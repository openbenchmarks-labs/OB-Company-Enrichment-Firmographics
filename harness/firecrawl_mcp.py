"""Minimal client for the hosted Firecrawl MCP server (streamable HTTP, JSON-RPC 2.0).

Hands a thin scout agent Firecrawl's hosted MCP tools: dedicated B2B company waterfall enrichment,
web search, page scrape, and the Alexandria data library (free catalogue browsing plus typed
provider reads). Uses `harness.http_client`'s pooled `requests.Session` (so keep-alive connections
and `connect_ms()` timing match REST peers), bounded retry/backoff on `429` and `5xx`, and process/
thread caching of MCP `tools/list` specs, `instructions`, and sessions.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import re
import threading
import time
from dataclasses import dataclass, field
from email.utils import parsedate_to_datetime
from typing import Any

import requests

from harness import http_client

DEFAULT_URL = "https://mcp.firecrawl.dev/v2/mcp"
DEFAULT_TOOLS = (
    "people_company_enrich",
    "firecrawl_search",
    "firecrawl_scrape",
)
# Catalogue browsing returns provider contracts, not billed data, so it does not consume the paid call budget.
FREE_TOOLS = ("alexandria_library_search",)
FETCH_TOOLS = ("firecrawl_scrape",)
AUTH_GATED_TOOL_PREFIXES = ("alexandria_", "people_company_")
PROTOCOL_VERSION = "2025-03-26"
MAX_TOOL_DESCRIPTION = 1024  # OpenAI function-tool description limit

RETRY_STATUSES = {429, 500, 502, 503, 504}
DEFAULT_MAX_RETRIES = 3
MAX_RETRY_DELAY_S = 30.0

# Process-wide cache of immutable (instructions, specs) keyed by (url, api_key_sha256, tools), plus
# thread-local session_id cache so worker threads reuse initialized MCP sessions across companies
# without firing 3 handshake RPCs per company.
_SPEC_CACHE_LOCK = threading.Lock()
_SPEC_CACHE: dict[tuple[str, str, tuple[str, ...]], tuple[str, list[dict[str, Any]]]] = {}
_THREAD_SESSIONS = threading.local()


def clear_cache() -> None:
    """Clear cached MCP specs/instructions and current thread's session cache (used by tests)."""
    with _SPEC_CACHE_LOCK:
        _SPEC_CACHE.clear()
    sessions = getattr(_THREAD_SESSIONS, "by_key", None)
    if isinstance(sessions, dict):
        sessions.clear()


def _normalize_description(spec: dict[str, Any]) -> str:
    return " ".join((spec.get("description") or "").split())


def _split_description(description: str) -> tuple[str, str]:
    """Keep the function-tool description within OpenAI's 1,024-char limit without losing its tail."""
    if len(description) <= MAX_TOOL_DESCRIPTION:
        return description, ""
    head = description[: MAX_TOOL_DESCRIPTION - 1]
    cut = head.rsplit(" ", 1)[0] if " " in head else head
    tail = description[len(cut):].lstrip()
    return cut + "…", tail


def _retry_after_seconds(value: str | None) -> float | None:
    if not value:
        return None
    try:
        return min(max(0.0, float(value)), MAX_RETRY_DELAY_S)
    except ValueError:
        try:
            delay = parsedate_to_datetime(value).timestamp() - time.time()
            return min(max(0.0, delay), MAX_RETRY_DELAY_S)
        except (ValueError, TypeError, OverflowError):
            return None


def _parse_messages(raw: str) -> list[dict[str, Any]]:
    """Parse SSE `data:` frames or a plain JSON body, ignoring non-JSON keepalives/sentinels (`data: [DONE]`)."""
    messages: list[dict[str, Any]] = []
    # Split strictly on ASCII newlines (not str.splitlines(), which splits on Unicode U+2028/U+2029 inside
    # JSON string payloads and breaks SSE `data:` frames).
    for line in raw.replace("\r\n", "\n").split("\n"):
        if line.startswith("data:"):
            payload = line[5:].strip()
            if not payload or payload == "[DONE]":
                continue
            try:
                parsed = json.loads(payload)
            except json.JSONDecodeError:
                continue
            if isinstance(parsed, dict):
                messages.append(parsed)
            elif isinstance(parsed, list):
                messages.extend(item for item in parsed if isinstance(item, dict))
    if not messages and raw.strip():
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            return [{"error": {"message": raw[:800]}}]
        if isinstance(parsed, list):
            messages = [item for item in parsed if isinstance(item, dict)]
        elif isinstance(parsed, dict):
            messages = [parsed]
    return messages


def _is_session_expired(status: int, reply: dict[str, Any]) -> bool:
    if status == 404:
        return True
    err = reply.get("error")
    msg = (err.get("message") if isinstance(err, dict) else str(err or "")).lower()
    return "session" in msg and any(w in msg for w in ("expired", "not found", "invalid", "unknown", "closed"))


class McpError(RuntimeError):
    """MCP session or transport error carrying its HTTP status when available."""

    def __init__(self, message: str, *, http_status: int = 0) -> None:
        super().__init__(message)
        self.http_status = http_status


@dataclass
class McpCall:
    name: str
    arguments: dict[str, Any]
    text: str
    is_error: bool
    http_status: int
    elapsed_ms: int
    error: str | None = None
    raw: Any = None


@dataclass
class FirecrawlMcp:
    api_key: str = field(repr=False)
    url: str = DEFAULT_URL
    tools: tuple[str, ...] = DEFAULT_TOOLS
    timeout: float = 120.0
    max_retries: int = DEFAULT_MAX_RETRIES
    use_cache: bool = True
    session_id: str | None = None
    # Server guidance returned by initialize. Added to the scout's system prompt, along with any tool-description
    # tails clipped by OpenAI's 1,024-char tool-description cap.
    instructions: str = ""
    _specs: list[dict[str, Any]] = field(default_factory=list)
    _next_id: int = 0

    @classmethod
    def from_env(cls, tools: tuple[str, ...] | list[str] | None = None, **kwargs: Any) -> "FirecrawlMcp":
        key = os.environ.get("FIRECRAWL_API_KEY") or ""
        if not key:
            raise McpError("FIRECRAWL_API_KEY is not set", http_status=401)
        url = os.environ.get("FIRECRAWL_MCP_URL") or DEFAULT_URL
        selected = DEFAULT_TOOLS if tools is None else tuple(tools)
        return cls(api_key=key, url=url, tools=selected, **kwargs)

    def _cache_key(self) -> tuple[str, str, tuple[str, ...]]:
        key_hash = hashlib.sha256(self.api_key.encode("utf-8")).hexdigest()[:16]
        return (self.url, key_hash, self.tools)

    def _session_cache_key(self) -> tuple[str, str]:
        key_hash = hashlib.sha256(self.api_key.encode("utf-8")).hexdigest()[:16]
        return (self.url, key_hash)

    def _thread_sessions(self) -> dict[tuple[str, str], str]:
        by_key = getattr(_THREAD_SESSIONS, "by_key", None)
        if not isinstance(by_key, dict):
            by_key = {}
            _THREAD_SESSIONS.by_key = by_key
        return by_key

    # ---- transport -------------------------------------------------------------------------------------------
    def _post(self, body: dict[str, Any], *, idempotent: bool = False) -> tuple[int, list[dict[str, Any]]]:
        session = http_client.session_for(self.url)
        attempts = max(1, self.max_retries + 1)
        for attempt in range(attempts):
            headers = {
                "Content-Type": "application/json",
                "Accept": "application/json, text/event-stream",
                "Authorization": f"Bearer {self.api_key}",
                "MCP-Protocol-Version": PROTOCOL_VERSION,
            }
            if self.session_id:
                headers["Mcp-Session-Id"] = self.session_id
            try:
                resp = session.post(self.url, json=body, headers=headers, timeout=self.timeout)
            except (requests.ConnectionError, requests.Timeout, requests.exceptions.ChunkedEncodingError) as exc:
                can_retry = attempt < attempts - 1 and (idempotent or http_client.not_sent(exc))
                if not can_retry:
                    return 0, [{"error": {"message": f"{type(exc).__name__}: {exc}"[:800]}}]
                time.sleep(min(MAX_RETRY_DELAY_S, 1.5 * (2 ** attempt) + random.uniform(0, 0.5)))
                continue

            status = resp.status_code
            sid = resp.headers.get("Mcp-Session-Id")
            if sid:
                self.session_id = sid
                if self.use_cache:
                    self._thread_sessions()[self._session_cache_key()] = sid
            raw = resp.text

            if status in RETRY_STATUSES and attempt < attempts - 1:
                delay = _retry_after_seconds(resp.headers.get("Retry-After"))
                if delay is None:
                    delay = min(MAX_RETRY_DELAY_S, 1.5 * (2 ** attempt) + random.uniform(0, 0.5))
                time.sleep(delay)
                continue

            if not (200 <= status < 300):
                parsed = _parse_messages(raw)
                if parsed and any("error" in m for m in parsed):
                    return status, parsed
                return status, [{"error": {"message": raw[:800]}}]

            return status, _parse_messages(raw)
        return 0, [{"error": {"message": "exhausted MCP retries"}}]

    def _rpc(self, method: str, params: dict[str, Any] | None = None, *, idempotent: bool = False) -> tuple[int, dict[str, Any]]:
        self._next_id += 1
        status, messages = self._post(
            {"jsonrpc": "2.0", "id": self._next_id, "method": method, "params": params or {}},
            idempotent=idempotent,
        )
        for message in messages:
            if message.get("id") == self._next_id or "result" in message or "error" in message:
                return status, message
        return status, {"error": {"message": "no JSON-RPC reply"}}

    def _initialize_session(self) -> str:
        self.session_id = None
        status, reply = self._rpc(
            "initialize",
            {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": {"name": "openbenchmarks-firmographics", "version": "1"},
            },
            idempotent=True,
        )
        if "result" not in reply:
            raise McpError(f"MCP initialize failed (HTTP {status}): {reply.get('error')}", http_status=status)
        instructions = str(reply["result"].get("instructions") or "")
        self._post({"jsonrpc": "2.0", "method": "notifications/initialized"}, idempotent=True)
        return instructions

    def connect(self) -> None:
        if self._specs or not self.tools:
            return
        cache_key = self._cache_key()
        sess_key = self._session_cache_key()
        if self.use_cache:
            with _SPEC_CACHE_LOCK:
                cached = _SPEC_CACHE.get(cache_key)
            if cached is not None:
                self.instructions, self._specs = cached[0], list(cached[1])
                if not self.session_id:
                    self.session_id = self._thread_sessions().get(sess_key)
                if not self.session_id:
                    self._initialize_session()
                return

        self.instructions = self._initialize_session()
        status, reply = self._rpc("tools/list", idempotent=True)
        if "result" not in reply:
            raise McpError(f"MCP tools/list failed (HTTP {status}): {reply.get('error')}", http_status=status)
        listed = {tool["name"]: tool for tool in reply["result"].get("tools", []) if isinstance(tool, dict) and tool.get("name")}
        missing = [name for name in self.tools if name not in listed]
        if missing:
            # HTTP 200 omitting auth-gated Alexandria/enrichment tools indicates an invalid/unauthenticated key.
            err_status = (
                401
                if status == 200 and any(name.startswith(AUTH_GATED_TOOL_PREFIXES) for name in missing)
                else status
            )
            raise McpError(f"MCP server does not list {missing}; listed: {sorted(listed)}", http_status=err_status)
        self._specs = [listed[name] for name in self.tools]
        if self.use_cache:
            with _SPEC_CACHE_LOCK:
                _SPEC_CACHE[cache_key] = (self.instructions, list(self._specs))

    # ---- what the model sees ---------------------------------------------------------------------------------
    def tool_specs(self, *, allow_fetch: bool = True) -> list[dict[str, Any]]:
        """OpenAI Responses function tools built from the server's tool names, descriptions, and input schemas."""
        self.connect()
        out = []
        for spec in self._specs:
            if spec["name"] in FETCH_TOOLS and not allow_fetch:
                continue
            description, _ = _split_description(_normalize_description(spec))
            parameters = dict(spec.get("inputSchema") or {"type": "object", "properties": {}})
            parameters.pop("$schema", None)
            out.append({
                "type": "function",
                "name": spec["name"],
                "description": description,
                "parameters": parameters,
                "strict": False,
            })
        return out

    def system_instructions(self, *, allow_fetch: bool = True) -> str:
        """Any server tool-description text clipped by OpenAI's 1,024-char tool-description cap, plus the server's
        global `initialize` instructions when `FIRECRAWL_MCP_INSTRUCTIONS=1` (off by default to avoid nudging the
        lean 3-tool firmographics setup toward unused catalogue tools)."""
        self.connect()
        include_server_instructions = os.environ.get("FIRECRAWL_MCP_INSTRUCTIONS", "0") == "1"
        parts = [self.instructions] if (include_server_instructions and self.instructions) else []
        overflow: list[str] = []
        for spec in self._specs:
            if spec["name"] in FETCH_TOOLS and not allow_fetch:
                continue
            _, tail = _split_description(_normalize_description(spec))
            if tail:
                overflow.append(f"- {spec['name']} (continued): {tail}")
        if overflow:
            parts.append("Additional MCP tool descriptions:\n" + "\n".join(overflow))
        return "\n\n".join(parts)

    def is_free(self, name: str) -> bool:
        return name in FREE_TOOLS

    def is_fetch(self, name: str) -> bool:
        return name in FETCH_TOOLS

    # ---- calls -----------------------------------------------------------------------------------------------
    def call(self, name: str, arguments: dict[str, Any]) -> McpCall:
        self.connect()
        if name not in self.tools:
            return McpCall(name, arguments, "", True, 0, 0, error=f"unknown tool {name}")
        started = time.perf_counter()
        status, reply = self._rpc("tools/call", {"name": name, "arguments": arguments})
        # If a cached session expired on the server, re-initialize once and retry the tool call.
        if "result" not in reply and self.session_id and _is_session_expired(status, reply):
            if self.use_cache:
                self._thread_sessions().pop(self._session_cache_key(), None)
            try:
                self._initialize_session()
            except McpError as exc:
                elapsed = int((time.perf_counter() - started) * 1000)
                return McpCall(name, arguments, "", True, exc.http_status, elapsed, error=str(exc)[:800])
            status, reply = self._rpc("tools/call", {"name": name, "arguments": arguments})

        elapsed = int((time.perf_counter() - started) * 1000)
        if "result" not in reply:
            message = (reply.get("error") or {}).get("message") or str(reply)[:800]
            return McpCall(name, arguments, "", True, status, elapsed, error=f"MCP error (HTTP {status}): {message}")
        result = reply["result"]
        parts = [c.get("text", "") for c in result.get("content", []) if c.get("type") == "text"]
        text = "\n".join(part for part in parts if part)
        if not text and result.get("structuredContent") is not None:
            text = json.dumps(result["structuredContent"], ensure_ascii=False)
        is_error = bool(result.get("isError"))
        return McpCall(
            name, arguments, text, is_error, status, elapsed,
            error=text[:800] if is_error else None,
            raw=result,
        )


def urls_in(text: str) -> list[str]:
    """http(s) URLs found in a tool reply."""
    return [m.rstrip(').,"\'>]') for m in re.findall(r"https?://[^\s\"'<>)\]]+", text)]
