"""Minimal client for the hosted Firecrawl MCP server (streamable HTTP, JSON-RPC 2.0).

Hands a thin scout agent Firecrawl's hosted MCP tools: dedicated B2B company waterfall enrichment,
web search, page scrape, and the Alexandria data library (free catalogue browsing plus typed
provider reads). Standard-library only so it stays dependency-free across harnesses.
"""
from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any

DEFAULT_URL = "https://mcp.firecrawl.dev/v2/mcp"
DEFAULT_TOOLS = (
    "people_company_enrich",
    "firecrawl_search",
    "firecrawl_scrape",
    "alexandria_library_search",
    "alexandria_library_read",
)
# Catalogue browsing returns provider contracts, not billed data, so it does not consume the paid call budget.
FREE_TOOLS = ("alexandria_library_search",)
FETCH_TOOLS = ("firecrawl_scrape",)
PROTOCOL_VERSION = "2025-03-26"
MAX_TOOL_DESCRIPTION = 1024  # OpenAI function-tool description limit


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

    # ---- transport -------------------------------------------------------------------------------------------
    def _post(self, body: dict[str, Any]) -> tuple[int, list[dict[str, Any]]]:
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
            "Authorization": f"Bearer {self.api_key}",
            "MCP-Protocol-Version": PROTOCOL_VERSION,
        }
        if self.session_id:
            headers["Mcp-Session-Id"] = self.session_id
        req = urllib.request.Request(self.url, data=json.dumps(body).encode(), headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                status = resp.status
                sid = resp.headers.get("Mcp-Session-Id")
                if sid:
                    self.session_id = sid
                raw = resp.read().decode("utf-8", errors="replace")
        except urllib.error.HTTPError as exc:
            raw = exc.read().decode("utf-8", errors="replace")
            return exc.code, [{"error": {"message": raw[:800]}}]
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            return 0, [{"error": {"message": f"{type(exc).__name__}: {exc}"[:800]}}]
        messages: list[dict[str, Any]] = []
        # Split strictly on ASCII newlines (not str.splitlines(), which splits on Unicode U+2028/U+2029 inside
        # JSON string payloads and breaks SSE `data:` frames).
        for line in raw.replace("\r\n", "\n").split("\n"):
            if line.startswith("data:"):
                payload = line[5:].strip()
                if payload:
                    messages.append(json.loads(payload))
        if not messages and raw.strip():
            parsed = json.loads(raw)
            messages = parsed if isinstance(parsed, list) else [parsed]
        return status, messages

    def _rpc(self, method: str, params: dict[str, Any] | None = None) -> tuple[int, dict[str, Any]]:
        self._next_id += 1
        status, messages = self._post({"jsonrpc": "2.0", "id": self._next_id, "method": method, "params": params or {}})
        for message in messages:
            if message.get("id") == self._next_id or "result" in message or "error" in message:
                return status, message
        return status, {"error": {"message": "no JSON-RPC reply"}}

    def connect(self) -> None:
        if self._specs or not self.tools:
            return
        status, reply = self._rpc("initialize", {
            "protocolVersion": PROTOCOL_VERSION,
            "capabilities": {},
            "clientInfo": {"name": "openbenchmarks-firmographics", "version": "1"},
        })
        if "result" not in reply:
            raise McpError(f"MCP initialize failed (HTTP {status}): {reply.get('error')}", http_status=status)
        self.instructions = str(reply["result"].get("instructions") or "")
        self._post({"jsonrpc": "2.0", "method": "notifications/initialized"})
        status, reply = self._rpc("tools/list")
        if "result" not in reply:
            raise McpError(f"MCP tools/list failed (HTTP {status}): {reply.get('error')}", http_status=status)
        listed = {tool["name"]: tool for tool in reply["result"].get("tools", [])}
        missing = [name for name in self.tools if name not in listed]
        if missing:
            raise McpError(f"MCP server does not list {missing}; listed: {sorted(listed)}", http_status=status)
        self._specs = [listed[name] for name in self.tools]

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
        """The server's instructions for the model, plus any server tool-description text clipped by OpenAI's
        1,024-char tool-description cap. FIRECRAWL_MCP_INSTRUCTIONS=0 leaves them out (ablation knob)."""
        self.connect()
        if os.environ.get("FIRECRAWL_MCP_INSTRUCTIONS") == "0":
            return ""
        parts = [self.instructions] if self.instructions else []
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
