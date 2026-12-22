"""Firecrawl, in two forms.

1. Firecrawl Agent (setup `firecrawl-agent`):
   One agent run per company at POST /v2/agent with the shared research instruction and the shared output schema, the
   same input every web-research tool gets. The call usually answers synchronously; under load it returns a job id,
   which is polled at GET /v2/agent/<id> until the run completes. Firecrawl bills credits per run (reported as
   `creditsUsed`); `maxCredits` caps one run so a single company cannot run away with the budget.

2. Firecrawl MCP — Scout + Alexandria (setup `firecrawl-mcp`):
   A thin, open multi-turn scout loop over Firecrawl's hosted MCP server (`POST https://mcp.firecrawl.dev/v2/mcp`),
   exposing Firecrawl's B2B company enrichment waterfall (`people_company_enrich`), web search (`firecrawl_search`),
   and page scrape (`firecrawl_scrape`) by default (additional Alexandria library tools remain configurable via
   `tools` in `tools/firecrawl.yaml`). Uses the exact same shared research instruction and strict `OUTPUT_SCHEMA`
   with no hidden extraction pass. Bills exact Firecrawl credits reported per MCP call at the Standard annual rate
   ($0.00083/credit) plus transparent scout model token cost in the raw audit.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from functools import cache
from typing import Any

from harness import http_client
from harness.firecrawl_mcp import DEFAULT_TOOLS, FirecrawlMcp, McpCall, McpError
from harness.models import Answer, Company
from harness.tool_base import Adapter, OurFailure
from harness.web_research import OUTPUT_SCHEMA, company_record, has_scored_value, instruction, parse_structured_value

URL = "https://api.firecrawl.dev/v2/agent"
COST_UNIT = "firecrawl_credit"
# A run still unfinished after this long is recorded as an error. The funding benchmark measured a 57 s median and a
# tail past 180 s, so the cutoff sits far above it.
DEADLINE_S = 600
POLL_S = 1
# A "completed" reply often lacks creditsUsed, or reports 0; the count lands in the same job a moment later. Read the
# finished job again for up to this long before keeping what it gave. Firecrawl keeps a finished job for about 24 hours,
# so a count still missing here can be read from the saved job_id after the run.
CREDITS_WAIT_S = 10

# ---- Firecrawl MCP (Scout + Alexandria) constants ------------------------------------------------------------
DEFAULT_MCP_MODEL = "gpt-6.1-sol"
DEFAULT_MCP_REASONING_EFFORT = "medium"
DEFAULT_MCP_MAX_TURNS = 6
DEFAULT_MCP_MAX_TOOL_CALLS = 6
DEFAULT_MCP_MAX_FETCHES = 2
DEFAULT_MCP_MAX_RESULTS = 10
DEFAULT_MCP_MAX_OUTPUT_TOKENS = 8000
DEFAULT_USD_PER_CREDIT = 0.00083
MCP_MODEL_TIMEOUT_S = 300
MCP_RESULT_CHARS = 32_000
AUDIT_PREVIEW_CHARS = 4096

# Only genuine account/auth/billing errors (401/402) classify as `error_class="ours"` (`OurFailure`).
# HTTP 403 (e.g. site-blocked scrapes such as LinkedIn) and 429 (retried in FirecrawlMcp with backoff)
# must never halt grading for the entire setup.
_MCP_ACCOUNT_STATUSES = {401, 402}
_MCP_ACCOUNT_PHRASES = (
    "api key is invalid",
    "invalid api key",
    "revoked",
    "insufficient credits",
    "payment required",
    "unauthorized",
)
_MCP_CREDIT_KEYS = ("creditsCost", "creditsUsed", "credits_used", "credits")
# Fallback list credits used ONLY when a flat-priced MCP tool omits explicit usage. Variable-priced tools
# (`people_company_enrich`, `people_company_search`, `alexandria_library_read`) are never silently imputed as 0.
_MCP_FALLBACK_CREDITS: dict[str, float] = {
    "firecrawl_search": 2.0,
    "firecrawl_scrape": 1.0,
}

# Standard OpenAI list prices per million tokens: (input, cached_input, cache_write, output).
# Aligned with `tools/model-only.yaml` (`gpt-6.3-astra`: $10/$50) and OB-Company-Search-Multi-Turn (`gpt-6.1-sol`: $2/$10).
MODEL_LIST_PRICES: dict[str, tuple[float, float, float, float]] = {
    "gpt-6.1-sol": (2.0, 0.10, 2.50, 10.0),
    "gpt-6-luna": (0.10, 0.01, 0.125, 0.50),
    "gpt-6.3-astra": (10.0, 0.50, 12.50, 50.0),
    "gpt-5.6-sol": (5.0, 0.50, 6.25, 30.0),
}

MCP_SCOUT_SYSTEM_PROMPT = """You are a company-enrichment research scout. Your goal is to return the exact requested JSON company-enrichment record for the supplied company domain and name, using the Firecrawl MCP tools provided.

Tools & budgets:
- Configured tools: {tool_list}.
- Budgets: {budget_summary}, across at most {max_turns} turns.{free_note}

Research strategy:
- When `people_company_enrich` is available, call it first with the company domain and name to get structured firmographics quickly.
- Use {verify_tools} to fill any missing fields or verify headquarters, founding year, industry, LinkedIn page, and headcount band.
- If the company's own website states headquarters or founding year differently from a third-party directory, prefer the company's own website.
- Never substitute a parent company, subsidiary, similarly named company, or brand owner unless the supplied domain itself identifies that entity.
- Stop calling tools and return the final strict JSON object as soon as the five firmographic fields are well-supported."""


def unwrap(data: Any) -> Any:
    """Some agent responses nest the object under one key named after the schema; take it out when the flat fields
    are absent."""
    if isinstance(data, dict) and len(data) == 1 and not any(k in data for k in OUTPUT_SCHEMA["properties"]):
        inner = next(iter(data.values()))
        if isinstance(inner, dict):
            return inner
    return data


class FirecrawlAgent(Adapter):
    def request_body(self, company: Company) -> dict[str, Any]:
        return {
            "prompt": instruction(company.name, company.domain),
            "model": self.settings.get("model", "spark-2"),
            "schema": OUTPUT_SCHEMA,
            "maxCredits": int(self.settings.get("max_credits", 1500)),
        }

    def lookup(self, company: Company) -> Answer:
        headers = {"Authorization": f"Bearer {self.key('FIRECRAWL_API_KEY')}", "Content-Type": "application/json"}
        connect_before = http_client.connect_ms()
        started = time.monotonic()
        request_body = self.request_body(company)
        body = http_client.request_json("POST", URL, headers=headers, json=request_body, timeout=DEADLINE_S).body
        job_id = body.get("id") or body.get("jobId")
        while True:
            status = body.get("status")
            if status in ("failed", "cancelled"):
                raise RuntimeError(f"Firecrawl agent {status}: {body.get('error') or body.get('message')}")
            if status == "completed" or body.get("data") is not None:
                break
            if not job_id:
                raise ValueError(f"Firecrawl returned no data and no job id (status {status!r})")
            if time.monotonic() - started > DEADLINE_S:
                raise TimeoutError(f"Firecrawl agent {job_id} did not finish within {DEADLINE_S} s")
            time.sleep(POLL_S)
            response = http_client.request("GET", f"{URL}/{job_id}", headers=headers, timeout=60)
            if response.status == 404:  # the job is not always queryable the instant its id comes back
                continue
            if not response.ok:
                raise http_client.HTTPError(response, f"{URL}/{job_id}")
            body = response.body
        # Firecrawl gives no run timestamps, so the time is our own clock less our connection setup. Polls are 1 s
        # apart, so a run that went async can read up to 1 s long.
        latency_ms = round((time.monotonic() - started) * 1000 - (http_client.connect_ms() - connect_before))
        credits = body.get("creditsUsed")
        credit_polls = 0
        waited_from = time.monotonic()
        while not (isinstance(credits, (int, float)) and credits > 0) and job_id \
                and time.monotonic() - waited_from < CREDITS_WAIT_S:
            time.sleep(POLL_S)
            credit_polls += 1
            response = http_client.request("GET", f"{URL}/{job_id}", headers=headers, timeout=60)
            if response.ok and isinstance(response.body, dict) and isinstance(response.body.get("creditsUsed"), (int, float)):
                credits = response.body["creditsUsed"]
        units = credits if isinstance(credits, (int, float)) else None
        raw = {"request": {k: v for k, v in request_body.items() if k != "schema"}, "response": body, "job_id": job_id,
               "credits_used": credits, "credit_polls": credit_polls}
        value = parse_structured_value(unwrap(body.get("data")))
        if not has_scored_value(value):
            return self.answer(company, "not_found", latency_ms=latency_ms, cost_units=units, cost_unit=COST_UNIT, raw=raw)
        return self.answer(
            company, "ok", {**company_record(value).fields(), "sources": value["sources"]},
            latency_ms=latency_ms, cost_units=units, cost_unit=COST_UNIT, raw=raw,
        )


# ---- Firecrawl MCP (Scout + Alexandria) helpers --------------------------------------------------------------
def _first_credit_in(container: Any) -> float | None:
    if not isinstance(container, dict):
        return None
    for key in _MCP_CREDIT_KEYS:
        val = container.get(key)
        if not isinstance(val, bool) and isinstance(val, (int, float)) and val >= 0:
            return float(val)
    return None


def _extract_credits_from_obj(parsed: Any) -> float | None:
    if not isinstance(parsed, dict):
        return None
    data = parsed.get("data") if isinstance(parsed.get("data"), dict) else None
    metadata = parsed.get("metadata") if isinstance(parsed.get("metadata"), dict) else None
    data_metadata = data.get("metadata") if (data is not None and isinstance(data.get("metadata"), dict)) else None
    for container in (parsed, data, metadata, data_metadata):
        found = _first_credit_in(container)
        if found is not None:
            return found
    if data is not None and isinstance(data.get("alexandria"), list):
        total = 0.0
        found_any = False
        for item in data["alexandria"]:
            if not isinstance(item, dict):
                continue
            item_val = None
            for sub in (item, item.get("metadata"), item.get("data")):
                item_val = _first_credit_in(sub)
                if item_val is not None:
                    break
            if item_val is not None:
                total += item_val
                found_any = True
        if found_any:
            return total
    providers = parsed.get("providers")
    if isinstance(providers, list):
        total = 0.0
        found_any = False
        for item in providers:
            if not isinstance(item, dict):
                continue
            val = _first_credit_in(item)
            if val is not None:
                total += val
                found_any = True
        if found_any:
            return total
    return None


def _normalize_mcp_arguments(name: str, arguments: dict[str, Any], *, max_results: int) -> dict[str, Any]:
    """Enforce search-result parity on `firecrawl_search` (inject default `limit` and clamp `limit <= max_results`)."""
    args = dict(arguments)
    if name == "firecrawl_search" and max_results > 0:
        raw_limit = args.get("limit")
        if isinstance(raw_limit, bool) or not isinstance(raw_limit, (int, float)):
            args["limit"] = max_results
        else:
            args["limit"] = max(1, min(int(raw_limit), max_results))
    return args


def _mcp_call_ops(name: str, arguments: dict[str, Any]) -> int:
    """How many paid budget slots one MCP call consumes (`len(calls)` for batched `alexandria_library_read`)."""
    if name == "alexandria_library_read":
        calls = arguments.get("calls")
        if isinstance(calls, list) and len(calls) > 0:
            return len(calls)
    return 1


def extract_mcp_credits(text: str, tool_name: str, *, raw: Any = None, is_free: bool = False) -> tuple[float | None, str]:
    """Read exact Firecrawl credits reported in an MCP tool reply.

    Returns `(credits, source)` where `source` is:
      - `"free"`: free catalogue lookup (0 credits)
      - `"reported"`: explicit numeric credits field in text JSON or `raw["structuredContent"]`
      - `"imputed"`: flat-priced tool omitted usage; fell back to `_MCP_FALLBACK_CREDITS`
      - `"missing"`: variable-priced tool omitted usage (never silently imputed as 0)
    """
    if is_free:
        return 0.0, "free"
    candidates: list[Any] = []
    try:
        candidates.append(json.loads(text))
    except (TypeError, json.JSONDecodeError):
        pass
    if isinstance(raw, dict) and isinstance(raw.get("structuredContent"), dict):
        candidates.append(raw["structuredContent"])
    for parsed in candidates:
        found = _extract_credits_from_obj(parsed)
        if found is not None:
            return found, "reported"
    if tool_name in _MCP_FALLBACK_CREDITS:
        return _MCP_FALLBACK_CREDITS[tool_name], "imputed"
    return None, "missing"


def _is_account_error(http_status: int, error_text: str | None) -> bool:
    if http_status in _MCP_ACCOUNT_STATUSES:
        return True
    err_lower = (error_text or "").lower()
    return any(phrase in err_lower for phrase in _MCP_ACCOUNT_PHRASES)


def _model_rates(model: str | None) -> tuple[float, float, float, float] | None:
    if not model:
        return None
    if model in MODEL_LIST_PRICES:
        return MODEL_LIST_PRICES[model]
    # Handle dated snapshot IDs returned in response.model (e.g. "gpt-6.1-sol-2026-11-01").
    for name in sorted(MODEL_LIST_PRICES, key=len, reverse=True):
        if model.startswith(name + "-"):
            return MODEL_LIST_PRICES[name]
    return None


def compute_model_cost_usd(
    model_usage: dict[str, tuple[int, int, int, int]],
    fallback_model: str,
) -> float | None:
    total = 0.0
    for served_model, (inp, cached, cache_write, out) in model_usage.items():
        rates = _model_rates(served_model) or _model_rates(fallback_model)
        if rates is None:
            return None
        in_rate, cached_rate, cache_write_rate, out_rate = rates
        cached_clamped = min(cached, inp)
        write_clamped = min(cache_write, max(inp - cached_clamped, 0))
        uncached = max(inp - cached_clamped - write_clamped, 0)
        total += (
            uncached * in_rate
            + cached_clamped * cached_rate
            + write_clamped * cache_write_rate
            + out * out_rate
        ) / 1_000_000.0
    return round(total, 6)


def _bounded_preview(text: str) -> Any:
    if len(text) <= AUDIT_PREVIEW_CHARS:
        try:
            return json.loads(text)
        except (TypeError, json.JSONDecodeError):
            return text
    return {"truncated": True, "total_chars": len(text), "preview": text[:AUDIT_PREVIEW_CHARS]}


def _item_type(item: Any) -> str:
    return str(item.get("type") if isinstance(item, dict) else getattr(item, "type", "") or "")


def _function_calls(response: Any) -> list[Any]:
    return [item for item in (getattr(response, "output", None) or []) if _item_type(item) == "function_call"]


def _call_value(call: Any, key: str) -> str:
    value = call.get(key) if isinstance(call, dict) else getattr(call, key, "")
    return str(value or "")


def _call_arguments(call: Any) -> dict[str, Any]:
    raw = call.get("arguments") if isinstance(call, dict) else getattr(call, "arguments", "{}")
    if isinstance(raw, dict):
        return raw
    try:
        parsed = json.loads(raw or "{}")
    except json.JSONDecodeError:
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _item_as_input(item: Any) -> dict[str, Any]:
    if isinstance(item, dict):
        return item
    if hasattr(item, "model_dump"):
        return item.model_dump(mode="json", exclude_none=True)
    payload = {
        "type": getattr(item, "type", None),
        "id": getattr(item, "id", None),
        "call_id": getattr(item, "call_id", None),
        "name": getattr(item, "name", None),
        "arguments": getattr(item, "arguments", None),
        "status": getattr(item, "status", None),
    }
    return {k: v for k, v in payload.items() if v is not None}


def _response_dict(response: Any) -> dict[str, Any]:
    if isinstance(response, dict):
        return response
    if hasattr(response, "model_dump"):
        return response.model_dump(mode="json", exclude_none=True)
    return {}


def _final_answer_text(response: Any, response_dict: dict[str, Any]) -> str:
    """Read the final non-commentary output_text from a Responses API reply."""
    text = "".join(
        part.get("text", "")
        for item in response_dict.get("output") or []
        if isinstance(item, dict) and item.get("type") == "message" and item.get("phase") != "commentary"
        for part in item.get("content") or []
        if isinstance(part, dict) and part.get("type") == "output_text"
    ).strip()
    if text:
        return text
    return str(getattr(response, "output_text", "") or "").strip()


def _extract_usage(response: Any) -> tuple[int, int, int, int]:
    usage = response.get("usage") if isinstance(response, dict) else getattr(response, "usage", None)
    if usage is None:
        return 0, 0, 0, 0
    if isinstance(usage, dict):
        details = usage.get("input_tokens_details") or {}
        cached = details.get("cached_tokens") if isinstance(details, dict) else getattr(details, "cached_tokens", 0)
        cwrite = (details.get("cache_write_tokens") if isinstance(details, dict)
                  else getattr(details, "cache_write_tokens", 0))
        return (
            int(usage.get("input_tokens") or 0),
            int(cached or 0),
            int(cwrite or 0),
            int(usage.get("output_tokens") or 0),
        )
    details = getattr(usage, "input_tokens_details", None)
    return (
        int(getattr(usage, "input_tokens", 0) or 0),
        int(getattr(details, "cached_tokens", 0) or 0),
        int(getattr(details, "cache_write_tokens", 0) or 0),
        int(getattr(usage, "output_tokens", 0) or 0),
    )


@cache
def _openai_client_cached(api_key: str, base_url: str) -> Any:
    from openai import OpenAI

    return OpenAI(api_key=api_key, base_url=base_url)


def _openai_client() -> Any:
    key = os.getenv("OPENAI_API_KEY")
    if not key:
        raise OurFailure("firecrawl-mcp: OPENAI_API_KEY is not set")
    base_url = (os.getenv("OPENAI_BASE_URL") or "https://api.openai.com/v1").rstrip("/")
    return _openai_client_cached(key, base_url)


class FirecrawlMcpScout(Adapter):
    """Firecrawl Scout + Alexandria over hosted MCP (`https://mcp.firecrawl.dev/v2/mcp`).

    Called directly on OpenAI with `OPENAI_API_KEY` (like `model-only-gpt-6.3-astra`), also when Azure OpenAI
    is configured for the judge, because `gpt-6.1-sol` is not deployed on Azure.
    """

    def _configured_tools(self) -> tuple[str, ...]:
        if "tools" in self.settings and self.settings["tools"] is not None:
            return tuple(self.settings["tools"])
        return DEFAULT_TOOLS

    def missing_env(self) -> list[str]:
        missing: list[str] = []
        if self._configured_tools() and not os.getenv("FIRECRAWL_API_KEY"):
            missing.append("FIRECRAWL_API_KEY")
        if not os.getenv("OPENAI_API_KEY"):
            missing.append("OPENAI_API_KEY")
        return missing

    def lookup(self, company: Company) -> Answer:
        tools = self._configured_tools()
        mcp = FirecrawlMcp(
            api_key=self.key("FIRECRAWL_API_KEY"),
            url=os.getenv("FIRECRAWL_MCP_URL") or FirecrawlMcp.url,
            tools=tools,
        ) if tools else None
        client = _openai_client().with_options(timeout=MCP_MODEL_TIMEOUT_S, max_retries=4)
        return self.lookup_with_clients(company, mcp=mcp, client=client)

    def lookup_with_clients(self, company: Company, *, mcp: Any, client: Any) -> Answer:
        model = str(self.settings.get("model") or DEFAULT_MCP_MODEL)
        reasoning_effort = str(self.settings.get("reasoning_effort") or DEFAULT_MCP_REASONING_EFFORT)
        max_turns = max(1, int(self.settings.get("max_turns", DEFAULT_MCP_MAX_TURNS)))
        max_tool_calls = max(0, int(self.settings.get("max_tool_calls", DEFAULT_MCP_MAX_TOOL_CALLS)))
        max_fetches = max(0, int(self.settings.get("max_fetches", DEFAULT_MCP_MAX_FETCHES)))
        max_results = max(1, int(self.settings.get("max_results", DEFAULT_MCP_MAX_RESULTS)))
        max_output_tokens = int(self.settings.get("max_output_tokens", DEFAULT_MCP_MAX_OUTPUT_TOKENS))
        usd_per_credit = float((self.spec.get("pricing") or {}).get("usd") or DEFAULT_USD_PER_CREDIT)
        configured_tools = self._configured_tools()
        allow_fetch = max_fetches > 0

        connect_before = http_client.connect_ms()
        started = time.perf_counter()
        connect_started = time.perf_counter()
        mcp_instructions = ""
        tool_specs: list[dict[str, Any]] = []
        if configured_tools and mcp is not None:
            try:
                mcp.connect()
                tool_specs = mcp.tool_specs(allow_fetch=allow_fetch)
                mcp_instructions = mcp.system_instructions(allow_fetch=allow_fetch)
            except McpError as exc:
                if _is_account_error(exc.http_status, str(exc)):
                    raise OurFailure(f"{self.setup} MCP connect failed: {exc}") from exc
                raise
        mcp_connect_ms = round((time.perf_counter() - connect_started) * 1000)

        active_names = [t["name"] for t in tool_specs]
        free_names = [n for n in active_names if mcp is not None and mcp.is_free(n)]
        fetch_names = [n for n in active_names if mcp is not None and mcp.is_fetch(n)]
        paid_names = [n for n in active_names if n not in free_names and n not in fetch_names]

        conversation: list[dict[str, Any]] = []
        if tool_specs:
            budget_parts = [f"up to {max_tool_calls} paid data calls ({', '.join(paid_names) or 'none'})"]
            if fetch_names:
                budget_parts.append(f"up to {max_fetches} page scrapes ({', '.join(fetch_names)})")
            if free_names:
                budget_parts.append(f"up to {max_tool_calls} free catalogue lookups ({', '.join(free_names)})")
            free_note = (
                f"\n- Free catalogue lookups ({', '.join(f'`{n}`' for n in free_names)}) do not consume "
                "the paid data-call budget and may run in the same turn alongside paid calls."
                if free_names
                else ""
            )
            verify_candidates = [n for n in active_names if n != "people_company_enrich"]
            verify_tools = (
                ", ".join(f"`{n}`" for n in verify_candidates)
                if verify_candidates
                else "the available tools"
            )
            conversation.append({
                "role": "system",
                "content": MCP_SCOUT_SYSTEM_PROMPT.format(
                    tool_list=", ".join(active_names),
                    budget_summary=", ".join(budget_parts),
                    max_turns=max_turns,
                    free_note=free_note,
                    verify_tools=verify_tools,
                ),
            })
            if mcp_instructions:
                conversation.append({"role": "system", "content": mcp_instructions})
        conversation.append({"role": "user", "content": instruction(company.name, company.domain)})

        used = {"paid": 0, "fetch": 0, "free": 0}
        tool_calls: list[dict[str, Any]] = []
        turn_usages: list[dict[str, Any]] = []
        model_usage: dict[str, tuple[int, int, int, int]] = {}
        total_input_tokens = 0
        total_cached_tokens = 0
        total_cache_write_tokens = 0
        total_output_tokens = 0
        model_latency_ms = 0
        mcp_tool_latency_ms = 0
        credits_reported = 0.0
        credits_imputed = 0.0
        credits_missing_calls = 0

        parsed_value: dict[str, Any] | None = None
        for turn_index in range(1, max_turns + 1):
            final_turn = (turn_index == max_turns) or not tool_specs
            if final_turn and tool_specs:
                conversation.append({
                    "role": "system",
                    "content": "This is the final turn. Return the final company-enrichment JSON object now from the evidence collected.",
                })
            request: dict[str, Any] = {
                "model": model,
                "input": conversation,
                "max_output_tokens": max_output_tokens,
                "store": False,
                "text": {
                    "format": {
                        "type": "json_schema",
                        "name": "company_enrichment",
                        "strict": True,
                        "schema": OUTPUT_SCHEMA,
                    }
                },
            }
            if reasoning_effort and reasoning_effort != "none":
                request["reasoning"] = {"effort": reasoning_effort}
                request["include"] = ["reasoning.encrypted_content"]
            if tool_specs and not final_turn:
                request["tools"] = tool_specs

            turn_started = time.perf_counter()
            try:
                response = client.responses.create(**request)
            except Exception as exc:  # noqa: BLE001
                raise OurFailure(f"{self.setup} scout model error: {type(exc).__name__}: {exc}") from exc
            turn_ms = round((time.perf_counter() - turn_started) * 1000)
            model_latency_ms += turn_ms

            resp_dict = _response_dict(response)
            served_model = str(resp_dict.get("model") or getattr(response, "model", None) or model)
            inp, cached, cwrite, out = _extract_usage(response)
            total_input_tokens += inp
            total_cached_tokens += cached
            total_cache_write_tokens += cwrite
            total_output_tokens += out
            prior = model_usage.get(served_model, (0, 0, 0, 0))
            model_usage[served_model] = (prior[0] + inp, prior[1] + cached, prior[2] + cwrite, prior[3] + out)
            turn_usages.append({
                "turn": turn_index,
                "model": served_model,
                "response_id": resp_dict.get("id") or getattr(response, "id", None),
                "status": resp_dict.get("status") or getattr(response, "status", None),
                "latency_ms": turn_ms,
                "input_tokens": inp,
                "cached_input_tokens": cached,
                "cache_write_input_tokens": cwrite,
                "output_tokens": out,
            })

            calls = _function_calls(response)
            if not calls:
                resp_status = resp_dict.get("status") or getattr(response, "status", "completed")
                if resp_status not in ("completed", None):
                    raise ValueError(f"{self.setup} scout model did not complete: {resp_status}")
                if configured_tools and not any(entry["status"] == "ok" for entry in tool_calls):
                    raise ValueError(f"{self.setup} returned without a successful MCP tool call")
                final_text = _final_answer_text(response, resp_dict)
                if not final_text:
                    raise ValueError(f"{self.setup} returned empty structured output on turn {turn_index}")
                parsed_value = parse_structured_value(unwrap(json.loads(final_text)))
                break

            for item in getattr(response, "output", None) or []:
                conversation.append(_item_as_input(item))

            for call in calls:
                name = _call_value(call, "name")
                call_id = _call_value(call, "call_id") or _call_value(call, "id")
                arguments = _normalize_mcp_arguments(name, _call_arguments(call), max_results=max_results)
                is_free = bool(mcp is not None and mcp.is_free(name))
                is_fetch = bool(mcp is not None and mcp.is_fetch(name))
                kind = "fetch" if is_fetch else "free" if is_free else "paid"
                limit = max_fetches if kind == "fetch" else max_tool_calls
                n_ops = _mcp_call_ops(name, arguments) if kind == "paid" else 1
                remaining = max(0, limit - used[kind])

                if n_ops > remaining:
                    label = {"paid": "paid data call", "fetch": "page scrape", "free": "catalogue lookup"}[kind]
                    tool_calls.append({
                        "turn": turn_index, "tool": name, "arguments": arguments,
                        "status": "refused", "http_status": 0, "elapsed_ms": 0,
                        "ops_requested": n_ops, "ops_charged": 0,
                        "credits": 0.0, "credit_source": "none", "cost_usd": 0.0,
                    })
                    reason = (
                        f"not run: requested {n_ops} {label} ops exceeds remaining budget "
                        f"({remaining} of {limit} left); send at most {remaining} calls or return the final JSON answer now"
                        if remaining > 0
                        else f"not run: {label} budget exhausted ({limit} of {limit} used); finish with remaining tools or return the final JSON answer now"
                    )
                    conversation.append({
                        "type": "function_call_output",
                        "call_id": call_id,
                        "output": json.dumps({
                            "tool": name,
                            "error": reason,
                            "remaining_budget": remaining,
                        }, ensure_ascii=False),
                    })
                    continue

                mcp_call: McpCall = mcp.call(name, arguments)
                mcp_tool_latency_ms += mcp_call.elapsed_ms
                if mcp_call.is_error and _is_account_error(mcp_call.http_status, mcp_call.error):
                    raise OurFailure(
                        f"{self.setup} {name} account error (HTTP {mcp_call.http_status}): {mcp_call.error}"
                    )

                if mcp_call.is_error:
                    tool_calls.append({
                        "turn": turn_index, "tool": name, "arguments": arguments,
                        "status": "error", "http_status": mcp_call.http_status, "elapsed_ms": mcp_call.elapsed_ms,
                        "ops_requested": n_ops, "ops_charged": 0,
                        "credits": 0.0, "credit_source": "error", "cost_usd": 0.0,
                        "error": mcp_call.error,
                    })
                    conversation.append({
                        "type": "function_call_output",
                        "call_id": call_id,
                        "output": json.dumps({
                            "tool": name, "result": "", "error": mcp_call.error,
                        }, ensure_ascii=False),
                    })
                    continue

                used[kind] += n_ops
                credits, credit_source = extract_mcp_credits(
                    mcp_call.text, name, raw=mcp_call.raw, is_free=is_free
                )
                if credit_source == "reported" and credits is not None:
                    credits_reported += credits
                elif credit_source == "imputed" and credits is not None:
                    credits_imputed += credits
                elif credit_source == "missing":
                    credits_missing_calls += 1

                call_cost_usd = round((credits or 0.0) * usd_per_credit, 6) if credits is not None else None
                tool_calls.append({
                    "turn": turn_index, "tool": name, "arguments": arguments,
                    "status": "ok", "http_status": mcp_call.http_status, "elapsed_ms": mcp_call.elapsed_ms,
                    "ops_requested": n_ops, "ops_charged": n_ops,
                    "credits": credits, "credit_source": credit_source, "cost_usd": call_cost_usd,
                    "response_preview": _bounded_preview(mcp_call.text),
                })
                budget_bits = [f"{used['paid']}/{max_tool_calls} paid data calls"]
                if fetch_names:
                    budget_bits.append(f"{used['fetch']}/{max_fetches} scrapes")
                if free_names:
                    budget_bits.append(f"{used['free']}/{max_tool_calls} free catalogue lookups")
                budget_note = ", ".join(budget_bits) + " used"
                conversation.append({
                    "type": "function_call_output",
                    "call_id": call_id,
                    "output": json.dumps({
                        "tool": name,
                        "budget": budget_note,
                        "result": mcp_call.text[:MCP_RESULT_CHARS],
                    }, ensure_ascii=False),
                })

        if parsed_value is None:
            raise ValueError(f"{self.setup} exhausted max_turns ({max_turns}) without a final structured answer")

        total_latency_ms = max(0, round((time.perf_counter() - started) * 1000 - (http_client.connect_ms() - connect_before)))
        total_credits = round(credits_reported + credits_imputed, 4)
        firecrawl_cost_usd = round(total_credits * usd_per_credit, 6)
        model_cost_usd = compute_model_cost_usd(model_usage, model)
        cost_complete = (credits_missing_calls == 0) and (model_cost_usd is not None)
        total_cost_usd = round(firecrawl_cost_usd + model_cost_usd, 6) if cost_complete and model_cost_usd is not None else None

        # Surface scout LLM tokens in the repo's standard `raw["extraction"]` structure (matching Nimble/Seltz
        # search setups) alongside `model_cost_usd` / `total_cost_usd` so board cost tooling sees all LLM spend.
        extraction_audit = {
            "model": model,
            "served_models": sorted(model_usage),
            "reasoning_effort": reasoning_effort,
            "response_id": turn_usages[-1]["response_id"] if turn_usages else None,
            "response_ids": [t["response_id"] for t in turn_usages if t.get("response_id")],
            "status": turn_usages[-1]["status"] if turn_usages else None,
            "turns": len(turn_usages),
            "usage": {
                "input_tokens": total_input_tokens,
                "input_tokens_details": {
                    "cached_tokens": total_cached_tokens,
                    "cache_write_tokens": total_cache_write_tokens,
                },
                "output_tokens": total_output_tokens,
                "total_tokens": total_input_tokens + total_output_tokens,
            },
            "latency_ms": model_latency_ms,
            "cost_usd": model_cost_usd,
            "output": parsed_value,
        }

        raw = {
            "model": model,
            "reasoning_effort": reasoning_effort,
            "served_models": sorted(model_usage),
            "turns": len(turn_usages),
            "mcp_connect_ms": mcp_connect_ms,
            "model_latency_ms": model_latency_ms,
            "mcp_tool_latency_ms": mcp_tool_latency_ms,
            "total_latency_ms": total_latency_ms,
            "mcp_instructions_chars": len(mcp_instructions),
            "mcp_instructions_sha256": (
                hashlib.sha256(mcp_instructions.encode("utf-8")).hexdigest()[:16] if mcp_instructions else None
            ),
            "usage": {
                "input_tokens": total_input_tokens,
                "cached_input_tokens": total_cached_tokens,
                "cache_write_input_tokens": total_cache_write_tokens,
                "output_tokens": total_output_tokens,
            },
            "turn_usages": turn_usages,
            "extraction": extraction_audit,
            "tool_calls_used": dict(used),
            "tool_calls": tool_calls,
            "firecrawl_usd_per_credit": usd_per_credit,
            "firecrawl_credits": total_credits,
            "firecrawl_credits_reported": round(credits_reported, 4),
            "firecrawl_credits_imputed": round(credits_imputed, 4),
            "firecrawl_credits_missing_calls": credits_missing_calls,
            "firecrawl_cost_usd": firecrawl_cost_usd,
            "model_cost_usd": model_cost_usd,
            "total_cost_usd": total_cost_usd,
            "cost_complete": cost_complete,
            "output": parsed_value,
        }
        units: float | None = None if (credits_missing_calls > 0 and total_credits == 0.0) else total_credits
        if not has_scored_value(parsed_value):
            return self.answer(
                company, "not_found", latency_ms=total_latency_ms,
                cost_units=units, cost_unit=COST_UNIT, raw=raw,
            )
        return self.answer(
            company, "ok", {**company_record(parsed_value).fields(), "sources": parsed_value["sources"]},
            latency_ms=total_latency_ms, cost_units=units, cost_unit=COST_UNIT, raw=raw,
        )


def build(setup: str, spec: dict[str, Any], env: list[str]) -> Adapter:
    endpoint = str(spec.get("endpoint") or "")
    settings = spec.get("settings") or {}
    if "/mcp" in endpoint or "tools" in settings:
        return FirecrawlMcpScout(setup, spec, env)
    return FirecrawlAgent(setup, spec, env)
