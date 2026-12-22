"""Offline unit tests for Firecrawl Agent (`firecrawl-agent`) and Firecrawl MCP Scout (`firecrawl-mcp`)."""
from __future__ import annotations

import json
import os
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from harness import http_client, registry
from harness.adapters.firecrawl import (
    COST_UNIT,
    MODEL_LIST_PRICES,
    FirecrawlAgent,
    FirecrawlMcpScout,
    compute_model_cost_usd,
    extract_mcp_credits,
)
from harness.firecrawl_mcp import FirecrawlMcp, MAX_TOOL_DESCRIPTION, McpCall, McpError, clear_cache
from harness.models import Company
from harness.tool_base import OurFailure, failure_class
from judge.grader import grade_row


LINEAR_RECORD = {
    "legal_name": "Linear Orbit, Inc.",
    "primary_domain": "linear.app",
    "hq_country": "United States",
    "hq_city": "San Francisco",
    "founded_year": 2019,
    "industry": "Software Development",
    "industries": ["Software Development"],
    "linkedin_url": "https://www.linkedin.com/company/linearapp",
    "headcount_min": 51,
    "headcount_max": 200,
    "sources": ["https://linear.app", "https://www.linkedin.com/company/linearapp"],
}

EMPTY_RECORD = {
    "legal_name": "Linear",
    "primary_domain": "linear.app",
    "hq_country": None,
    "hq_city": None,
    "founded_year": None,
    "industry": None,
    "industries": [],
    "linkedin_url": None,
    "headcount_min": None,
    "headcount_max": None,
    "sources": [],
}


class _FakeMcp:
    def __init__(
        self,
        responses: list[McpCall],
        *,
        connect_error: Exception | None = None,
        tools: tuple[str, ...] = ("people_company_enrich", "firecrawl_search", "firecrawl_scrape"),
    ) -> None:
        self._responses = list(responses)
        self._connect_error = connect_error
        self._tools = tools
        self.calls: list[tuple[str, dict]] = []
        self.connected = False

    def connect(self) -> None:
        if self._connect_error is not None:
            raise self._connect_error
        self.connected = True

    def tool_specs(self, *, allow_fetch: bool = True) -> list[dict]:
        all_specs = {
            "people_company_enrich": {"type": "function", "name": "people_company_enrich", "description": "Enrich company", "parameters": {"type": "object", "properties": {}}, "strict": False},
            "firecrawl_search": {"type": "function", "name": "firecrawl_search", "description": "Search web", "parameters": {"type": "object", "properties": {}}, "strict": False},
            "firecrawl_scrape": {"type": "function", "name": "firecrawl_scrape", "description": "Scrape URL", "parameters": {"type": "object", "properties": {}}, "strict": False},
            "alexandria_library_search": {"type": "function", "name": "alexandria_library_search", "description": "Browse Alexandria", "parameters": {"type": "object", "properties": {}}, "strict": False},
            "alexandria_library_read": {"type": "function", "name": "alexandria_library_read", "description": "Read Alexandria", "parameters": {"type": "object", "properties": {}}, "strict": False},
        }
        specs = [all_specs[name] for name in self._tools]
        return specs if allow_fetch else [s for s in specs if s["name"] != "firecrawl_scrape"]

    def system_instructions(self, *, allow_fetch: bool = True) -> str:
        return "Prefer people_company_enrich for named company firmographics."

    def is_free(self, name: str) -> bool:
        return name == "alexandria_library_search"

    def is_fetch(self, name: str) -> bool:
        return name == "firecrawl_scrape"

    def call(self, name: str, arguments: dict) -> McpCall:
        self.calls.append((name, arguments))
        return self._responses.pop(0)


class _ScriptedOpenAI:
    def __init__(self, turns: list) -> None:
        self._turns = list(turns)
        self.requests: list[dict] = []
        self.responses = self

    def create(self, **kwargs):
        self.requests.append(dict(kwargs))
        turn = self._turns.pop(0)
        if isinstance(turn, Exception):
            raise turn
        return turn


def _make_turn(
    *,
    output: list[dict],
    model: str = "gpt-6.1-sol-2026-11-01",
    input_tokens: int = 1000,
    cached_tokens: int = 0,
    output_tokens: int = 100,
    status: str = "completed",
    resp_id: str = "resp_1",
    output_text: str = "",
):
    usage = {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "input_tokens_details": {"cached_tokens": cached_tokens},
    }
    payload = {
        "id": resp_id,
        "model": model,
        "status": status,
        "output": output,
        "usage": usage,
    }
    return SimpleNamespace(
        id=resp_id,
        model=model,
        status=status,
        output=output,
        usage=usage,
        output_text=output_text,
        model_dump=lambda **_: payload,
    )


def _fake_http_response(status: int, text: str, headers: dict[str, str] | None = None) -> SimpleNamespace:
    return SimpleNamespace(status_code=status, text=text, headers=headers or {})


class FirecrawlRegistryContracts(unittest.TestCase):
    def test_both_setups_registered_and_dispatched_independently(self) -> None:
        agent = registry.build("firecrawl-agent")
        mcp_scout = registry.build("firecrawl-mcp")
        self.assertIsInstance(agent, FirecrawlAgent)
        self.assertIsInstance(mcp_scout, FirecrawlMcpScout)
        main = registry.main_setups()
        self.assertIn("firecrawl-agent", main)
        self.assertIn("firecrawl-mcp", main)

    def test_firecrawl_mcp_config_matches_expected_tools_and_pricing(self) -> None:
        spec = registry.setups()["firecrawl-mcp"].spec
        self.assertEqual(spec["endpoint"], "POST https://mcp.firecrawl.dev/v2/mcp")
        self.assertEqual(spec["pricing"]["usd"], 0.00083)
        self.assertEqual(spec["pricing"]["unit"], "credit")
        self.assertEqual(spec["settings"]["model"], "gpt-6.1-sol")
        self.assertEqual(spec["settings"]["max_results"], 10)
        self.assertEqual(
            spec["settings"]["tools"],
            [
                "people_company_enrich",
                "firecrawl_search",
                "firecrawl_scrape",
            ],
        )

    def test_missing_env_requires_direct_openai_key_even_when_azure_set(self) -> None:
        adapter = registry.build("firecrawl-mcp")
        env = {
            "FIRECRAWL_API_KEY": "fc-test",
            "AZURE_OPENAI_BASE_URL": "https://example.openai.azure.com/openai/v1",
            "AZURE_OPENAI_API_KEY": "az-test",
        }
        with patch.dict(os.environ, env, clear=True):
            self.assertEqual(adapter.missing_env(), ["OPENAI_API_KEY"])
        with patch.dict(os.environ, {"FIRECRAWL_API_KEY": "fc-test", "OPENAI_API_KEY": "sk-test"}, clear=True):
            self.assertEqual(adapter.missing_env(), [])


class FirecrawlMcpClientContracts(unittest.TestCase):
    def setUp(self) -> None:
        clear_cache()

    def tearDown(self) -> None:
        clear_cache()

    def test_long_tool_descriptions_respect_1024_cap_and_preserve_tail_in_instructions(self) -> None:
        tail_marker = "Each requested field runs a waterfall, cheapest provider first, and misses are free."
        long_desc = ("Company enrichment guidance. " * 45) + tail_marker
        self.assertGreater(len(long_desc), MAX_TOOL_DESCRIPTION)

        mcp = FirecrawlMcp(api_key="fc-secret-key", tools=("people_company_enrich", "firecrawl_scrape"))
        mcp.instructions = "Base server instructions."
        mcp._specs = [
            {"name": "people_company_enrich", "description": long_desc, "inputSchema": {"type": "object", "properties": {}, "$schema": "http://json-schema.org/draft-07/schema#"}},
            {"name": "firecrawl_scrape", "description": ("Scrape " * 220) + "SCRAPE_TAIL", "inputSchema": {"type": "object", "properties": {}}},
        ]
        # Verify API key is excluded from repr
        self.assertNotIn("fc-secret-key", repr(mcp))

        specs = mcp.tool_specs(allow_fetch=False)
        self.assertEqual([s["name"] for s in specs], ["people_company_enrich"])
        self.assertLessEqual(len(specs[0]["description"]), MAX_TOOL_DESCRIPTION)
        self.assertNotIn("$schema", specs[0]["parameters"])
        self.assertNotIn(tail_marker, specs[0]["description"])

        # Default FIRECRAWL_MCP_INSTRUCTIONS="0": omits global server instructions, preserves clipped tool tails!
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("FIRECRAWL_MCP_INSTRUCTIONS", None)
            default_instructions = mcp.system_instructions(allow_fetch=False)
        self.assertNotIn("Base server instructions.", default_instructions)
        self.assertIn("people_company_enrich (continued):", default_instructions)
        self.assertIn(tail_marker, default_instructions)
        self.assertNotIn("SCRAPE_TAIL", default_instructions)

        # Opt-in FIRECRAWL_MCP_INSTRUCTIONS="1": includes global server instructions AND clipped tool tails!
        with patch.dict(os.environ, {"FIRECRAWL_MCP_INSTRUCTIONS": "1"}):
            opt_in_instructions = mcp.system_instructions(allow_fetch=False)
        self.assertIn("Base server instructions.", opt_in_instructions)
        self.assertIn("people_company_enrich (continued):", opt_in_instructions)
        self.assertIn(tail_marker, opt_in_instructions)
        self.assertNotIn("SCRAPE_TAIL", opt_in_instructions)

    def test_sse_parsing_handles_unicode_line_separators_and_done_sentinels(self) -> None:
        payload = {"jsonrpc": "2.0", "id": 1, "result": {"content": [{"type": "text", "text": "line1\u2028line2\u2029end"}]}}
        sse_body = (
            "event: ping\r\n"
            "data: keepalive\r\n\r\n"
            f"event: message\r\ndata: {json.dumps(payload, ensure_ascii=False)}\r\n\r\n"
            "data: [DONE]\r\n\r\n"
        )
        fake_session = MagicMock()
        fake_session.post.return_value = _fake_http_response(200, sse_body, {"Mcp-Session-Id": "sess-123"})

        mcp = FirecrawlMcp(api_key="fc-test")
        with patch.object(http_client, "session_for", return_value=fake_session):
            status, messages = mcp._post({"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {}})
        self.assertEqual(status, 200)
        self.assertEqual(mcp.session_id, "sess-123")
        self.assertEqual(len(messages), 1)
        self.assertEqual(messages[0]["result"]["content"][0]["text"], "line1\u2028line2\u2029end")

    def test_pooled_session_retries_429_and_recovers(self) -> None:
        ok_body = json.dumps({"jsonrpc": "2.0", "id": 1, "result": {"content": [{"type": "text", "text": "{\"creditsUsed\": 2}"}]}})
        fake_session = MagicMock()
        fake_session.post.side_effect = [
            _fake_http_response(429, "rate limited", {"Retry-After": "0"}),
            _fake_http_response(503, "temporarily unavailable"),
            _fake_http_response(200, ok_body, {"Mcp-Session-Id": "sess-retry"}),
        ]

        mcp = FirecrawlMcp(api_key="fc-test", tools=("firecrawl_search",), max_retries=3)
        mcp._specs = [{"name": "firecrawl_search", "description": "Search", "inputSchema": {"type": "object", "properties": {}}}]
        with patch.object(http_client, "session_for", return_value=fake_session), patch("time.sleep"):
            call = mcp.call("firecrawl_search", {"query": "Linear", "limit": 10})
        self.assertFalse(call.is_error)
        self.assertEqual(call.http_status, 200)
        self.assertEqual(fake_session.post.call_count, 3)

    def test_session_and_spec_caching_avoids_repeat_handshakes_and_recovers_on_404(self) -> None:
        init_reply = json.dumps({"jsonrpc": "2.0", "id": 1, "result": {"instructions": "Use enrich first."}})
        list_reply = json.dumps({
            "jsonrpc": "2.0",
            "id": 2,
            "result": {"tools": [{"name": "firecrawl_search", "description": "Search web", "inputSchema": {"type": "object", "properties": {}}}]},
        })
        call_ok = json.dumps({"jsonrpc": "2.0", "id": 3, "result": {"content": [{"type": "text", "text": "{\"creditsUsed\": 2}"}]}})
        reinit_reply = json.dumps({"jsonrpc": "2.0", "id": 2, "result": {"instructions": "Use enrich first."}})
        call_ok_after_reinit = json.dumps({"jsonrpc": "2.0", "id": 3, "result": {"content": [{"type": "text", "text": "{\"creditsUsed\": 2}"}]}})

        fake_session = MagicMock()
        fake_session.post.side_effect = [
            _fake_http_response(200, init_reply, {"Mcp-Session-Id": "sess-1"}),
            _fake_http_response(200, ""),  # notifications/initialized
            _fake_http_response(200, list_reply),
            _fake_http_response(200, call_ok),
            # Second FirecrawlMcp instance: zero handshake RPCs; hits 404 session expired, re-initializes once, succeeds
            _fake_http_response(404, json.dumps({"error": {"message": "Session not found"}})),
            _fake_http_response(200, reinit_reply, {"Mcp-Session-Id": "sess-2"}),
            _fake_http_response(200, ""),  # notifications/initialized
            _fake_http_response(200, call_ok_after_reinit),
        ]

        with patch.object(http_client, "session_for", return_value=fake_session):
            mcp1 = FirecrawlMcp(api_key="fc-cache-test", tools=("firecrawl_search",))
            res1 = mcp1.call("firecrawl_search", {"query": "Stripe", "limit": 10})
            self.assertFalse(res1.is_error)
            self.assertEqual(fake_session.post.call_count, 4)

            # Second instance reuses cached specs + thread-local session (no connect RPCs before tools/call)
            mcp2 = FirecrawlMcp(api_key="fc-cache-test", tools=("firecrawl_search",))
            mcp2.connect()
            self.assertEqual(fake_session.post.call_count, 4)
            self.assertEqual(mcp2.session_id, "sess-1")
            res2 = mcp2.call("firecrawl_search", {"query": "Figma", "limit": 10})
            self.assertFalse(res2.is_error)
            self.assertEqual(mcp2.session_id, "sess-2")
            self.assertEqual(fake_session.post.call_count, 8)

    def test_missing_auth_gated_tools_on_http_200_maps_to_401(self) -> None:
        init_reply = json.dumps({"jsonrpc": "2.0", "id": 1, "result": {"instructions": ""}})
        list_reply = json.dumps({
            "jsonrpc": "2.0",
            "id": 2,
            "result": {"tools": [
                {"name": "firecrawl_search", "description": "Search", "inputSchema": {"type": "object", "properties": {}}},
                {"name": "firecrawl_scrape", "description": "Scrape", "inputSchema": {"type": "object", "properties": {}}},
            ]},
        })
        fake_session = MagicMock()
        fake_session.post.side_effect = [
            _fake_http_response(200, init_reply),
            _fake_http_response(200, ""),
            _fake_http_response(200, list_reply),
        ]
        # Lean 3-tool default checks people_company_enrich (without requiring alexandria_*!)
        mcp = FirecrawlMcp(api_key="fc-bad-key", tools=("people_company_enrich", "firecrawl_search", "firecrawl_scrape"))
        with patch.object(http_client, "session_for", return_value=fake_session):
            with self.assertRaises(McpError) as ctx:
                mcp.connect()
        self.assertEqual(ctx.exception.http_status, 401)

    def test_lean_3_tool_connect_does_not_require_alexandria_tools(self) -> None:
        init_reply = json.dumps({"jsonrpc": "2.0", "id": 1, "result": {"instructions": "Server text."}})
        list_reply = json.dumps({
            "jsonrpc": "2.0",
            "id": 2,
            "result": {"tools": [
                {"name": "people_company_enrich", "description": "Enrich", "inputSchema": {"type": "object", "properties": {}}},
                {"name": "firecrawl_search", "description": "Search", "inputSchema": {"type": "object", "properties": {}}},
                {"name": "firecrawl_scrape", "description": "Scrape", "inputSchema": {"type": "object", "properties": {}}},
            ]},
        })
        fake_session = MagicMock()
        fake_session.post.side_effect = [
            _fake_http_response(200, init_reply, {"Mcp-Session-Id": "sess-lean"}),
            _fake_http_response(200, ""),
            _fake_http_response(200, list_reply),
        ]
        mcp = FirecrawlMcp(api_key="fc-lean-key")
        with patch.object(http_client, "session_for", return_value=fake_session):
            mcp.connect()
        self.assertEqual([s["name"] for s in mcp.tool_specs()], ["people_company_enrich", "firecrawl_search", "firecrawl_scrape"])

    def test_from_env_preserves_explicit_empty_tools(self) -> None:
        with patch.dict(os.environ, {"FIRECRAWL_API_KEY": "fc-test"}):
            mcp = FirecrawlMcp.from_env(tools=[])
        self.assertEqual(mcp.tools, ())
        mcp.connect()  # no-op when tools is empty


class CreditAndCostAccountingContracts(unittest.TestCase):
    def test_extract_mcp_credits_all_shapes_including_metadata(self) -> None:
        self.assertEqual(extract_mcp_credits(json.dumps({"companies": [], "credits_used": 3}), "people_company_enrich"), (3.0, "reported"))
        self.assertEqual(extract_mcp_credits(json.dumps({"results": [], "credits": 5}), "people_company_search"), (5.0, "reported"))
        self.assertEqual(
            extract_mcp_credits(json.dumps({"providers": [{"name": "a", "credits": 2}, {"name": "b", "credits": 4}]}), "people_company_search"),
            (6.0, "reported"),
        )
        self.assertEqual(
            extract_mcp_credits(json.dumps({"data": {"alexandria": [{"creditsCost": 1.5}, {"metadata": {"creditsUsed": 2.5}}]}}), "alexandria_library_read"),
            (4.0, "reported"),
        )
        # metadata.creditsUsed and data.metadata.creditsUsed (C6)
        self.assertEqual(
            extract_mcp_credits(json.dumps({"markdown": "hi", "metadata": {"creditsUsed": 1}}), "firecrawl_scrape"),
            (1.0, "reported"),
        )
        self.assertEqual(
            extract_mcp_credits(json.dumps({"data": {"markdown": "hi", "metadata": {"creditsUsed": 1.5}}}), "firecrawl_scrape"),
            (1.5, "reported"),
        )
        # Explicit 0 credit in data.alexandria[] does not fall through
        self.assertEqual(
            extract_mcp_credits(json.dumps({"data": {"alexandria": [{"creditsUsed": 0, "metadata": {"creditsUsed": 9}}]}}), "alexandria_library_read"),
            (0.0, "reported"),
        )
        # structuredContent fallback when text is plain prose
        self.assertEqual(
            extract_mcp_credits("Enriched 1 company.", "people_company_enrich", raw={"structuredContent": {"metadata": {"creditsUsed": 4}}}),
            (4.0, "reported"),
        )
        # Booleans ignored
        self.assertEqual(extract_mcp_credits(json.dumps({"credits": True}), "firecrawl_search"), (2.0, "imputed"))
        # Flat-priced fallbacks vs variable-priced missing
        self.assertEqual(extract_mcp_credits("not json", "firecrawl_search"), (2.0, "imputed"))
        self.assertEqual(extract_mcp_credits("not json", "firecrawl_scrape"), (1.0, "imputed"))
        self.assertEqual(extract_mcp_credits("not json", "people_company_enrich"), (None, "missing"))
        self.assertEqual(extract_mcp_credits("not json", "alexandria_library_read"), (None, "missing"))
        # Free catalogue tool
        self.assertEqual(extract_mcp_credits("catalogue", "alexandria_library_search", is_free=True), (0.0, "free"))

    def test_model_cost_aligns_gpt_6_3_astra_includes_gpt_6_luna_and_handles_snapshots(self) -> None:
        # C3: gpt-6.3-astra matches tools/model-only.yaml ($10/$50)
        self.assertEqual(MODEL_LIST_PRICES["gpt-6.3-astra"][0], 10.0)
        self.assertEqual(MODEL_LIST_PRICES["gpt-6.3-astra"][3], 50.0)
        # gpt-6-luna: $0.10/1M input, $0.01/1M cached, $0.125/1M write, $0.50/1M output
        self.assertEqual(MODEL_LIST_PRICES["gpt-6-luna"], (0.10, 0.01, 0.125, 0.50))
        luna_cost = compute_model_cost_usd({"gpt-6-luna-2026-11-01": (100_000, 40_000, 10_000, 20_000)}, "gpt-6-luna")
        expected_luna = round((50_000 * 0.10 + 40_000 * 0.01 + 10_000 * 0.125 + 20_000 * 0.50) / 1_000_000, 6)
        self.assertEqual(luna_cost, expected_luna)
        # gpt-6.1-sol: $2/1M input, $0.10/1M cached, $2.50/1M write, $10/1M output
        cost = compute_model_cost_usd({"gpt-6.1-sol-2026-11-01": (10_000, 4_000, 0, 1_000)}, "gpt-6.1-sol")
        expected = round((6_000 * 2.0 + 4_000 * 0.10 + 1_000 * 10.0) / 1_000_000, 6)
        self.assertEqual(cost, expected)


class FirecrawlMcpScoutLoopContracts(unittest.TestCase):
    def _adapter(self, **setting_overrides) -> FirecrawlMcpScout:
        base = registry.setups()["firecrawl-mcp"]
        spec = {**base.spec, "settings": {**base.spec["settings"], **setting_overrides}}
        return FirecrawlMcpScout("firecrawl-mcp", spec, base.env)

    def test_end_to_end_scout_loop_answers_prices_surfaces_extraction_and_grades_perfectly(self) -> None:
        adapter = self._adapter()
        mcp = _FakeMcp([
            McpCall("people_company_enrich", {"companies": [{"domain": "linear.app", "name": "Linear"}]}, json.dumps({"companies": [{"domain": "linear.app"}], "credits_used": 3}), False, 200, 45),
            McpCall("firecrawl_search", {"query": "Linear linear.app San Francisco founded", "limit": 10}, json.dumps({"creditsUsed": 2, "data": {"web": [{"url": "https://linear.app"}]}}), False, 200, 30),
            McpCall("firecrawl_scrape", {"url": "https://linear.app/about"}, json.dumps({"metadata": {"creditsUsed": 1}, "markdown": "Founded 2019 in San Francisco"}), False, 200, 25),
        ])
        turn1 = _make_turn(
            resp_id="resp_1",
            input_tokens=2000,
            cached_tokens=0,
            output_tokens=150,
            output=[
                {"type": "function_call", "call_id": "c1", "name": "people_company_enrich", "arguments": json.dumps({"companies": [{"domain": "linear.app", "name": "Linear"}]})},
            ],
        )
        turn2 = _make_turn(
            resp_id="resp_2",
            input_tokens=3000,
            cached_tokens=1500,
            output_tokens=120,
            output=[
                {"type": "function_call", "call_id": "c2", "name": "firecrawl_search", "arguments": json.dumps({"query": "Linear linear.app San Francisco founded"})},
                {"type": "function_call", "call_id": "c3", "name": "firecrawl_scrape", "arguments": json.dumps({"url": "https://linear.app/about"})},
            ],
        )
        turn3 = _make_turn(
            resp_id="resp_3",
            input_tokens=3500,
            cached_tokens=2000,
            output_tokens=180,
            output=[
                {"type": "message", "phase": "commentary", "content": [{"type": "output_text", "text": "All five fields confirmed."}]},
                {"type": "message", "content": [{"type": "output_text", "text": json.dumps(LINEAR_RECORD)}]},
            ],
        )
        client = _ScriptedOpenAI([turn1, turn2, turn3])
        ans = adapter.lookup_with_clients(Company("linear.app", "Linear"), mcp=mcp, client=client)

        self.assertEqual(ans.status, "ok")
        self.assertEqual(ans.cost_unit, COST_UNIT)
        self.assertAlmostEqual(ans.cost_units, 6.0)
        self.assertEqual(ans.fields["hq"], "San Francisco, United States")
        self.assertEqual(ans.fields["founded_year"], 2019)
        self.assertEqual(ans.fields["employee_band"], "51-200")
        self.assertEqual(ans.fields["linkedin_url"], "https://www.linkedin.com/company/linearapp")

        # Lean 3-tool prompt does not mention unused alexandria_library_search
        sys_prompt = client.requests[0]["input"][0]["content"]
        self.assertNotIn("alexandria_library_search", sys_prompt)

        # Verify default limit=10 was injected on firecrawl_search (C2)
        self.assertEqual(mcp.calls[1][0], "firecrawl_search")
        self.assertEqual(mcp.calls[1][1]["limit"], 10)

        # Verify transparent cost breakdown in raw AND standard raw["extraction"] structure (C3)
        self.assertAlmostEqual(ans.raw["firecrawl_credits"], 6.0)
        self.assertAlmostEqual(ans.raw["firecrawl_credits_reported"], 6.0)
        self.assertAlmostEqual(ans.raw["firecrawl_credits_imputed"], 0.0)
        self.assertEqual(ans.raw["firecrawl_credits_missing_calls"], 0)
        self.assertAlmostEqual(ans.raw["firecrawl_cost_usd"], round(6.0 * 0.00083, 6))
        self.assertIsNotNone(ans.raw["model_cost_usd"])
        self.assertAlmostEqual(ans.raw["total_cost_usd"], round(ans.raw["firecrawl_cost_usd"] + ans.raw["model_cost_usd"], 6))
        self.assertTrue(ans.raw["cost_complete"])
        self.assertEqual(ans.raw["tool_calls_used"], {"paid": 2, "fetch": 1, "free": 0})

        ext = ans.raw["extraction"]
        self.assertEqual(ext["model"], "gpt-6.1-sol")
        self.assertEqual(ext["turns"], 3)
        self.assertEqual(ext["usage"]["input_tokens"], 8500)
        self.assertEqual(ext["usage"]["input_tokens_details"]["cached_tokens"], 3500)
        self.assertEqual(ext["usage"]["output_tokens"], 450)
        self.assertEqual(ext["cost_usd"], ans.raw["model_cost_usd"])

        truth = {
            "domain": "linear.app",
            "hq": "San Francisco, United States",
            "industry": "Software Development",
            "employee_band": "51-200",
            "founded_year": 2019,
            "linkedin_url": "https://www.linkedin.com/company/linearapp",
        }
        verdicts = grade_row(truth, ans.row())
        self.assertEqual(verdicts, {k: "correct" for k in ("hq", "industry", "employee_band", "founded_year", "linkedin_url")})

    def test_403_site_blocked_scrape_does_not_raise_our_failure_and_recovers(self) -> None:
        # C3: HTTP 403 site-blocked LinkedIn scrape must NOT become error_class="ours"
        adapter = self._adapter()
        mcp = _FakeMcp([
            McpCall("firecrawl_scrape", {"url": "https://www.linkedin.com/company/linearapp"}, "Forbidden: we do not support this site", True, 403, 18, error="Forbidden: we do not support this site"),
            McpCall("people_company_enrich", {"companies": [{"domain": "linear.app"}]}, json.dumps({"credits_used": 3}), False, 200, 22),
        ])
        turn1 = _make_turn(output=[
            {"type": "function_call", "call_id": "c1", "name": "firecrawl_scrape", "arguments": json.dumps({"url": "https://www.linkedin.com/company/linearapp"})},
            {"type": "function_call", "call_id": "c2", "name": "people_company_enrich", "arguments": json.dumps({"companies": [{"domain": "linear.app"}]})},
        ])
        turn2 = _make_turn(output=[{"type": "message", "content": [{"type": "output_text", "text": json.dumps(LINEAR_RECORD)}]}])
        ans = adapter.lookup_with_clients(Company("linear.app", "Linear"), mcp=mcp, client=_ScriptedOpenAI([turn1, turn2]))
        self.assertEqual(ans.status, "ok")
        self.assertIsNone(ans.error_class)
        self.assertEqual(ans.raw["tool_calls"][0]["status"], "error")
        self.assertEqual(ans.raw["tool_calls"][0]["http_status"], 403)
        self.assertEqual(ans.raw["tool_calls"][1]["status"], "ok")

    def test_429_exhausted_tool_error_does_not_raise_our_failure(self) -> None:
        # C3: Even if 429 exhausts FirecrawlMcp retries, it must NOT abort grading as error_class="ours"
        adapter = self._adapter()
        mcp = _FakeMcp([
            McpCall("firecrawl_search", {"query": "Linear", "limit": 10}, "Rate limit exceeded", True, 429, 25, error="Rate limit exceeded"),
            McpCall("people_company_enrich", {"companies": [{"domain": "linear.app"}]}, json.dumps({"credits_used": 2}), False, 200, 20),
        ])
        turn1 = _make_turn(output=[
            {"type": "function_call", "call_id": "c1", "name": "firecrawl_search", "arguments": json.dumps({"query": "Linear"})},
            {"type": "function_call", "call_id": "c2", "name": "people_company_enrich", "arguments": json.dumps({"companies": [{"domain": "linear.app"}]})},
        ])
        turn2 = _make_turn(output=[{"type": "message", "content": [{"type": "output_text", "text": json.dumps(LINEAR_RECORD)}]}])
        ans = adapter.lookup_with_clients(Company("linear.app", "Linear"), mcp=mcp, client=_ScriptedOpenAI([turn1, turn2]))
        self.assertEqual(ans.status, "ok")
        self.assertEqual(ans.raw["tool_calls"][0]["http_status"], 429)

    def test_alexandria_library_read_multi_call_budget_and_search_limit_clamping(self) -> None:
        # C2: len(calls) charged against max_tool_calls when Alexandria tools are enabled; clamp search limit <= 10
        five_tools = ("people_company_enrich", "firecrawl_search", "firecrawl_scrape", "alexandria_library_search", "alexandria_library_read")
        adapter = self._adapter(max_turns=3, max_tool_calls=4, max_results=10, tools=list(five_tools))
        mcp = _FakeMcp(
            [
                McpCall("alexandria_library_read", {}, json.dumps({"data": {"alexandria": [{"creditsUsed": 1}, {"creditsUsed": 1}, {"creditsUsed": 1}]}}), False, 200, 30),
                McpCall("firecrawl_search", {}, json.dumps({"creditsUsed": 2, "data": {"web": []}}), False, 200, 20),
            ],
            tools=five_tools,
        )
        turn1 = _make_turn(output=[
            # 3 calls -> fits within budget of 4 (remaining becomes 1)
            {"type": "function_call", "call_id": "c1", "name": "alexandria_library_read", "arguments": json.dumps({"calls": [{"p": 1}, {"p": 2}, {"p": 3}]})},
            # 2 calls -> exceeds remaining budget of 1 -> must be refused WITHOUT calling MCP
            {"type": "function_call", "call_id": "c2", "name": "alexandria_library_read", "arguments": json.dumps({"calls": [{"p": 4}, {"p": 5}]})},
            # 1 search with limit=50 -> fits in remaining 1 slot, clamped to limit=10
            {"type": "function_call", "call_id": "c3", "name": "firecrawl_search", "arguments": json.dumps({"query": "Linear", "limit": 50})},
        ])
        turn2 = _make_turn(output=[{"type": "message", "content": [{"type": "output_text", "text": json.dumps(LINEAR_RECORD)}]}])
        ans = adapter.lookup_with_clients(Company("linear.app", "Linear"), mcp=mcp, client=_ScriptedOpenAI([turn1, turn2]))

        self.assertEqual(ans.status, "ok")
        self.assertEqual(len(mcp.calls), 2)
        self.assertEqual(ans.raw["tool_calls"][0]["ops_charged"], 3)
        self.assertEqual(ans.raw["tool_calls"][1]["status"], "refused")
        self.assertEqual(ans.raw["tool_calls"][1]["ops_requested"], 2)
        self.assertEqual(ans.raw["tool_calls"][1]["ops_charged"], 0)
        self.assertEqual(mcp.calls[1][0], "firecrawl_search")
        self.assertEqual(mcp.calls[1][1]["limit"], 10)
        self.assertEqual(ans.raw["tool_calls_used"]["paid"], 4)

    def test_budget_exhaustion_and_final_turn_omits_tools(self) -> None:
        adapter = self._adapter(max_turns=2, max_tool_calls=1, max_fetches=0)
        mcp = _FakeMcp([
            McpCall("people_company_enrich", {"companies": [{"domain": "linear.app"}]}, json.dumps({"credits_used": 2}), False, 200, 20),
        ])
        turn1 = _make_turn(output=[
            {"type": "function_call", "call_id": "c1", "name": "people_company_enrich", "arguments": json.dumps({"companies": [{"domain": "linear.app"}]})},
            {"type": "function_call", "call_id": "c2", "name": "firecrawl_search", "arguments": json.dumps({"query": "Linear"})},
        ])
        turn2 = _make_turn(output=[{"type": "message", "content": [{"type": "output_text", "text": json.dumps(LINEAR_RECORD)}]}])
        client = _ScriptedOpenAI([turn1, turn2])
        ans = adapter.lookup_with_clients(Company("linear.app", "Linear"), mcp=mcp, client=client)

        self.assertEqual(ans.status, "ok")
        self.assertEqual(len(mcp.calls), 1)
        self.assertEqual(ans.raw["tool_calls"][1]["status"], "refused")
        self.assertIn("tools", client.requests[0])
        self.assertNotIn("tools", client.requests[1])

    def test_revoked_key_on_http_200_classifies_as_our_failure(self) -> None:
        adapter = self._adapter()
        mcp = _FakeMcp([
            McpCall("people_company_enrich", {}, "The Firecrawl API key is invalid or revoked.", True, 200, 10, error="The Firecrawl API key is invalid or revoked."),
        ])
        turn1 = _make_turn(output=[{"type": "function_call", "call_id": "c1", "name": "people_company_enrich", "arguments": "{}"}])
        client = _ScriptedOpenAI([turn1])
        with self.assertRaises(OurFailure) as ctx:
            adapter.lookup_with_clients(Company("linear.app", "Linear"), mcp=mcp, client=client)
        self.assertEqual(failure_class(ctx.exception), "ours")

    def test_connect_401_and_openai_errors_classify_as_our_failure(self) -> None:
        adapter = self._adapter()
        mcp_401 = _FakeMcp([], connect_error=McpError("MCP initialize failed (HTTP 401): unauthorized", http_status=401))
        with self.assertRaises(OurFailure) as ctx:
            adapter.lookup_with_clients(Company("linear.app", "Linear"), mcp=mcp_401, client=_ScriptedOpenAI([]))
        self.assertEqual(failure_class(ctx.exception), "ours")

        mcp_ok = _FakeMcp([])
        with self.assertRaises(OurFailure) as ctx2:
            adapter.lookup_with_clients(Company("linear.app", "Linear"), mcp=mcp_ok, client=_ScriptedOpenAI([RuntimeError("OpenAI 429")]))
        self.assertEqual(failure_class(ctx2.exception), "ours")

    def test_zero_successful_mcp_calls_rejected(self) -> None:
        adapter = self._adapter()
        turn1 = _make_turn(output=[{"type": "message", "content": [{"type": "output_text", "text": json.dumps(LINEAR_RECORD)}]}])
        with self.assertRaises(ValueError) as ctx:
            adapter.lookup_with_clients(Company("linear.app", "Linear"), mcp=_FakeMcp([]), client=_ScriptedOpenAI([turn1]))
        self.assertEqual(failure_class(ctx.exception), "vendor")

    def test_empty_scored_fields_returns_not_found(self) -> None:
        adapter = self._adapter()
        mcp = _FakeMcp([McpCall("firecrawl_search", {"query": "unknown", "limit": 10}, json.dumps({"creditsUsed": 2}), False, 200, 15)])
        turn1 = _make_turn(output=[{"type": "function_call", "call_id": "c1", "name": "firecrawl_search", "arguments": json.dumps({"query": "unknown"})}])
        turn2 = _make_turn(output=[{"type": "message", "content": [{"type": "output_text", "text": json.dumps(EMPTY_RECORD)}]}])
        ans = adapter.lookup_with_clients(Company("linear.app", "Linear"), mcp=mcp, client=_ScriptedOpenAI([turn1, turn2]))
        self.assertEqual(ans.status, "not_found")
        self.assertEqual(ans.fields, {})
        self.assertAlmostEqual(ans.cost_units, 2.0)


class FirecrawlAgentRegressionContracts(unittest.TestCase):
    def test_firecrawl_agent_unchanged(self) -> None:
        adapter = registry.build("firecrawl-agent")
        self.assertIsInstance(adapter, FirecrawlAgent)
        body = adapter.request_body(Company("linear.app", "Linear"))
        self.assertEqual(body["model"], "spark-2")
        self.assertEqual(body["maxCredits"], 1500)

        fake_reply = http_client.Response(
            status=200,
            body={"status": "completed", "data": LINEAR_RECORD, "creditsUsed": 38, "id": "job_1"},
            latency_ms=100,
            attempts=1,
            headers={},
        )
        with patch.dict(os.environ, {"FIRECRAWL_API_KEY": "fc-test"}), \
                patch.object(http_client, "request_json", return_value=fake_reply):
            ans = adapter.lookup(Company("linear.app", "Linear"))
        self.assertEqual(ans.status, "ok")
        self.assertEqual(ans.cost_units, 38)
        self.assertEqual(ans.cost_unit, COST_UNIT)


if __name__ == "__main__":
    unittest.main()
