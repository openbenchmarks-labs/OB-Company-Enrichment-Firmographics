"""A model answering from its own knowledge, with no search tool (setup model-only-gpt-6.3-astra).

The baseline for the web-research tools: the same company identity, the same instruction and the same output schema
they get, sent to an OpenAI model with no tools, so the score shows what the model knows without looking anything up.
The model is called on the OpenAI API directly with `OPENAI_API_KEY`, also when Azure OpenAI is configured for the
extraction step and the judge, because the model is not deployed on Azure.
"""
from __future__ import annotations

import json
import os
import time
from functools import cache
from typing import Any

from harness.models import Answer, Company
from harness.tool_base import Adapter, OurFailure
from harness.web_research import OUTPUT_SCHEMA, company_record, has_scored_value, instruction, parse_structured_value

TIMEOUT_S = 600


@cache
def _client() -> Any:
    from openai import OpenAI

    key = os.getenv("OPENAI_API_KEY")
    if not key:
        raise OurFailure("model-only: OPENAI_API_KEY is not set")
    return OpenAI(api_key=key, base_url="https://api.openai.com/v1")


class ModelOnly(Adapter):
    def missing_env(self) -> list[str]:
        return [] if os.getenv("OPENAI_API_KEY") else ["OPENAI_API_KEY"]

    def lookup(self, company: Company) -> Answer:
        model = self.settings["model"]
        effort = self.settings.get("reasoning_effort", "high")
        request = {
            "model": model,
            "reasoning": {"effort": effort},
            "max_output_tokens": int(self.settings.get("max_output_tokens", 32000)),
            "store": False,
            "input": [{"role": "user", "content": instruction(company.name, company.domain)}],
            "text": {"format": {"type": "json_schema", "name": "company_enrichment", "schema": OUTPUT_SCHEMA,
                                "strict": True}},
        }
        started = time.perf_counter()
        response = _client().with_options(timeout=TIMEOUT_S, max_retries=8).responses.create(**request)
        latency_ms = round((time.perf_counter() - started) * 1000)
        usage = response.usage.model_dump() if response.usage else None
        raw = {"request": {k: v for k, v in request.items() if k != "text"}, "response_id": response.id,
               "status": response.status, "usage": usage, "output_text": response.output_text}
        if response.status != "completed":
            raise ValueError(f"{model} did not complete: {response.status}")
        value = parse_structured_value(json.loads(response.output_text))
        if not has_scored_value(value):
            return self.answer(company, "not_found", latency_ms=latency_ms, cost_units=1, cost_unit="model_call", raw=raw)
        return self.answer(
            company, "ok", {**company_record(value).fields(), "sources": value["sources"]},
            latency_ms=latency_ms, cost_units=1, cost_unit="model_call", raw=raw,
        )


def build(setup: str, spec: dict[str, Any], env: list[str]) -> Adapter:
    return ModelOnly(setup, spec, env)
