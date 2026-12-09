"""Firecrawl Agent (setup firecrawl-agent).

One agent run per company at POST /v2/agent with the shared research instruction and the shared output schema, the
same input every web-research tool gets. The call usually answers synchronously; under load it returns a job id, which
is polled at GET /v2/agent/<id> until the run completes. Firecrawl bills credits per run (reported as `creditsUsed`);
`maxCredits` caps one run so a single company cannot run away with the budget.
"""
from __future__ import annotations

import time
from typing import Any

from harness import http_client
from harness.models import Answer, Company
from harness.tool_base import Adapter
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


def build(setup: str, spec: dict[str, Any], env: list[str]) -> Adapter:
    return FirecrawlAgent(setup, spec, env)
