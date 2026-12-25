"""Data Legion: one company enrichment call per domain."""
from __future__ import annotations

from typing import Any

from harness import http_client
from harness.company import CompanyRecord
from harness.models import Answer, Company
from harness.tool_base import Adapter
from harness.vendor_values import parse_employee_range

URL = "https://api.datalegion.ai/company/enrich"
COST_UNIT = "datalegion_company_credit"
TIMEOUT = 45


def parse(company: dict[str, Any]) -> CompanyRecord:
    hq = next((place for place in company.get("locations") or [] if place.get("primary")), None) or {}
    industry = company.get("industry")
    low, high = parse_employee_range(company.get("size"))
    return CompanyRecord(
        primary_domain=company.get("domain"),
        hq_country=hq.get("country_code") or hq.get("country"),
        hq_city=hq.get("city"),
        founded_year=company.get("founded"),
        industry=industry,
        industries=[industry] if industry else [],
        linkedin_url=company.get("linkedin_url"),
        headcount_min=low,
        headcount_max=high,
    )


class DataLegion(Adapter):
    def lookup(self, company: Company) -> Answer:
        headers = {"API-Key": self.key("DATALEGION_API_KEY"), "Accept": "application/json"}
        try:
            response = http_client.request_json("POST", URL, headers=headers, json={"domain": company.domain}, timeout=TIMEOUT)
        except http_client.HTTPError as error:
            if error.status == 404:
                return self.answer(company, "not_found", latency_ms=error.response.latency_ms, cost_units=0,
                                   cost_unit=COST_UNIT, raw={"status": 404, "body": error.response.body})
            raise
        matches = response.body.get("matches") if isinstance(response.body, dict) else None
        if not matches:
            return self.answer(company, "not_found", latency_ms=response.latency_ms, raw=response.body)
        return self.answer(company, "ok", parse(matches[0]["company"]).fields(), latency_ms=response.latency_ms,
                           cost_units=len(matches), cost_unit=COST_UNIT, raw=response.body)


def build(setup: str, spec: dict[str, Any], env: list[str]) -> Adapter:
    return DataLegion(setup, spec, env)
