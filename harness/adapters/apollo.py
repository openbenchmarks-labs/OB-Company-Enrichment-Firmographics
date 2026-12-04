"""Apollo: one company enrichment call by domain (GET /organizations/enrich, 1 credit per company)."""
from __future__ import annotations

from typing import Any

from harness import http_client
from harness.company import CompanyRecord
from harness.models import Answer, Company
from harness.tool_base import Adapter
from harness.vendor_values import as_list, first_value, parse_employee_range

URL = "https://api.apollo.io/api/v1/organizations/enrich"
COST_UNIT = "credit_event"
TIMEOUT = 45


def parse(organization: dict[str, Any]) -> CompanyRecord:
    headcount = first_value(organization, "estimated_num_employees", "employee_count", "employees")
    low, high = parse_employee_range(headcount)
    industries = as_list(first_value(organization, "industries", "industry"))
    return CompanyRecord(
        legal_name=first_value(organization, "name", "organization_name", "legal_name"),
        primary_domain=first_value(organization, "primary_domain", "website_url", "domain"),
        aliases=[str(v) for v in as_list(first_value(organization, "names", "aliases")) if v],
        domains=[str(v) for v in as_list(first_value(organization, "domains", "website_url")) if v],
        hq_country=first_value(organization, "country", "country_name"),
        hq_city=first_value(organization, "city"),
        founded_year=first_value(organization, "founded_year", "founded"),
        industry=str(industries[0]) if industries else None,
        industries=[str(v) for v in industries if v],
        linkedin_url=first_value(organization, "linkedin_url", "linkedin_company_url"),
        headcount_min=low,
        headcount_max=high,
    )


class Apollo(Adapter):
    def lookup(self, company: Company) -> Answer:
        headers = {"x-api-key": self.key("APOLLO_API_KEY"), "Accept": "application/json"}
        try:
            response = http_client.request_json("GET", URL, headers=headers, params={"domain": company.domain}, timeout=TIMEOUT)
        except http_client.HTTPError as error:
            if error.status == 404:
                return self.answer(company, "not_found", latency_ms=error.response.latency_ms,
                                   raw={"status": 404, "body": error.response.body})
            raise
        organization = response.body.get("organization") if isinstance(response.body, dict) else None
        if not isinstance(organization, dict) or not organization.get("id"):
            return self.answer(company, "not_found", latency_ms=response.latency_ms, raw=response.body)
        return self.answer(
            company, "ok", parse(organization).fields(), latency_ms=response.latency_ms,
            cost_units=1, cost_unit=COST_UNIT, raw=response.body,
        )


def build(setup: str, spec: dict[str, Any], env: list[str]) -> Adapter:
    return Apollo(setup, spec, env)
