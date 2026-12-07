"""PredictLeads: the extended company record for a domain, following a redirect to the company it points to."""
from __future__ import annotations

import unicodedata
from typing import Any
from urllib.parse import quote

from harness import http_client
from harness.company import CompanyRecord
from harness.models import Answer, Company
from harness.tool_base import Adapter
from harness.vendor_values import as_list, first_dict

URL = "https://predictleads.com/api/v3/extended_companies/{domain}"
COST_UNIT = "extended_company_request"
TIMEOUT = 45


def _fold(text: Any) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", str(text or "")) if not unicodedata.combining(c)).casefold()


def _location(attributes: dict[str, Any]) -> tuple[str | None, str | None]:
    """PredictLeads can list several headquarters entries. Prefer one that is not a fuzzy
    match (documented as possibly inaccurate), then the one its social_headquarters names,
    then the first."""
    locations = [v for v in as_list(attributes.get("location_data")) if isinstance(v, dict)]
    social = [v for v in as_list(attributes.get("social_location_data")) if isinstance(v, dict)]
    headquarters = [v for v in locations if v.get("category") == "headquarters"]
    # "Washington" names "WASHINGTON DC", but "York" must not name "New York, NY":
    # the city has to start one comma-separated part of social_headquarters.
    hint_parts = [part.strip() for part in _fold(attributes.get("social_headquarters")).split(",")]

    def named(city: str) -> bool:
        return bool(city) and any(part == city or part.startswith(city + " ") for part in hint_parts)

    def rank(entry: dict[str, Any]) -> tuple[bool, bool]:
        return entry.get("fuzzy_match") is True, not named(_fold(entry.get("city")))

    chosen = min(headquarters, key=rank) if headquarters else first_dict(locations)
    if not chosen:
        chosen = first_dict(social)
        return chosen.get("country"), chosen.get("city")
    city = chosen.get("city")
    if not city:
        # The entry has a country but no city: take the city of a social location in that country.
        city = next((v.get("city") for v in social if v.get("city") and v.get("country") == chosen.get("country")), None)
    return chosen.get("country"), city


def parse(body: dict[str, Any], record: dict[str, Any]) -> CompanyRecord:
    attributes = record.get("attributes") or {}
    redirect = ((record.get("relationships") or {}).get("redirects_to") or {}).get("data")
    target = next((v for v in body.get("included") or [] if redirect and v.get("id") == redirect.get("id")), None)
    target_attributes = (target or {}).get("attributes") or {}
    country, city = _location(attributes)
    aliases = [attributes.get("company_name"), attributes.get("friendly_company_name"), target_attributes.get("company_name")]
    return CompanyRecord(
        legal_name=target_attributes.get("company_name") or attributes.get("company_name") or attributes.get("friendly_company_name"),
        primary_domain=target_attributes.get("domain") or attributes.get("domain"),
        aliases=[v for v in aliases if v],
        domains=[v for v in [attributes.get("domain"), target_attributes.get("domain")] if v],
        hq_country=country,
        hq_city=city,
        founded_year=attributes.get("social_founded"),
        industry=attributes.get("social_industry"),
        industries=[attributes["social_industry"]] if attributes.get("social_industry") else [],
        linkedin_url=attributes.get("social_url"),
        headcount_min=attributes.get("employees_min"),
        headcount_max=attributes.get("employees_max"),
    )


class PredictLeads(Adapter):
    def lookup(self, company: Company) -> Answer:
        headers = {
            "X-Api-Key": self.key("PREDICTLEADS_API_KEY"),
            "X-Api-Token": self.key("PREDICTLEADS_API_TOKEN"),
            "Accept": "application/json",
        }
        try:
            response = http_client.request_json("GET", URL.format(domain=quote(company.domain)), headers=headers, timeout=TIMEOUT)
        except http_client.HTTPError as error:
            if error.status == 404:
                return self.answer(company, "not_found", latency_ms=error.response.latency_ms, cost_units=1,
                                   cost_unit=COST_UNIT, raw={"status": 404, "body": error.response.body})
            raise
        body = response.body
        records = body.get("data") if isinstance(body, dict) else None
        records = records if isinstance(records, list) else ([records] if isinstance(records, dict) else [])
        if not records:
            return self.answer(company, "not_found", latency_ms=response.latency_ms, raw=body)
        return self.answer(company, "ok", parse(body, records[0]).fields(), latency_ms=response.latency_ms,
                           cost_units=1, cost_unit=COST_UNIT, raw=body)


def build(setup: str, spec: dict[str, Any], env: list[str]) -> Adapter:
    return PredictLeads(setup, spec, env)
