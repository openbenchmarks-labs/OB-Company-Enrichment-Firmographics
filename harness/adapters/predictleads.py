"""PredictLeads: the extended company record for a domain. When PredictLeads says the domain redirects,
the record of the domain it redirects to is fetched too (a second request). The answer comes from that
record, with any graded field it leaves blank taken from the requested domain's record."""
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


def _redirect_domain(body: dict[str, Any], record: dict[str, Any]) -> str | None:
    """The domain PredictLeads says this domain redirects to, if any."""
    redirect = ((record.get("relationships") or {}).get("redirects_to") or {}).get("data")
    target = next((v for v in body.get("included") or [] if redirect and v.get("id") == redirect.get("id")), None)
    domain = ((target or {}).get("attributes") or {}).get("domain")
    return domain or (body.get("meta") or {}).get("redirects_to_domain") or None


# Each graded field, with the extra keys that come from the same values.
_GRADED = {
    "hq": ("hq_city", "hq_country"),
    "industry": ("industries",),
    "employee_band": ("headcount_min", "headcount_max"),
    "founded_year": (),
    "linkedin_url": (),
}


def _blank(value: Any) -> bool:
    return value in (None, "", [])


def parse(body: dict[str, Any], record: dict[str, Any], old: dict[str, Any] | None = None) -> CompanyRecord:
    """Fields from `record`. `old` is the record of the requested domain when `record` is the one it redirects to."""
    attributes = record.get("attributes") or {}
    old_attributes = (old or {}).get("attributes") or {}
    country, city = _location(attributes)
    aliases = [attributes.get("company_name"), attributes.get("friendly_company_name"),
               old_attributes.get("company_name"), old_attributes.get("friendly_company_name")]
    return CompanyRecord(
        legal_name=attributes.get("company_name") or attributes.get("friendly_company_name"),
        primary_domain=attributes.get("domain"),
        aliases=list(dict.fromkeys(v for v in aliases if v)),
        domains=list(dict.fromkeys(v for v in [old_attributes.get("domain"), attributes.get("domain")] if v)),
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
    def _get(self, domain: str) -> tuple[dict[str, Any] | None, int, Any]:
        """One extended company request: (first record or None, latency in ms, raw body)."""
        headers = {
            "X-Api-Key": self.key("PREDICTLEADS_API_KEY"),
            "X-Api-Token": self.key("PREDICTLEADS_API_TOKEN"),
            "Accept": "application/json",
        }
        try:
            response = http_client.request_json("GET", URL.format(domain=quote(domain)), headers=headers, timeout=TIMEOUT)
        except http_client.HTTPError as error:
            if error.status == 404:
                return None, error.response.latency_ms, {"status": 404, "body": error.response.body}
            raise
        body = response.body
        records = body.get("data") if isinstance(body, dict) else None
        records = records if isinstance(records, list) else ([records] if isinstance(records, dict) else [])
        return (records[0] if records else None), response.latency_ms, body

    def lookup(self, company: Company) -> Answer:
        record, latency_ms, body = self._get(company.domain)
        if record is None:
            # A 404 is billed as one request; an empty body is not (as before).
            billed = {"cost_units": 1, "cost_unit": COST_UNIT} if isinstance(body, dict) and body.get("status") == 404 else {}
            return self.answer(company, "not_found", latency_ms=latency_ms, raw=body, **billed)
        # A domain that now redirects keeps an old, often sparse record; PredictLeads points to the
        # domain it redirects to. Ask for that record too and answer from it, as a user would.
        target_domain = _redirect_domain(body, record)
        if target_domain and target_domain != company.domain:
            target, target_ms, target_body = self._get(target_domain)
            latency_ms += target_ms
            raw = {"requested": body, "redirect_target": target_body}
            fields = parse(body, record).fields()
            if target is not None:
                # Answer from the target's record. It can be emptier than the old one (an empty or
                # regional record), so a graded field the target leaves blank is taken from the old record.
                old_fields, fields = fields, parse(target_body, target, old=record).fields()
                for key, companions in _GRADED.items():
                    if _blank(fields.get(key)) and not _blank(old_fields.get(key)):
                        for k in (key, *companions):
                            fields[k] = old_fields.get(k)
            return self.answer(company, "ok", fields, latency_ms=latency_ms, cost_units=2, cost_unit=COST_UNIT, raw=raw)
        return self.answer(company, "ok", parse(body, record).fields(), latency_ms=latency_ms,
                           cost_units=1, cost_unit=COST_UNIT, raw=body)


def build(setup: str, spec: dict[str, Any], env: list[str]) -> Adapter:
    return PredictLeads(setup, spec, env)
