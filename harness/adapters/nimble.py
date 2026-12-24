"""Nimble, in two forms.

Search setups (nimble-lite, nimble-standard) run one Nimble search. Its results can carry company entities, Nimble's
own company record (`results[].entities`, type company). When one names the input's website, its fields are the answer
(an entity with no website of its own belongs to the website its result's "Homepage" line, else its result URL,
names; fields the entity leaves out are read from that result's "- Key: value" company detail lines)
as Nimble gives them, with two corrections by our extraction model: an HQ or founding year stated by results from the
company's own website replaces the entity's (the company's own website wins), and a scored field still empty is read
from all the results. When no entity names the website, an OpenAI model reads only the returned titles and snippets
into the shared schema. The agent setups (nimble-agents-low, nimble-agents-medium) start one Nimble agent
run per company at the setup's `effort` and poll it until it finishes.
"""
from __future__ import annotations

import random
import re
import threading
import time
from email.utils import parsedate_to_datetime
from typing import Any
from urllib.parse import quote

import requests

from harness import http_client
from harness.models import Answer, Company
from harness.tool_base import Adapter, OurFailure, failure_class
from harness.company import normalize_domain
from harness.web_research import (
    OUTPUT_SCHEMA, company_record, extract_from_results, fill_gaps, has_scored_value, instruction, parse_structured_value,
    profile_gaps, site_hits, site_overrides,
)

SEARCH_URL = "https://sdk.nimbleway.com/v2/search"
RUNS_URL = "https://sdk.nimbleway.com/v2/agents/runs"
AGENT_URL = "https://sdk.nimbleway.com/v2/agents/{agent_id}/runs/{run_id}"
SEARCH_TIMEOUT = 60
RUN_TIMEOUT_S = 1800
POLL_INTERVAL_S = 1
MAX_REQUEST_ATTEMPTS = 7


def search_query(company: Company) -> str:
    return (
        f'Company profile for "{company.name or company.domain}" ({company.domain}): '
        "official company name, headquarters country and city, founding year, industry, "
        "LinkedIn company page and employee count."
    )


def search_hits(payload: Any, max_results: int) -> list[dict[str, str]]:
    """Unique result URLs with their title and description, in Nimble's order."""
    rows = payload.get("results") if isinstance(payload, dict) else None
    hits: list[dict[str, str]] = []
    seen: set[str] = set()
    for row in rows if isinstance(rows, list) else []:
        if not isinstance(row, dict) or not isinstance(row.get("url"), str):
            continue
        url = row["url"].strip()
        if not url or url in seen:
            continue
        seen.add(url)
        hits.append({"url": url, "title": str(row.get("title") or ""), "snippet": str(row.get("description") or "")})
        if len(hits) >= max_results:
            break
    return hits


DETAIL_LINE = re.compile(r"^- ([A-Za-z][A-Za-z ]*):[ \t]*(.+?)[ \t]*$", re.M)


def company_details(content: Any) -> dict[str, str]:
    """The top-level "- Key: value" lines of a result's content (Nimble's "Company Details" and "Workforce" sections),
    keys lower-cased, first occurrence kept."""
    details: dict[str, str] = {}
    for key, value in DETAIL_LINE.findall(content if isinstance(content, str) else ""):
        details.setdefault(key.strip().casefold(), value)
    return details


def entity_for(payload: Any, company: Company) -> dict[str, Any] | None:
    """The company entity among the results whose website is the input's domain: the one named like the input company
    first, then Nimble's order. An entity without a domain or website field takes its result's Homepage line, else
    its result's URL."""
    domain = normalize_domain(company.domain)
    matches = []
    rows = payload.get("results") if isinstance(payload, dict) else None
    for row in rows if isinstance(rows, list) else []:
        if not isinstance(row, dict):
            continue
        details = company_details(row.get("content"))
        for entity in row.get("entities") or []:
            if not (isinstance(entity, dict) and entity.get("type") == "company" and domain):
                continue
            site = entity.get("domain") or entity.get("website") or details.get("homepage") or row.get("url")
            if normalize_domain(site) == domain:
                matches.append((len(matches), row.get("url"), entity, details))
    if not matches:
        return None
    name = (company.name or "").strip().casefold()
    _, url, entity, details = min(matches, key=lambda m: (str(m[2].get("name") or "").strip().casefold() != name, m[0]))
    return {"url": url, "entity": entity, "details": details}


def _size_band(label: str) -> tuple[int | None, int | None]:
    """"11-50 employees" -> (11, 50); "10,001+ employees" -> (10001, None); "Myself Only" -> (0, 1)."""
    text = label.replace(",", "").strip().casefold()
    if text.startswith("myself only"):
        return 0, 1
    if m := re.match(r"(\d+)\s*-\s*(\d+)", text):
        return int(m.group(1)), int(m.group(2))
    if m := re.match(r"(\d+)\s*\+", text):
        return int(m.group(1)), None
    return None, None


def _linkedin(url: Any) -> str | None:
    if not isinstance(url, str) or "linkedin.com/" not in url:
        return None
    url = url.strip()
    return url if url.startswith("http") else "https://" + url.removeprefix("www.").lstrip("/")


def _int(value: Any) -> int | None:
    try:
        number = int(value)
    except (TypeError, ValueError):
        return None
    return number if number >= 0 else None


def entity_value(found: dict[str, Any]) -> dict[str, Any]:
    """A Nimble company entity in the output schema. LinkedIn's "Myself Only" band is 0-1."""
    entity, details = found["entity"], found.get("details") or {}
    hq = entity.get("headquarters") if isinstance(entity.get("headquarters"), dict) else {}
    workforce = entity.get("workforce_range") if isinstance(entity.get("workforce_range"), dict) else {}
    low, high = _int(workforce.get("min")), _int(workforce.get("max"))
    if str(workforce.get("label") or "").strip().casefold() == "myself only":
        low, high = 0, 1
    if low is None and high is None and details.get("company size"):
        low, high = _size_band(details["company size"])
    if low is None and high is None and _int(entity.get("workforce_total")) is not None:
        low = high = _int(entity.get("workforce_total"))
    industry = entity.get("industry") or details.get("industry") or None
    value = {key: None for key in OUTPUT_SCHEMA["properties"]}
    value.update({
        "legal_name": entity.get("name") or None,
        "primary_domain": normalize_domain(entity.get("domain") or entity.get("website") or details.get("homepage")),
        "hq_country": hq.get("country") or None, "hq_city": hq.get("city") or None,
        "founded_year": _int(entity.get("founded_year")) or _int(details.get("founded year")) or None, "industry": industry, "industries": [industry] if industry else [],
        "linkedin_url": entity.get("linkedin_url") or _linkedin(details.get("linkedin")), "headcount_min": low, "headcount_max": high,
        "sources": [url for url in [found.get("url")] if isinstance(url, str) and url],
    })
    return value


class NimbleSearch(Adapter):
    def request_body(self, company: Company) -> dict[str, Any]:
        return {
            "query": search_query(company),
            "search_depth": self.settings["search_depth"],
            "full_content": bool(self.settings.get("full_content", False)),
            "focus": self.settings.get("focus", "general"),
            "max_results": int(self.settings.get("max_results", 10)),
        }

    def extract(self, company: Company, hits: list[dict[str, str]], raw: dict[str, Any], key: str = "extraction") -> dict[str, Any]:
        try:
            value, raw[key] = extract_from_results(company.name, company.domain, hits, self.settings.get("extractor") or {})
        except Exception as exc:
            raise OurFailure(f"our extraction model: {type(exc).__name__}: {exc}") from exc
        return value

    def lookup(self, company: Company) -> Answer:
        request_body = self.request_body(company)
        headers = {"Authorization": f"Bearer {self.key('NIMBLE_API_KEY')}", "Content-Type": "application/json"}
        response = http_client.request_json("POST", SEARCH_URL, headers=headers, json=request_body, timeout=SEARCH_TIMEOUT)
        body = response.body
        raw: dict[str, Any] = {"request": request_body, "response": body, "search_latency_ms": response.latency_ms}
        status, value, error, error_class = "not_found", None, None, None
        try:
            if not isinstance(body, dict) or not isinstance(body.get("results"), list):
                raise ValueError("Nimble returned no results array")
            hits = search_hits(body, request_body["max_results"])
            raw["search_evidence"] = hits
            found = entity_for(body, company)
            if found:
                raw["answered_from"] = "entity"
                value = entity_value(found)
                own = site_hits(hits, company.domain)
                if own:
                    raw["answered_from"], raw["site_evidence"] = "entity+site", own
                    site = self.extract(company, own, raw, "site_extraction")
                    value = fill_gaps(site_overrides(value, site), site)
                if hits and profile_gaps(value):
                    raw["answered_from"] += "+extraction"
                    value = fill_gaps(value, self.extract(company, hits, raw))
            elif hits:
                raw["answered_from"] = "extraction"
                value = self.extract(company, hits, raw)
            if value is not None:
                status = "ok" if has_scored_value(value) else "not_found"
        except Exception as exc:
            status, error, error_class = "error", f"{type(exc).__name__}: {exc}", failure_class(exc)
        fields = {**company_record(value).fields(), "sources": value["sources"]} if status == "ok" and value else {}
        # Latency is Nimble's search only; the extraction model's time is ours and stays in raw["extraction"].
        return self.answer(
            company, status, fields, latency_ms=response.latency_ms,
            cost_units=1, cost_unit="nimble_search_request", error=error, error_class=error_class, raw=raw,
        )


_RATE_LOCK = threading.Lock()
_COOLDOWN_UNTIL = 0.0


def _retry_seconds(retry_after: str | None) -> float:
    if not retry_after:
        return 0
    try:
        return float(retry_after)
    except ValueError:
        try:
            return parsedate_to_datetime(retry_after).timestamp() - time.time()
        except (ValueError, TypeError, OverflowError):
            return 0


def request_with_backoff(method: str, url: str, *, deadline: float, retries: list[dict[str, Any]],
                         **kwargs: Any) -> http_client.Response:
    """Retry a rejected create only on 429; retry polls also on 403, 408, 5xx and transport failures.

    A 429 pauses every worker of the account, not just the one that got it.
    """
    global _COOLDOWN_UNTIL
    for attempt in range(MAX_REQUEST_ATTEMPTS):
        while True:
            with _RATE_LOCK:
                wait = max(0.0, _COOLDOWN_UNTIL - time.monotonic())
            remaining = deadline - time.monotonic()
            if wait and wait >= remaining:
                raise OurFailure("our Nimble rate limit (429 cooldown) outlasts the deadline")
            if remaining <= 0:
                raise TimeoutError("Nimble request deadline exceeded during backoff")
            if not wait:
                break
            time.sleep(wait)
        try:
            timeout = max(1, min(kwargs.pop("timeout", 60), int(remaining)))
            return http_client.request_json(method, url, attempts=1, timeout=timeout, **kwargs)
        except (http_client.HTTPError, requests.Timeout, requests.ConnectionError) as exc:
            status = getattr(exc, "status", None)
            retryable = status == 429 or (method == "GET" and (
                status in {403, 408, 500, 502, 503, 504} or isinstance(exc, (requests.Timeout, requests.ConnectionError))))
            if not retryable or attempt == MAX_REQUEST_ATTEMPTS - 1:
                raise
            delay = max(min(120, 5 * 2 ** attempt) + random.uniform(0, 1), _retry_seconds(getattr(exc, "retry_after", None)))
            retries.append({"method": method, "http_status": status, "attempt": attempt + 1, "delay_s": round(delay, 2)})
            if status == 429:
                with _RATE_LOCK:
                    _COOLDOWN_UNTIL = max(_COOLDOWN_UNTIL, time.monotonic() + delay)
            else:
                if time.monotonic() + delay >= deadline:
                    raise TimeoutError("Nimble request deadline exceeded during backoff") from exc
                time.sleep(delay)
    raise AssertionError("unreachable")


def parse_agent_result(payload: Any) -> dict[str, Any]:
    output = payload.get("output") if isinstance(payload, dict) else None
    if not isinstance(output, dict) or output.get("type") != "json":
        raise ValueError("Nimble Agents returned no JSON output")
    value = parse_structured_value(output.get("content"))
    citations = [
        citation.get("url")
        for claim in (output.get("trust") or {}).get("claims", []) or []
        for citation in claim.get("citations", []) or []
        if isinstance(citation.get("url"), str) and citation["url"].startswith(("https://", "http://"))
    ]
    return {**value, "sources": list(dict.fromkeys([*value["sources"], *citations]))}


class NimbleAgents(Adapter):
    def request_body(self, company: Company) -> dict[str, Any]:
        return {
            "use_case": self.settings.get("use_case", "enrichment"),
            "effort": self.settings["effort"],
            "input": instruction(company.name, company.domain),
            # Identity only. Do not send reference fields or reuse agent memory.
            "input_data": {"primary_domain": company.domain},
            "output_schema": OUTPUT_SCHEMA,
        }

    def lookup(self, company: Company) -> Answer:
        connect_before = http_client.connect_ms()
        started = time.monotonic()
        headers = {"Authorization": f"Bearer {self.key('NIMBLE_API_KEY')}", "Content-Type": "application/json"}
        body = self.request_body(company)
        raw: dict[str, Any] = {"request": body, "polls": [], "retries": []}
        value, status, error, error_class, accepted, finished = None, "error", None, None, False, None
        try:
            deadline = started + RUN_TIMEOUT_S
            create = request_with_backoff("POST", RUNS_URL, headers=headers, json=body, timeout=60,
                                          deadline=deadline, retries=raw["retries"])
            state = raw["create_response"] = create.body
            accepted = True
            raw.update(agent_id=state["web_search_agent_id"], run_id=state["id"])
            url = AGENT_URL.format(agent_id=quote(state["web_search_agent_id"], safe=""), run_id=quote(state["id"], safe=""))
            while state.get("status") not in {"completed", "failed", "cancelled"}:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("Nimble agent polling timed out; the remote run may still be active; see run_id")
                time.sleep(min(POLL_INTERVAL_S, remaining))
                state = request_with_backoff("GET", url, headers=headers, timeout=60, deadline=deadline,
                                             retries=raw["retries"]).body
                raw["polls"].append(state)
            if state["status"] != "completed":
                raise RuntimeError(f"Nimble agent run {state['status']}: {state.get('error') or state.get('error_message') or ''}")
            result = request_with_backoff("GET", url + "/result", headers=headers, timeout=60,
                                          deadline=time.monotonic() + 600, retries=raw["retries"])
            finished = time.monotonic()
            run_ms = http_client.between_ms(state.get("created_at"), state.get("completed_at"))
            if run_ms is not None:
                raw["vendor_run_ms"] = round(run_ms)
            raw["response"] = result.body
            value = parse_agent_result(result.body)
            raw["sources"] = value["sources"]
            status = "ok" if has_scored_value(value) else "not_found"
        except Exception as exc:
            error, error_class = f"{type(exc).__name__}: {exc}", failure_class(exc)
        fields = {**company_record(value).fields(), "sources": value["sources"]} if status == "ok" and value else {}
        # Our own clock, as for every agent setup: from the create request to the result in hand, less our connection
        # setup. Status is checked every second, so a run can read up to 1 s long. Nimble's own run time
        # (created_at to completed_at) is kept in raw["vendor_run_ms"] for reference.
        latency_ms = ((finished if finished is not None else time.monotonic()) - started) * 1000 \
            - (http_client.connect_ms() - connect_before)
        return self.answer(
            company, status, fields, latency_ms=round(latency_ms),
            cost_units=1 if accepted else None, cost_unit="nimble_agent_run", error=error, error_class=error_class,
            raw=raw,
        )


def build(setup: str, spec: dict[str, Any], env: list[str]) -> Adapter:
    settings = spec.get("settings") or {}
    if "search_depth" in settings:
        return NimbleSearch(setup, spec, env)
    if "effort" in settings:
        return NimbleAgents(setup, spec, env)
    raise ValueError(f"{setup}: settings need either search_depth (search) or effort (agents)")
