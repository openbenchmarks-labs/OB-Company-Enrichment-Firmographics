"""The base class every tool adapter in `harness/adapters/` extends."""
from __future__ import annotations

import os
from abc import ABC, abstractmethod
from typing import Any

from . import llm
from .http_client import HTTPError, our_dns
from .models import Answer, Company

# Refusals of our account: key refused (401, 403), out of credit (402), or our rate still over the limit after the
# retries (429). Each is about our key, plan or pacing, not the vendor's answer.
OUR_ACCOUNT = (401, 402, 403, 429)


class OurFailure(RuntimeError):
    """A failure on our side that is not an HTTP refusal: a missing key, our extraction model, our rate limit
    outlasting the deadline."""


def failure_class(error: Exception) -> str:
    """Classify a failure: "ours" when our account was refused, our resolver failed or our own code failed; "vendor"
    for any other, including a reply the vendor's product could not make readable (adapters raise ValueError)."""
    if isinstance(error, HTTPError):
        return "ours" if error.status in OUR_ACCOUNT else "vendor"
    status = getattr(error, "status_code", None)
    if status is None:
        status = getattr(getattr(error, "response", None), "status_code", None)
    if status in OUR_ACCOUNT:
        return "ours"
    ours = our_dns(error) or isinstance(error, (OurFailure, KeyError, TypeError, AttributeError, IndexError))
    return "ours" if ours else "vendor"


class Adapter(ABC):
    """Builds one setup's requests from its `settings` in `tools/<tool>.yaml` and reads the answers."""

    # Companies per request. An adapter that sends several companies in one request sets this above 1.
    batch_size = 1

    def __init__(self, setup: str, spec: dict[str, Any], env: list[str]) -> None:
        self.setup = setup
        self.spec = spec
        self.settings: dict[str, Any] = dict(spec.get("settings") or {})
        self.env = list(spec.get("env") or env or [])
        # Pacing the runner enforces across its workers, from the setup's settings.
        self.seconds_between_requests = float(self.settings.get("seconds_between_requests") or 0)
        self.max_workers = int(self.settings.get("max_workers") or 0) or None

    def missing_env(self) -> list[str]:
        # The model key is met by OpenAI or by Azure OpenAI; see harness/llm.py.
        return [name for name in self.env if not os.getenv(name) and not (name == "OPENAI_API_KEY" and llm.provider())]

    def key(self, name: str) -> str:
        value = os.getenv(name)
        if not value:
            raise OurFailure(f"{self.setup}: {name} is not set")
        return value

    def answer(self, company: Company, status: str, fields: dict[str, Any] | None = None, **kwargs: Any) -> Answer:
        return Answer(setup=self.setup, domain=company.domain, status=status, fields=fields or {}, **kwargs)

    @abstractmethod
    def lookup(self, company: Company) -> Answer:
        """Ask the tool about one company. Return an Answer; raise only for a failure the runner should record."""

    def lookup_many(self, companies: list[Company]) -> list[Answer]:
        return [self.lookup(company) for company in companies]
