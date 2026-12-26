"""HTTP requests with retries and timing, and removal of API keys before anything is saved."""
from __future__ import annotations

import dataclasses
import re
import threading
import time
from contextvars import ContextVar
from datetime import datetime
from typing import Any
from urllib.parse import urlsplit

import requests
from requests.adapters import HTTPAdapter
from urllib3.connection import HTTPConnection, HTTPSConnection
from urllib3.connectionpool import HTTPConnectionPool, HTTPSConnectionPool
from urllib3.exceptions import ConnectTimeoutError, NameResolutionError

RETRY_STATUSES = {429, 500, 502, 503, 504}
# A field name that ends in a credential word, such as `apiKey`, `accessToken`, `X-Api-Token` or `Authorization`.
# Matching only the end of the name keeps counts like `input_tokens`.
SECRET_KEY = re.compile(r"(api[_-]?key|apikey|access[_-]?key|secret[_-]?key|token|secret|authorization|password)$", re.I)
REDACTED = "***REDACTED***"

_SESSIONS: dict[str, requests.Session] = {}
_SESSIONS_LOCK = threading.Lock()
_CONNECT = threading.local()


def connect_ms() -> float:
    """Milliseconds this thread has spent opening connections (DNS, TCP and TLS) so far. A timer subtracts the
    change over the call it times, so no latency includes our connection setup, whichever call opens one."""
    return getattr(_CONNECT, "ms", 0.0)


def between_ms(start: Any, end: Any) -> float | None:
    """Milliseconds between two of a vendor's ISO 8601 timestamps; None when either is missing or unreadable."""
    try:
        return (datetime.fromisoformat(str(end).replace("Z", "+00:00"))
                - datetime.fromisoformat(str(start).replace("Z", "+00:00"))).total_seconds() * 1000
    except (ValueError, TypeError):
        return None


def _cause(error: BaseException) -> BaseException | None:
    """urllib3's error under a requests connection error (requests wraps it in a MaxRetryError)."""
    reason = error.args[0] if error.args else None
    return getattr(reason, "reason", reason) if isinstance(reason, BaseException) else None


def not_sent(error: BaseException) -> bool:
    """True when the request failed while connecting, before the vendor received any of it."""
    return isinstance(error, requests.ConnectTimeout) or isinstance(_cause(error), ConnectTimeoutError)


def our_dns(error: BaseException) -> bool:
    """True when our resolver could not find the vendor's host: our network, not the vendor."""
    return isinstance(_cause(error), NameResolutionError)


def _timed(connection_cls: type) -> type:
    class TimedConnection(connection_cls):
        def connect(self) -> None:
            started = time.perf_counter()
            try:
                super().connect()
            finally:
                _CONNECT.ms = connect_ms() + (time.perf_counter() - started) * 1000

    return TimedConnection


class _HTTPPool(HTTPConnectionPool):
    ConnectionCls = _timed(HTTPConnection)


class _HTTPSPool(HTTPSConnectionPool):
    ConnectionCls = _timed(HTTPSConnection)


class _TimedAdapter(HTTPAdapter):
    def init_poolmanager(self, *args: Any, **kwargs: Any) -> None:
        super().init_poolmanager(*args, **kwargs)
        self.poolmanager.pool_classes_by_scheme = {"http": _HTTPPool, "https": _HTTPSPool}


def session_for(url: str) -> requests.Session:
    """The kept-open session for the URL's host, so calls reuse its connections."""
    parts = urlsplit(url)
    origin = f"{parts.scheme}://{parts.netloc}"
    with _SESSIONS_LOCK:
        session = _SESSIONS.get(origin)
        if session is None:
            session = requests.Session()
            adapter = _TimedAdapter()
            session.mount("http://", adapter)
            session.mount("https://", adapter)
            _SESSIONS[origin] = session
    return session


def warm(endpoint: str) -> None:
    """Open the kept-open connection to an endpoint's host without sending a request, so the first timed call does not
    open it. The connection goes back to the pool, and the setup's own call reuses it."""
    found = re.search(r"https?://[^/\s]+", endpoint)
    if found is None:
        return
    url = found.group(0)
    session = session_for(url)
    request = requests.Request("GET", url).prepare()
    # The same pool Session.send picks: its TLS settings (CA bundle, client cert, proxies) key the pool.
    settings = session.merge_environment_settings(request.url, None, None, None, None)
    pool = session.get_adapter(url).get_connection_with_tls_context(
        request, verify=settings["verify"], proxies=settings["proxies"], cert=settings["cert"])
    conn = pool._get_conn()
    try:
        if conn.sock is None:
            conn.connect()
    finally:
        pool._put_conn(conn)


TRIES: ContextVar[list[dict[str, Any]] | None] = ContextVar("tries", default=None)


def record_try(attempt: int, latency_ms: int, failure: str) -> None:
    """Keep a failed try of the call in progress, so the answer shows every attempt."""
    tries = TRIES.get()
    if tries is not None:
        tries.append({"attempt": attempt, "latency_ms": latency_ms, "failure": failure})


class HTTPError(RuntimeError):
    """A non-2xx response, raised by `request_json`."""

    def __init__(self, response: "Response", url: str) -> None:
        self.response = response
        self.status = response.status
        self.retry_after = response.headers.get("retry-after")
        body = response.body
        message = ""
        if isinstance(body, dict):
            message = str(body.get("message") or body.get("error") or body.get("detail") or body.get("non_json_body") or "")
        super().__init__(f"HTTP {response.status} from {url}: {message[:300]}")


@dataclasses.dataclass
class Response:
    status: int
    body: Any
    latency_ms: int  # Time of the attempt that produced this response. Earlier failed attempts are not counted.
    attempts: int
    headers: dict[str, str]

    @property
    def ok(self) -> bool:
        return 200 <= self.status < 300


def request(
    method: str,
    url: str,
    *,
    headers: dict[str, str] | None = None,
    params: dict[str, Any] | None = None,
    json: Any = None,
    timeout: float = 60,
    attempts: int = 3,
) -> Response:
    """Send one request. Retries connection errors, 429 and GET 5xx with backoff, and honours Retry-After."""
    session = session_for(url)
    for attempt in range(1, attempts + 1):
        connect_before = connect_ms()
        started = time.perf_counter()
        try:
            response = session.request(method, url, headers=headers, params=params, json=json, timeout=timeout)
        except (requests.ConnectionError, requests.Timeout, requests.exceptions.ChunkedEncodingError) as error:
            record_try(attempt, round((time.perf_counter() - started) * 1000 - (connect_ms() - connect_before)),
                       f"{type(error).__name__}: {error}"[:300])
            # Once a POST has left, the vendor may have done the work, whatever failed after (a dropped connection, a
            # read timeout, a body that stalled); sending it again could pay twice. Only a failed connect is resent.
            if attempt == attempts or (method != "GET" and not not_sent(error)):
                raise
            time.sleep(2 ** attempt)
            continue
        latency_ms = round((time.perf_counter() - started) * 1000 - (connect_ms() - connect_before))
        if response.status_code in RETRY_STATUSES:  # a 404 or a long poll's 408 is an answer
            record_try(attempt, latency_ms, f"HTTP {response.status_code}")
        # A 5xx reply can arrive after the vendor accepted a POST and billed it, so only a GET is retried after one.
        # A 429 is a refusal before any work, so every method retries it.
        retryable = response.status_code == 429 or (response.status_code in RETRY_STATUSES and method == "GET")
        try:
            body: Any = response.json()
        except ValueError:
            body = {"non_json_body": response.text[:2000]}
        if retryable and attempt < attempts:
            time.sleep(_retry_after(response) or 2 ** attempt)
            continue
        kept = {k.lower(): v for k, v in response.headers.items()
                if k.lower().startswith(("retry-after", "x-ratelimit", "ratelimit", "x-call-credits"))}
        return Response(response.status_code, body, latency_ms, attempt, kept)
    raise AssertionError("unreachable")


def request_json(method: str, url: str, **kwargs: Any) -> Response:
    """`request`, but raise HTTPError for a non-2xx response."""
    response = request(method, url, **kwargs)
    if not response.ok:
        raise HTTPError(response, url)
    return response


def _retry_after(response: requests.Response) -> float | None:
    try:
        return min(float(response.headers.get("retry-after", "")), 60.0)
    except ValueError:
        return None


def redact(value: Any) -> Any:
    """Copy of `value` with every field whose name looks like a credential replaced by a placeholder."""
    if isinstance(value, dict):
        return {k: REDACTED if SECRET_KEY.search(str(k)) and v else redact(v) for k, v in value.items()}
    if isinstance(value, list):
        return [redact(v) for v in value]
    return value
