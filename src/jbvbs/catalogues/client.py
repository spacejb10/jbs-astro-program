"""One careful way out to the internet: timeouts, few retries, a pause between requests, and a local cache.

What leaves the computer is exactly the `params` given to `Client.fetch` plus a generic program name. No
cookies, stored passwords, file names, user names or observing site are ever attached.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any
from urllib.parse import urlsplit

from ..core.errors import JbvbsError
from ..core.settings import Settings
from ..core.store import Store

# Deliberately not the application's name, because that contains the user's initials.
USER_AGENT = "fits-investigation-client/1.0"
CONNECT_TIMEOUT_S = 8.0
READ_TIMEOUT_S = 40.0  # an official VizieR mirror was seen to need 24 s for a small answer
HURRY_TIMEOUT_S = 10.0  # while another copy of the same catalogue is still to be asked
COPY_DAYS = 1.0  # how long the copy that answered is asked first
MAX_ATTEMPTS = 2
RETRY_WAIT_S = 3.0
MAX_WAIT_S = 20.0  # a service asking for a longer pause is left alone for the rest of the job
MIN_INTERVAL_S = 1.0  # between two requests to the same host
MAX_BYTES = 20_000_000  # the longest list, of variable stars, has 8 million


class CatalogueError(JbvbsError):
    """A catalogue service could not give a usable answer."""


class OfflineMiss(CatalogueError):
    """Online lookups are off and this question has never been answered before."""


class Busy(ValueError):
    """The service answered, but only to say that it has no capacity right now. Raised by a reader."""


class TransportError(Exception):
    """No answer arrived: connection refused, timeout, broken transfer."""


@dataclass(slots=True)
class Reply:
    status: int
    text: str
    retry_after: float | None = None
    body: bytes = b""


Transport = Callable[..., Reply]  # (address, parameters), and the wanted bytes where only a part is asked for


@dataclass(slots=True, frozen=True)
class Service:
    """A public service. `urls` are tried in order; the later ones are the provider's own mirrors."""

    key: str
    name: str
    urls: tuple[str, ...]
    absent: tuple[int, ...] | None = None  # set for a service that sends files: the statuses that mean "no such file"
    part: str = ""  # only these bytes of the file, as in the Range header, for example "bytes=0-99,200-299"
    pause: float | None = None  # seconds between two requests, MIN_INTERVAL_S if not set; shorter only for small pieces of files made to be read so
    attempts: int | None = None  # for a service that is often busy for a moment only: asked this often, and again for the next question


@dataclass(slots=True)
class Answer:
    payload: Any
    fetched: str  # UTC timestamp of the retrieval
    from_cache: bool
    stale: bool  # older than the user's limit, used because nothing newer could be had
    problem: str = ""  # why a stale answer had to be used

    def age_days(self, now: datetime | None = None) -> float:
        then = datetime.fromisoformat(self.fetched.replace("Z", "+00:00"))
        return max(0.0, ((now or datetime.now(UTC)) - then).total_seconds() / 86400)


def http_transport(patience: Callable[[], float] = lambda: READ_TIMEOUT_S) -> Transport:
    """`patience` tells, before every request, how many seconds to wait for an answer."""
    import requests

    session = requests.Session()
    session.headers["User-Agent"] = USER_AGENT
    session.auth = lambda request: request  # otherwise requests would look for passwords in ~/.netrc

    def get(url: str, params: dict[str, str], part: str = "") -> Reply:
        try:
            # Redirects are not followed: the coordinates go only to the hosts listed in services.py.
            with session.get(
                url, params=params, timeout=(CONNECT_TIMEOUT_S, patience()), allow_redirects=False, stream=True,
                headers={"Range": part} if part else None,
            ) as r:
                session.cookies.clear()
                body = bytearray()
                deadline = time.monotonic() + 5 * READ_TIMEOUT_S  # the read timeout restarts with every byte
                for block in r.iter_content(65536):
                    body += block
                    if len(body) > MAX_BYTES:
                        raise TransportError("the answer was unexpectedly large")
                    if time.monotonic() > deadline:
                        raise TransportError("the answer arrived too slowly")
                wait = r.headers.get("Retry-After", "")
                return Reply(r.status_code, bytes(body).decode("utf-8", "replace"), float(wait) if wait.isdigit() else None, bytes(body))
        except requests.Timeout as exc:
            raise TransportError("no answer in time") from exc
        except requests.RequestException as exc:
            raise TransportError(type(exc).__name__) from exc

    return get


@dataclass
class Client:
    store: Store
    settings: Settings
    check: Callable[[], None] = lambda: None  # raises Cancelled; called before every wait and request
    transport: Transport | None = None
    sleep: Callable[[float], None] = time.sleep
    clock: Callable[[], float] = time.monotonic
    _last: dict[str, float] = field(default_factory=dict)
    _down: dict[str, str] = field(default_factory=dict)  # host -> reason; not asked again in this job
    _patience: float = READ_TIMEOUT_S  # seconds the next request may wait for its answer

    def fetch(
        self, service: Service, params: dict[str, str], parse: Callable[[Any], Any], keep_empty: bool = True
    ) -> Answer:
        """The parsed answer, from the cache when recent enough. `parse` must raise ValueError on nonsense.

        Only parsed answers are cached, so an error page can never be mistaken for "nothing found".
        With keep_empty off, "nothing found" itself is not stored either and is asked again the next time.
        """
        key = json.dumps(params, sort_keys=True, separators=(",", ":"))
        recent = self.store.cache_get(service.key, key, self.settings.catalogue_cache_days)
        if recent is not None:
            return Answer(recent[1], recent[0], True, False)
        old = self.store.cache_get(service.key, key)
        if not self.settings.online_enabled:
            if old is not None:
                return Answer(old[1], old[0], True, True, "online lookups are switched off")
            raise OfflineMiss(f"{service.name}: no stored answer for this position.")
        try:
            payload = self._ask(service, params, parse)
        except CatalogueError as exc:
            if old is None:
                raise
            return Answer(old[1], old[0], True, True, str(exc))
        if not payload and not keep_empty:
            return Answer(payload, datetime.now(UTC).isoformat(), False, False)
        self.store.cache_put(service.key, key, payload)
        stored = self.store.cache_get(service.key, key)  # read back: the same JSON types as later cache hits
        assert stored is not None
        return Answer(stored[1], stored[0], False, False)

    def download(self, service: Service, params: dict[str, str], parse: Callable[[str], Any]) -> Any:
        """A long general list, for the caller to keep. It is not put into the database with the investigations."""
        if not self.settings.online_enabled:
            raise OfflineMiss("Online lookups are switched off in Settings.")
        return self._ask(service, params, parse)

    def _copies(self, service: Service) -> list[tuple[str, str]]:
        """(address, host) of every copy of the service, the one that answered last, within a day, first."""
        copies = [(url, urlsplit(url).hostname or url) for url in service.urls]
        if len(copies) > 1 and (known := self.store.cache_get("copy", copies[0][1], COPY_DAYS)):
            copies.sort(key=lambda c: c[1] != known[1])
        return copies

    def _remember(self, service: Service, host: str) -> None:
        """Ask this copy first for a day. The day is not prolonged, so the main address gets its chance again."""
        if len(service.urls) < 2:
            return
        main = urlsplit(service.urls[0]).hostname or service.urls[0]
        known = self.store.cache_get("copy", main, COPY_DAYS)
        if known[1] != host if known else host != main:
            self.store.cache_put("copy", main, host)

    def _ask(self, service: Service, params: dict[str, str], parse: Callable[[Any], Any]) -> Any:
        """Every copy in turn: briefly and once while another is left, and those that failed in a
        passing way (slow, busy, connection lost) once more with patience."""
        problems: dict[str, str] = {}
        queue = [(url, host, False) for url, host in self._copies(service)]
        while queue:
            url, host, again = queue.pop(0)
            if host in self._down:
                problems[host] = self._down[host]
                continue
            problem, refused, host_is_fine, passing = "", False, False, False
            hurry = not again and any(h not in self._down for _, h, _ in queue)
            self._patience = HURRY_TIMEOUT_S if hurry else READ_TIMEOUT_S
            if again:
                self._pause(RETRY_WAIT_S)
            tries = 1 if again else service.attempts or (1 if hurry else MAX_ATTEMPTS)
            for attempt in range(tries):
                try:
                    reply = self._get(url, host, params, service)
                except TransportError as exc:
                    problem, passing = str(exc), True
                    if attempt + 1 < tries:
                        self._pause(RETRY_WAIT_S)
                    continue
                passing = reply.status >= 500
                if service.absent is not None and reply.status in (200, *((206,) if service.part else ()), *service.absent):
                    try:
                        return parse(reply.body if reply.status in (200, 206) else b"")
                    except ValueError as exc:
                        problem, host_is_fine = f"the file could not be read ({exc})", True
                        break
                if reply.status in (200, 204):
                    try:
                        out = parse(reply.text if reply.status == 200 else "")
                        self._remember(service, host)
                        return out
                    except Busy as exc:
                        passing = True
                        problem, host_is_fine = str(exc), service.attempts is not None
                        if attempt + 1 < tries:
                            self._pause(RETRY_WAIT_S)
                        continue
                    except (ValueError, KeyError, TypeError, IndexError) as exc:
                        problem = f"the answer could not be understood ({exc})"
                        host_is_fine = True
                        break  # asking again would give the same text
                problem = f"HTTP status {reply.status}"
                if reply.status in (401, 403):
                    # The service does not want this request. That is its decision: no retry, no mirror.
                    problem, refused = f"the service refused the request (HTTP status {reply.status})", True
                    break
                if reply.status == 429:
                    wait = reply.retry_after if reply.retry_after is not None else MAX_WAIT_S
                    problem = "the service asked for fewer requests"
                    if wait > MAX_WAIT_S or attempt + 1 == tries:
                        refused = True
                        break
                    self._pause(wait)
                elif reply.status >= 500:
                    if attempt + 1 < tries:
                        self._pause(RETRY_WAIT_S)
                else:
                    host_is_fine = reply.status in (400, 422)  # it disliked this question, not every question
                    break  # other codes will not change by asking again
            if hurry and passing:
                queue.append((url, host, True))
            elif not host_is_fine:
                self._down[host] = problem
            problems[host] = problem
            if refused:
                break
        raise CatalogueError(f"{service.name} gave no usable answer. " + "; ".join(f"{h}: {p}" for h, p in problems.items()) + ".")

    def _get(self, url: str, host: str, params: dict[str, str], service: Service) -> Reply:
        wait = self._last.get(host, -1e9) + (MIN_INTERVAL_S if service.pause is None else service.pause) - self.clock()
        if wait > 0:
            self._pause(wait)
        self.check()
        if not self.settings.online_enabled:  # switched off since this question began
            raise OfflineMiss("Online lookups were switched off.")
        if self.transport is None:
            self.transport = http_transport(lambda: self._patience)
        try:
            return self.transport(url, params, service.part) if service.part else self.transport(url, params)
        finally:
            self._last[host] = self.clock()

    def _pause(self, seconds: float) -> None:
        """Wait in short steps so that cancelling is not held up."""
        while seconds > 0:
            self.check()
            self.sleep(min(0.5, seconds))
            seconds -= 0.5
