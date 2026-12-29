"""Looking for a newer version on GitHub, and fetching its installer. No Qt here; the messages are in ``ui/updates.py``.

GitHub is asked one fixed question that is the same for everybody. Nothing about the user or this copy is sent, not even
its version. An installer is only kept when it has exactly the size and the fingerprint (SHA-256) that GitHub states.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import shutil
import sys
import time
from collections.abc import Callable, Iterator
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urljoin, urlsplit

from .. import __version__
from . import paths
from .errors import JbvbsError

log = logging.getLogger("jbvbs.updates")

PROJECT = "https://github.com/spacejb10/jbs-astro-program"
QUESTION = "https://api.github.com/repos/spacejb10/jbs-astro-program/releases/latest"
USER_AGENT = "fits-investigation-client/1.0"  # as in catalogues/client.py: the application's name holds initials
CONNECT_S, READ_S = 8.0, 15.0
MAX_ANSWER = 1_000_000
MAX_INSTALLER = 1_000_000_000
ROOM = 4  # times the installer must be free on the disk: it unpacks to about 2.5 times its size
BLOCK = 1 << 18


class UpdateError(JbvbsError):
    """The check or the download did not work. The text says why."""


class Stopped(UpdateError):
    """The user stopped the download."""


@dataclass(slots=True, frozen=True)
class Release:
    version: str
    url: str = ""  # of the installer; empty when it has none that can be checked
    size: int = 0
    sha256: str = ""

    @property
    def page(self) -> str:
        return f"{PROJECT}/releases/tag/v{self.version}"


def numbers(version: str) -> tuple[int, ...] | None:
    """(1, 9, 2) for "1.9.2" or "v1.9.2"; None for anything else."""
    m = re.fullmatch(r"v?(\d{1,4})\.(\d{1,4})\.(\d{1,4})", version, re.ASCII)
    return tuple(map(int, m.groups())) if m else None


def newer(release: Release, than: str = __version__) -> bool:
    theirs, mine = numbers(release.version), numbers(than)
    return theirs is not None and mine is not None and theirs > mine


def read(answer: str) -> Release:
    """The latest release from GitHub's answer."""
    try:
        d = json.loads(answer)
        version = numbers(d["tag_name"])
        if version is None or d.get("draft") or d.get("prerelease"):
            raise ValueError
        name = ".".join(map(str, version))
        for a in d.get("assets") or []:
            digest = re.fullmatch(r"sha256:([0-9a-f]{64})", a.get("digest") or "")
            size, url = a.get("size"), a.get("browser_download_url") or ""
            if (
                re.fullmatch(rf"JBAP[. ]Setup[. ]{re.escape(name)}\.exe", a.get("name") or "")
                and a.get("state") == "uploaded"
                and digest
                and isinstance(size, int)
                and 0 < size <= MAX_INSTALLER
                and url.startswith(f"{PROJECT}/releases/download/")
            ):
                return Release(name, url, size, digest[1])
        return Release(name)
    except (ValueError, KeyError, TypeError, AttributeError) as exc:
        raise UpdateError("GitHub's answer could not be understood.") from exc


# ---- the way out -------------------------------------------------------------------------------------------------
Fetch = Callable[[str], Iterator[bytes]]  # an address -> its content in blocks


def _allowed(url: str) -> bool:
    """GitHub hands the file over from its own storage, githubusercontent.com. Nobody else may."""
    p = urlsplit(url)
    host = p.hostname or ""
    return p.scheme == "https" and (host in ("github.com", "api.github.com") or host.endswith(".githubusercontent.com"))


def fetch(url: str) -> Iterator[bytes]:
    import requests

    try:
        with requests.Session() as session:
            session.headers["User-Agent"] = USER_AGENT
            session.auth = lambda request: request  # otherwise requests would look for passwords in ~/.netrc
            for _ in range(5):
                if not _allowed(url):
                    raise UpdateError("GitHub pointed to an unexpected address, so nothing was fetched.")
                with session.get(url, timeout=(CONNECT_S, READ_S), allow_redirects=False, stream=True) as r:
                    session.cookies.clear()
                    if r.is_redirect:
                        url = urljoin(url, r.headers["Location"])
                        continue
                    if r.status_code in (403, 429):
                        raise UpdateError("GitHub is asked too often from this internet connection. Try again in an hour.")
                    if r.status_code != 200:
                        raise UpdateError(f"GitHub gave no usable answer (HTTP status {r.status_code}).")
                    yield from r.iter_content(BLOCK)
                    return
            raise UpdateError("GitHub gave no usable answer.")
    except requests.RequestException as exc:
        raise UpdateError("GitHub could not be reached. Check your internet connection.") from exc


def latest(get: Fetch = fetch) -> Release:
    body = bytearray()
    for block in get(QUESTION):
        body += block
        if len(body) > MAX_ANSWER:
            raise UpdateError("GitHub's answer was unexpectedly large.")
    return read(body.decode("utf-8", "replace"))


# ---- the installer -----------------------------------------------------------------------------------------------
def folder() -> Path:
    return paths.home() / "updates"


def _file(release: Release) -> Path:
    return folder() / f"JBAP Setup {release.version}.exe"


def is_genuine(path: Path, release: Release) -> bool:
    try:
        if path.stat().st_size != release.size:
            return False
        with path.open("rb") as f:
            return hashlib.file_digest(f, "sha256").hexdigest() == release.sha256
    except OSError:
        return False


def download(
    release: Release, progress: Callable[[float], Any] = lambda _f: None, stop: Callable[[], bool] = lambda: False, get: Fetch = fetch
) -> Path:
    """The checked installer. One that was fetched before is used again."""
    if not release.url:
        raise UpdateError("This version has no installer that can be checked.")
    target = _file(release)
    if is_genuine(target, release):
        return target
    part = target.with_suffix(".part")
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        if shutil.disk_usage(target.parent).free < ROOM * release.size:
            raise UpdateError(f"There is not enough room on the disk. The update needs {ROOM * release.size / 1e9:.1f} GB.")
        done, digest, started = 0, hashlib.sha256(), time.monotonic()
        with part.open("wb") as f:
            for block in get(release.url):
                if stop():
                    raise Stopped("The download was stopped.")
                done += len(block)
                if done > release.size:
                    break
                digest.update(block)
                f.write(block)
                progress(done / release.size)
        if done != release.size or digest.hexdigest() != release.sha256:
            raise UpdateError("The download arrived damaged or incomplete and was deleted. Try again.")
        part.replace(target)
        log.info("fetched version %s in %.0f s", release.version, time.monotonic() - started)
        return target
    except OSError as exc:
        raise UpdateError(f"The update could not be saved: {exc.strerror or type(exc).__name__}.") from exc
    finally:
        with suppress(OSError):
            part.unlink(missing_ok=True)


def tidy() -> None:
    """Remove installers that are no longer needed: those of this version and older ones, and unfinished downloads."""
    mine = numbers(__version__) or ()
    for p in folder().glob("JBAP Setup *"):
        version = numbers(p.stem.removeprefix("JBAP Setup "))
        if p.suffix == ".part" or (p.suffix == ".exe" and version is not None and version <= mine):
            with suppress(OSError):
                p.unlink()


def is_installed() -> bool:
    """Whether this copy came from the installer. Another copy, such as the folder alone, cannot replace itself."""
    return bool(getattr(sys, "frozen", False)) and any(Path(sys.executable).parent.glob("unins*.exe"))


def start(installer: Path, release: Release) -> None:
    """Open the installer. It is checked once more, because it may have lain there for days."""
    if not is_genuine(installer, release):
        with suppress(OSError):
            installer.unlink(missing_ok=True)
        raise UpdateError("The installer changed after it was fetched, so it was deleted. Try again.")
    try:
        import os

        # Started from its own folder: a program holds on to the folder it starts in, and the old one must be replaced.
        os.startfile(installer, cwd=installer.parent)  # type: ignore[attr-defined]
    except OSError as exc:
        raise UpdateError(f"Windows did not start the installer: {exc.strerror or type(exc).__name__}.") from exc
