"""Saved catalogue answers of the Deep Sky page, in a file of their own.

They are kept apart from the investigations: a rich field has thousands of stars, and nothing here belongs to a dataset.
``Client`` only needs the two functions below, which behave like those of ``core.store.Store``.
"""

from __future__ import annotations

import json
import sqlite3
import zlib
from contextlib import closing
from datetime import UTC, datetime
from typing import Any

from ..core import paths


class Answers:
    def __init__(self) -> None:
        folder = paths.home() / "deep sky"
        folder.mkdir(exist_ok=True)
        self.path = folder / "answers.sqlite3"
        with closing(self._open()) as c, c:
            c.execute("CREATE TABLE IF NOT EXISTS answers(service TEXT, key TEXT, fetched TEXT, body BLOB, PRIMARY KEY(service, key))")

    def _open(self) -> sqlite3.Connection:
        return sqlite3.connect(self.path, timeout=10)  # one per call, because lookups run in several threads

    def cache_get(self, service: str, key: str, max_age_days: float | None = None) -> tuple[str, Any] | None:
        with closing(self._open()) as c:
            r = c.execute("SELECT fetched, body FROM answers WHERE service=? AND key=?", (service, key)).fetchone()
        if r is None:
            return None
        if max_age_days is not None and (datetime.now(UTC) - datetime.fromisoformat(r[0])).total_seconds() > max_age_days * 86400:
            return None
        return r[0], json.loads(zlib.decompress(r[1]))

    def cache_put(self, service: str, key: str, payload: Any) -> None:
        body = zlib.compress(json.dumps(payload, separators=(",", ":")).encode())
        with closing(self._open()) as c, c:
            c.execute("INSERT OR REPLACE INTO answers VALUES(?,?,?,?)", (service, key, datetime.now(UTC).isoformat(timespec="seconds"), body))
