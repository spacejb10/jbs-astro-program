"""SQLite project database: datasets, exposures, runs, candidates, light curves and history.

Each thread and process opens its own Store; WAL mode lets the UI read while the worker writes.
Nothing here ever writes to a FITS file.
"""

from __future__ import annotations

import json
import math
import sqlite3
import threading
from collections.abc import Iterable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass, fields
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from . import paths
from .errors import JbvbsError
from .identity import recognise
from .models import (
    PART_OF,
    UID_PREFIX,
    Candidate,
    Category,
    Dataset,
    Evidence,
    Exposure,
    HistoryEntry,
    LightCurve,
    Measurement,
    Provenance,
    Run,
    RunStatus,
    Session,
    Sighting,
    Status,
)

SCHEMA_VERSION = 1


def largest_hits_first(candidates: list[Candidate]) -> list[Candidate]:
    """Order the cosmic-ray hits by their number of pixels. Every other candidate keeps its place in the list."""

    def pixels(c: Candidate) -> float:
        n = next((m.value for m in c.measurements if m.name == "Pixels"), None)
        return n if isinstance(n, (int, float)) else 0

    hits = iter(sorted((c for c in candidates if c.category == Category.COSMIC_RAY), key=pixels, reverse=True))
    return [next(hits) if c.category == Category.COSMIC_RAY else c for c in candidates]

_RATINGS = {"high": 0, "medium": 1}

_SCHEMA = """
CREATE TABLE IF NOT EXISTS datasets(
  id INTEGER PRIMARY KEY, name TEXT NOT NULL UNIQUE, created TEXT NOT NULL, notes TEXT NOT NULL DEFAULT '');
CREATE TABLE IF NOT EXISTS sessions(
  id INTEGER PRIMARY KEY, dataset_id INTEGER NOT NULL REFERENCES datasets(id) ON DELETE CASCADE,
  name TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS exposures(
  id INTEGER PRIMARY KEY, dataset_id INTEGER NOT NULL REFERENCES datasets(id) ON DELETE CASCADE,
  session_id INTEGER REFERENCES sessions(id) ON DELETE SET NULL,
  path TEXT NOT NULL, content_id TEXT NOT NULL, jd REAL, body TEXT NOT NULL,
  excluded INTEGER NOT NULL DEFAULT 0, exclude_reason TEXT,
  UNIQUE(dataset_id, content_id));
CREATE INDEX IF NOT EXISTS ix_exp ON exposures(dataset_id, jd);
CREATE TABLE IF NOT EXISTS runs(
  id INTEGER PRIMARY KEY, dataset_id INTEGER NOT NULL REFERENCES datasets(id) ON DELETE CASCADE,
  parent_id INTEGER REFERENCES runs(id) ON DELETE SET NULL,
  engine TEXT NOT NULL, engine_version TEXT NOT NULL, status TEXT NOT NULL,
  started TEXT NOT NULL, finished TEXT, error TEXT, body TEXT NOT NULL DEFAULT '{}');
CREATE TABLE IF NOT EXISTS candidates(
  id INTEGER PRIMARY KEY, uid TEXT NOT NULL UNIQUE,
  dataset_id INTEGER NOT NULL REFERENCES datasets(id) ON DELETE CASCADE,
  run_id INTEGER REFERENCES runs(id) ON DELETE SET NULL,
  engine TEXT NOT NULL, category TEXT NOT NULL, quality TEXT NOT NULL,
  dedupe_key TEXT NOT NULL, status TEXT NOT NULL, status_reason TEXT,
  merged_into INTEGER REFERENCES candidates(id) ON DELETE SET NULL,
  created TEXT NOT NULL, updated TEXT NOT NULL, body TEXT NOT NULL,
  UNIQUE(dataset_id, engine, category, dedupe_key));
CREATE TABLE IF NOT EXISTS run_candidates(
  run_id INTEGER NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
  candidate_id INTEGER NOT NULL REFERENCES candidates(id) ON DELETE CASCADE,
  PRIMARY KEY(run_id, candidate_id));
CREATE TABLE IF NOT EXISTS lightcurves(
  id INTEGER PRIMARY KEY, dataset_id INTEGER NOT NULL REFERENCES datasets(id) ON DELETE CASCADE,
  run_id INTEGER REFERENCES runs(id) ON DELETE CASCADE,
  key TEXT NOT NULL, label TEXT NOT NULL, body TEXT NOT NULL, UNIQUE(run_id, key));
CREATE TABLE IF NOT EXISTS photometry(
  id INTEGER PRIMARY KEY, dataset_id INTEGER NOT NULL REFERENCES datasets(id) ON DELETE CASCADE,
  group_key TEXT NOT NULL, params_key TEXT NOT NULL, path TEXT NOT NULL, created TEXT NOT NULL,
  UNIQUE(dataset_id, group_key, params_key));
CREATE TABLE IF NOT EXISTS history(
  id INTEGER PRIMARY KEY, at TEXT NOT NULL, dataset_id INTEGER, candidate_id INTEGER,
  action TEXT NOT NULL, detail TEXT NOT NULL DEFAULT '');
CREATE TABLE IF NOT EXISTS counters(prefix TEXT PRIMARY KEY, n INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS catalogue_cache(
  service TEXT NOT NULL, key TEXT NOT NULL, fetched TEXT NOT NULL, body TEXT NOT NULL,
  PRIMARY KEY(service, key));
"""


def now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds").replace("+00:00", "Z")


def json_safe(value: Any) -> Any:
    """Convert numpy scalars/arrays and non-finite floats so JSON round-trips. NaN -> None."""
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [json_safe(v) for v in value]
    if hasattr(value, "tolist") and not isinstance(value, (str, bytes)):  # numpy scalar or array
        return json_safe(value.tolist())
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if value is None or isinstance(value, (bool, int, str)):
        return value if not isinstance(value, str) else str(value)
    return str(value)


def _dump(value: Any) -> str:
    return json.dumps(json_safe(value), separators=(",", ":"))


@dataclass(slots=True)
class AddResult:
    added: int = 0
    duplicates: int = 0
    relinked: int = 0  # same content found at a new path (file was moved)


_EXPOSURE_COLUMNS = {"id", "dataset_id", "session_id", "excluded", "exclude_reason"}
_CANDIDATE_COLUMNS = {
    "id", "uid", "dataset_id", "run_id", "engine", "status", "status_reason", "created", "updated", "merged_into",
}  # fmt: skip


def _known(cls: type, body: dict[str, Any]) -> dict[str, Any]:
    names = {f.name for f in fields(cls)}
    return {k: v for k, v in body.items() if k in names}


def _keep_catalogue(old: dict[str, Any], new: dict[str, Any]) -> None:
    """Carry catalogue answers over to a re-measured candidate: a new run does not make them out of date."""
    for key in ("identity", "satellites"):
        known = (old.get("extra") or {}).get(key)
        if known and not (new.get("extra") or {}).get(key):
            new["extra"] = {**(new.get("extra") or {}), key: known}
    book = (old.get("extra") or {}).get("catalogue")
    if not book or (new.get("extra") or {}).get("catalogue"):
        return
    new["extra"] = {**(new.get("extra") or {}), "catalogue": book}
    for name in ("evidence", "measurements"):
        new[name] = [*new[name], *(x for x in old.get(name, []) if x["provenance"] == Provenance.CATALOGUE)]


class Store:
    def __init__(self, db_path: Path | None = None):
        self.path = Path(db_path) if db_path else paths.database()
        self._local = threading.local()
        self._all: list[sqlite3.Connection] = []
        self._lock = threading.Lock()
        con = self._con
        con.executescript(_SCHEMA)
        version = con.execute("PRAGMA user_version").fetchone()[0]
        if version > SCHEMA_VERSION:
            raise JbvbsError("This investigation database was made by a newer version of the application.")
        con.execute(f"PRAGMA user_version={SCHEMA_VERSION}")

    @property
    def _con(self) -> sqlite3.Connection:
        con = getattr(self._local, "con", None)
        if con is None:
            con = sqlite3.connect(self.path, timeout=30, isolation_level=None, check_same_thread=False)
            con.row_factory = sqlite3.Row
            con.execute("PRAGMA journal_mode=WAL")
            con.execute("PRAGMA synchronous=NORMAL")
            con.execute("PRAGMA foreign_keys=ON")
            self._local.con = con
            with self._lock:
                self._all.append(con)
        return con

    def close(self) -> None:
        with self._lock:
            for con in self._all:
                con.close()
            self._all.clear()
        self._local = threading.local()

    @contextmanager
    def _tx(self) -> Iterator[sqlite3.Connection]:
        con = self._con
        if con.in_transaction:  # nested call joins the outer transaction
            yield con
            return
        con.execute("BEGIN IMMEDIATE")
        try:
            yield con
        except BaseException:
            con.execute("ROLLBACK")
            raise
        con.execute("COMMIT")

    # ---- datasets and sessions -------------------------------------------------------------
    def create_dataset(self, name: str, notes: str = "") -> int:
        name = name.strip()
        if not name:
            raise JbvbsError("A dataset needs a name.")
        try:
            with self._tx() as c:
                cur = c.execute("INSERT INTO datasets(name,created,notes) VALUES(?,?,?)", (name, now(), notes))
                ds = int(cur.lastrowid or 0)
                self.log("dataset created", name, dataset_id=ds)
                return ds
        except sqlite3.IntegrityError as exc:
            raise JbvbsError(f"A dataset called “{name}” already exists.") from exc

    def datasets(self) -> list[Dataset]:
        rows = self._con.execute(
            "SELECT d.*, (SELECT COUNT(*) FROM exposures e WHERE e.dataset_id=d.id) n FROM datasets d ORDER BY d.id DESC"
        )
        return [Dataset(r["id"], r["name"], r["created"], r["notes"], r["n"]) for r in rows]

    def dataset(self, dataset_id: int) -> Dataset | None:
        return next((d for d in self.datasets() if d.id == dataset_id), None)

    def update_dataset(self, dataset_id: int, name: str | None = None, notes: str | None = None) -> None:
        try:
            with self._tx() as c:
                if name is not None:
                    if not name.strip():
                        raise JbvbsError("A dataset needs a name.")
                    c.execute("UPDATE datasets SET name=? WHERE id=?", (name.strip(), dataset_id))
                if notes is not None:
                    c.execute("UPDATE datasets SET notes=? WHERE id=?", (notes, dataset_id))
        except sqlite3.IntegrityError as exc:
            raise JbvbsError(f"A dataset called “{name}” already exists.") from exc

    def delete_dataset(self, dataset_id: int) -> None:
        self.delete_datasets([dataset_id])

    def delete_datasets(self, dataset_ids: Iterable[int]) -> list[int]:
        """Remove the index, its results and its log, all or nothing. The FITS files themselves are never touched.
        Returns the numbers of the runs that went with it. SQLite gives such numbers out again, so nothing may keep using them."""
        runs: list[int] = []
        with self._tx() as c:
            for i in dataset_ids:
                runs += [r["id"] for r in c.execute("SELECT id FROM runs WHERE dataset_id=?", (i,))]
                c.execute("DELETE FROM history WHERE dataset_id=? OR candidate_id IN (SELECT id FROM candidates WHERE dataset_id=?)", (i, i))
                c.execute("DELETE FROM datasets WHERE id=?", (i,))
        return runs

    def shrink(self) -> None:
        """Give the room of deleted rows back, and with it what they held."""
        self._con.execute("VACUUM")
        self._con.execute("PRAGMA wal_checkpoint(TRUNCATE)")

    def sessions(self, dataset_id: int) -> list[Session]:
        rows = self._con.execute(
            "SELECT s.id,s.dataset_id,s.name,COUNT(e.id) n,"
            " MIN(json_extract(e.body,'$.date_obs')) a, MAX(json_extract(e.body,'$.date_obs')) b"
            " FROM sessions s LEFT JOIN exposures e ON e.session_id=s.id WHERE s.dataset_id=?"
            " GROUP BY s.id ORDER BY a IS NULL, a, s.id",
            (dataset_id,),
        )
        return [Session(r["id"], r["dataset_id"], r["name"], r["a"], r["b"], r["n"]) for r in rows]

    def create_session(self, dataset_id: int, name: str) -> int:
        with self._tx() as c:
            return int(
                c.execute("INSERT INTO sessions(dataset_id,name) VALUES(?,?)", (dataset_id, name)).lastrowid or 0
            )

    def rename_session(self, session_id: int, name: str) -> None:
        with self._tx() as c:
            c.execute("UPDATE sessions SET name=? WHERE id=?", (name, session_id))

    def assign_session(self, exposure_ids: Iterable[int], session_id: int | None) -> None:
        with self._tx() as c:
            c.executemany("UPDATE exposures SET session_id=? WHERE id=?", [(session_id, i) for i in exposure_ids])

    def delete_empty_sessions(self, dataset_id: int) -> None:
        with self._tx() as c:
            c.execute(
                "DELETE FROM sessions WHERE dataset_id=? AND id NOT IN"
                " (SELECT session_id FROM exposures WHERE session_id IS NOT NULL)",
                (dataset_id,),
            )

    # ---- exposures ---------------------------------------------------------------------------
    def add_exposures(self, dataset_id: int, exposures: Iterable[Exposure]) -> AddResult:
        out = AddResult()
        with self._tx() as c:
            for e in exposures:
                if not e.content_id:
                    raise JbvbsError(f"{e.name} has no content id; it cannot be traced.")
                body = {k: v for k, v in asdict(e).items() if k not in _EXPOSURE_COLUMNS}
                old = c.execute(
                    "SELECT id,path,body FROM exposures WHERE dataset_id=? AND content_id=?", (dataset_id, e.content_id)
                ).fetchone()
                if old is None:
                    c.execute(
                        "INSERT INTO exposures(dataset_id,session_id,path,content_id,jd,body) VALUES(?,?,?,?,?,?)",
                        (dataset_id, e.session_id, e.path, e.content_id, e.jd_utc_mid, _dump(body)),
                    )
                    out.added += 1
                elif old["path"] != e.path and not Path(old["path"]).exists():
                    # Same content, so sky coordinates worked out earlier still hold.
                    if not body.get("solution"):
                        body["solution"] = json.loads(old["body"]).get("solution")
                    if not body.get("calibration"):
                        body["calibration"] = json.loads(old["body"]).get("calibration")
                    c.execute(
                        "UPDATE exposures SET path=?,jd=?,body=? WHERE id=?",
                        (e.path, e.jd_utc_mid, _dump(body), old["id"]),
                    )
                    out.relinked += 1
                else:
                    out.duplicates += 1
            if out.added or out.relinked:
                self.log("exposures imported", f"{out.added} added, {out.duplicates} already present", dataset_id=dataset_id)
        return out

    @staticmethod
    def _exposure(r: sqlite3.Row) -> Exposure:
        e = Exposure(**_known(Exposure, json.loads(r["body"])))
        e.id, e.dataset_id, e.session_id = r["id"], r["dataset_id"], r["session_id"]
        e.path = r["path"]
        e.excluded, e.exclude_reason = bool(r["excluded"]), r["exclude_reason"]
        return e

    def exposures(
        self, dataset_id: int, session_id: int | None = None, include_excluded: bool = True, lights_only: bool = False
    ) -> list[Exposure]:
        sql, args = "SELECT * FROM exposures WHERE dataset_id=?", [dataset_id]
        if session_id is not None:
            sql, args = sql + " AND session_id=?", [*args, session_id]
        if not include_excluded:
            sql += " AND excluded=0"
        out = [self._exposure(r) for r in self._con.execute(sql + " ORDER BY jd IS NULL, jd, path", args)]
        return [e for e in out if e.is_light] if lights_only else out

    def exposure(self, exposure_id: int) -> Exposure | None:
        r = self._con.execute("SELECT * FROM exposures WHERE id=?", (exposure_id,)).fetchone()
        return self._exposure(r) if r else None

    def set_plate_solution(self, exposure_id: int, solution: dict[str, Any] | None) -> None:
        """Store (or with None remove) a solution made by this application. The original header is not touched."""
        with self._tx() as c:
            r = c.execute("SELECT * FROM exposures WHERE id=?", (exposure_id,)).fetchone()
            if r is None:
                raise JbvbsError("That exposure is no longer stored.")
            body = json.loads(r["body"])
            body["solution"] = solution
            c.execute("UPDATE exposures SET body=? WHERE id=?", (_dump(body), exposure_id))

    def set_calibration(self, dataset_id: int, recipes: dict[int, dict[str, Any] | None] | None) -> None:
        """Which prepared calibration frames each exposure uses. ``recipes`` None: none, for the whole dataset."""
        with self._tx() as c:
            if recipes is None:
                rows = c.execute(
                    "SELECT id FROM exposures WHERE dataset_id=? AND json_extract(body,'$.calibration') IS NOT NULL", (dataset_id,)
                )
                recipes = {r["id"]: None for r in rows.fetchall()}
            for i, recipe in recipes.items():
                value = None if recipe is None else _dump(recipe)
                c.execute(
                    "UPDATE exposures SET body=json_set(body,'$.calibration',json(?)) WHERE id=? AND dataset_id=?",
                    (value or "null", i, dataset_id),
                )
            used = sum(r is not None for r in recipes.values())
            text = f"used for {used} exposures" if used else "not used"
            self.log("calibration frames", text, dataset_id=dataset_id)

    def calibration_names(self) -> set[str]:
        """Prepared calibration frames in use, over all datasets."""
        rows = self._con.execute(
            "SELECT DISTINCT json_extract(body,'$.calibration.dark') d, json_extract(body,'$.calibration.flat') f FROM exposures"
        )
        return {n for r in rows for n in (r["d"], r["f"]) if n}

    def set_image_type(self, exposure_ids: Sequence[int], image_type: str) -> None:
        """For files that do not say themselves what kind of frame they are."""
        with self._tx() as c:
            c.executemany(
                "UPDATE exposures SET body=json_set(body,'$.image_type',?) WHERE id=?", [(image_type, i) for i in exposure_ids]
            )

    def known_files(self, dataset_id: int) -> dict[str, tuple[int, int]]:
        """{path: (size, mtime_ns)} so an import can skip files already indexed and unchanged."""
        rows = self._con.execute(
            "SELECT path, json_extract(body,'$.file_size') s, json_extract(body,'$.mtime_ns') m"
            " FROM exposures WHERE dataset_id=?",
            (dataset_id,),
        )
        return {r["path"]: (r["s"], r["m"]) for r in rows}

    def set_excluded(self, exposure_ids: Sequence[int], excluded: bool, reason: str | None = None) -> None:
        with self._tx() as c:
            c.executemany(
                "UPDATE exposures SET excluded=?, exclude_reason=? WHERE id=?",
                [(int(excluded), reason if excluded else None, i) for i in exposure_ids],
            )
            for i in exposure_ids:
                r = c.execute("SELECT dataset_id,path FROM exposures WHERE id=?", (i,)).fetchone()
                if r:
                    word = "exposure excluded" if excluded else "exposure restored"
                    self.log(word, f"{r['path']} {reason or ''}".strip(), dataset_id=r["dataset_id"])

    # ---- runs --------------------------------------------------------------------------------
    def start_run(
        self, dataset_id: int, engine: str, version: str, params: dict[str, Any], parent_id: int | None = None
    ) -> int:
        with self._tx() as c:
            cur = c.execute(
                "INSERT INTO runs(dataset_id,parent_id,engine,engine_version,status,started,body) VALUES(?,?,?,?,?,?,?)",
                (dataset_id, parent_id, engine, version, RunStatus.RUNNING, now(), _dump({"params": params})),
            )
            return int(cur.lastrowid or 0)

    def finish_run(
        self,
        run_id: int,
        status: str,
        *,
        summary: Sequence[Measurement] = (),
        notes: Sequence[str] = (),
        limitations: Sequence[str] = (),
        warnings: Sequence[str] = (),
        tables: dict[str, list[dict[str, Any]]] | None = None,
        error: str | None = None,
    ) -> None:
        with self._tx() as c:
            r = c.execute("SELECT * FROM runs WHERE id=?", (run_id,)).fetchone()
            if r is None:
                return
            body = json.loads(r["body"])
            body.update(
                summary=[asdict(m) for m in summary],
                notes=list(notes),
                limitations=list(limitations),
                warnings=list(warnings),
                tables=tables or {},
            )
            c.execute(
                "UPDATE runs SET status=?,finished=?,error=?,body=? WHERE id=?",
                (status, now(), error, _dump(body), run_id),
            )
            self.log(f"analysis {status}", f"{r['engine']} (run {run_id})", dataset_id=r["dataset_id"])

    def _run(self, r: sqlite3.Row) -> Run:
        body = _known(Run, json.loads(r["body"]))
        body["summary"] = [Measurement(**m) for m in body.get("summary", [])]
        base = {k: r[k] for k in ("id", "dataset_id", "engine", "engine_version", "status", "started", "finished", "error", "parent_id")}  # fmt: skip
        n = self._con.execute("SELECT COUNT(*) FROM run_candidates WHERE run_id=?", (r["id"],)).fetchone()[0]
        return Run(**{**body, **base, "n_candidates": n})

    def run(self, run_id: int) -> Run | None:
        r = self._con.execute("SELECT * FROM runs WHERE id=?", (run_id,)).fetchone()
        return self._run(r) if r else None

    def runs(self, dataset_id: int | None = None, parent_id: int | None = None, limit: int = 200) -> list[Run]:
        """Newest first."""
        where, args = ["1=1"], []
        if dataset_id is not None:
            where.append("dataset_id=?")
            args.append(dataset_id)
        if parent_id is not None:
            where.append("parent_id=?")
            args.append(parent_id)
        rows = self._con.execute(
            f"SELECT * FROM runs WHERE {' AND '.join(where)} ORDER BY id DESC LIMIT ?", [*args, limit]
        ).fetchall()
        return [self._run(r) for r in rows]

    def close_unfinished_runs(self, status: str, reason: str) -> int:
        """Give every run that is still marked as running its true end. Call only when no analysis can be running.

        What the run had already stored is kept.
        """
        with self._tx() as c:
            rows = c.execute(
                "SELECT id,dataset_id,engine FROM runs WHERE status=?", (RunStatus.RUNNING,)
            ).fetchall()
            for r in rows:
                c.execute("UPDATE runs SET status=?,finished=?,error=? WHERE id=?", (status, now(), reason, r["id"]))
                self.log(f"analysis {status}", f"{r['engine']} (run {r['id']}): {reason}", dataset_id=r["dataset_id"])
            return len(rows)

    # ---- candidates --------------------------------------------------------------------------
    def _next_uid(self, c: sqlite3.Connection, category: str) -> str:
        prefix = UID_PREFIX.get(category, "ANO")
        c.execute("INSERT INTO counters VALUES(?,1) ON CONFLICT(prefix) DO UPDATE SET n=n+1", (prefix,))
        return f"{prefix}-{c.execute('SELECT n FROM counters WHERE prefix=?', (prefix,)).fetchone()[0]:06d}"

    def save_candidates(self, dataset_id: int, run_id: int, engine: str, items: Sequence[Candidate]) -> list[int]:
        """Insert, or refresh the measurements of a finding already known from an earlier run.

        The user's review status is never overwritten by a re-run.
        """
        ids: dict[int, int] = {}
        with self._tx() as c:
            for category in dict.fromkeys(cand.category for cand in items):
                rows = c.execute(
                    "SELECT * FROM candidates WHERE dataset_id=? AND engine=? AND category=? ORDER BY id",
                    (dataset_id, engine, category),
                ).fetchall()
                keys = {r["dedupe_key"] for r in rows}
                places = [n for n, cand in enumerate(items) if cand.category == category]
                known = recognise([items[n] for n in places], [self._candidate(r) for r in rows])
                for place, n in enumerate(places):
                    old = rows[known[place]] if place in known else None
                    ids[n] = self._save_candidate(c, dataset_id, run_id, engine, items[n], old, keys)
        return [ids[n] for n in range(len(items))]

    def _save_candidate(
        self, c: sqlite3.Connection, dataset_id: int, run_id: int, engine: str, cand: Candidate, old: sqlite3.Row | None,
        keys: set[str],
    ) -> int:  # fmt: skip
        body = {k: v for k, v in asdict(cand).items() if k not in _CANDIDATE_COLUMNS}
        stamp = now()
        if old is not None:
            cid = int(old["id"])
            body["dedupe_key"] = old["dedupe_key"]  # as in the column: the name it was first given
            _keep_catalogue(json.loads(old["body"]), body)
            c.execute(
                "UPDATE candidates SET run_id=?,quality=?,updated=?,body=? WHERE id=?",
                (run_id, cand.quality, stamp, _dump(body), cid),
            )
            self.log("found again", f"run {run_id}", dataset_id=dataset_id, candidate_id=cid)
        else:
            # Keys round positions, and positions move with the reference frame, so another finding can hold this key.
            key, n = cand.dedupe_key, 1
            while key in keys:
                n += 1
                key = f"{cand.dedupe_key}#{n}"
            keys.add(key)
            body["dedupe_key"] = key
            uid = self._next_uid(c, cand.category)
            cur = c.execute(
                "INSERT INTO candidates(uid,dataset_id,run_id,engine,category,quality,dedupe_key,status,"
                "created,updated,body) VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                (uid, dataset_id, run_id, engine, cand.category, cand.quality, key, Status.NEW, stamp, stamp, _dump(body)),
            )
            cid = int(cur.lastrowid or 0)
            self.log("candidate recorded", f"{uid} {cand.title}", dataset_id=dataset_id, candidate_id=cid)
        c.execute("INSERT OR IGNORE INTO run_candidates VALUES(?,?)", (run_id, cid))
        return cid

    @staticmethod
    def _candidate(r: sqlite3.Row) -> Candidate:
        body = _known(Candidate, json.loads(r["body"]))
        body["measurements"] = [Measurement(**m) for m in body.get("measurements", [])]
        body["evidence"] = [Evidence(**m) for m in body.get("evidence", [])]
        body["sightings"] = [Sighting(**m) for m in body.get("sightings", [])]
        for k in _CANDIDATE_COLUMNS:
            body[k] = r[k]
        return Candidate(**body)

    def candidates(
        self,
        dataset_id: int | None = None,
        run_id: int | None = None,
        category: str | None = None,
        status: str | None = None,
        include_merged: bool = False,
    ) -> list[Candidate]:
        """Strongest evidence first; among themselves, cosmic-ray hits run from the most pixels to the fewest."""
        # Problems with the pictures themselves are no longer looked for. What older versions found stays stored, unseen.
        where, args = ["category<>?"], [Category.IMAGE_QUALITY]
        for col, val in (("dataset_id", dataset_id), ("category", category), ("status", status)):
            if val is not None:
                where.append(f"{col}=?")
                args.append(val)
        if run_id is not None:
            where.append(
                "id IN (SELECT candidate_id FROM run_candidates WHERE run_id=? OR run_id IN"
                " (SELECT id FROM runs WHERE parent_id=?))"
            )
            args += [run_id, run_id]
        if not include_merged:
            where.append("merged_into IS NULL")
        rows = self._con.execute(
            f"SELECT * FROM candidates WHERE {' AND '.join(where)}"
            " ORDER BY CASE quality WHEN 'high' THEN 0 WHEN 'medium' THEN 1 ELSE 2 END, id DESC",
            args,
        )
        # Within a rating, what a known galaxy or the combined image explains comes after what nothing explains.
        found = sorted((self._candidate(r) for r in rows), key=lambda c: (_RATINGS.get(str(c.quality), 2), PART_OF in c.extra))
        return largest_hits_first(found)

    def candidate(self, candidate_id: int) -> Candidate | None:
        r = self._con.execute("SELECT * FROM candidates WHERE id=?", (candidate_id,)).fetchone()
        return self._candidate(r) if r else None

    def set_status(self, candidate_id: int, status: str, reason: str | None = None) -> None:
        status = Status(status)
        reason = (reason or "").strip() or None
        if status is Status.DISMISSED and not reason:
            raise JbvbsError("Please record a reason before dismissing a candidate.")
        with self._tx() as c:
            c.execute(
                "UPDATE candidates SET status=?,status_reason=?,updated=? WHERE id=?",
                (status, reason, now(), candidate_id),
            )
            self._log_candidate(c, candidate_id, f"marked {status.replace('_', ' ')}", reason or "")

    def add_note(self, candidate_id: int, text: str) -> None:
        with self._tx() as c:
            self._log_candidate(c, candidate_id, "note", text.strip())

    def merge_candidate(self, duplicate_id: int, primary_id: int, why: str) -> None:
        with self._tx() as c:
            c.execute("UPDATE candidates SET merged_into=? WHERE id=?", (primary_id, duplicate_id))
            self._log_candidate(c, primary_id, "duplicate merged", why)
            self._log_candidate(c, duplicate_id, "merged into another candidate", why)

    def unmerge_candidate(self, candidate_id: int, why: str) -> None:
        with self._tx() as c:
            c.execute("UPDATE candidates SET merged_into=NULL WHERE id=?", (candidate_id,))
            self._log_candidate(c, candidate_id, "no longer merged", why)

    def update_candidate_body(self, cand: Candidate, action: str, detail: str = "") -> None:
        """Save added evidence (for example a catalogue cross-match) on an existing candidate."""
        if cand.id is None:
            raise JbvbsError("Candidate has not been saved yet.")
        body = {k: v for k, v in asdict(cand).items() if k not in _CANDIDATE_COLUMNS}
        with self._tx() as c:
            c.execute(
                "UPDATE candidates SET quality=?,updated=?,body=? WHERE id=?",
                (cand.quality, now(), _dump(body), cand.id),
            )
            self._log_candidate(c, cand.id, action, detail)

    # ---- history -----------------------------------------------------------------------------
    def _log_candidate(self, c: sqlite3.Connection, candidate_id: int, action: str, detail: str) -> None:
        r = c.execute("SELECT dataset_id FROM candidates WHERE id=?", (candidate_id,)).fetchone()
        self.log(action, detail, dataset_id=r["dataset_id"] if r else None, candidate_id=candidate_id)

    def log(
        self, action: str, detail: str = "", *, dataset_id: int | None = None, candidate_id: int | None = None
    ) -> None:
        self._con.execute(
            "INSERT INTO history(at,dataset_id,candidate_id,action,detail) VALUES(?,?,?,?,?)",
            (now(), dataset_id, candidate_id, action, detail),
        )

    def history(
        self, dataset_id: int | None = None, candidate_id: int | None = None, limit: int = 500
    ) -> list[HistoryEntry]:
        """Newest first."""
        where, args = ["1=1"], []
        for col, val in (("dataset_id", dataset_id), ("candidate_id", candidate_id)):
            if val is not None:
                where.append(f"{col}=?")
                args.append(val)
        rows = self._con.execute(
            f"SELECT * FROM history WHERE {' AND '.join(where)} ORDER BY id DESC LIMIT ?", [*args, limit]
        )
        return [HistoryEntry(r["id"], r["at"], r["dataset_id"], r["candidate_id"], r["action"], r["detail"]) for r in rows]

    # ---- light curves and photometry -----------------------------------------------------------
    def save_lightcurves(self, dataset_id: int, run_id: int, items: Sequence[LightCurve]) -> None:
        with self._tx() as c:
            for lc in items:
                body = {k: v for k, v in asdict(lc).items() if k not in ("id", "run_id", "dataset_id")}
                c.execute(
                    "INSERT OR REPLACE INTO lightcurves(dataset_id,run_id,key,label,body) VALUES(?,?,?,?,?)",
                    (dataset_id, run_id, lc.key, lc.label, _dump(body)),
                )

    @staticmethod
    def _lightcurve(r: sqlite3.Row) -> LightCurve:
        lc = LightCurve(**_known(LightCurve, json.loads(r["body"])))
        lc.id, lc.run_id, lc.dataset_id = r["id"], r["run_id"], r["dataset_id"]
        return lc

    def lightcurves(self, dataset_id: int, run_id: int | None = None) -> list[LightCurve]:
        sql, args = "SELECT * FROM lightcurves WHERE dataset_id=?", [dataset_id]
        if run_id is not None:
            sql, args = sql + " AND run_id=?", [*args, run_id]
        return [self._lightcurve(r) for r in self._con.execute(sql + " ORDER BY id DESC", args)]

    def lightcurve_for(self, cand: Candidate) -> LightCurve | None:
        if cand.lightcurve_key is None or cand.run_id is None:
            return None
        r = self._con.execute(
            "SELECT * FROM lightcurves WHERE run_id=? AND key=?", (cand.run_id, cand.lightcurve_key)
        ).fetchone()
        return self._lightcurve(r) if r else None

    def register_photometry(self, dataset_id: int, group_key: str, params_key: str, path: Path) -> None:
        with self._tx() as c:
            c.execute(
                "INSERT OR REPLACE INTO photometry(dataset_id,group_key,params_key,path,created) VALUES(?,?,?,?,?)",
                (dataset_id, group_key, params_key, str(path), now()),
            )

    def photometry_sets(self, dataset_id: int) -> list[tuple[str, Path]]:
        """Newest existing (group_key, npz path) per group."""
        rows = self._con.execute(
            "SELECT group_key,path FROM photometry WHERE dataset_id=? ORDER BY id DESC", (dataset_id,)
        )
        out: dict[str, Path] = {}
        for r in rows:
            p = Path(r["path"])
            if r["group_key"] not in out and p.exists():
                out[r["group_key"]] = p
        return list(out.items())

    def forget_private(self) -> None:
        """Take the observing place and the observer's name out of every stored exposure, and empty the saved catalogue answers."""
        from .privacy import SITE_KEY, clean

        def tidy(body: dict[str, Any]) -> dict[str, Any]:
            header = {k: v for k, v in (body.get("header") or {}).items() if not SITE_KEY.fullmatch(k) and k not in ("OBSERVER", "AUTHOR")}
            gone = {"site_lat_deg": None, "site_lon_deg": None, "site_elev_m": None}
            return {**body, **gone, "header": header, "issues": [clean(i) for i in body.get("issues") or []]}

        self._con.execute("PRAGMA secure_delete=ON")  # overwrite, not only mark as free
        with self._tx() as c:
            for r in c.execute("SELECT id, body FROM exposures").fetchall():
                c.execute("UPDATE exposures SET body=? WHERE id=?", (_dump(tidy(json.loads(r["body"]))), r["id"]))
            c.execute("DELETE FROM catalogue_cache")
        self.shrink()

    # ---- catalogue cache -----------------------------------------------------------------------
    def cache_get(self, service: str, key: str, max_age_days: float | None = None) -> tuple[str, Any] | None:
        """(fetched timestamp, payload) or None when missing or older than max_age_days."""
        r = self._con.execute(
            "SELECT fetched,body FROM catalogue_cache WHERE service=? AND key=?", (service, key)
        ).fetchone()
        if r is None:
            return None
        if max_age_days is not None:
            age = datetime.now(UTC) - datetime.fromisoformat(r["fetched"].replace("Z", "+00:00"))
            if age.total_seconds() > max_age_days * 86400:
                return None
        return r["fetched"], json.loads(r["body"])

    def cache_put(self, service: str, key: str, payload: Any) -> None:
        with self._tx() as c:
            c.execute("INSERT OR REPLACE INTO catalogue_cache VALUES(?,?,?,?)", (service, key, now(), _dump(payload)))
