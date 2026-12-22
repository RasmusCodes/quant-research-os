"""Keep one central registry in step with the repositories connected to it.

A connections file (TOML on Python 3.11+, or JSON) lists each repository, the adapter that reads it
and the adapter's options (see ``qros.adapters.generic``)::

    registry = "registry"          # relative to this file
    dashboard = "dashboard"        # where `qros sync --dashboard` exports (optional)

    [[connection]]
    name = "market-weather-forecast"
    adapter = "terminal-sdk"
    root = "../market-weather-forecast"
    [connection.options]
    key_sub = [['[-+]?\\d+\\.\\d+%?', '#']]    # names quote their result: mask the numbers

``qros sync`` only reads the repositories. For every record an adapter finds:

* new - ingested as an experiment;
* unchanged (same content hash) - left alone;
* changed - the new version is ingested and the previous experiment *superseded*: kept, frozen as it
  was, out of the trial count. When the specification changed too, the replaced configuration still
  counts as one trial declared outside qros;
* gone from the source - kept and still counted (a trial does not disappear because a file was
  deleted), and marked missing in the sync ledger;
* failing - recorded with its error and retried when its content changes (or with ``retry_failed``).

Families that gained or lost members are re-validated at the end, so every member's multiple-testing
adjustment reflects the family as it stands. Each pass is written to the ``sync_runs`` table and the
audit log.

A connection whose input files are unchanged is not read again. Adapters list those files without
opening them (:meth:`~qros.adapters.base.ProjectAdapter.inputs`); after a pass with no failures, their
sizes and modification times are stored with the connection's options and a fingerprint of this qros
version. The next sync compares only those, so a repository that wrote nothing new costs a directory
listing instead of a full read. A file changed within a few seconds of a pass is not trusted to its
timestamp (it could change again within the same tick), and ``full`` re-reads everything.
"""

from __future__ import annotations

import dataclasses
import functools
import hashlib
import json
import os
import platform
import time
from importlib import metadata
from pathlib import Path
from typing import Any, Callable, Iterable

import numpy as np
import pandas as pd

from qros.adapters.manifest import ingest_manifest, read_returns, record_prior_touches, validate_manifest
from qros.adapters.projects import get_adapter
from qros.registry import db
from qros.util.hashing import canonical_json, fingerprint_frame, sha256_file, sha256_json

CONTENT_HASH_VERSION = 1
INPUTS_VERSION = 1
# A file modified this recently may be modified again without its timestamp changing (file times have
# a coarse tick on some systems): its connection is read in full and its signature not stored.
RACY_SECONDS = 3.0
_INPUTS_KEY = "sync.inputs/"
_VOLATILE = ("started_at", "finished_at", "environment", "artifacts", "code")
# The name is descriptive (some sources quote results in it); the key is the record's identity.
_VOLATILE_EXPERIMENT = ("name", "notes", "tags", "hypothesis", "key")


@dataclasses.dataclass
class Connection:
    name: str
    adapter: str
    root: Path
    project: str
    options: dict[str, Any]
    enabled: bool = True


@dataclasses.dataclass
class SyncConfig:
    path: Path | None
    registry: Path
    dashboard: Path | None
    connections: list[Connection]
    title: str | None = None

    def select(self, only: list[str] | None = None) -> list[Connection]:
        if not only:
            return [c for c in self.connections if c.enabled]
        names = {c.name for c in self.connections}
        unknown = [n for n in only if n not in names]
        if unknown:
            raise KeyError(f"unknown connection(s) {unknown}; known: {sorted(names)}")
        return [c for c in self.connections if c.name in only]


def load_config(path: str | Path) -> SyncConfig:
    p = Path(path)
    text = p.read_text(encoding="utf-8")
    if p.suffix.lower() == ".json":
        raw = json.loads(text)
    else:
        try:
            import tomllib
        except ModuleNotFoundError:  # pragma: no cover - Python 3.10 reads TOML with tomli (a dependency there)
            try:
                import tomli as tomllib
            except ModuleNotFoundError:
                raise ValueError("TOML connection files need Python 3.11+ or the tomli package; "
                                 "or write the file as JSON") from None
        raw = tomllib.loads(text)
    base = p.parent.resolve()
    conns, seen = [], set()
    for c in raw.get("connection") or raw.get("connections") or []:
        name = str(c.get("name") or "")
        if not name or name in seen:
            raise ValueError(f"every connection needs a unique name (problem: {name!r})")
        seen.add(name)
        if not c.get("adapter") or not c.get("root"):
            raise ValueError(f"connection {name!r} needs an adapter and a root")
        conns.append(Connection(name=name, adapter=str(c["adapter"]), root=(base / c["root"]).resolve(),
                                project=str(c.get("project") or name), options=dict(c.get("options") or {}),
                                enabled=bool(c.get("enabled", True))))
    dash = raw.get("dashboard")
    return SyncConfig(path=p.resolve(), registry=(base / raw.get("registry", "registry")).resolve(),
                      dashboard=(base / dash).resolve() if dash else None, connections=conns,
                      title=raw.get("title"))


# ----------------------------------------------------------------------------- content hashing

_FILE_CACHE: dict[tuple[str, int, int], str] = {}


def _file_digest(path: Path) -> str | None:
    if not path.is_file():
        return None
    st = path.stat()
    key = (str(path.resolve()), st.st_size, st.st_mtime_ns)
    if key not in _FILE_CACHE:
        _FILE_CACHE[key] = sha256_file(path)
    return _FILE_CACHE[key]


def content_hash(manifest: dict[str, Any], frames: dict[str, pd.DataFrame] | None = None,
                 base: Path | None = None) -> str:
    """What the source reports for a record: its specification and results, not when it was run.

    Timestamps, the environment, the name, notes, tags and the hypothesis text are left out (they change
    without the result changing); return series count by content, files by their hash.
    """
    m = {k: v for k, v in manifest.items() if k not in _VOLATILE}
    exp = dict(m.get("experiment") or {})
    hyp = exp.get("hypothesis")
    exp = {k: v for k, v in exp.items() if k not in _VOLATILE_EXPERIMENT}
    if isinstance(hyp, dict):
        exp["hypothesis"] = hyp.get("id") or hyp.get("title")
    m["experiment"] = exp
    if isinstance(m.get("holdout"), dict):
        m["holdout"] = {k: v for k, v in m["holdout"].items() if k != "prior_touches"}
    results = dict(m.get("results") or {})
    ret = results.get("returns")
    if isinstance(ret, dict):
        ret = dict(ret)
        if ret.get("frame"):
            ret["frame"] = fingerprint_frame((frames or {})[ret["frame"]])
        elif ret.get("path") and not ret.get("sha256") and base is not None:
            ret["sha256"] = _file_digest(Path(base) / ret["path"])
        results["returns"] = ret
    m["results"] = results
    data = []
    for d in m.get("data") or []:
        d = dict(d)
        if d.get("path") and not d.get("sha256") and base is not None:
            d["sha256"] = _file_digest(Path(base) / d["path"])
        data.append(d)
    if data:
        m["data"] = data
    return sha256_json({"v": CONTENT_HASH_VERSION, "manifest": m})


# ----------------------------------------------------------------------------- unchanged inputs


@functools.lru_cache(maxsize=1)
def code_fingerprint() -> str:
    """This qros's adapters, content hash and sync code, and the library versions that parse the files:
    a stored input signature is only trusted by the same code."""
    from qros import adapters
    from qros._version import __version__
    from qros.util import hashing

    h = hashlib.sha256()
    files = sorted(Path(adapters.__file__).parent.glob("*.py")) + [Path(__file__), Path(hashing.__file__)]
    for f in files:
        h.update(f.name.encode() + b"\0" + f.read_bytes() + b"\0")
    versions = {"qros": __version__, "python": platform.python_version(), "numpy": np.__version__,
                "pandas": pd.__version__}
    for dist in ("pyarrow",):
        try:
            versions[dist] = metadata.version(dist)
        except metadata.PackageNotFoundError:
            versions[dist] = None
    h.update(canonical_json(versions).encode())
    return h.hexdigest()


def input_signature(conn: Connection, files: Iterable[Path | str], now: float | None = None) -> dict[str, Any]:
    """Size and modification time of each input file (``os.stat``, nothing is opened), with the
    connection's settings and :func:`code_fingerprint`. ``stable`` is False when a file changed less than
    :data:`RACY_SECONDS` ago (or carries a time in the future)."""
    cutoff = int(((time.time() if now is None else now) - RACY_SECONDS) * 1e9)
    root = os.path.abspath(conn.root)
    paths = sorted({os.path.abspath(os.path.join(root, f)) for f in files})
    rows, stable = [], True
    for p in paths:
        try:
            st = os.stat(p)
            size, mtime = int(st.st_size), int(st.st_mtime_ns)
            stable = stable and mtime < cutoff
        except OSError:
            size = mtime = None
        rows.append([os.path.relpath(p, root).replace(os.sep, "/"), size, mtime])
    settings = json.loads(json.dumps(conn.options, default=str))
    digest = sha256_json({"v": INPUTS_VERSION, "code": code_fingerprint(), "adapter": conn.adapter,
                          "project": conn.project, "root": root.replace(os.sep, "/"), "options": settings,
                          "files": rows})
    return {"signature": digest, "files": len(rows), "stable": stable}


def stored_inputs(reg: Any, connection: str) -> dict[str, Any] | None:
    raw = db.get_meta(reg.conn, _INPUTS_KEY + connection)
    return json.loads(raw) if raw else None


def _store_inputs(reg: Any, connection: str, value: dict[str, Any] | None) -> None:
    with db.transaction(reg.conn):
        if value is None:
            reg.conn.execute("DELETE FROM meta WHERE key = ?", (_INPUTS_KEY + connection,))
        else:
            db.set_meta(reg.conn, _INPUTS_KEY + connection, canonical_json(value))


def _connection_inputs(adapter: Any, conn: Connection) -> dict[str, Any] | None:
    """The connection's input signature, or None when its adapter cannot list its inputs."""
    try:
        files = adapter.inputs(conn.root, project=conn.project, **conn.options)
    except Exception:  # the full read reports whatever is wrong
        return None
    return None if files is None else input_signature(conn, files)


# ----------------------------------------------------------------------------- results


@dataclasses.dataclass
class ConnectionResult:
    connection: str
    adapter: str
    project: str
    discovered: int = 0
    added: int = 0
    changed: int = 0
    unchanged: int = 0
    missing: int = 0
    failed: int = 0
    error: str | None = None
    warnings: list[str] = dataclasses.field(default_factory=list)
    failures: list[tuple[str, str]] = dataclasses.field(default_factory=list)
    families: set[str] = dataclasses.field(default_factory=set)
    seconds: float = 0.0
    inputs_unchanged: bool = False   # not re-read: its input files are as they were at the last clean pass

    def to_dict(self) -> dict[str, Any]:
        out = dataclasses.asdict(self)
        out["families"] = sorted(self.families)
        return out


@dataclasses.dataclass
class SyncResult:
    connections: list[ConnectionResult]
    revalidated_families: int = 0
    revalidated_experiments: int = 0
    dry_run: bool = False
    seconds: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {"connections": [c.to_dict() for c in self.connections], "dry_run": self.dry_run,
                "revalidated_families": self.revalidated_families,
                "revalidated_experiments": self.revalidated_experiments, "seconds": self.seconds}


# ----------------------------------------------------------------------------- the sync


def _linked_status(reg: Any, row: dict[str, Any] | None) -> str | None:
    """Status of the experiment a source record points at (None when it has none)."""
    eid = row.get("experiment_id") if row else None
    if not eid:
        return None
    try:
        return reg.get_experiment(eid).status
    except Exception:
        return None


def _rows(reg: Any, connection: str) -> dict[str, dict[str, Any]]:
    return {r["run_key"]: dict(r) for r in reg.conn.execute(
        "SELECT * FROM sync_sources WHERE connection = ?", (connection,)).fetchall()}


def _upsert(reg: Any, conn: Connection, key: str, *, digest: str, experiment_id: str | None, status: str,
            now: str, changed: bool, error: str | None = None, new_version: bool = False) -> None:
    source_key = f"{conn.name}::{key}"
    with db.transaction(reg.conn):
        row = reg.conn.execute("SELECT versions FROM sync_sources WHERE source_key = ?", (source_key,)).fetchone()
        if row is None:
            reg.conn.execute(
                "INSERT INTO sync_sources(source_key, connection, project, adapter, run_key, content_hash,"
                " experiment_id, status, first_seen, last_seen, last_changed, versions, error)"
                " VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (source_key, conn.name, conn.project, conn.adapter, key, digest, experiment_id, status, now, now, now,
                 1, error))
        else:
            reg.conn.execute(
                "UPDATE sync_sources SET content_hash = ?, experiment_id = COALESCE(?, experiment_id), status = ?,"
                " last_seen = ?, last_changed = CASE WHEN ? THEN ? ELSE last_changed END,"
                " versions = versions + ?, error = ?, project = ?, adapter = ? WHERE source_key = ?",
                (digest, experiment_id, status, now, int(changed), now, int(new_version), error, conn.project,
                 conn.adapter, source_key))


def dry_run_problems(manifest: dict[str, Any], base: Any, frames: dict[str, Any] | None) -> list[str]:
    """What would stop a record from being ingested, checked without writing anything: the manifest's
    structure, its return series (read and hash-checked) and the data files it names."""
    problems = validate_manifest(manifest)
    if problems:
        return problems
    ret = (manifest.get("results") or {}).get("returns")
    if isinstance(ret, dict):
        try:
            read_returns(ret, Path(base), frames)
        except Exception as exc:
            problems.append(f"{type(exc).__name__}: {exc}")
    for d in manifest.get("data") or []:
        if isinstance(d, dict) and d.get("path") and not (Path(base) / d["path"]).exists():
            problems.append(f"data file {d['path']} not found")
    return problems


def _not_reread(reg: Any, conn: Connection, res: ConnectionResult, existing: dict[str, dict[str, Any]],
                stored: dict[str, Any], *, dry_run: bool) -> ConnectionResult:
    """Report a connection whose inputs are unchanged: its records stand as the last pass left them."""
    res.inputs_unchanged = True
    res.unchanged = res.discovered = sum(1 for r in existing.values() if r["status"] == "current")
    res.missing = sum(1 for r in existing.values() if r["status"] == "missing")
    res.warnings.extend(stored.get("warnings") or [])
    if not dry_run:
        with db.transaction(reg.conn):
            reg.conn.execute("UPDATE sync_sources SET last_seen = ? WHERE connection = ? AND status = 'current'",
                             (reg.now(), conn.name))
    return res


def sync_connection(reg: Any, conn: Connection, *, dry_run: bool = False, retry_failed: bool = False,
                    full: bool = False, log: Callable[[str], None] | None = None) -> ConnectionResult:
    """Bring one connection's records into the registry (no re-validation; see :func:`run_sync`).

    Unless ``full`` (or ``retry_failed``), a connection whose input files are unchanged since its last
    pass without failures is not read again (see the module notes)."""
    t0 = time.perf_counter()
    res = ConnectionResult(conn.name, conn.adapter, conn.project)
    started = reg.now()
    inputs = None
    try:
        adapter = get_adapter(conn.adapter)
        if not conn.root.is_dir():
            raise FileNotFoundError(f"root folder {conn.root} not found")
        inputs = _connection_inputs(adapter, conn)
        stored = stored_inputs(reg, conn.name) if inputs and not (full or retry_failed) else None
        if stored and stored.get("signature") == inputs["signature"]:
            existing = _rows(reg, conn.name)
            if not any(r["status"] == "failed" for r in existing.values()):
                _not_reread(reg, conn, res, existing, stored, dry_run=dry_run)
                res.seconds = time.perf_counter() - t0
                if not dry_run:
                    _log_run(reg, conn, res, started)
                if log:
                    log(_line(res))
                return res
        records = list(adapter.discover(conn.root, project=conn.project, **conn.options))
    except Exception as exc:
        res.error = f"{type(exc).__name__}: {exc}"
        res.seconds = time.perf_counter() - t0
        if not dry_run:
            _store_inputs(reg, conn.name, None)
            _log_run(reg, conn, res, started)
        if log:
            log(_line(res))
        return res

    res.discovered = len(records)
    for key, reason in getattr(adapter, "skipped", []):
        res.warnings.append(f"skipped {key!r}: {reason}")
    res.warnings.extend(getattr(adapter, "notices", []))
    existing = _rows(reg, conn.name)
    seen: set[str] = set()
    holdouts: dict[str, list[dict[str, Any]]] = {}
    for manifest, base, frames in records:
        exp_spec = manifest.get("experiment") or {}
        key = str(exp_spec.get("key") or exp_spec.get("name") or "").strip()
        if not key:
            res.failed += 1
            res.failures.append(("(no key)", "the record has neither experiment.key nor experiment.name"))
            continue
        if key in seen:
            n = 2
            while f"{key}#{n}" in seen:
                n += 1
            res.warnings.append(f"duplicate key {key!r}: recorded as {key}#{n}; give the connection a key template "
                                "that tells these records apart")
            key = f"{key}#{n}"
        seen.add(key)
        ho = manifest.get("holdout")
        if isinstance(ho, dict) and ho.get("name") and ho.get("prior_touches"):
            holdouts.setdefault(ho["name"], ho["prior_touches"])
        try:
            digest = content_hash(manifest, frames, base)
        except Exception as exc:
            res.failed += 1
            res.failures.append((key, f"{type(exc).__name__}: {exc}"))
            continue
        row = existing.get(key)
        now = reg.now()
        if row is not None and row["content_hash"] == digest:
            if row["status"] == "failed" and not retry_failed:
                res.failed += 1
                res.failures.append((key, f"still failing (unchanged since): {row['error']}"))
                continue
            if row["status"] != "failed":
                res.unchanged += 1
                if not dry_run:
                    _upsert(reg, conn, key, digest=digest, experiment_id=None, status="current", now=now,
                            changed=False, error=None)
                continue
        if dry_run:
            problems = dry_run_problems(manifest, base, frames)
            if problems:
                res.failed += 1
                res.failures.append((key, "would fail: " + "; ".join(problems)))
            elif _linked_status(reg, row) == "completed":
                res.changed += 1
            else:
                res.added += 1
            continue
        try:
            new = ingest_manifest(reg, manifest, base_dir=base, frames=frames, validate=False)
        except Exception as exc:
            failed_id = getattr(exc, "experiment_id", None)
            message = f"{type(exc).__name__}: {exc}" + (f" (failed record {failed_id})" if failed_id else "")
            res.failed += 1
            res.failures.append((key, message))
            # A record with no successful version links its latest failed attempt (an earlier failed attempt
            # is retired), so the first success supersedes it. One that succeeded before keeps that version
            # current until a new one is ingested.
            link = None
            linked = row.get("experiment_id") if row else None
            if failed_id and linked != failed_id:
                prior = reg.get_experiment(linked) if linked else None
                if prior is None or prior.status == "failed":
                    link = failed_id
                    if prior is not None:
                        reg.supersede_experiment(linked, failed_id, f"the source's record was attempted again "
                                                                    f"({conn.name}: {key})")
            _upsert(reg, conn, key, digest=digest, experiment_id=link, status="failed", now=now, changed=True,
                    error=message[-2000:])
            continue
        res.families.add(new.family)
        previous = row.get("experiment_id") if row else None
        was_completed = False
        if previous and previous != new.id:
            old = reg.get_experiment(previous)
            was_completed = old.status == "completed"
            if old.status in ("completed", "failed"):
                reg.supersede_experiment(previous, new.id, f"the source's result changed ({conn.name}: {key})"
                                         if was_completed else f"the source's record was ingested ({conn.name}: "
                                                               f"{key})")
                res.families.add(old.family)
                if was_completed and old.spec_hash != new.spec_hash:
                    reg.declare_external_trials(old.family, 1, f"{conn.name}: {key} was replaced by a different "
                                                               f"configuration ({previous} -> {new.id})")
        if was_completed:
            res.changed += 1
        else:  # the first successful version (possibly after failed attempts)
            res.added += 1
        _upsert(reg, conn, key, digest=digest, experiment_id=new.id, status="current", now=now, changed=True,
                error=None, new_version=was_completed)

    for key, row in existing.items():
        if key in seen:
            continue
        res.missing += 1
        if not dry_run and row["status"] != "missing":
            with db.transaction(reg.conn):
                reg.conn.execute("UPDATE sync_sources SET status = 'missing' WHERE source_key = ?",
                                 (row["source_key"],))
    if not dry_run:
        for name, priors in holdouts.items():
            try:
                hoid = reg.get_holdout(name).id
            except Exception:
                continue
            record_prior_touches(reg, hoid, priors, conn.project)
        # Remember the inputs this pass read (taken before reading, so a file written meanwhile shows as
        # a change next time) - only after a clean pass, and only when no file is too fresh to trust.
        clean = inputs is not None and inputs["stable"] and res.failed == 0
        _store_inputs(reg, conn.name, {"signature": inputs["signature"], "files": inputs["files"],
                                       "records": res.discovered, "warnings": res.warnings,
                                       "recorded_at": reg.now()} if clean else None)
    res.seconds = time.perf_counter() - t0
    if not dry_run:
        _log_run(reg, conn, res, started)
    if log:
        log(_line(res))
    return res


def _log_run(reg: Any, conn: Connection, res: ConnectionResult, started: str) -> None:
    with db.transaction(reg.conn):
        now = reg.now()
        reg.conn.execute(
            "INSERT INTO sync_runs(connection, project, adapter, root, started_at, finished_at, discovered, added,"
            " changed, unchanged, missing, failed, error) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (conn.name, conn.project, conn.adapter, str(conn.root), started, now, res.discovered, res.added,
             res.changed, res.unchanged, res.missing, res.failed, res.error))
        payload = {"adapter": conn.adapter, "project": conn.project, "discovered": res.discovered,
                   "added": res.added, "changed": res.changed, "unchanged": res.unchanged, "missing": res.missing,
                   "failed": res.failed, "error": res.error}
        if res.inputs_unchanged:
            payload["inputs_unchanged"] = True
        reg._event("sync.connection", "connection", conn.name, payload, at=now)


def run_sync(reg: Any, connections: list[Connection], *, dry_run: bool = False, retry_failed: bool = False,
             full: bool = False, validate: bool = True, log: Callable[[str], None] | None = None) -> SyncResult:
    """Sync every connection, then re-validate the families whose membership changed. ``full`` re-reads
    connections whose input files are unchanged."""
    from qros.evaluate import revalidate_family
    t0 = time.perf_counter()
    results = [sync_connection(reg, c, dry_run=dry_run, retry_failed=retry_failed, full=full, log=log)
               for c in connections]
    out = SyncResult(results, dry_run=dry_run)
    if validate and not dry_run:
        families = sorted({f for r in results for f in r.families})
        for i, family in enumerate(families, start=1):
            verdicts = revalidate_family(reg, family)
            out.revalidated_families += 1
            out.revalidated_experiments += len(verdicts)
            if log and len(families) > 5 and (i % 10 == 0 or i == len(families)):
                log(f"  re-validated {i}/{len(families)} families")
    out.seconds = time.perf_counter() - t0
    return out


def _line(res: ConnectionResult) -> str:
    if res.error:
        return f"{res.connection}: ERROR {res.error}"
    if res.inputs_unchanged:
        return (f"{res.connection}: input files unchanged, not re-read; {res.unchanged} unchanged, "
                f"{res.missing} missing ({res.seconds:.1f} s)")
    return (f"{res.connection}: {res.discovered} found, {res.added} new, {res.changed} changed, "
            f"{res.unchanged} unchanged, {res.missing} missing, {res.failed} failed ({res.seconds:.1f} s)")


# ----------------------------------------------------------------------------- status


def sync_status(reg: Any) -> list[dict[str, Any]]:
    """One row per connection: its records by status and its last sync pass."""
    rows = reg.conn.execute(
        "SELECT connection, MAX(project) AS project, MAX(adapter) AS adapter, COUNT(*) AS records,"
        " SUM(status = 'current') AS current, SUM(status = 'missing') AS missing,"
        " SUM(status = 'failed') AS failed, SUM(versions - 1) AS superseded"
        " FROM sync_sources GROUP BY connection ORDER BY connection").fetchall()
    last = {r["connection"]: dict(r) for r in reg.conn.execute(
        "SELECT * FROM sync_runs WHERE id IN (SELECT MAX(id) FROM sync_runs GROUP BY connection)").fetchall()}
    out = []
    for r in rows:
        item = dict(r)
        run = last.get(r["connection"]) or {}
        item["last_sync"] = run.get("finished_at")
        item["last_error"] = run.get("error")
        out.append(item)
    for name, run in last.items():
        if name not in {o["connection"] for o in out}:
            out.append({"connection": name, "project": run.get("project"), "adapter": run.get("adapter"),
                        "records": 0, "current": 0, "missing": 0, "failed": 0, "superseded": 0,
                        "last_sync": run.get("finished_at"), "last_error": run.get("error")})
    return sorted(out, key=lambda o: o["connection"])


def source_records(reg: Any, connection: str | None = None) -> list[dict[str, Any]]:
    sql = "SELECT * FROM sync_sources"
    args: tuple = ()
    if connection:
        sql += " WHERE connection = ?"
        args = (connection,)
    return [dict(r) for r in reg.conn.execute(sql + " ORDER BY source_key", args).fetchall()]
