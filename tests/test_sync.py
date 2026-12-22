"""Connected repositories: generic adapters, claimed pre-registration, the sync ledger, upgrading a v1
registry, skipping connections whose input files are unchanged."""

import hashlib
import json
import os
import shutil
import sqlite3
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from qros.adapters import ingest_manifest
from qros.adapters.evidence import git_toplevel, hypothesis_claim
from qros.adapters.generic import MetricsTableAdapter, parse_window
from qros.adapters.projects import get_adapter
from qros.cli.main import main
from qros.hygiene.rules import preregistration_status
from qros.registry import db
from qros.registry.core import Registry
from qros.sync import Connection, content_hash, load_config, run_sync, stored_inputs, sync_status
from qros.validation.report import VERDICTS

FIXTURES = Path(__file__).parent / "fixtures"
needs_git = pytest.mark.skipif(shutil.which("git") is None, reason="git not installed")


def git(repo, *args, when="2026-01-01T12:00:00+00:00"):
    env = {**os.environ, "GIT_AUTHOR_DATE": when, "GIT_COMMITTER_DATE": when}
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid", "-c", "commit.gpgsign=false",
                    *args], cwd=repo, check=True, capture_output=True, env=env)


def connection(conn_name, adapter, root, **options):
    return Connection(name=conn_name, adapter=adapter, root=Path(root), project=conn_name, options=options)


def write_sdk(root, entries):
    (root / "results").mkdir(parents=True, exist_ok=True)
    (root / "results" / "terminal_experiments.json").write_text(json.dumps(entries), encoding="utf-8")


def sdk_entry(name, p, hyp="H1", period="2015-2026", logged="2025-12-01T10:00:00"):
    return {"name": name, "metrics": {"p_value": p, "n_obs": 500}, "logged": logged, "oos": True, "period": period,
            "hypothesis": hyp, "verdict": "supported" if p < 0.05 else "not supported"}


@pytest.mark.parametrize("text,window", [
    ("2015-2026", ("2015-01-01", "2026-12-31")),
    ("fiscal years 2005-2023", ("2005-01-01", "2023-12-31")),
    ("2019-01-02 to 2024-12-31", ("2019-01-02", "2024-12-31")),
    ("2019-2025 test (pre-registered, validation 2015-2018)", ("2019-01-01", "2025-12-31")),
    ("1936-1999 + 2015-2026", None),
    ("2024", ("2024-01-01", "2024-12-31")),
    ("all", None),
])
def test_parse_window(text, window):
    assert parse_window(text) == window


def test_v1_registry_upgrades_in_place(tmp_path):
    folder = tmp_path / "old"
    folder.mkdir()
    con = sqlite3.connect(folder / "registry.db")
    con.executescript((FIXTURES / "schema_v1.sql").read_text(encoding="utf-8"))
    con.execute("PRAGMA user_version = 1")
    con.commit()
    con.close()
    with Registry.open(folder) as reg:
        cols = {r[1] for r in reg.conn.execute("PRAGMA table_info(hypotheses)")}
        tables = {r[0] for r in reg.conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
        assert {"claimed_registered_at", "claim_json"} <= cols
        assert {"sync_sources", "sync_runs"} <= tables
        assert reg.conn.execute("PRAGMA user_version").fetchone()[0] == db.SCHEMA_VERSION == 3
        # An upgraded registry has the same tables, indexes and triggers as a new one.
        objects = "SELECT type, name FROM sqlite_master WHERE name NOT LIKE 'sqlite_%' ORDER BY 1, 2"
        with Registry.init(tmp_path / "new") as fresh:
            assert reg.conn.execute(objects).fetchall() == fresh.conn.execute(objects).fetchall()
        plan = reg.conn.execute("EXPLAIN QUERY PLAN SELECT * FROM events WHERE entity_id = ? ORDER BY seq", ("x",))
        assert any("ix_events_entity" in row[-1] for row in plan)
        hid = reg.add_hypothesis("t", "a statement long enough").id
        reg.record_preregistration_claim(hid, "2025-01-01T00:00:00Z", {"source": "test"})
    with Registry.open(folder) as reg:  # opening again changes nothing
        assert reg.get_hypothesis(hid).claimed_registered_at == "2025-01-01T00:00:00Z"
        assert reg.verify(deep=False)["ok"]


def test_content_hash_ignores_run_times_and_notes():
    m = {"schema": "qros.run-manifest/1", "experiment": {"name": "x", "notes": "a"},
         "results": {"metrics": {"s": 1.0}}, "started_at": "2026-01-01T00:00:00Z"}
    m2 = json.loads(json.dumps(m))
    m2["started_at"], m2["experiment"]["notes"] = "2026-02-01T00:00:00Z", "b"
    assert content_hash(m) == content_hash(m2)
    m2["results"]["metrics"]["s"] = 2.0
    assert content_hash(m) != content_hash(m2)


def test_claim_must_precede_the_run(reg):
    def run(name, started):
        return ingest_manifest(reg, {
            "schema": "qros.run-manifest/1", "project": "p", "started_at": started,
            "experiment": {"name": name, "family": "p/H1", "hypothesis": {
                "title": "p H1", "statement": "Signal X predicts returns.",
                "registered_at_claimed": "2025-06-01T00:00:00Z", "evidence": {"source": "test"}}},
            "results": {"metrics": {"p_value": 0.01}}})
    after, same = run("after", "2025-06-02T00:00:00Z"), run("same time", "2025-06-01T00:00:00Z")
    assert preregistration_status(reg, after)[0] == "claimed"
    assert preregistration_status(reg, same)[0] == "not"   # committed together: no evidence of order
    gates = {g["key"]: g for g in reg.latest_validation(after.id)["scorecard"]}
    assert gates["preregistered"]["status"] == "claimed"
    assert "NOT_PREREGISTERED" in {w["code"] for w in reg.warnings(experiment=same.id)}
    assert "PREREG_CLAIMED" in {w["code"] for w in reg.warnings(experiment=after.id)}


@needs_git
def test_hypothesis_claim_dates_the_commit_that_added_the_id(tmp_path):
    repo = tmp_path / "src"
    (repo / "docs").mkdir(parents=True)
    git(repo, "init", "-q")
    doc = repo / "docs" / "PREREGISTRATION.md"
    doc.write_text("# Plan\n\n## H1: momentum beats the market\nNet of 10 bp costs.\n", encoding="utf-8")
    git(repo, "add", ".")
    git(repo, "commit", "-q", "-m", "prereg", when="2026-02-01T10:00:00+00:00")
    doc.write_text(doc.read_text(encoding="utf-8") + "\nLater, as an addendum. H2: value does too.\n", encoding="utf-8")
    git(repo, "add", ".")
    git(repo, "commit", "-q", "-m", "h2", when="2026-03-01T10:00:00+00:00")
    h1, h2, h1b, h9 = (hypothesis_claim(repo, h) for h in ("H1", "H2", "H1b", "H9"))
    assert h1["registered_at_claimed"] == "2026-02-01T10:00:00+00:00"
    assert "momentum beats the market" in h1["statement"]
    assert h2["registered_at_claimed"] == "2026-03-01T10:00:00+00:00"
    assert h2["statement"].startswith("H2: value does too")
    assert h1b["statement"].startswith("H1b (registered as part of H1)")
    assert h9["statement"] is None and h9["registered_at_claimed"] is None


@needs_git
def test_sdk_sync_claims_adjusts_supersedes_and_keeps_missing(reg, tmp_path):
    repo = tmp_path / "proj"
    (repo / "docs").mkdir(parents=True)
    git(repo, "init", "-q")
    (repo / "docs" / "PREREGISTRATION.md").write_text("H1: signal X predicts returns out of sample.\n",
                                                      encoding="utf-8")
    git(repo, "add", ".")
    git(repo, "commit", "-q", "-m", "prereg", when="2025-11-01T00:00:00+00:00")
    ps = [0.001, 0.02, 0.3, 0.8]
    write_sdk(repo, [sdk_entry(f"H1 task {i}: skill +{i}.5%", p) for i, p in enumerate(ps)])
    conn = connection("proj", "terminal-sdk", repo, key_sub=[[r"[-+]?\d+\.\d+%?", "#"]])

    first = run_sync(reg, [conn]).connections[0]
    assert (first.discovered, first.added, first.failed) == (4, 4, 0), first.failures
    exps = reg.list_experiments(family="proj/H1")
    assert len(exps) == 4
    rep = reg.latest_validation(exps[0].id)
    gates = {g["key"]: g for g in rep["scorecard"]}
    assert gates["preregistered"]["status"] == "claimed"
    assert rep["significance"]["reported_p_holm"] == pytest.approx(0.004)   # 4 trials, smallest p
    assert rep["verdict"] == "insufficient"

    again = run_sync(reg, [conn]).connections[0]
    assert (again.unchanged, again.added, again.changed) == (4, 0, 0)

    # the source re-runs task 0 with a different result: same key (the number is masked), same specification
    write_sdk(repo, [sdk_entry(f"H1 task {i}: skill +{i + 1}.5%", 0.04 if i == 0 else p) for i, p in enumerate(ps)])
    changed = run_sync(reg, [conn]).connections[0]
    assert (changed.changed, changed.unchanged) == (1, 3)
    old = reg.get_experiment(exps[0].id)
    assert (old.status, old.verdict) == ("invalidated", "superseded")
    assert reg.family_trial_count("proj/H1") == {"registered": 4, "distinct": 4, "external": 0, "total": 4}

    # a different specification under the same key: the replaced one still counts, as an outside trial
    entries = [sdk_entry(f"H1 task {i}: skill +{i + 1}.5%", 0.04 if i == 0 else p) for i, p in enumerate(ps)]
    entries[1]["period"] = "2010-2026"
    write_sdk(repo, entries)
    respec = run_sync(reg, [conn]).connections[0]
    assert respec.changed == 1
    assert reg.family_trial_count("proj/H1")["total"] == 5

    # a record that disappears from the source stays in the registry and in the count
    write_sdk(repo, entries[:3])
    gone = run_sync(reg, [conn]).connections[0]
    assert (gone.missing, gone.unchanged) == (1, 3)
    assert reg.family_trial_count("proj/H1")["total"] == 5
    status = {r["connection"]: r for r in sync_status(reg)}["proj"]
    assert (status["records"], status["current"], status["missing"], status["superseded"]) == (4, 3, 1, 2)


def test_returns_and_metrics_tables(reg, tmp_path):
    repo = tmp_path / "rt"
    (repo / "out").mkdir(parents=True)
    idx = pd.bdate_range("2015-01-01", "2020-12-31")
    rng = np.random.default_rng(3)
    wide = pd.DataFrame(rng.normal(2, 10, (len(idx), 3)), index=idx, columns=["a", "b", "c"])  # basis points
    wide.index.name = "date"
    wide.to_csv(repo / "out" / "daily_bps.csv")
    pd.DataFrame({"strategy": ["a", "b", "c"], "lookback": [5, 10, 20], "sharpe": [0.5, 1.2, -0.1],
                  "n_obs": [1500] * 3, "t_stat": [1.1, 2.9, -0.2]}).to_csv(repo / "out" / "summary.csv", index=False)
    conns = [
        connection("rt-series", "returns-table", repo, files="out/daily_bps.csv", units="bps", family="rt/grid",
                   periods={"train": ["2015-01-01", "2018-12-31"], "test": ["2019-01-01", "2020-12-31"]},
                   holdout={"name": "rt holdout", "start": "2020-07-01", "end": "2020-12-31", "max_touches": 3},
                   data=[{"dataset": "vendor prices", "licensed": True, "source": "a vendor"}]),
        connection("rt-summary", "metrics-table", repo, files="out/summary.csv", name="{strategy} lookback {lookback}",
                   family="rt/summary", periods_per_year=252, family_trials={"rt/summary": 7}),
    ]
    out = run_sync(reg, conns)
    assert all(not c.error and not c.failed for c in out.connections), [c.failures for c in out.connections]

    series = reg.list_experiments(family="rt/grid")
    assert len(series) == 3
    assert all(e.status == "completed" and e.holdout_opened for e in series)
    r = reg.returns(series[0].id)
    assert r.std() == pytest.approx(10e-4, rel=0.1)
    assert reg.latest_validation(series[0].id)["verdict"] in VERDICTS
    assert reg.get_dataset("vendor prices")["licensed"]

    scalar = reg.list_experiments(family="rt/summary")
    assert len(scalar) == 3
    assert reg.family_trial_count("rt/summary")["total"] == 10
    b = next(e for e in scalar if e.params.get("strategy") == "b")
    sig = reg.latest_validation(b.id)["significance"]
    assert sig["n_trials"] == 10
    assert sig["reported_p"] == pytest.approx(0.00373, abs=2e-4)   # two-sided normal p from t = 2.9
    assert 0.0 <= sig["reported_dsr"] <= 1.0

    again = run_sync(reg, conns)
    assert sum(c.unchanged for c in again.connections) == 6


def test_cli_sync_with_a_json_connections_file(tmp_path, capsys):
    repo = tmp_path / "p"
    write_sdk(repo, [sdk_entry("a", 0.01, hyp=""), sdk_entry("b", 0.5, hyp="")])
    cfg = tmp_path / "hub" / "connections.json"
    cfg.parent.mkdir()
    cfg.write_text(json.dumps({"registry": "registry", "connection": [
        {"name": "p", "adapter": "terminal-sdk", "root": "../p"},
        {"name": "off", "adapter": "terminal-sdk", "root": "../nowhere", "enabled": False}]}), encoding="utf-8")
    assert main(["sync", str(cfg)]) == 0
    assert main(["sync", str(cfg)]) == 0
    assert "2 unchanged" in capsys.readouterr().out
    assert main(["sync", str(cfg), "--status"]) == 0
    assert "terminal-sdk" in capsys.readouterr().out
    assert main(["sync", str(cfg), "--only", "off"]) == 1   # its root does not exist
    assert "off: ERROR" in capsys.readouterr().out


def test_sdk_options_prefer_raw_p_map_ids_and_skip_empty_entries(tmp_path):
    repo = tmp_path / "s"
    write_sdk(repo, [
        {"name": "Q1 test: skill +5.0%", "metrics": {"p_value": 0.04, "p_unadjusted": 0.01}, "hypothesis": "Q1 persistence",
         "logged": "2025-12-01T10:00:00"},
        {"name": "descriptive", "metrics": {"table": {"a": 1}}, "hypothesis": "Q2", "logged": "2025-12-01T10:00:00"},
    ])
    adapter = get_adapter("terminal-sdk")
    recs = list(adapter.discover(repo, project="s", hypothesis_pattern=r"^(Q\d+)", hypothesis_sub=[["^Q", "H"]],
                                 metrics_prefer={"p_value": ["p_unadjusted", "p_value"]}, notes="See {name}."))
    assert len(recs) == 1 and [key for key, _ in adapter.skipped] == ["descriptive"]
    m = recs[0][0]
    assert m["results"]["metrics"]["p_value"] == 0.01 and m["results"]["metrics"]["p_value_source"] == 0.04
    assert m["experiment"]["family"] == "s/H1" and m["experiment"]["hypothesis"]["title"] == "s H1"
    assert "Hypothesis (source): Q1 persistence" in m["experiment"]["notes"]
    assert m["experiment"]["notes"].endswith("See Q1 test: skill +5.0%.")


def test_table_renames_json_series_lists_and_ledger_looks(tmp_path):
    repo = tmp_path / "t"
    repo.mkdir()
    pd.DataFrame({"sharpe": [0.4, 0.9], "t_stat": [1.0, 2.5]}, index=["a", "b"]).to_csv(repo / "tests.csv")  # "Unnamed: 0"
    rows = list(get_adapter("metrics-table").discover(repo, project="t", files="tests.csv",
                                                       columns_rename={"Unnamed: 0": "method"}, name="{method}"))
    assert [m["experiment"]["name"] for m, _, _ in rows] == ["a", "b"]

    dates = [d.strftime("%Y-%m-%d") for d in pd.date_range("2020-01-03", periods=60, freq="W-FRI")]
    rng = np.random.default_rng(1)
    strategies = [{"name": n, "weekly": np.cumsum(rng.normal(0, 0.01, 60)).round(6).tolist()} for n in ("s1", "s2")]
    (repo / "bt.json").write_text(json.dumps({"dates": dates, "strategies": strategies}), encoding="utf-8")
    (repo / "ledger.json").write_text(json.dumps([{"run_at": f"2025-0{i}-01T00:00:00Z"} for i in (1, 2, 3)]),
                                      encoding="utf-8")
    holdout = {"name": "h", "start": "2020-06-01", "end": "2021-02-26", "ledger": {"path": "ledger.json", "at": "run_at"}}
    opts = dict(project="t", files="bt.json", layout="json", dates_path="dates", series_path="strategies",
                columns={"net": "weekly"}, transform="diff", periods_per_year=52)
    recs = list(get_adapter("returns-table").discover(
        repo, **opts, started_at="2025-03-01T00:05:00Z", holdout={**holdout, "ledger": {**holdout["ledger"], "skip_latest": True}}))
    assert [m["experiment"]["name"] for m, _, _ in recs] == ["s1", "s2"]
    (m, _, frames), = recs[:1]
    net = next(iter(frames.values()))["net"].to_numpy()
    assert net[0] == pytest.approx(strategies[0]["weekly"][1] - strategies[0]["weekly"][0], abs=1e-9)
    assert [p["at"][:10] for p in m["holdout"]["prior_touches"]] == ["2025-01-01", "2025-02-01"]  # March is this run
    early = list(get_adapter("returns-table").discover(repo, **opts, started_at="2025-01-15T00:00:00Z", holdout=holdout))
    assert [p["at"][:10] for p in early[0][0]["holdout"]["prior_touches"]] == ["2025-01-01"]   # later looks are not prior


def test_example_connections_file_loads():
    cfg = load_config(Path(__file__).parents[1] / "examples" / "connections.example.toml")
    names = [c.name for c in cfg.connections]
    assert len(names) == len(set(names)) == 7
    assert [c.name for c in cfg.select(None)] == names[:-1]          # the disabled one is skipped
    for c in cfg.connections:
        get_adapter(c.adapter)                                        # every adapter named exists


def test_a_changed_data_file_fails_unless_the_declared_version_is_kept(reg, tmp_path):
    repo = tmp_path / "sim"
    (repo / "out").mkdir(parents=True)
    (repo / "presets.json").write_bytes(b'{\n  "depth": 1\n}\n')
    crlf = hashlib.sha256(b'{\r\n  "depth": 1\r\n}\r\n').hexdigest()      # hashed on a CRLF checkout
    idx = pd.bdate_range("2024-01-01", periods=300)
    pd.DataFrame({"date": idx, "net": np.random.default_rng(0).normal(0, 0.01, 300)}).to_csv(repo / "out" / "r.csv",
                                                                                           index=False)
    for name, sha in (("a", crlf), ("b", "0" * 64)):
        (repo / "out" / f"{name}_qros-run.json").write_text(json.dumps({
            "schema": "qros.run-manifest/1", "experiment": {"name": name, "family": "f"},
            "data": [{"role": "calibration", "dataset": "presets", "path": "../presets.json", "sha256": sha}],
            "results": {"returns": {"path": "r.csv"}}}), encoding="utf-8")

    strict = run_sync(reg, [connection("sim", "manifests", repo)]).connections[0]
    assert (strict.added, strict.failed) == (0, 2)
    reasons = dict(strict.failures)
    assert "only in line endings" in reasons["out/a_qros-run.json"] and "CRLF" in reasons["out/a_qros-run.json"]
    assert "line endings" not in reasons["out/b_qros-run.json"]

    kept = run_sync(reg, [connection("sim", "manifests", repo, data_hash_mismatch="declared")]).connections[0]
    assert (kept.added, kept.failed) == (2, 0), kept.failures
    assert any("1 manifest declare ../presets.json" in w and "only in line endings" in w for w in kept.warnings)
    assert any("has changed since the run" in w for w in kept.warnings)
    b = next(e for e in reg.list_experiments(family="f") if e.name == "b")
    assert b.status == "completed"
    assert reg.get_version(b.data["calibration"]).content_hash == "0" * 64
    assert any("recorded at the declared version" in n["text"] for n in reg.notes(experiment=b.id))
    again = run_sync(reg, [connection("sim", "manifests", repo, data_hash_mismatch="declared")]).connections[0]
    assert again.unchanged == 2


def test_holdout_overuse_says_which_looks_the_source_recorded(reg):
    idx = pd.bdate_range("2023-01-02", periods=300)
    frame = pd.DataFrame({"date": idx, "net": np.random.default_rng(4).normal(0, 0.01, 300)})
    ingest_manifest(reg, {
        "schema": "qros.run-manifest/1", "project": "p", "started_at": "2025-03-01T00:00:00Z",
        "experiment": {"name": "final test", "family": "p/test"},
        "holdout": {"name": "p test", "start": "2023-06-01", "end": "2024-03-01", "opened": True, "max_touches": 1,
                    "prior_touches": [{"at": "2025-01-01T00:00:00Z", "purpose": "look 1"},
                                      {"at": "2025-02-01T00:00:00Z", "purpose": "look 2"}]},
        "results": {"returns": {"frame": "r"}}}, frames={"r": frame})
    messages = [w["message"] for w in reg.warnings() if w["code"] == "HOLDOUT_OVERUSE"]
    assert any("evaluated 3 times (1 experiment and 2 earlier looks recorded by the source); the limit is 1" in m
               for m in messages), messages


def test_a_failed_attempt_is_retired_by_the_first_success(reg, tmp_path):
    repo = tmp_path / "f"
    repo.mkdir()
    idx = list(pd.bdate_range("2024-01-01", periods=300))
    net = np.random.default_rng(1).normal(0, 0.01, 300)
    pd.DataFrame({"date": idx + idx[:1], "net": [*net, 0.0]}).to_csv(repo / "r.csv", index=False)  # a repeated date
    (repo / "x_qros-run.json").write_text(json.dumps({
        "schema": "qros.run-manifest/1", "experiment": {"name": "x", "family": "fam"},
        "results": {"returns": {"path": "r.csv"}}}), encoding="utf-8")
    conn = connection("f", "manifests", repo)

    def failed_id(res):
        (_, message), = res.failures
        assert "duplicate timestamps" in message
        return message.split("failed record ")[1].rstrip(")")

    first = failed_id(run_sync(reg, [conn]).connections[0])
    assert "still failing" in run_sync(reg, [conn]).connections[0].failures[0][1]
    second = failed_id(run_sync(reg, [conn], retry_failed=True).connections[0])
    assert reg.get_experiment(first).verdict == "superseded"         # the newer attempt replaced it

    pd.DataFrame({"date": idx, "net": net}).to_csv(repo / "r.csv", index=False)
    fixed = run_sync(reg, [conn]).connections[0]
    assert (fixed.added, fixed.changed, fixed.failed) == (1, 0, 0)
    assert (reg.get_experiment(second).status, reg.get_experiment(second).verdict) == ("invalidated", "superseded")
    status = {r["connection"]: r for r in sync_status(reg)}["f"]
    assert (status["records"], status["current"], status["failed"]) == (1, 1, 0)


def test_rl_runs_on_several_instruments_use_their_equal_weight_book(reg, tmp_path):
    run = tmp_path / "rl" / "runs" / "eq2" / "dqn__wf1__s0"
    run.mkdir(parents=True)
    (run / "config.json").write_text(json.dumps({
        "spec": {"algo": "dqn", "universe": "eq2", "fold": "wf1", "seed": 0},
        "fold": {"dates": {"train": ["2010-01-04", "2014-12-31"], "test": ["2015-01-01", "2016-12-30"]}}}),
        encoding="utf-8")
    (run / "eval.json").write_text(json.dumps({"run_id": "dqn__wf1__s0", "env_version": 2, "test_sharpe": 0.3,
                                               "test_ew_sharpe": 0.5}), encoding="utf-8")
    dates = pd.bdate_range("2015-01-01", periods=400).strftime("%Y-%m-%d").tolist()
    rng = np.random.default_rng(2)
    books = {a: rng.normal(0.0004, 0.01, 400) for a in ("A", "B")}
    pd.concat([pd.DataFrame({"date": dates, "ret": r, "cost": 0.0001, "turnover": t, "asset": a})
               for (a, r), t in zip(books.items(), (1.0, 0.5))]).to_csv(run / "ledger_test.csv", index=False)
    (m, base, frames), = get_adapter("rl-trading-lab").discover(tmp_path / "rl")
    assert m["results"]["returns"]["frame"] == "ledger"
    book = frames["ledger"]
    assert len(book) == 400
    assert book["ret"].to_numpy() == pytest.approx((books["A"] + books["B"]) / 2)
    assert book["turnover"].to_numpy() == pytest.approx(np.full(400, 0.75))
    assert "equal-weight combination of the 2" in m["experiment"]["notes"]
    exp = ingest_manifest(reg, m, base_dir=base, frames=frames)
    assert exp.status == "completed"


def test_dry_run_on_a_new_hub_checks_records_without_writing(tmp_path, capsys):
    repo = tmp_path / "m"
    repo.mkdir()
    (repo / "run_qros-run.json").write_text(json.dumps({
        "schema": "qros.run-manifest/1", "experiment": {"name": "lost returns"},
        "results": {"returns": {"path": "missing.csv"}}}), encoding="utf-8")
    write_sdk(repo, [sdk_entry("ok", 0.01, hyp="")])
    cfg = tmp_path / "hub" / "connections.json"
    cfg.parent.mkdir()
    cfg.write_text(json.dumps({"registry": "registry", "connection": [
        {"name": "m", "adapter": "manifests", "root": "../m"}, {"name": "sdk", "adapter": "terminal-sdk", "root": "../m"}]}),
        encoding="utf-8")
    assert main(["sync", str(cfg), "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "dry run against an empty one" in out and "would fail" in out and "sdk: 1 found, 1 new" in out
    assert not (cfg.parent / "registry").exists()


def age(root, seconds=60):
    """Date every file under ``root`` back: sync trusts a file's timestamp once it is a few seconds old."""
    past = time.time() - seconds
    for p in Path(root).rglob("*"):
        if p.is_file():
            os.utime(p, (past, past))


def test_unchanged_inputs_are_not_read_again(reg, tmp_path, monkeypatch):
    repo = tmp_path / "m"
    (repo / "out").mkdir(parents=True)
    summary = pd.DataFrame({"strategy": ["a", "b"], "sharpe": [0.5, 1.2], "n_obs": [500, 500], "t_stat": [1.1, 2.9]})
    summary.to_csv(repo / "out" / "summary.csv", index=False)
    conn = connection("m", "metrics-table", repo, files="out/*.csv", name="{strategy}", family="m/summary")
    assert run_sync(reg, [conn]).connections[0].added == 2
    assert stored_inputs(reg, "m") is None          # written moments ago: its timestamp is not trusted yet
    age(repo)
    assert run_sync(reg, [conn]).connections[0].unchanged == 2
    assert stored_inputs(reg, "m")["files"] == 1

    reads = []
    discover = MetricsTableAdapter.discover

    def counted(self, *args, **kwargs):
        reads.append(1)
        yield from discover(self, *args, **kwargs)

    monkeypatch.setattr(MetricsTableAdapter, "discover", counted)
    same = run_sync(reg, [conn]).connections[0]
    assert same.inputs_unchanged and (same.discovered, same.unchanged, same.failed) == (2, 2, 0) and not reads
    assert run_sync(reg, [conn], dry_run=True).connections[0].inputs_unchanged and not reads
    assert not run_sync(reg, [conn], full=True).connections[0].inputs_unchanged and len(reads) == 1

    # the same bytes written again: read again, nothing has changed
    (repo / "out" / "summary.csv").write_bytes((repo / "out" / "summary.csv").read_bytes())
    age(repo, 30)
    again = run_sync(reg, [conn]).connections[0]
    assert (again.inputs_unchanged, again.unchanged, len(reads)) == (False, 2, 2)

    # a new file matching the glob, and new connection options, are changes too
    summary.assign(strategy=["c", "d"]).to_csv(repo / "out" / "more.csv", index=False)
    age(repo, 20)
    assert run_sync(reg, [conn]).connections[0].added == 2 and len(reads) == 3
    tagged = connection("m", "metrics-table", repo, files="out/*.csv", name="{strategy}", family="m/summary",
                        tags=["grid"])
    assert run_sync(reg, [tagged]).connections[0].unchanged == 4 and len(reads) == 4
    assert run_sync(reg, [tagged]).connections[0].inputs_unchanged and len(reads) == 4


def rl_run(root, name, dates, ret):
    run = root / "runs" / "spy" / name
    run.mkdir(parents=True, exist_ok=True)
    (run / "config.json").write_text(json.dumps({
        "spec": {"algo": "dqn", "universe": "spy", "fold": "wf1", "seed": 0},
        "fold": {"dates": {"train": ["2010-01-04", "2014-12-31"], "test": ["2015-01-01", "2016-12-30"]}}}),
        encoding="utf-8")
    (run / "eval.json").write_text(json.dumps({"run_id": name, "env_version": 2, "test_sharpe": 0.3}), encoding="utf-8")
    pd.DataFrame({"date": dates, "ret": ret, "cost": 0.0001, "turnover": 1.0}).to_csv(run / "ledger_test.csv",
                                                                                     index=False)


def test_a_failed_record_keeps_its_connection_read_in_full(reg, tmp_path):
    root = tmp_path / "rl"
    dates = pd.bdate_range("2015-01-01", periods=300).strftime("%Y-%m-%d").tolist()
    ret = np.random.default_rng(5).normal(0.0003, 0.01, 300)
    rl_run(root, "a", dates, ret)
    rl_run(root, "b", dates + dates[:1], [*ret, 0.0])           # a repeated date: this record fails
    conn = connection("rl", "rl-trading-lab", root)
    age(root)
    first = run_sync(reg, [conn]).connections[0]
    assert (first.added, first.failed) == (1, 1)
    assert stored_inputs(reg, "rl") is None
    assert "still failing" in run_sync(reg, [conn]).connections[0].failures[0][1]

    rl_run(root, "b", dates, ret[::-1])
    age(root, 30)
    fixed = run_sync(reg, [conn]).connections[0]
    assert (fixed.added, fixed.failed) == (1, 0), fixed.failures
    assert run_sync(reg, [conn]).connections[0].inputs_unchanged
    rl_run(root, "c", dates, ret * 0.5)                          # a new run folder is a change
    age(root, 20)
    assert run_sync(reg, [conn]).connections[0].added == 1


def test_cli_sync_full_reads_unchanged_connections_again(tmp_path, capsys):
    repo = tmp_path / "p"
    write_sdk(repo, [sdk_entry("a", 0.01, hyp="")])
    age(repo)
    cfg = tmp_path / "hub" / "connections.json"
    cfg.parent.mkdir()
    cfg.write_text(json.dumps({"registry": "registry",
                               "connection": [{"name": "p", "adapter": "terminal-sdk", "root": "../p"}]}), encoding="utf-8")
    assert main(["sync", str(cfg)]) == 0
    assert main(["sync", str(cfg)]) == 0
    assert "p: input files unchanged, not re-read; 1 unchanged" in capsys.readouterr().out
    assert main(["sync", str(cfg), "--full"]) == 0
    assert "p: 1 found, 0 new, 0 changed, 1 unchanged" in capsys.readouterr().out


@needs_git
def test_git_toplevel_matches_git(tmp_path):
    repo = tmp_path / "r"
    (repo / "a" / "b").mkdir(parents=True)
    git(repo, "init", "-q")
    out = subprocess.run(["git", "-C", str(repo / "a" / "b"), "rev-parse", "--show-toplevel"], capture_output=True,
                         text=True, check=True).stdout.strip()
    assert Path(git_toplevel(str(repo / "a" / "b"))).resolve() == Path(out).resolve()
