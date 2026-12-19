"""The dashboard export: JSON cleaning (normalised once, rounded at the leaves), weekly sampling and
incremental exports."""

import json
import math

import numpy as np
import pandas as pd

import qros
from qros.dashboard.export import EXPORT_STATE, _by_week, _clean, _r, export_site
from qros.util.hashing import normalize
from helpers import make_returns


def _clean_per_level(obj, nd=4):
    """The earlier definition, which normalised again at every level: the output must not change."""
    obj = normalize(obj)
    if isinstance(obj, dict):
        return {k: _clean_per_level(v, nd) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_clean_per_level(v, nd) for v in obj]
    return _r(obj, nd)


def test_clean_normalises_once_with_the_same_result():
    obj = {"a": [np.float64(1.234567), -0.0, float("nan"), {"b": (np.int64(3), {2, 1})}],
           "c": {"d": pd.Timestamp("2026-01-02"), "e": np.array([0.123456789, math.inf]), 5: -1e-9},
           "f": [[[np.float32(0.5)]]], "g": None, "h": True, "i": "text"}
    for nd in (3, 4, 6):
        once, per_level = _clean(obj, nd), _clean_per_level(obj, nd)
        # Compared as JSON text: == would not tell -0.0 from 0.0.
        assert json.dumps(once) == json.dumps(per_level)
        assert json.dumps(_clean(once, nd)) == json.dumps(_clean_per_level(per_level, nd))


def test_weekly_grouping_matches_resample():
    rng = np.random.default_rng(0)
    # Business days across a year end, plus a Saturday, a Sunday afternoon and a Friday one second
    # before midnight (resample's weekly bins end at the end of Friday).
    idx = pd.bdate_range("2019-12-25", periods=400).union(
        pd.DatetimeIndex(["2020-03-07", "2020-03-08 15:30", "2021-01-01 23:59:59"]))
    s = pd.Series(rng.normal(size=len(idx)), index=idx)
    s.iloc[3:8] = np.nan            # a week with no values
    s = s.drop(s.index[50:70])      # weeks with no dates
    s[s.index[s.index.day_of_week == 4][30]] = np.nan    # a week whose last value is missing
    for how in ("last", "min"):
        expected = getattr(s.resample("W-FRI"), how)().dropna()
        got = getattr(_by_week(s), how)().dropna()
        assert list(got.index.strftime("%Y-%m-%d")) == list(expected.index.strftime("%Y-%m-%d"))
        np.testing.assert_array_equal(got.to_numpy(), expected.to_numpy())


def _files(folder):
    return {p.relative_to(folder).as_posix(): p.read_bytes() for p in folder.rglob("*")
            if p.is_file() and p.name != EXPORT_STATE}


def test_incremental_export_rewrites_only_what_changed(reg, tmp_path, monkeypatch):
    h = reg.add_hypothesis("Drift", "The series has a positive drift", register=True)
    ids = []
    for i in range(3):
        with qros.track(f"drift {i}", registry=reg, hypothesis=h.id, params={"k": i}, seed=i, train="2010:2014",
                        test="2015:2019") as run:
            ids.append(run.log_result(make_returns(seed=i, n=2600, mu=0.0003 * i)).id)
    reads = []
    result_frame = reg.result_frame
    monkeypatch.setattr(reg, "result_frame", lambda eid: reads.append(eid) or result_frame(eid))

    full = export_site(reg, tmp_path / "full")
    assert sorted(reads) == ids and not (full / EXPORT_STATE).exists()
    inc = tmp_path / "inc"
    reads.clear()
    export_site(reg, inc, incremental=True)
    assert sorted(reads) == ids and (inc / EXPORT_STATE).exists() and _files(inc) == _files(full)

    reads.clear()
    export_site(reg, inc, incremental=True)     # nothing changed: no stored result is read again
    assert reads == [] and _files(inc) == _files(full)

    reg.add_note("Looked at again after the first export.", experiment=ids[1])
    reads.clear()
    export_site(reg, inc, incremental=True)
    assert reads == [ids[1]]
    assert _files(inc) == _files(export_site(reg, tmp_path / "full2"))

    (inc / "data" / "experiments" / f"{ids[0]}.json").unlink()     # a missing file is written again
    reads.clear()
    export_site(reg, inc, incremental=True)
    assert reads == [ids[0]] and _files(inc) == _files(tmp_path / "full2")

    state = json.loads((inc / EXPORT_STATE).read_text(encoding="utf-8"))
    (inc / EXPORT_STATE).write_text(json.dumps({**state, "code": "other"}), encoding="utf-8")
    reads.clear()
    export_site(reg, inc, incremental=True)     # keys recorded by other code are not trusted
    assert sorted(reads) == ids

    export_site(reg, inc)                       # a full export removes the record
    assert not (inc / EXPORT_STATE).exists() and _files(inc) == _files(tmp_path / "full2")
