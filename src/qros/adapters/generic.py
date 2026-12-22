"""Generic adapters: connect a repository by describing where its results are, without writing code.

Four adapters read the layouts the research repositories already write. A connection (see
``qros.sync``) names one and gives its options; nothing is imported from the source repository and
nothing in it is changed.

* ``terminal-sdk`` - the research-terminal SDK log (``results/terminal_experiments.json``): one record per
  logged result, with the source's own metrics, period, hypothesis id and verdict.
* ``metrics-table`` - rows of a CSV, Parquet, JSON or JSONL results table: one record per row.
* ``returns-table`` - return series in wide, single-series, long or JSON layouts: one record per
  series, re-scored by qros like a native run (Sharpe, DSR, PBO, out-of-sample tests).
* ``manifests`` - run manifests the repository writes itself (``qros.run-manifest/1``).

Options every adapter understands (templates are ``str.format`` strings over the record's fields):

``project``            name recorded on every experiment (``qros sync`` passes the connection's)
``include``/``exclude`` ``{field: regex}`` (all must match) or a list of them (any may match)
``name``/``key``       templates for the experiment name and the stable identity of the record;
                       ``key_pattern`` (regex, group 1) trims the key, e.g. a result quoted in a name
``family``             template for the multiple-testing family
``hypothesis``         template giving the source's hypothesis id (``hypothesis_pattern`` extracts it);
                       its statement and the dated evidence of its registration come from the
                       pre-registration documents (``prereg`` globs)
``metrics_rename``     ``{source name: qros name}``; an empty name drops the metric
``metrics_prefer``     ``{target: [source, ...]}``: the first source present becomes the target (e.g. the
                       raw p-value where the log's ``p_value`` is already family-adjusted); the
                       target's own value is kept as ``<target>_source``
``columns_rename``     tables: ``{column: new name}`` before anything else ("Unnamed: 0" = "method")
``notes``              template appended to each experiment's notes
``periods`` / ``period``  fixed or templated ``{train: [start, end], test: [start, end]}``, or a
                       period label parsed into a window ("2015-2026"); ``oos`` says which window
``periods_per_year``   number or template
``holdout``            ``{name, start, end, max_touches, opened: auto|true|false, when: {field: regex},
                       purpose, prior_touches: [{at, purpose}], ledger: {path, at, purpose}}``
``data``               datasets behind the results, declared (qros holds no hash of them):
                       ``[{dataset, licensed, source}]``
``family_trials``      ``{family: N or {external: N, note}}``: configurations the source tried and
                       did not keep, so they count in multiple-testing corrections
``started_at``         ``git`` (commit that first added the results file; default), ``mtime`` or a
                       template over a timestamp field
``tags``, ``overrides`` (``[{match: {field: regex}, set: {option: value}}]``, per-record options)
"""

from __future__ import annotations

import datetime as dt
import json
import math
import re
import string
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import pandas as pd

from qros.adapters.base import ProjectAdapter, Record
from qros.adapters.evidence import expand, file_time, hypothesis_claim, to_utc
from qros.adapters.manifest import SCHEMA_ID, ManifestError, line_ending_variant
from qros.util.hashing import sha256_file, sha256_json

__all__ = ["GENERIC_ADAPTERS", "ManifestsAdapter", "MetricsTableAdapter", "ReturnsTableAdapter", "RtsSdkAdapter",
           "parse_window", "render"]


# ----------------------------------------------------------------------------- fields and templates


class _Fields(dict):
    def __missing__(self, key: str) -> Any:
        raise ManifestError(f"template field {{{key}}} is not available; fields: {', '.join(sorted(map(str, self)))}")


def render(template: Any, fields: dict[str, Any]) -> Any:
    """Fill a ``str.format`` template from a record's fields; anything but a string passes through."""
    if not isinstance(template, str):
        return template
    return template.format_map(_Fields(fields))


def template_fields(template: Any) -> list[str]:
    out: list[str] = []
    if isinstance(template, str):
        for _, field, _, _ in string.Formatter().parse(template):
            if field:
                name = re.split(r"[.\[]", field, maxsplit=1)[0]
                if name not in out:
                    out.append(name)
    return out


def plain(value: Any) -> Any:
    """A table cell as a plain value: numpy scalars unwrapped, NaN/NaT as None, timestamps as ISO text."""
    if isinstance(value, np.generic):
        value = value.item()
    if value is None or isinstance(value, (list, dict, tuple, str, bool)):
        return value
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        return value
    if isinstance(value, (pd.Timestamp, dt.datetime, dt.date)):
        return pd.Timestamp(value).isoformat()
    return value


def number(value: Any) -> float | None:
    if value is None or isinstance(value, (bool, np.bool_)):
        return None
    if isinstance(value, (int, float, np.integer, np.floating)):
        f = float(value)
        return f if math.isfinite(f) else None
    return None


def rules_match(rules: Any, fields: dict[str, Any]) -> bool:
    """``{field: regex}`` matches when every rule finds its pattern; a list matches when any dict does."""
    if rules is None:
        return True
    if isinstance(rules, list):
        return any(rules_match(r, fields) for r in rules)
    for key, pattern in rules.items():
        value = fields.get(key)
        if value is None:
            return False
        patterns = pattern if isinstance(pattern, list) else [pattern]
        if not any(re.search(str(p), str(value)) for p in patterns):
            return False
    return True


def selected(fields: dict[str, Any], options: dict[str, Any]) -> bool:
    if options.get("include") is not None and not rules_match(options["include"], fields):
        return False
    return not (options.get("exclude") is not None and rules_match(options["exclude"], fields))


def with_overrides(options: dict[str, Any], fields: dict[str, Any]) -> dict[str, Any]:
    rules = options.get("overrides") or []
    if not rules:
        return options
    out = dict(options)
    for rule in rules:
        if rules_match(rule.get("match") or {}, fields):
            out.update(rule.get("set") or {})
    return out


def rename_metrics(metrics: dict[str, float], mapping: dict[str, Any] | None) -> dict[str, float]:
    if not mapping:
        return metrics
    out: dict[str, float] = {}
    for key, value in metrics.items():
        new = mapping.get(key, key)
        if new:
            out[str(new)] = value
    return out


def prefer_metrics(metrics: dict[str, float], spec: dict[str, Any] | None) -> dict[str, float]:
    """``{target: [source, ...]}``: the first source the record has becomes ``target``.

    For a log that reports a family-adjusted p-value next to the raw one (``p_value`` adjusted,
    ``p_unadjusted`` raw): qros adjusts over its own family, so it is given the raw value, and the
    source's value is kept as ``<target>_source``.
    """
    if not spec:
        return metrics
    out = dict(metrics)
    for target, sources in spec.items():
        for src in [sources] if isinstance(sources, str) else list(sources):
            if src in metrics:
                old = out.get(target)
                if old is not None and src != target and old != metrics[src]:
                    out[f"{target}_source"] = old
                out[str(target)] = metrics[src]
                break
    return out


def metrics_from(raw: dict[str, Any], opts: dict[str, Any]) -> dict[str, float]:
    """Numeric values only, then ``metrics_rename`` and ``metrics_prefer``."""
    numeric = {str(k): f for k, v in raw.items() if (f := number(v)) is not None}
    return prefer_metrics(rename_metrics(numeric, opts.get("metrics_rename")), opts.get("metrics_prefer"))


def extra_notes(opts: dict[str, Any], fields: dict[str, Any]) -> str:
    """The connection's ``notes`` template (e.g. how the source computed a p-value), or ''."""
    note = opts.get("notes")
    return f" {str(render(note, fields)).strip()}" if note else ""


def dig(obj: Any, path: str | None) -> Any:
    for part in (path or "").split("."):
        if part:
            obj = obj[int(part)] if isinstance(obj, list) else obj[part]
    return obj


def _pick(text: str, pattern: str | None) -> str:
    if not pattern or not text:
        return text
    m = re.search(pattern, text)
    if not m:
        return ""
    return (m.group(1) if m.groups() else m.group(0)).strip()


def make_key(options: dict[str, Any], fields: dict[str, Any], default: str) -> str:
    """The record's stable identity: the key template, then ``key_sub`` ([[regex, replacement], ...],
    e.g. masking the numbers a name quotes) and ``key_pattern`` (regex; group 1 is kept)."""
    key = str(render(options.get("key") or default, fields))
    for pattern, replacement in options.get("key_sub") or []:
        key = re.sub(pattern, replacement, key)
    key = re.sub(r"\s+", " ", key).strip()
    return _pick(key, options.get("key_pattern")) or key


def hypothesis_id(options: dict[str, Any], fields: dict[str, Any], default: str = "") -> str:
    """The source's hypothesis id: the template, ``hypothesis_pattern`` (group 1), then ``hypothesis_sub``
    ([[regex, replacement], ...]) where a log names hypotheses differently from its pre-registration
    (e.g. [['^Q', 'H']] when the log says Q1 and the document H1)."""
    template = options.get("hypothesis", default)
    hid = str(render(template, fields) or "").strip() if template else ""
    hid = _pick(hid, options.get("hypothesis_pattern"))
    for pattern, replacement in options.get("hypothesis_sub") or []:
        hid = re.sub(pattern, replacement, hid) if hid else hid
    return hid


def file_fields(rel: str, pattern: str | None) -> dict[str, Any] | None:
    """Named groups of ``pattern`` matched against a file's path relative to the root (None: no match)."""
    if not pattern:
        return {}
    m = re.search(pattern, rel)
    return {k: v for k, v in m.groupdict().items() if v is not None} if m else None


# ----------------------------------------------------------------------------- periods

_DATE_RANGE = re.compile(r"(?<!\d)(\d{4}-\d{2}-\d{2})\s*(?:to|until|through|\.\.|–|—|/|,)\s*(\d{4}-\d{2}-\d{2})(?!\d)")
_YEAR_RANGE = re.compile(r"(?<![\d-])((?:18|19|20)\d{2})\s*(?:-|–|—|to|until|through|\.\.)\s*((?:18|19|20)\d{2})"
                         r"(?![\d-])")
_TEST_AFTER = re.compile(r"\s*\(?\s*(test|oos|out[- ]of[- ]sample)\b", re.I)
_TEST_BEFORE = re.compile(r"\b(test|oos|out[- ]of[- ]sample)\s*[:=]?\s*$", re.I)


def parse_window(text: Any) -> tuple[str, str] | None:
    """A ``(start, end)`` window from a period label ("2015-2026", "2019-01-02 to 2024-12-31").

    None when there is no single unambiguous range; of several ranges, the one labelled as the test
    period is used ("2019-2025 test (validation 2015-2018)").
    """
    if not isinstance(text, str) or not text.strip():
        return None
    found = [(m.start(), m.end(), m.group(1), m.group(2)) for m in _DATE_RANGE.finditer(text)]
    if not found:
        found = [(m.start(), m.end(), f"{m.group(1)}-01-01", f"{m.group(2)}-12-31") for m in _YEAR_RANGE.finditer(text)]
    if not found:
        m = re.fullmatch(r"\s*((?:18|19|20)\d{2})\s*", text)
        return (f"{m.group(1)}-01-01", f"{m.group(1)}-12-31") if m else None
    if len(found) > 1:
        found = [f for f in found if _TEST_AFTER.match(text[f[1]:]) or _TEST_BEFORE.search(text[:f[0]])]
        if len(found) != 1:
            return None
    start, end = found[0][2], found[0][3]
    return (start, end) if start <= end else None


def periods_from(options: dict[str, Any], fields: dict[str, Any], oos: Any = True) -> dict[str, list[str]] | None:
    spec = options.get("periods")
    if spec:
        out = {}
        for k in ("train", "test"):
            w = spec.get(k)
            if w:
                out[k] = [str(render(w[0], fields)), str(render(w[1], fields))]
        return out or None
    label = options.get("period")
    if label:
        window = parse_window(render(label, fields))
        if window:
            is_oos = options.get("oos", oos)
            is_oos = str(render(is_oos, fields)).lower() not in ("false", "0", "no", "") if isinstance(is_oos, str) \
                else bool(is_oos)
            return {"test" if is_oos else "train": list(window)}
    return None


# ----------------------------------------------------------------------------- shared pieces


class SourceHypotheses:
    """A source's hypothesis ids, resolved once each against its pre-registration documents."""

    def __init__(self, root: Path, project: str, docs: Any = None):
        self.root, self.project, self.docs = root, project, docs
        self._cache: dict[str, dict[str, Any]] = {}

    def spec(self, hid: Any) -> dict[str, Any] | None:
        hid = "" if hid is None else str(hid).strip()
        if not hid:
            return None
        if hid not in self._cache:
            claim = hypothesis_claim(self.root, hid, self.docs)
            statement = claim["statement"] or (f"{hid}, as named by {self.project}. No pre-registration text for it "
                                               "was found in the repository.")
            out: dict[str, Any] = {"title": f"{self.project} {hid}", "statement": statement, "register": True}
            if claim["registered_at_claimed"]:
                out.update(registered_at_claimed=claim["registered_at_claimed"], evidence=claim["evidence"])
            self._cache[hid] = out
        return dict(self._cache[hid])


def load_records(path: Path, json_path: str | None = None, key_field: str = "key") -> list[dict[str, Any]]:
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".jsonl":
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    obj = dig(json.loads(text), json_path)
    if isinstance(obj, list):
        return [o if isinstance(o, dict) else {"value": o} for o in obj]
    if isinstance(obj, dict):
        if obj and all(isinstance(v, dict) for v in obj.values()):
            return [{key_field: k, **v} for k, v in obj.items()]
        return [obj]
    raise ManifestError(f"{path.name}: expected a list or an object of records at {json_path or 'the top level'}")


def read_table(path: Path, options: dict[str, Any]) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix == ".parquet":
        df = pd.read_parquet(path)
    elif suffix in (".csv", ".tsv", ".txt"):
        df = pd.read_csv(path, sep=options.get("sep") or ("\t" if suffix == ".tsv" else ","))
    elif suffix in (".json", ".jsonl"):
        df = pd.json_normalize(load_records(path, options.get("json_path"), options.get("json_key", "key")), sep=".")
    else:
        raise ManifestError(f"{path.name}: unsupported table format {suffix!r} (csv, tsv, parquet, json, jsonl)")
    if not isinstance(df.index, pd.RangeIndex):
        df = df.reset_index()
    rename = options.get("columns_rename")
    if rename:    # e.g. {"Unnamed: 0" = "method"}: a name a template can use (":" starts a format spec)
        df = df.rename(columns={str(k): str(v) for k, v in rename.items()})
    return df


def prior_touches(root: Path, spec: dict[str, Any] | None) -> list[dict[str, Any]]:
    """Looks at a holdout the source recorded itself: listed in the connection and/or read from its ledger."""
    if not spec:
        return []
    out = [{"at": to_utc(str(t["at"])), "purpose": str(t.get("purpose") or "earlier look")}
           for t in spec.get("prior_touches") or [] if t.get("at")]
    ledger = spec.get("ledger")
    if ledger:
        path = root / ledger["path"]
        looks = []
        for i, entry in enumerate(load_records(path, ledger.get("json_path"))):
            flat = {k: plain(v) for k, v in pd.json_normalize(entry, sep=".").iloc[0].items()}
            if not rules_match(ledger.get("include"), flat):
                continue
            at = flat.get(ledger.get("at", "at"))
            if not at:
                continue
            purpose = render(ledger["purpose"], flat) if ledger.get("purpose") else \
                (flat.get("purpose") or f"look {i + 1} in {ledger['path']}")
            looks.append({"at": to_utc(str(at)), "purpose": str(purpose)})
        if ledger.get("skip_latest") and looks:
            # the newest entry is the run the connected records come from: it is their own look
            looks.remove(max(looks, key=lambda t: pd.Timestamp(t["at"])))
        out.extend(looks)
    return out


def ledger_inputs(root: Path, options: dict[str, Any]) -> list[Path]:
    """Holdout ledgers a connection reads (its own ``holdout`` and any set by ``overrides``)."""
    specs = [options.get("holdout")] + [(rule.get("set") or {}).get("holdout") for rule in options.get("overrides") or []]
    return [root / s["ledger"]["path"] for s in specs
            if isinstance(s, dict) and isinstance(s.get("ledger"), dict) and s["ledger"].get("path")]


def holdout_for(spec: dict[str, Any] | None, fields: dict[str, Any], priors: list[dict[str, Any]],
                span: tuple[pd.Timestamp, pd.Timestamp] | None = None, before: str | None = None) -> dict[str, Any] | None:
    """The record's holdout section. Only looks recorded before the run's start (``before``) are its
    prior looks: a ledger entry written by the run itself is that run, not an earlier look."""
    if not spec:
        return None
    if before and priors:
        cutoff = pd.Timestamp(to_utc(str(before)))
        priors = [p for p in priors if pd.Timestamp(p["at"]) < cutoff]
    ho: dict[str, Any] = {"name": str(render(spec["name"], fields)), "start": str(spec["start"]),
                          "end": str(spec["end"]), "max_touches": int(spec.get("max_touches", 1))}
    if spec.get("description"):
        ho["description"] = spec["description"]
    if spec.get("when") is not None:
        opened = rules_match(spec["when"], fields)
    else:
        mode = spec.get("opened", "auto")
        if mode == "auto":
            opened = bool(span) and span[0] <= pd.Timestamp(ho["end"]) and span[1] >= pd.Timestamp(ho["start"])
        else:
            opened = bool(mode)
    ho["opened"] = bool(opened)
    if opened:
        ho["purpose"] = str(render(spec.get("purpose") or "{name}", fields))
    if priors:
        ho["prior_touches"] = priors
    return ho


def declared_data(specs: Any, project: str) -> list[dict[str, Any]]:
    """Datasets named in the connection. qros holds no copy or hash of them: the version is keyed by the
    declaration itself and labelled so (licensed vendor data stays where it is)."""
    out = []
    for i, d in enumerate(specs or []):
        d = {"dataset": d} if isinstance(d, str) else dict(d)
        name = str(d["dataset"])
        out.append({"role": d.get("role") or ("source" if i == 0 else f"source{i + 1}"), "dataset": name,
                    "sha256": sha256_json({"declared_dataset": name, "project": project}),
                    "label": "declared, not hashed",
                    "notes": "Named in the connection; qros holds no copy or hash of this data.",
                    "licensed": bool(d.get("licensed", False)), "source": d.get("source"), "license": d.get("license"),
                    "description": d.get("description"), "kind": d.get("kind", "external"), "store": False})
    return out


def family_trials_for(options: dict[str, Any], family: str) -> dict[str, Any] | None:
    spec = (options.get("family_trials") or {}).get(family)
    if spec is None:
        return None
    if isinstance(spec, (int, float)):
        spec = {"external": int(spec)}
    return {"external": int(spec["external"]), "note": str(spec.get("note") or "declared in the connection")}


def started_at(option: Any, fields: dict[str, Any], path: Path | None) -> str | None:
    mode = option or "git"
    if mode in ("git", "mtime"):
        return file_time(path, mode) if path is not None else None
    value = render(mode, fields)
    if value in (None, "", "None"):
        return file_time(path, "git") if path is not None else None
    return to_utc(str(value))


def _slug(text: Any) -> str:
    return re.sub(r"[^a-z0-9]+", "-", str(text).lower()).strip("-")[:48]


def build_manifest(*, project: str, name: str, key: str, family: str, params: dict[str, Any],
                   metrics: dict[str, float] | None = None, returns: dict[str, Any] | None = None,
                   hypothesis: dict[str, Any] | None = None, periods: dict[str, Any] | None = None,
                   ppy: Any = None, data: list[dict[str, Any]] | None = None, holdout: dict[str, Any] | None = None,
                   tags: Any = (), notes: str | None = None, started: str | None = None, model: str | None = None,
                   code: dict[str, Any] | None = None, family_trials: dict[str, Any] | None = None) -> dict[str, Any]:
    exp: dict[str, Any] = {"name": name, "key": key, "family": family,
                           "tags": sorted({str(t) for t in tags if t})}
    if model:
        exp["model"] = str(model)
    if notes:
        exp["notes"] = notes
    if hypothesis:
        exp["hypothesis"] = hypothesis
    if family_trials:
        exp["family_trials"] = family_trials
    m: dict[str, Any] = {"schema": SCHEMA_ID, "project": project, "experiment": exp,
                         "code": code or {"repo": project}, "params": params, "results": {}}
    if metrics:
        m["results"]["metrics"] = metrics
    if returns:
        m["results"]["returns"] = returns
    if periods:
        m["periods"] = periods
    if ppy not in (None, ""):
        m["periods_per_year"] = float(ppy)
    if data:
        m["data"] = data
    if holdout:
        m["holdout"] = holdout
    if started:
        m["started_at"] = started
    return m


def _ppy(options: dict[str, Any], fields: dict[str, Any]) -> float | None:
    value = render(options.get("periods_per_year"), fields)
    try:
        return float(value) if value not in (None, "") else None
    except (TypeError, ValueError):
        raise ManifestError(f"periods_per_year {value!r} is not a number") from None


# ----------------------------------------------------------------------------- terminal-sdk


class RtsSdkAdapter(ProjectAdapter):
    """The research-terminal SDK log: ``[{name, metrics, logged, oos, period, hypothesis, verdict, ...}]``.

    The SDK replaces an entry when the same name is logged again and stamps ``logged`` with the local
    time of that write, so ``logged`` is the run's start as far as qros can tell. Names that quote the
    result ("...: CRPS skill +5.0%") need ``key_pattern`` so a re-run replaces the record instead of
    adding one.
    """

    name = "terminal-sdk"

    def inputs(self, root: str | Path, *, project: str | None = None, path: str = "results/terminal_experiments.json",
               **options: Any) -> list[Path]:
        return [Path(root) / path, *ledger_inputs(Path(root), options)]

    def discover(self, root: str | Path, *, project: str | None = None, path: str = "results/terminal_experiments.json",
                 **options: Any) -> Iterator[Record]:
        root = Path(root)
        project = project or root.name
        file = root / path
        if not file.is_file():
            raise FileNotFoundError(f"{file} not found")
        entries = json.loads(file.read_text(encoding="utf-8"))
        if isinstance(entries, dict):
            entries = entries.get("experiments") or []
        rel = file.relative_to(root).as_posix()
        hyps = SourceHypotheses(root, project, options.get("prereg"))
        data = declared_data(options.get("data"), project)
        priors = prior_touches(root, options.get("holdout"))
        for entry in entries:
            if not isinstance(entry, dict) or not entry.get("name"):
                continue
            fields = {k: plain(v) for k, v in entry.items() if k != "metrics"}
            fields.update(project=project, file=rel, file_stem=file.stem, name=str(entry["name"]),
                          hypothesis=str(entry.get("hypothesis") or ""),
                          result_kind=str(entry.get("result_kind") or "results"))
            opts = with_overrides(options, fields)
            if not selected(fields, opts):
                continue
            key = make_key(opts, fields, "{name}")
            fields["key"] = key
            hid = hypothesis_id(opts, fields, "{hypothesis}")
            family = str(render(opts.get("family") or ("{project}/{hypothesis}" if hid else "{project}/{result_kind}"),
                                {**fields, "hypothesis": hid}))
            metrics = metrics_from(entry.get("metrics") or {}, opts)
            if not metrics:
                self.skipped.append((key, "no numeric metrics in the log entry: nothing to validate"))
                continue
            oos = entry.get("oos")
            periods = periods_from(opts, fields)
            if periods is None:
                window = parse_window(entry.get("period"))
                if window:
                    periods = {"train" if oos is False else "test": list(window)}
            params = {"name": key, **{k: plain(entry[k]) for k in ("dataset", "period", "result_kind", "costs", "oos")
                                      if entry.get(k) not in (None, "")}}
            verdict = entry.get("verdict")
            tags = [entry.get("result_kind"), "oos" if oos else ("in-sample" if oos is False else None),
                    f"source-verdict:{_slug(verdict)}" if verdict else None, *(opts.get("tags") or [])]
            notes = "; ".join(f"{label}: {entry[k]}" for k, label in (
                ("verdict", "Source verdict"), ("dataset", "Dataset"), ("period", "Period"), ("costs", "Costs"))
                if entry.get(k) not in (None, ""))
            source_hyp = fields["hypothesis"].strip()
            if source_hyp and source_hyp != hid:    # a description, not an id: keep the source's words
                notes = f"{notes}; Hypothesis (source): {source_hyp}" if notes else f"Hypothesis (source): {source_hyp}"
            logged = entry.get("logged")
            started = to_utc(str(logged)) if logged else file_time(file, "mtime")
            manifest = build_manifest(
                project=project, name=str(entry["name"]), key=key, family=family, params=params, metrics=metrics,
                hypothesis=hyps.spec(hid), periods=periods, ppy=_ppy(opts, fields), data=data,
                holdout=holdout_for(opts.get("holdout"), fields, priors, before=started), tags=tags,
                notes=f"Imported from {project}/{rel}. {notes}".strip() + extra_notes(opts, fields),
                started=started, model=entry.get("result_kind"),
                code={"repo": project, "source": rel, "language": opts.get("language", "python")},
                family_trials=family_trials_for(opts, family))
            yield manifest, root, {}


# ----------------------------------------------------------------------------- metrics-table


class MetricsTableAdapter(ProjectAdapter):
    """One record per row of a results table (scalar results: a test statistic, a reported Sharpe)."""

    name = "metrics-table"

    def inputs(self, root: str | Path, *, project: str | None = None, files: Any = None,
               **options: Any) -> list[Path]:
        return [*expand(Path(root), files), *ledger_inputs(Path(root), options)]

    def discover(self, root: str | Path, *, project: str | None = None, files: Any = None,
                 **options: Any) -> Iterator[Record]:
        root = Path(root)
        project = project or root.name
        paths = expand(root, files)
        if not paths:
            raise FileNotFoundError(f"no files match {files!r} under {root}")
        hyps = SourceHypotheses(root, project, options.get("prereg"))
        data = declared_data(options.get("data"), project)
        priors = prior_touches(root, options.get("holdout"))
        for path in paths:
            rel = path.relative_to(root).as_posix()
            ff = file_fields(rel, options.get("file_pattern"))
            if ff is None:
                continue
            table = read_table(path, options)
            base = {"project": project, "file": rel, "file_stem": path.stem, **ff}
            for i, row in enumerate(table.to_dict("records")):
                fields = {**base, **{str(k): plain(v) for k, v in row.items()}, "row": i}
                opts = with_overrides(options, fields)
                if not selected(fields, opts):
                    continue
                name_t = opts.get("name") or "{file_stem} row {row}"
                name = str(render(name_t, fields))
                fields["name"] = name
                key = make_key(opts, fields, "{file}::" + name_t)
                params = self._params(opts, fields, name_t)
                metrics = prefer_metrics(rename_metrics(self._metrics(opts, fields, params), opts.get("metrics_rename")),
                                         opts.get("metrics_prefer"))
                if not metrics:
                    self.skipped.append((key, "no numeric values in the row: nothing to validate"))
                    continue
                hid = hypothesis_id(opts, fields)
                family = str(render(opts.get("family") or "{project}/{file_stem}", {**fields, "hypothesis": hid}))
                started = started_at(opts.get("started_at"), fields, path)
                manifest = build_manifest(
                    project=project, name=name, key=key, family=family, params=params, metrics=metrics,
                    hypothesis=hyps.spec(hid), periods=periods_from(opts, fields), ppy=_ppy(opts, fields), data=data,
                    holdout=holdout_for(opts.get("holdout"), fields, priors, before=started),
                    tags=[render(t, fields) for t in opts.get("tags") or []],
                    notes=f"Imported from {project}/{rel}, row {i}." + extra_notes(opts, fields),
                    started=started,
                    model=render(opts.get("model"), fields) if opts.get("model") else None,
                    code={"repo": project, "source": rel, "language": opts.get("language", "python")},
                    family_trials=family_trials_for(opts, family))
                yield manifest, root, {}

    @staticmethod
    def _params(opts: dict[str, Any], fields: dict[str, Any], name_t: str) -> dict[str, Any]:
        spec = opts.get("params")
        if isinstance(spec, dict):
            out = {str(k): plain(render(v, fields)) for k, v in spec.items()}
        else:
            # default: the fields that identify the row (those its key or name is built from)
            names = spec if isinstance(spec, list) else [f for f in template_fields(opts.get("key") or name_t)
                                                         if f not in ("project", "file_stem")]
            out = {n: fields.get(n) for n in names}
        out.setdefault("file", fields["file"])
        return out

    @staticmethod
    def _metrics(opts: dict[str, Any], fields: dict[str, Any], params: dict[str, Any]) -> dict[str, float]:
        spec = opts.get("metrics")
        if isinstance(spec, dict):
            pairs = [(str(src), str(dst)) for src, dst in spec.items()]
        elif isinstance(spec, list):
            pairs = [(str(c), str(c)) for c in spec]
        else:
            skip = set(params) | {"row"}
            pairs = [(k, k) for k, v in fields.items() if k not in skip and number(v) is not None]
        out = {}
        for src, dst in pairs:
            value = number(fields.get(src))
            if value is not None:
                out[dst] = value
        return out


# ----------------------------------------------------------------------------- returns-table


def _date_column(df: pd.DataFrame, option: str | None) -> str:
    if option:
        if option not in df.columns:
            raise ManifestError(f"date column {option!r} not found; columns: {list(df.columns)[:12]}")
        return option
    for c in ("date", "Date", "DATE", "datetime", "timestamp", "month", "index", "Unnamed: 0"):
        if c in df.columns:
            return c
    first = df.columns[0]
    try:
        pd.to_datetime(df[first].head(20))
    except (ValueError, TypeError):
        raise ManifestError("no date column found; set date_column") from None
    return str(first)


def _to_dates(values: Any, fmt: str | None = None) -> pd.DatetimeIndex:
    s = pd.Series(values)
    if isinstance(s.dtype, pd.PeriodDtype):
        return pd.DatetimeIndex(s.dt.to_timestamp(how="end").dt.normalize())
    idx = pd.DatetimeIndex(pd.to_datetime(s, format=fmt))
    if idx.tz is not None:
        idx = idx.tz_convert("UTC").tz_localize(None)
    return idx


def _numeric(values: Any) -> np.ndarray:
    return pd.to_numeric(pd.Series(values), errors="coerce").to_numpy(dtype=float)


def series_in_file(path: Path, options: dict[str, Any], fields: dict[str, Any]) -> Iterator[tuple[str, pd.DataFrame]]:
    """(series name, frame with a net column and optional gross/cost/turnover) for each series in a file."""
    layout = options.get("layout", "wide")
    if layout == "json":
        obj = json.loads(path.read_text(encoding="utf-8"))
        index = _to_dates(dig(obj, options.get("dates_path", "dates")), options.get("date_format"))
        mapping = options.get("columns") or {"net": "net"}
        series = dig(obj, options.get("series_path", "series"))
        if isinstance(series, list):    # [{name: ..., weekly: [...]}, ...]: named by series_name
            label = options.get("series_name", "name")
            series = {str(s[label]): s for s in series if isinstance(s, dict) and s.get(label) is not None}
        for name, values in series.items():
            if isinstance(values, dict):
                cols = {t: _numeric(values[s]) for t, s in mapping.items() if s in values}
            else:
                cols = {"net": _numeric(values)}
            if "net" in cols and len(cols["net"]) == len(index):
                yield str(name), pd.DataFrame(cols, index=index)
        return
    df = read_table(path, options)
    dcol = _date_column(df, options.get("date_column"))
    if layout == "wide":
        index = _to_dates(df[dcol], options.get("date_format"))
        skip = {dcol, *(options.get("ignore_columns") or [])}
        for col in df.columns:
            if col in skip:
                continue
            values = _numeric(df[col])
            if np.isfinite(values).any():
                yield str(col), pd.DataFrame({"net": values}, index=index)
    elif layout == "single":
        mapping = options.get("columns") or {"net": "net"}
        if mapping.get("net") not in df.columns:
            raise ManifestError(f"{path.name}: no column {mapping.get('net')!r} for net returns (set columns.net)")
        index = _to_dates(df[dcol], options.get("date_format"))
        cols = {t: _numeric(df[s]) for t, s in mapping.items() if s in df.columns}
        yield str(render(options.get("series") or "{file_stem}", fields)), pd.DataFrame(cols, index=index)
    elif layout == "long":
        scol = options.get("series_column", "strategy")
        mapping = options.get("columns") or {"net": options.get("value_column", "net")}
        for name, g in df.groupby(scol, sort=True):
            cols = {t: _numeric(g[s]) for t, s in mapping.items() if s in g.columns}
            if "net" in cols:
                yield str(name), pd.DataFrame(cols, index=_to_dates(g[dcol], options.get("date_format")))
    else:
        raise ManifestError(f"unknown layout {layout!r} (wide, single, long, json)")


_MONEY = ("net", "gross", "cost", "benchmark")
_SCALE = {"decimal": 1.0, "percent": 0.01, "pct": 0.01, "bps": 1e-4, "bp": 1e-4}


def prepare_returns(frame: pd.DataFrame, options: dict[str, Any]) -> pd.DataFrame:
    f = frame.loc[~frame.index.isna()].sort_index(kind="mergesort").copy()
    money = [c for c in _MONEY if c in f.columns]
    transform = options.get("transform")
    if transform == "diff":            # cumulative P&L -> per-period P&L
        f[money] = f[money].diff()
    elif transform == "pct_change":    # wealth or equity curve -> returns
        f[money] = f[money].pct_change(fill_method=None)
    elif transform:
        raise ManifestError(f"unknown transform {transform!r} (diff, pct_change)")
    units = options.get("units", "decimal")
    if units == "pnl":
        capital = float(options.get("capital") or 0)
        if capital <= 0:
            raise ManifestError("units = 'pnl' needs a positive capital")
        f[money] = f[money] / capital
    elif units in _SCALE:
        if _SCALE[units] != 1.0:
            f[money] = f[money] * _SCALE[units]
    else:
        raise ManifestError(f"unknown units {units!r} (decimal, percent, bps, pnl)")
    if options.get("shift"):
        f.index = f.index + pd.tseries.frequencies.to_offset(options["shift"])
    period_end = options.get("period_end")
    if period_end == "month":
        f.index = f.index.to_period("M").to_timestamp(how="end").normalize()
    elif period_end == "day":
        f.index = f.index.normalize()
    f = f.dropna(subset=["net"])
    if f.index.has_duplicates:
        raise ManifestError("duplicate dates in the series (check period_end, or combine/keep for split files)")
    f.index = pd.DatetimeIndex(f.index).astype("datetime64[ns]")
    f.index.name = "date"
    return f


class ReturnsTableAdapter(ProjectAdapter):
    """One record per return series; qros recomputes every statistic from the series.

    Split files (a development and a validation file per configuration) are joined with ``combine``
    (the ``file_pattern`` fields that differ between the parts) and ``combine_windows`` maps each part
    to the train or test window, e.g. ``{dev = "train", val = "test"}``.
    """

    name = "returns-table"

    def inputs(self, root: str | Path, *, project: str | None = None, files: Any = None,
               **options: Any) -> list[Path]:
        return [*expand(Path(root), files), *ledger_inputs(Path(root), options)]

    def discover(self, root: str | Path, *, project: str | None = None, files: Any = None,
                 **options: Any) -> Iterator[Record]:
        root = Path(root)
        project = project or root.name
        paths = expand(root, files)
        if not paths:
            raise FileNotFoundError(f"no files match {files!r} under {root}")
        combine = list(options.get("combine") or [])
        groups: dict[tuple, list[tuple[Path, dict[str, Any]]]] = {}
        for path in paths:
            ff = file_fields(path.relative_to(root).as_posix(), options.get("file_pattern"))
            if ff is None:
                continue
            gkey = tuple(sorted((k, str(v)) for k, v in ff.items() if k not in combine)) if combine else \
                (("__file", path.relative_to(root).as_posix()),)
            groups.setdefault(gkey, []).append((path, ff))
        hyps = SourceHypotheses(root, project, options.get("prereg"))
        data = declared_data(options.get("data"), project)
        priors = prior_touches(root, options.get("holdout"))
        for members in groups.values():
            rels = [p.relative_to(root).as_posix() for p, _ in members]
            common = {k: v for k, v in members[0][1].items() if k not in combine}
            first = members[0][0]
            base = {"project": project, "file": rels[0] if len(rels) == 1 else " + ".join(rels),
                    "file_stem": first.stem, **common}
            parts: dict[str, list[tuple[str, pd.DataFrame]]] = {}
            for path, ff in members:
                label = "/".join(str(ff.get(c, "")) for c in combine) if combine else ""
                for series, frame in series_in_file(path, options, {**base, **ff, "file_stem": path.stem}):
                    parts.setdefault(series, []).append((label, frame))
            for series, pieces in parts.items():
                fields = {**base, "series": series, "strategy": series}
                opts = with_overrides(options, fields)
                if not selected(fields, opts):
                    continue
                frame, spans = self._join(pieces, opts.get("combine_keep", "first"))
                frame = prepare_returns(frame, opts)
                if len(frame) < int(opts.get("min_obs", 2)):
                    continue
                name_t = opts.get("name") or "{series}"
                name = str(render(name_t, fields))
                fields["name"] = name
                key = make_key(opts, fields, "{file}::{series}")
                hid = hypothesis_id(opts, fields)
                family = str(render(opts.get("family") or "{project}/{file_stem}", {**fields, "hypothesis": hid}))
                params = self._params(opts, fields)
                periods = periods_from(opts, fields)
                windows = opts.get("combine_windows") or {}
                if periods is None and windows:
                    periods = {}
                    for label, role in windows.items():
                        if label in spans:
                            periods[role] = [d.strftime("%Y-%m-%d") for d in spans[label]]
                span = (frame.index[0], frame.index[-1]) if len(frame) else None
                fkey = "series-" + sha256_json([key, series])[:16]
                ppy = _ppy(opts, fields)
                spec = {"frame": fkey, "date_column": "date", "columns": {c: c for c in frame.columns}}
                if ppy:
                    spec["periods_per_year"] = ppy
                started = started_at(opts.get("started_at"), fields, first)
                manifest = build_manifest(
                    project=project, name=name, key=key, family=family, params=params, returns=spec,
                    metrics=self._extra_metrics(opts, fields), hypothesis=hyps.spec(hid), periods=periods or None,
                    ppy=ppy, data=data, holdout=holdout_for(opts.get("holdout"), fields, priors, span, before=started),
                    tags=[render(t, fields) for t in opts.get("tags") or []],
                    notes=f"Imported from {project}/{base['file']}, series {series!r}." + extra_notes(opts, fields),
                    started=started,
                    model=render(opts.get("model"), fields) if opts.get("model") else None,
                    # files_sha256 is provenance only: it is not one of the code-hash keys, so a re-run that
                    # rewrites the file does not make the same configuration a new trial
                    code={"repo": project, "source": rels, "language": opts.get("language", "python"),
                          "files_sha256": {r: sha256_file(p) for r, (p, _) in zip(rels, members)}},
                    family_trials=family_trials_for(opts, family))
                yield manifest, root, {fkey: frame.reset_index()}

    @staticmethod
    def _join(pieces: list[tuple[str, pd.DataFrame]], keep: str) -> tuple[pd.DataFrame, dict[str, tuple]]:
        if len(pieces) == 1:
            frame = pieces[0][1]
            return frame, ({pieces[0][0]: (frame.index.min(), frame.index.max())} if len(frame) else {})
        tagged = [f.assign(__part=label) for label, f in pieces]
        joined = pd.concat(tagged).sort_index(kind="mergesort")
        joined = joined[~joined.index.duplicated(keep=keep)]
        spans = {}
        for label, grp in joined.groupby("__part", sort=False):
            spans[str(label)] = (grp.index.min(), grp.index.max())
        return joined.drop(columns="__part"), spans

    @staticmethod
    def _params(opts: dict[str, Any], fields: dict[str, Any]) -> dict[str, Any]:
        spec = opts.get("params")
        if isinstance(spec, dict):
            return {str(k): plain(render(v, fields)) for k, v in spec.items()}
        if isinstance(spec, list):
            return {n: fields.get(n) for n in spec}
        return {k: v for k, v in fields.items() if k not in ("project", "file_stem", "strategy", "name")}

    @staticmethod
    def _extra_metrics(opts: dict[str, Any], fields: dict[str, Any]) -> dict[str, float] | None:
        """Scalars the source reports next to the series (``metrics = {name: number or template}``)."""
        out = {}
        for k, v in (opts.get("metrics") or {}).items():
            try:
                value = float(render(v, fields))
            except (TypeError, ValueError):
                continue
            if math.isfinite(value):
                out[str(k)] = value
        return out or None


# ----------------------------------------------------------------------------- manifests


class ManifestsAdapter(ProjectAdapter):
    """Run manifests the repository writes itself. Hypothesis ids in them are the source's own: they
    are resolved against its pre-registration documents like the other adapters' ids. A ``holdout``
    in the connection applies to manifests that declare none (``opened: auto`` compares it with the
    manifest's test window).

    ``data_hash_mismatch``: a declared data file whose hash no longer matches fails the record
    (``"fail"``, the default); ``"declared"`` records the run at the version its manifest declares and
    says so in the experiment's notes and the sync's warnings (for a repository whose inputs changed
    after the runs it exported, e.g. a recalibration that has not been re-run yet)."""

    name = "manifests"

    def discover(self, root: str | Path, *, project: str | None = None,
                 files: Any = ("**/qros-run.json", "**/*_qros-run.json", "**/*.qros-run.json"),
                 **options: Any) -> Iterator[Record]:
        root = Path(root)
        project = project or root.name
        hyps = SourceHypotheses(root, project, options.get("prereg"))
        data = declared_data(options.get("data"), project)
        priors = prior_touches(root, options.get("holdout"))
        digests: dict[Path, str] = {}
        changed: dict[tuple[str, str, str, str], int] = {}
        for path in expand(root, files):
            rel = path.relative_to(root).as_posix()
            doc = json.loads(path.read_text(encoding="utf-8"))
            items = doc if isinstance(doc, list) else [doc]
            for i, m in enumerate(items):
                if not isinstance(m, dict):
                    continue
                m = json.loads(json.dumps(m))
                if m.get("project") and m["project"] != project:
                    m.setdefault("code", {})["source_project"] = m["project"]
                m["project"] = project
                exp = m.setdefault("experiment", {})
                exp.setdefault("key", rel if len(items) == 1 else f"{rel}#{i}")
                fields = {"project": project, "file": rel, "file_stem": path.stem, "name": exp.get("name"),
                          "family": exp.get("family"), **{f"param.{k}": plain(v)
                                                          for k, v in (m.get("params") or {}).items()}}
                opts = with_overrides(options, fields)
                if not selected(fields, opts):
                    continue
                if opts.get("family"):
                    exp["family"] = str(render(opts["family"], fields))
                hyp = exp.get("hypothesis")
                if isinstance(hyp, dict) and hyp.get("id") and not hyp.get("statement") \
                        and opts.get("hypothesis_ids", "source") == "source":
                    exp["hypothesis"] = {**hyps.spec(hyp["id"]), **{k: v for k, v in hyp.items() if k != "id"}}
                if data:
                    m["data"] = list(m.get("data") or []) + data
                if opts.get("tags"):
                    exp["tags"] = sorted({*exp.get("tags", []), *opts["tags"]})
                if exp.get("family") and family_trials_for(opts, exp["family"]):
                    exp["family_trials"] = family_trials_for(opts, exp["family"])
                if not m.get("started_at"):
                    m["started_at"] = started_at(opts.get("started_at"), fields, path)
                if opts.get("holdout") and not m.get("holdout"):
                    test = (m.get("periods") or {}).get("test")
                    span = (pd.Timestamp(test[0]), pd.Timestamp(test[1])) if test else None
                    m["holdout"] = holdout_for(opts["holdout"], fields, priors, span, before=m.get("started_at"))
                mode = opts.get("data_hash_mismatch", "fail")
                if mode not in ("fail", "declared"):
                    raise ManifestError(f"data_hash_mismatch must be 'fail' or 'declared', not {mode!r}")
                if mode == "declared":
                    keep_declared_versions(m, path.parent, digests, changed)
                yield m, path.parent, {}
        for (data_path, declared, now, why), n in sorted(changed.items()):
            self.notices.append(
                f"{n} manifest{'s' if n != 1 else ''} declare {data_path} at sha256 {declared}, but the file {why} "
                f"(now {now}): recorded at the declared version (data_hash_mismatch = \"declared\")")


def keep_declared_versions(m: dict[str, Any], base: Path, digests: dict[Path, str],
                           changed: dict[tuple[str, str, str, str], int]) -> None:
    """``data_hash_mismatch = "declared"``: a data file whose hash is no longer the one the manifest
    declares (it changed after the run, or only its line endings differ) is recorded at the declared
    version, as for a manifest that gives a hash without a path, instead of failing the record. The
    file on disk is not taken as the run's input; the experiment's notes say what changed."""
    notes = []
    for d in m.get("data") or []:
        if not (isinstance(d, dict) and d.get("path") and d.get("sha256")):
            continue
        file = (base / d["path"]).resolve()
        if not file.is_file():
            continue
        if file not in digests:
            digests[file] = sha256_file(file)
        declared = str(d["sha256"]).lower()
        if digests[file] == declared:
            continue
        variant = line_ending_variant(file, declared)
        why = f"differs from it only in line endings ({variant} gives the declared hash)" if variant \
            else "has changed since the run"
        changed[(d["path"], declared[:12], digests[file][:12], why)] = \
            changed.get((d["path"], declared[:12], digests[file][:12], why), 0) + 1
        notes.append(f"Data {d.get('role') or d.get('dataset')}: recorded at the declared version "
                     f"(sha256 {declared[:12]}); {d['path']} on disk {why} (now {digests[file][:12]}).")
        stable = f"{d['path']} on disk no longer has this hash; recorded at the declared version."
        d["notes"] = f"{d['notes']} {stable}" if d.get("notes") else stable
        d.pop("path")
    if notes:
        exp = m.setdefault("experiment", {})
        exp["notes"] = " ".join(filter(None, [exp.get("notes"), *notes]))


GENERIC_ADAPTERS: dict[str, type[ProjectAdapter]] = {
    RtsSdkAdapter.name: RtsSdkAdapter,
    MetricsTableAdapter.name: MetricsTableAdapter,
    ReturnsTableAdapter.name: ReturnsTableAdapter,
    ManifestsAdapter.name: ManifestsAdapter,
}
