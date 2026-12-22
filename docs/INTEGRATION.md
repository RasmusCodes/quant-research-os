# Integrating another repository

A project can report its experiments to quant-research-os without merging code bases. Pick the path
that fits; all of them end in the same registry records, metrics, validation and warnings.

| Path | Use when | Dependency on qros |
|---|---|---|
| 1. Managed runs | the strategy can be called as `module:function(ctx)` | the project imports qros |
| 2. Tracking API | the backtest runs in your own code or a notebook | the project imports qros |
| 3. Run manifests | any language (Rust, C++, Julia...) or no qros dependency wanted | none: write JSON + CSV |
| 4. Project adapters | the project already writes outputs in a known layout | none at all |
| 5. Connections and sync | many repositories feed one central registry, kept current | none at all |

## 1. Managed runs (strongest guarantees)

```python
# my_project/strategies.py
from qros import backtest_weights

def momentum(ctx):
    prices = ctx.data("prices")                 # the bound dataset version, hash-verified, holdout cut off
    fund = ctx.pit("fundamentals")              # audited point-in-time view
    lookback = ctx.param("lookback_months", 12)
    ...
    return backtest_weights(weights, returns, cost=10.0, lag=1)
```

```python
qros.run_experiment(reg, "my_project.strategies:momentum", params={"lookback_months": 12}, seed=1,
                    data={"prices": "dv:...", "fundamentals": "dv:..."},
                    periods=qros.Periods.of("2005:2014", "2015:2019"), hypothesis="H-001")
```

qros records the source-file hash and git state of the module, hides a sealed holdout from the
strategy, audits point-in-time access, and can re-run the experiment (`qros reproduce`).

## 2. Tracking API

```python
with qros.track("momentum 12-1", hypothesis="H-001", params={"lookback": 12}, seed=7,
                data={"prices": "dv:..."}, train="2005:2014", test="2015:2019",
                holdout="HO-01") as run:
    result = my_backtester.run(...)
    run.log_result(result)       # BacktestResult, a return Series, or a frame with net/gross/cost columns
```

The calling file's hash and git state are recorded. qros cannot hide data from code it does not run,
but it still detects results that reach into a sealed holdout (`HOLDOUT_IMPLICIT_ACCESS`).
`qros.adapters.register_returns(reg, name, returns, **same_kwargs)` does the same in one call.

## 3. Run manifests (any language)

A run writes its per-period returns and a `qros-run.json` manifest
([JSON Schema](../schemas/run-manifest.schema.json)):

```json
{
  "schema": "qros.run-manifest/1",
  "project": "my-sim",
  "experiment": {"name": "maker ladder step 7", "family": "rq1", "hypothesis": {"id": "H-003"}},
  "code": {"repo": "my-sim", "commit": "c9ae4d0", "dirty": false, "language": "rust",
           "command": ["target/release/sim", "--seed", "7"]},
  "params": {"gamma": 0.5},
  "seed": 7,
  "periods": {"train": ["2024-01-02", "2024-06-28"], "test": ["2024-07-01", "2024-12-31"]},
  "data": [{"role": "book", "dataset": "venue-l3", "path": "data/l3.jsonl", "sha256": "…"}],
  "results": {"returns": {"path": "returns.csv", "sha256": "…"}},
  "started_at": "2026-11-20T10:00:00Z"
}
```

`qros ingest qros-run.json` then:

1. checks the manifest against the schema rules and **verifies every declared SHA-256**, refusing the
   run if a file changed;
2. registers each input as a dataset version (stored, or by hash only for large or licensed files);
3. links or imports the hypothesis (an imported pre-registration date, `registered_at_claimed`, is kept
   as the source's claim and shown as *claimed* when it precedes the run; only registration in qros
   before the run passes the gate, and a run without a declared `started_at` cannot be shown to be
   pre-registered);
4. recomputes every metric from the returns file with the same code as native runs, validates the
   run against its family, and raises warnings.

Writers that need no qros install:

- **Python, stdlib only**: copy [`integrations/python/qros_emit.py`](../integrations/python/qros_emit.py)
  into the project.

  ```python
  from qros_emit import RunManifest, write_returns_csv
  write_returns_csv("out/returns.csv", dates, net, gross=gross, cost=cost)
  m = RunManifest("my-project", "momentum 12-1", family="momentum", seed=7, params={"lookback": 12},
                  train=("2005-01-01", "2014-12-31"), test=("2015-01-01", "2019-12-31"))
  m.add_data("prices", "equity-prices", "data/prices.csv")
  m.set_returns("out/returns.csv")
  m.write("out/qros-run.json")
  ```

- **Rust, zero dependencies**: [`integrations/rust/qros-manifest`](../integrations/rust/qros-manifest)
  (its own SHA-256 and JSON writer; `cargo run --example emit_run -- out` writes a complete example).

Runs with **scalar results only** (one simulated P&L, a forecast score) declare `results.metrics` and
optionally a `results.digest` that the program prints as JSON. They count as trials and get full
provenance; `qros reproduce <id> --cwd <project root>` re-runs `code.command` and compares the digest.

## 4. Project adapters

Adapters read a project's existing output files and turn each run into a manifest, importing nothing
from the project:

```
qros adapter --list
qros adapter rl-trading-lab ../rl-trading-lab --experiments main_spy,holdout_spy
qros adapter statarb ../statarb
qros adapter sports-quant ../sports-quant
qros adapter hft-sim ../hft-sim
```

| Adapter | Reads | Notes |
|---|---|---|
| `rl-trading-lab` | `runs/<experiment>/<run>/{config.json, eval.json, ledger_test.csv}` | one family per run group; `ret` is the net return; a run on several instruments (one book each, dates repeated) is scored on the equal-weight combination of its books, as the project's `test_ew_*` statistics; holdout runs open the project's 2019+ holdout |
| `statarb` | `results/dashboard/{books.json, daily_*.parquet}`, `reports/NN_preregistration.md` | one family per note; pre-registrations imported as hypotheses (their dates kept as claims) |
| `sports-quant` | `outputs/<league>/backtest_paths.parquet` | daily returns from bankroll paths |
| `hft-sim` | `reports/rqN.manifests.json`, `python/.cache/*.json` | scalar per-agent P&L; reproducible by re-running the recorded `hftsim run` command and comparing the event digest |

Writing a new adapter: subclass `qros.adapters.projects.ProjectAdapter`, implement `discover(root)`
to yield `(manifest_dict, base_dir, frames)` tuples, and register it in `ADAPTERS`. Implement
`inputs(root)` too, returning the files `discover` reads (found with globs or directory listings, none
opened), so that `qros sync` can skip the repository when none of them has changed.

## 5. Connections and sync (many repositories, one registry)

A connections file lists each repository, the adapter that reads it and the adapter's options; no
code is needed for the common layouts. `qros sync` reads every repository (read-only), registers what
is new or changed, and re-validates the affected families, so trial counts and multiple-testing
adjustments always span everything the registry has seen. A complete file:
[`examples/connections.example.toml`](../examples/connections.example.toml).

```toml
title = "Research registry"
registry = "registry"            # relative to this file
dashboard = "dashboard"          # `qros sync --dashboard` writes the static site here

[[connection]]
name = "weather-lab"
adapter = "terminal-sdk"              # results/terminal_experiments.json
root = "../weather-lab"
[connection.options]
key_sub = [['[-+]?\d+\.\d+%?', '#']]                         # names quote results: mask the numbers
metrics_prefer = { p_value = ["p_unadjusted", "p_value"] }   # qros adjusts the raw p itself

[[connection]]
name = "portfolio-lab"
adapter = "returns-table"        # one experiment per return series, re-scored by qros
root = "../portfolio-lab"
[connection.options]
files = ["results/E*/returns_*.csv"]
file_pattern = 'results/(?P<exp>E\d+)/returns_(?P<variant>[a-z_]+)\.csv$'
family = "{project}/{exp}-{variant}"
periods_per_year = 12
```

```
qros sync connections.toml --dry-run     # what would change; every record is checked, nothing written
qros sync connections.toml --dashboard   # sync, re-validate, rebuild the dashboard
qros sync connections.toml --status      # per connection: records, current, missing, failed, superseded
qros sync connections.toml --only portfolio-lab --retry-failed
qros sync connections.toml --full        # read every repository, also those whose files are unchanged
                                         # (with --dashboard: rewrite every dashboard file too)
```

A repository whose result files are unchanged is not read again. After a pass with no failures, the
sync stores each connection's input files with their sizes and modification times, together with the
connection's options and a fingerprint of the qros code that read them. The next sync compares only
those, which costs one directory listing instead of opening every file. Any difference (a file
rewritten, added or removed, an edited option, another qros version) means a full read. A file
written less than three seconds before a pass is not trusted to its timestamp, because file times can
have a coarse tick. Its connection is read again next time. Every built-in adapter lists its inputs except
`manifests`: the files a manifest refers to are only known by reading it, so manifest connections are
always read in full. `--full` reads everything regardless.

The dashboard export works the same way. An experiment's file is rewritten only when its content
changed: its key (recorded in the dashboard folder's `.qros-export.json`) is a hash of the file's
content apart from the equity series, plus the stored result and settings the series is drawn from,
so an unchanged experiment's stored result is not read again. The index and the audit log are always
rewritten, and a different qros version rewrites everything.

Generic adapters (templates are Python `str.format` strings over a record's fields; `{field:.8}` cuts
text):

| Adapter | Reads | One experiment per |
|---|---|---|
| `terminal-sdk` | the research-terminal SDK log `results/terminal_experiments.json` | logged result (its metrics, period, hypothesis id, verdict) |
| `metrics-table` | rows of CSV, TSV, Parquet, JSON or JSONL (`json_path` selects a list or an object of records) | row: reported statistics |
| `returns-table` | return series: `wide`, `single`, `long` or `json` layouts (JSON series as an object or a list named by `series_name`) | series: qros recomputes Sharpe, DSR, PBO and out-of-sample tests |
| `manifests` | run manifests the repository writes itself | manifest |

Options shared by all of them:

| Option | Meaning |
|---|---|
| `files`, `file_pattern` | globs under the root; named regex groups become fields (`(?P<exp>E\d+)`) |
| `include`, `exclude` | `{field: regex}` (all must match) or a list of them (any may match) |
| `name`, `key`, `key_sub`, `key_pattern` | the experiment's name and its stable identity in the source |
| `family`, `family_trials` | the multiple-testing family; configurations the source tried and did not keep (`{family = {external = N, note = "..."}}`) |
| `hypothesis`, `hypothesis_pattern`, `hypothesis_sub`, `prereg` | the source's hypothesis id, how to extract it, how to map it to the pre-registration's numbering, which documents hold it |
| `metrics`, `metrics_rename`, `metrics_prefer` | which numbers to keep and what to call them (`p_value`, `t_stat`, `sharpe`, `n_obs` are understood) |
| `columns_rename` | tables: rename columns first (`{"Unnamed: 0" = "method"}`) |
| `periods` / `period`, `periods_per_year` | train and test windows, fixed or templated (`["{start}", "{end}"]`), or a period label such as "2015-2026" |
| `holdout` | `{name, start, end, max_touches, opened = auto, ledger = {path, at, purpose, skip_latest}}`: the source's own record of earlier looks counts against the holdout |
| `data` | datasets behind the results, declared by name (qros holds no copy or hash; `licensed = true` keeps them out of anything published) |
| `notes`, `tags`, `overrides` | text added to each record; per-record options (`[{match = {...}, set = {...}}]`) |

The `manifests` adapter also takes `data_hash_mismatch`. A data file a manifest declares by path and
hash, whose hash on disk differs, fails the record by default (`"fail"`); the error says when the only
difference is line endings (a checkout with another `core.autocrlf`). `"declared"` records such runs at
the version their manifest declares instead, as for a manifest that gives a hash without a path, and
says so in the experiment's notes and the sync's warnings. Use it for a repository whose inputs changed
after the runs it exported (a recalibration not re-run yet); its re-exported manifests supersede those
records at the next sync.

What a sync does with each record it finds:

- **new**: ingested and validated like any run;
- **unchanged** (same content hash; run times, names and notes do not count): left alone;
- **changed**: the new version is ingested and the old experiment **superseded** (kept, frozen, out
  of the trial count); if the configuration changed as well, the replaced one still counts as a trial;
- **gone** from the source: kept and still counted, marked missing;
- **failing**: recorded with its error and retried when its content changes (or `--retry-failed`); a
  record that never succeeded keeps only its latest failed attempt current, and its first success
  supersedes that attempt (a record that succeeded before keeps that version until a new one ingests);
- **skipped**: a source record with no numbers to validate (reported as a warning).

Imported hypotheses are registered in qros when first seen. A hypothesis the source dated earlier (the
git commit that first added its id to a pre-registration document) carries that date as a **claim**:
the pre-registration gate shows *claimed* when the claim precedes the run and *pass* only for
registration in qros before the run. A registry built by `qros sync` holds whatever the sources
derived from their data; keep it local when any source uses licensed data.

## Checklist for a new integration

1. Put each configuration of one idea in the same **family**, and declare configurations tried
   outside qros with `declare_external_trials`.
2. **Register the hypothesis first** (`qros hypothesis add ... --register`).
3. Record **windows** (train, test) and use a **sealed holdout** for the final test.
4. Declare **data** by path or hash, and flag datasets honestly (survivorship, adjustment, licence).
5. Record the **code version** (commit and dirty flag, or source hashes) and the **seed**.
6. Emit **gross and cost** columns when you have them: they enable the cost-sensitivity check.
