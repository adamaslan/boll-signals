# boll-signals — Project Instructions

`signals.py` is a self-contained signal catalog + detection engine (23 categories,
`ConfluenceRanker`, `MultiTimeframeOutlook`). Consolidates the signal types from
`docs/boll4-500b.md` / `docs/boll4-500c.md` plus 10 more from the sibling signal
projects.

## Running the app — always via mamba, env `fin-core`

**Never run `signals.py` with the bare system Python or `pip`.** Use the mamba
env `fin-core` for every invocation, test, and REPL session in this directory.

```bash
source /opt/homebrew/Caskroom/miniforge/base/etc/profile.d/conda.sh
mamba activate fin-core
cd ~/code/homebase/docs/boll-signals
python signals.py AAPL --period 3mo --interval 1h            # markdown report
python signals.py AAPL --period 3mo --interval 1h --format narrative  # prose analyst note + Investopedia links
python signals.py AAPL --period 3mo --interval 1h --format json
python signals.py AAPL --mtf                                  # multi-timeframe outlook
```

One-shot form (no activate):

```bash
mamba run -n fin-core python ~/code/homebase/docs/boll-signals/signals.py AAPL
```

### Why `fin-core`

Checked on 2026-08-28 against every local mamba env:

| Env | pandas | numpy | yfinance | Verdict |
|---|---|---|---|---|
| **fin-core** | **2.2.3** | **1.26.4** | **0.2.54** | ✅ stable, all deps present, runs warning-clean |
| base | 3.0.0 (pre-release) | 1.26.4 | 1.1.0 | avoid — pandas 3.x pre-release |
| signals-app | 3.0.5 (pre-release) | 2.5.2 | 1.6.0 | avoid — pandas 3.x pre-release |
| fin-ml | — | — | missing | no yfinance |
| auto1 / auto1-py312 | — | — | — | reserved for social-pr-autopilot (per SessionStart hook) |

`fin-core` is the only env with a **stable** pandas 2.x line plus a working
yfinance. `signals.py` only needs `pandas` + `numpy` (yfinance is optional, used
by `YFinanceFeed`), so if `fin-core` is ever unavailable, any env with stable
pandas 2.x + numpy works — but `fin-core` is the default.

## Report output → `scans2/`

`--format html|tsx|all` writes files to `scans2/` (created if absent) instead of
printing. Filenames are `{SYMBOL}_{YYYYmmdd-HHMMSS}.{ext}`, so repeated scans
accumulate rather than overwrite.

```bash
mamba run -n fin-core python signals.py AAPL --format all      # html + tsx + json + md
mamba run -n fin-core python signals.py AAPL --format html
mamba run -n fin-core python signals.py AAPL --format tsx --out-dir some/other/dir
```

`markdown`, `narrative`, and `json` still print to stdout unless `--out-dir` is passed.

- **narrative** — a descriptive, prose-style analyst note (`render_narrative`): a
  verdict sentence, signals grouped into thematic sections (Trend & Structure,
  Momentum & Oscillators, Price Action & Range, Volume & Volatility,
  Candlesticks), each fired category linked to its **Investopedia** reference via
  `INDICATOR_REFERENCE`, and a 5-paragraph footer explaining the scoring
  mechanics. Written as `{SYMBOL}_{stamp}.narrative.md` under `--format all`.
  Every `Category` must have an `INDICATOR_REFERENCE` row — `test_signals.py`
  enforces this.

- **HTML** — standalone, no external assets (inlined CSS, inline-SVG sparkline),
  light/dark via `prefers-color-scheme`. Opens offline from `file://`.
- **TSX** — a self-contained React component with the payload embedded as a
  typed `const`. No props, no fetching, scoped `sr-` classnames. Drop it into
  any React app: `import SignalReport from "./scans2/AAPL_….tsx"`.

Both are generated from the same `run_to_json_dict` payload, so they cannot
drift apart.

### Verifying generated output

The renderers are covered by `TestRenderers` in the pytest suite, but the two
checks that actually matter run outside pytest:

```bash
# TSX must type-check under strict mode
cd /tmp && mkdir -p tsxcheck && cd tsxcheck
npm i --no-audit --no-fund typescript@5 @types/react@18
cp ~/code/homebase/docs/boll-signals/scans2/*.tsx Report.tsx
./node_modules/.bin/tsc --noEmit Report.tsx --jsx react-jsx --strict \
  --target ES2020 --lib ES2020,DOM --moduleResolution bundler --module ESNext --skipLibCheck
```

The TSX deliberately does **not** end with `as ScanPayload`. That assertion once
hid a real mismatch (the `bar_confluence` interface listed 3 fields while the
Python payload emitted 10). Without it, any drift between `run_to_json_dict` and
the TS interfaces fails the type-check — which is the point. If you change the
payload shape, update `ScanPayload` and re-run `tsc`.

## Tests

`test_signals.py` — 57 tests in 5 classes, all on seeded synthetic data (no
network, no yfinance):

```bash
mamba run -n fin-core python -m pytest test_signals.py -q
```

| Class | Covers |
|---|---|
| `TestConfluenceRanker` | scoring table, TRENDING sign-from-name, bias threshold exclusivity, HIGH-confidence majority gate, empty/generator input |
| `TestOHLCVValidation` | what `validate_ohlcv` repairs (sort, dedupe, coerce) vs. refuses (missing cols, >50% corrupt) |
| `TestDetectorContract` | signal well-formedness, **no look-ahead**, detector failure isolation, all new categories reachable |
| `TestEndToEndRun` | bar accounting, latest-bar consistency, strict-JSON output, feed injection |
| `TestRenderers` | HTML self-containment + escaping, TSX payload validity, `write_reports` dispatch, filename sanitisation |

The no-look-ahead test (`test_detectors_never_read_beyond_the_current_bar`) is
the highest-value one: it asserts signals for bars `0..k` are byte-identical
whether or not bars `k+1..` exist. Misaligned rolling windows and future-keyed
caches show up there and nowhere else.

### Verifying without network (synthetic OHLCV)

`SignalDetector.run_on_frame(df, ...)` takes a DataFrame directly, so tests don't
need yfinance. Run the smoke test with warnings-as-errors:

```bash
mamba run -n fin-core python -W error::FutureWarning -c "
import numpy as np, pandas as pd, signals as S
rng = np.random.default_rng(0); n = 500
idx = pd.date_range('2026-01-01', periods=n, freq='h', tz='America/New_York')
w = np.cumsum(rng.normal(0.03, 1.2, n)) + 120
hi = w + np.abs(rng.normal(0, .6, n)); lo = w - np.abs(rng.normal(0, .6, n))
c = np.clip(w + rng.normal(0, .3, n), lo, hi); o = np.clip(np.roll(c, 1), lo, hi); o[0] = c[0]
df = pd.DataFrame({'Open':o,'High':hi,'Low':lo,'Close':c,'Volume':rng.integers(8e5,6e6,n).astype(float)}, index=idx)
run = S.SignalDetector(warmup_bars=380).run_on_frame(df, symbol='X', period='syn', interval='1h')
print('OK', len(run.historical_signals), 'signals /', len({s.category.value for s in run.historical_signals}), 'categories')
"
```

## Adding a new signal category

1. Add a `Category` enum member.
2. Add its parameter grid to the constants block (no magic numbers inline).
3. Add vectorised indicator math as a `_helper(...)` and wire its columns into
   `compute_indicators` via the single-`dict` → `pd.concat` path (never
   `out[col] = ...` in a loop — that fragments the frame).
4. Add a `detect_<name>(row, prev, ts) -> list[Signal]` following the existing
   detectors' signature and early-return idiom.
5. Register it in `SignalDetector._detect_at_bar`'s `detectors` tuple.
6. Re-run the synthetic smoke test above and confirm the new category fires.
