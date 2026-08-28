# boll-signals

A self-contained technical-analysis **signal catalog and detection engine** in a
single Python module ([`signals.py`](signals.py)). It computes derived indicator
columns from an OHLCV price history, runs 23 categories of bar-by-bar signal
detectors, and aggregates each bar's signals into a net bias / confidence score
via a `ConfluenceRanker`. A `MultiTimeframeOutlook` helper blends confluence
scores across intervals for day-trade / swing / invest views.

## What's in the box

| File | Purpose |
|---|---|
| `signals.py` | The whole engine: indicator math, 23 detectors, `ConfluenceRanker`, `MultiTimeframeOutlook`, and five report renderers. |
| `test_signals.py` | 59 tests on seeded synthetic data — no network, no `yfinance`. |
| `scans2/` | Where `--out-dir` / `--format all` writes report files (accumulates, never overwrites). |

## Signal categories (23)

**Original 13** — `MA_CROSS`, `RSI`, `MACD`, `BB_BREAKOUT`, `VOLUME`,
`PRICE_ACTION`, `RANGE`, `MA_DISTANCE`, `SUPPORT_RESISTANCE`, `STOCHASTIC`,
`ADX`, `ICHIMOKU`, `OBV_CMF`.

**Plus 10** — `ATR` (volatility regime), `MOMENTUM` (multi-period ROC +
acceleration), `CANDLESTICK`, `SQUEEZE` (Bollinger-inside-Keltner), `VWAP`,
`CCI`, `MFI`, `WILLIAMS_R`, `AROON`, `PSAR`.

## Install

Only `pandas` + `numpy` are required. `yfinance` is optional — it's used solely
by `YFinanceFeed` for live data; the engine and tests run without it.

```bash
pip install pandas numpy yfinance
```

## Usage

```bash
# Prose analyst note with per-indicator Investopedia reference links
python signals.py AAPL --period 3mo --interval 1h --format narrative

# Terse markdown signal dump (default)
python signals.py AAPL --period 3mo --interval 1h

# Machine-readable
python signals.py AAPL --period 3mo --interval 1h --format json

# Standalone HTML / self-contained React (TSX) report files → scans2/
python signals.py AAPL --format html
python signals.py AAPL --format all          # md + narrative + json + html + tsx

# Multi-timeframe day/swing/invest outlook
python signals.py AAPL --mtf
```

### Output formats

| `--format` | Output |
|---|---|
| `markdown` | Signals grouped by category, headline confluence table. Prints to stdout. |
| `narrative` | Descriptive analyst note: verdict sentence, thematic sections (Trend & Structure, Momentum & Oscillators, Price Action & Range, Volume & Volatility, Candlesticks), each fired indicator linked to its Investopedia article, and a 5-paragraph footer explaining the scoring mechanics. |
| `json` | Full `run_to_json_dict` payload — the source both HTML and TSX render from, so they can't drift. |
| `html` | Standalone, no external assets. Inlined CSS, inline-SVG net-score sparkline, light/dark via `prefers-color-scheme`. Opens offline from `file://`. |
| `tsx` | A self-contained React component with the payload embedded as a typed `const`. No props, no fetching. |

## Library use

```python
import signals as S

detector = S.SignalDetector(warmup_bars=260)
run = detector.run("NVDA", period="3mo", interval="1h")

print(run.latest_confluence.bias, run.latest_confluence.net_score)
print(S.render_narrative(run))
```

`SignalDetector.run_on_frame(df, ...)` takes an OHLCV DataFrame directly, so no
data feed is needed for testing or when you already hold the bars.

## How the confluence score works

Each detector emits `Signal` objects tagged with a `Strength`
(`EXTREME BEARISH` … `NEUTRAL` … `EXTREME BULLISH`) and a `Category`. The
`ConfluenceRanker` maps each strength bucket to a point value (ordinary
directional signals ±1, `STRONG` ±2, `EXTREME` ±3; `NEUTRAL` / `TRENDING` /
`SIGNIFICANT` contribute ~0), sums the bullish and bearish sides, and reports:

- **net score** — bullish points minus bearish points
- **bias** — `BULLISH` / `BEARISH` / `NEUTRAL` by threshold
- **confidence** — `HIGH` needs a large `|net|` **and** the winning side to
  outnumber the losing side; `MEDIUM` needs only the score threshold
- **agreement ratio** — share of directional signals on the winning side

## Design constraints

- Single-responsibility functions, early returns, no magic numbers (parameter
  grids are module constants).
- Frozen dataclasses for the signal value objects.
- Vectorised indicator math; per-bar detection reads precomputed columns.
- **No look-ahead**: signals for bars `0..k` are byte-identical whether or not
  bars `k+1..` exist — asserted by `test_signals.py`.
- Detector failures are isolated: one detector raising on a bar never costs the
  other 22 categories.

## Tests

```bash
python -m pytest test_signals.py -q
```

## Disclaimer

Technical signals only. No fundamentals, news, earnings, or macro inputs. **Not
investment advice.**
