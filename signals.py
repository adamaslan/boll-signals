"""Signal catalog and detection engine — April 500 Edition.

Consolidates every signal type described in:
  - docs/boll4-500b.md  (Signal Guide — 13 categories, per-signal firing rules)
  - docs/boll4-500c.md  (ConfluenceRanker + multi-timeframe outlook)

Plus 10 further categories added by surveying the sibling signal projects
(signals-app's detector catalog, mcp-finance1's momentum/volatility_regime
modules, the single-file scan engine) and standard TA:
  ATR (volatility regime), MOMENTUM (multi-period ROC), CANDLESTICK,
  SQUEEZE (Bollinger/Keltner), VWAP, CCI, MFI, WILLIAMS_R, AROON, PSAR.

This module is self-contained. It computes the derived indicator columns,
runs all 23 signal-category detectors bar-by-bar over a price history, and
aggregates the per-bar signal list into a net bias / confidence score via
``ConfluenceRanker``. A ``MultiTimeframeOutlook`` helper blends confluence
scores across intervals for day-trade / swing / invest views.

Design goals (per user's Python guidelines):
  - Single-responsibility functions, early returns, no magic numbers.
  - Frozen dataclasses for the signal value objects.
  - Specific exceptions, dependency injection for the data feed.
  - Vectorised indicator math; per-bar detection reads precomputed columns.

Dependencies: pandas, numpy. yfinance is optional (only for ``YFinanceFeed``).
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Iterable, Protocol, Sequence

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------
class SignalError(Exception):
    """Base error for the signal engine."""


class DataFeedError(SignalError):
    """Raised when the price data feed fails or returns unusable data."""


class InsufficientHistoryError(SignalError):
    """Raised when there are not enough bars to compute the requested signals."""

    def __init__(self, needed: int, available: int) -> None:
        self.needed = needed
        self.available = available
        super().__init__(f"need >= {needed} bars, got {available}")


class InvalidPriceDataError(SignalError):
    """Raised when the OHLCV frame is structurally unusable.

    Distinct from :class:`InsufficientHistoryError`: the data is malformed
    (missing columns, non-monotonic index, High < Low, non-positive prices),
    not merely too short.
    """


# ---------------------------------------------------------------------------
# Enums & value objects
# ---------------------------------------------------------------------------
class Strength(str, Enum):
    """Signal strength buckets. String values match the markdown docs exactly."""

    EXTREME_BULLISH = "EXTREME BULLISH"
    STRONG_BULLISH = "STRONG BULLISH"
    BULLISH = "BULLISH"
    TRENDING = "TRENDING"
    NEUTRAL = "NEUTRAL"
    SIGNIFICANT = "SIGNIFICANT"
    BEARISH = "BEARISH"
    STRONG_BEARISH = "STRONG BEARISH"
    EXTREME_BEARISH = "EXTREME BEARISH"


class Category(str, Enum):
    """Signal categories.

    The first 13 are the original Signal Guide set (boll4-500b.md). The next 10
    were added by surveying sibling projects (signals-app's detector catalog,
    mcp-finance1's momentum/volatility_regime modules, the single-file engine's
    pivot/ATR blocks) plus standard TA:
      ATR, MOMENTUM (multi-period ROC), CANDLESTICK, SQUEEZE (BB/Keltner),
      VWAP, CCI, MFI, WILLIAMS_R, AROON, PSAR.
    """

    # --- original 13 ---
    MA_CROSS = "MA_CROSS"
    RSI = "RSI"
    MACD = "MACD"
    BB_BREAKOUT = "BB_BREAKOUT"
    VOLUME = "VOLUME"
    PRICE_ACTION = "PRICE_ACTION"
    RANGE = "RANGE"
    MA_DISTANCE = "MA_DISTANCE"
    SUPPORT_RESISTANCE = "SUPPORT_RESISTANCE"
    STOCHASTIC = "STOCHASTIC"
    ADX = "ADX"
    ICHIMOKU = "ICHIMOKU"
    OBV_CMF = "OBV_CMF"

    # --- 10 new categories ---
    ATR = "ATR"                    # volatility regime + expansion/contraction
    MOMENTUM = "MOMENTUM"          # multi-period ROC, acceleration, consistency
    CANDLESTICK = "CANDLESTICK"   # doji, hammer, shooting star, engulfing, marubozu
    SQUEEZE = "SQUEEZE"           # Bollinger-inside-Keltner squeeze + fire
    VWAP = "VWAP"                 # rolling VWAP position, cross, stretch
    CCI = "CCI"                   # Commodity Channel Index extremes + zero cross
    MFI = "MFI"                   # Money Flow Index (volume-weighted RSI)
    WILLIAMS_R = "WILLIAMS_R"     # Williams %R OB/OS + midline
    AROON = "AROON"              # Aroon up/down cross + strong-trend + consolidation
    PSAR = "PSAR"                # Parabolic SAR flip + trend state


@dataclass(frozen=True)
class Signal:
    """One detected signal on one bar."""

    signal: str
    description: str
    strength: Strength
    category: Category
    value: float
    timestamp: str

    def as_dict(self) -> dict:
        """JSON-safe mapping.

        ``value`` is emitted as ``None`` rather than ``NaN``/``Infinity`` when
        non-finite: ``json.dumps`` writes those as bare literals that are not
        valid JSON and blow up strict parsers on the consuming end.
        """
        return {
            "signal": self.signal,
            "description": self.description,
            "strength": self.strength.value,
            "category": self.category.value,
            "value": _json_safe_number(self.value),
            "timestamp": self.timestamp,
        }


def _json_safe_number(value: float | None, digits: int = 6) -> float | None:
    """Round a float for JSON, mapping ``None``/NaN/±Inf to ``None``."""
    if value is None:
        return None
    try:
        as_float = float(value)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(as_float):
        return None
    return round(as_float, digits)


# ---------------------------------------------------------------------------
# Parameter grids (from the Signal Guide) — no magic numbers inline
# ---------------------------------------------------------------------------
MA_CROSS_PAIRS: tuple[tuple[int, int], ...] = (
    (5, 10), (5, 20), (5, 50),
    (10, 20), (10, 50), (10, 100),
    (20, 50), (20, 100), (20, 200),
    (50, 100), (50, 200),
)
GOLDEN_DEATH_PAIR = (50, 200)

RSI_PERIODS: tuple[int, ...] = (5, 10, 14, 20, 30, 40, 50)
RSI_OS_OB_PAIRS: tuple[tuple[int, int], ...] = ((20, 80), (25, 75), (30, 70), (35, 65))
RSI_MIDLINE = 50.0

MACD_PARAM_SETS: tuple[tuple[int, int, int], ...] = (
    (12, 26, 9), (10, 20, 5), (19, 39, 9), (20, 50, 10),
)

BB_PERIODS: tuple[int, ...] = (10, 20, 30, 50)
BB_STDS: tuple[float, ...] = (1.5, 2.0, 2.5, 3.0)
BB_RIDING_CONSECUTIVE = 2

VOLUME_MA_PERIODS: tuple[int, ...] = (5, 10, 20, 50)
VOLUME_SPIKE_THRESHOLDS: tuple[float, ...] = (1.5, 2.0, 3.0)
VOLUME_LOW_THRESHOLDS: tuple[float, ...] = (0.3, 0.5, 0.7)
VOLUME_DIVERGENCE_LOOKBACK = 10

PRICE_ACTION_LOOKBACKS: tuple[int, ...] = (1, 5, 10, 20)
PRICE_ACTION_THRESHOLDS_PCT: tuple[float, ...] = (3.0, 5.0, 7.0, 10.0)
PRICE_ACTION_STRONG_MULTIPLE = 1.5

RANGE_LOOKBACKS: tuple[int, ...] = (20, 50, 100, 200, 252)
RANGE_PROXIMITY_PCT: tuple[float, ...] = (1.0, 2.0, 5.0)
RANGE_EXTREME_PROXIMITY_PCT = 1.0

MA_DISTANCE_PERIODS: tuple[int, ...] = (5, 10, 20, 30, 50, 100, 150, 200)
MA_DISTANCE_THRESHOLDS_PCT: tuple[float, ...] = (5.0, 10.0, 15.0, 20.0)

SR_PIVOT_WINDOWS: tuple[int, ...] = (5, 10, 15, 20)
SR_PROXIMITY_PCT: tuple[float, ...] = (0.5, 1.0, 1.5, 2.0)
SR_MAX_LEVELS_PER_SIDE = 5
SR_CLUSTER_TOLERANCE_PCT = 0.5
SR_CACHE_REFRESH_BARS = 20

STOCH_K_PERIOD = 14
STOCH_D_PERIOD = 3
STOCH_OVERSOLD = 20.0
STOCH_OVERBOUGHT = 80.0
STOCH_CROSS_OVERSOLD_ZONE = 30.0
STOCH_CROSS_OVERBOUGHT_ZONE = 70.0

ADX_PERIOD = 14
ADX_STRONG = 25.0
ADX_VERY_STRONG = 40.0

ICHIMOKU_TENKAN = 9
ICHIMOKU_KIJUN = 26
ICHIMOKU_SPAN_B = 52
ICHIMOKU_SHIFT = 26
ICHIMOKU_MIN_BARS = 52

OBV_EMA_PERIOD = 20
OBV_DIVERGENCE_LOOKBACK = 20
CMF_PERIOD = 20
CMF_STRONG_LEVEL = 0.1

# --- new category parameters -------------------------------------------------

# ATR — volatility regime (ATR as % of price) + expansion/contraction
ATR_PERIOD = 14
ATR_REGIME_MA_PERIOD = 50          # baseline for expansion/contraction comparison
ATR_PCT_LOW = 1.5                  # ATR% below this => LOW volatility regime
ATR_PCT_HIGH = 4.0                 # ATR% above this => HIGH volatility regime
ATR_EXPANSION_RATIO = 1.5         # ATR / ATR_MA above this => expansion
ATR_CONTRACTION_RATIO = 0.7      # ATR / ATR_MA below this => contraction

# MOMENTUM — rate-of-change across horizons + acceleration
MOMENTUM_LOOKBACKS: tuple[int, ...] = (5, 10, 20)
MOMENTUM_STRONG_PCT = 5.0         # |ROC| over a lookback beyond this => strong
MOMENTUM_ACCEL_LOOKBACK = 3       # bars used to measure momentum-of-momentum
MOMENTUM_CONSISTENCY_MIN = 0.8   # fraction of lookbacks agreeing in sign

# CANDLESTICK — single/two-bar reversal & continuation patterns
CANDLE_DOJI_BODY_MAX_PCT = 0.1    # body <= 10% of range => doji
CANDLE_HAMMER_WICK_RATIO = 2.0   # long wick >= 2x body
CANDLE_HAMMER_OPP_WICK_MAX = 0.3 # opposite wick <= 30% of range
CANDLE_MARUBOZU_BODY_MIN_PCT = 0.9  # body >= 90% of range

# SQUEEZE — Bollinger band inside Keltner channel (TTM-style)
SQUEEZE_BB_PERIOD = 20
SQUEEZE_BB_STD = 2.0
SQUEEZE_KC_PERIOD = 20
SQUEEZE_KC_ATR_MULT = 1.5

# VWAP — rolling (anchored-window) volume-weighted average price
VWAP_WINDOW = 20
VWAP_STRETCH_PCT = 2.0           # |close - vwap| / vwap beyond this => stretched

# CCI — Commodity Channel Index
CCI_PERIOD = 20
CCI_OVERBOUGHT = 100.0
CCI_OVERSOLD = -100.0
CCI_EXTREME = 200.0

# MFI — Money Flow Index (volume-weighted RSI)
MFI_PERIOD = 14
MFI_OVERBOUGHT = 80.0
MFI_OVERSOLD = 20.0
MFI_EXTREME_OB = 90.0
MFI_EXTREME_OS = 10.0

# WILLIAMS %R
WILLIAMS_PERIOD = 14
WILLIAMS_OVERBOUGHT = -20.0
WILLIAMS_OVERSOLD = -80.0
WILLIAMS_MIDLINE = -50.0

# AROON
AROON_PERIOD = 25
AROON_STRONG_LEVEL = 70.0
AROON_CONSOLIDATION_MAX = 50.0

# PSAR — Parabolic SAR
PSAR_AF_STEP = 0.02
PSAR_AF_MAX = 0.2


# ---------------------------------------------------------------------------
# Data feed abstraction (dependency injection)
# ---------------------------------------------------------------------------
class PriceDataFeed(Protocol):
    """Anything that returns an OHLCV DataFrame indexed by tz-aware datetime."""

    def fetch(self, symbol: str, period: str, interval: str) -> pd.DataFrame: ...


class YFinanceFeed:
    """Yahoo Finance feed. yfinance is imported lazily so this module loads without it."""

    _REQUIRED_COLS = ("Open", "High", "Low", "Close", "Volume")

    def fetch(self, symbol: str, period: str, interval: str) -> pd.DataFrame:
        try:
            import yfinance as yf
        except ImportError as exc:  # pragma: no cover - env dependent
            raise DataFeedError("yfinance not installed") from exc

        try:
            df = yf.download(
                symbol, period=period, interval=interval,
                auto_adjust=True, progress=False,
            )
        except Exception as exc:  # yfinance raises bare Exceptions
            raise DataFeedError(f"yfinance download failed for {symbol}: {exc}") from exc

        if df is None or df.empty:
            raise DataFeedError(f"no data returned for {symbol} {period}/{interval}")

        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)

        missing = [c for c in self._REQUIRED_COLS if c not in df.columns]
        if missing:
            raise DataFeedError(f"missing columns {missing} for {symbol}")

        return df[list(self._REQUIRED_COLS)].dropna()


# ---------------------------------------------------------------------------
# Indicator math (vectorised)
# ---------------------------------------------------------------------------
def _rsi(close: pd.Series, period: int) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    return (100.0 - 100.0 / (1.0 + rs)).fillna(100.0)


def _macd(close: pd.Series, fast: int, slow: int, signal: int) -> tuple[pd.Series, pd.Series, pd.Series]:
    ema_fast = close.ewm(span=fast, adjust=False).mean()
    ema_slow = close.ewm(span=slow, adjust=False).mean()
    macd_line = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal, adjust=False).mean()
    return macd_line, signal_line, macd_line - signal_line


def _bollinger(close: pd.Series, period: int, n_std: float) -> tuple[pd.Series, pd.Series, pd.Series]:
    mid = close.rolling(period).mean()
    sd = close.rolling(period).std(ddof=0)
    return mid + n_std * sd, mid, mid - n_std * sd


def _percent_b(close: pd.Series, upper: pd.Series, lower: pd.Series) -> pd.Series:
    width = (upper - lower).replace(0.0, np.nan)
    return (close - lower) / width


def _adx(high: pd.Series, low: pd.Series, close: pd.Series, period: int) -> tuple[pd.Series, pd.Series, pd.Series]:
    up_move = high.diff()
    down_move = -low.diff()
    plus_dm = np.where((up_move > down_move) & (up_move > 0.0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0.0), down_move, 0.0)

    tr = pd.concat(
        [(high - low), (high - close.shift()).abs(), (low - close.shift()).abs()],
        axis=1,
    ).max(axis=1)

    atr = tr.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    plus_di = 100.0 * pd.Series(plus_dm, index=high.index).ewm(
        alpha=1.0 / period, min_periods=period, adjust=False
    ).mean() / atr.replace(0.0, np.nan)
    minus_di = 100.0 * pd.Series(minus_dm, index=high.index).ewm(
        alpha=1.0 / period, min_periods=period, adjust=False
    ).mean() / atr.replace(0.0, np.nan)

    dx = 100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0.0, np.nan)
    adx = dx.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    return adx.fillna(0.0), plus_di.fillna(0.0), minus_di.fillna(0.0)


def _stochastic(high: pd.Series, low: pd.Series, close: pd.Series, k_period: int, d_period: int) -> tuple[pd.Series, pd.Series]:
    lowest = low.rolling(k_period).min()
    highest = high.rolling(k_period).max()
    rng = (highest - lowest).replace(0.0, np.nan)
    k = 100.0 * (close - lowest) / rng
    return k, k.rolling(d_period).mean()


def _obv(close: pd.Series, volume: pd.Series) -> pd.Series:
    direction = np.sign(close.diff()).fillna(0.0)
    return (direction * volume).cumsum()


def _cmf(high: pd.Series, low: pd.Series, close: pd.Series, volume: pd.Series, period: int) -> pd.Series:
    rng = (high - low).replace(0.0, np.nan)
    mfm = ((close - low) - (high - close)) / rng
    mfv = (mfm * volume).fillna(0.0)
    return mfv.rolling(period).sum() / volume.rolling(period).sum().replace(0.0, np.nan)


def _ichimoku(high: pd.Series, low: pd.Series) -> tuple[pd.Series, pd.Series, pd.Series, pd.Series]:
    def _mid(n: int) -> pd.Series:
        return (high.rolling(n).max() + low.rolling(n).min()) / 2.0

    tenkan = _mid(ICHIMOKU_TENKAN)
    kijun = _mid(ICHIMOKU_KIJUN)
    span_a = ((tenkan + kijun) / 2.0).shift(ICHIMOKU_SHIFT)
    span_b = _mid(ICHIMOKU_SPAN_B).shift(ICHIMOKU_SHIFT)
    return tenkan, kijun, span_a, span_b


def _true_range(high: pd.Series, low: pd.Series, close: pd.Series) -> pd.Series:
    prev_close = close.shift()
    return pd.concat(
        [(high - low), (high - prev_close).abs(), (low - prev_close).abs()],
        axis=1,
    ).max(axis=1)


def _atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int) -> pd.Series:
    tr = _true_range(high, low, close)
    return tr.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()


def _roc(close: pd.Series, period: int) -> pd.Series:
    """Rate of change, percent."""
    base = close.shift(period)
    return 100.0 * (close - base) / base.replace(0.0, np.nan)


def _vwap_rolling(high: pd.Series, low: pd.Series, close: pd.Series, volume: pd.Series, window: int) -> pd.Series:
    typical = (high + low + close) / 3.0
    pv = (typical * volume).rolling(window).sum()
    vol_sum = volume.rolling(window).sum().replace(0.0, np.nan)
    return pv / vol_sum


def _cci(high: pd.Series, low: pd.Series, close: pd.Series, period: int) -> pd.Series:
    typical = (high + low + close) / 3.0
    sma = typical.rolling(period).mean()
    mean_dev = (typical - sma).abs().rolling(period).mean().replace(0.0, np.nan)
    return (typical - sma) / (0.015 * mean_dev)


def _mfi(high: pd.Series, low: pd.Series, close: pd.Series, volume: pd.Series, period: int) -> pd.Series:
    typical = (high + low + close) / 3.0
    raw_flow = typical * volume
    delta = typical.diff()
    pos_flow = raw_flow.where(delta > 0.0, 0.0).rolling(period).sum()
    neg_flow = raw_flow.where(delta < 0.0, 0.0).rolling(period).sum().replace(0.0, np.nan)
    ratio = pos_flow / neg_flow
    return (100.0 - 100.0 / (1.0 + ratio)).fillna(100.0)


def _williams_r(high: pd.Series, low: pd.Series, close: pd.Series, period: int) -> pd.Series:
    highest = high.rolling(period).max()
    lowest = low.rolling(period).min()
    rng = (highest - lowest).replace(0.0, np.nan)
    return -100.0 * (highest - close) / rng


def _aroon(high: pd.Series, low: pd.Series, period: int) -> tuple[pd.Series, pd.Series]:
    # np.argmax/argmin on an all-NaN window returns 0 without complaint, which
    # would read as "the extreme is at the oldest bar" — a real value. Return
    # NaN so the detector's own is-na guard skips the bar instead.
    def _bars_since_high(window: np.ndarray) -> float:
        if not np.isfinite(window).any():
            return float("nan")
        return float(period - (len(window) - 1 - int(np.nanargmax(window))))

    def _bars_since_low(window: np.ndarray) -> float:
        if not np.isfinite(window).any():
            return float("nan")
        return float(period - (len(window) - 1 - int(np.nanargmin(window))))

    span = period + 1
    up = 100.0 * high.rolling(span).apply(_bars_since_high, raw=True) / period
    down = 100.0 * low.rolling(span).apply(_bars_since_low, raw=True) / period
    return up, down


def _psar(high: pd.Series, low: pd.Series, af_step: float, af_max: float) -> tuple[pd.Series, pd.Series]:
    """Parabolic SAR. Returns (sar, is_uptrend) as aligned Series.

    PSAR is inherently sequential (each bar's SAR depends on the previous
    bar's), so unlike the other indicators it cannot be vectorised. Any NaN in
    the input would propagate through the whole remaining series via the
    accumulator, so bars with NaN high/low are skipped rather than folded in.
    """
    h = high.to_numpy(dtype=float)
    l = low.to_numpy(dtype=float)
    n = len(h)
    sar = np.full(n, np.nan)
    up = np.zeros(n, dtype=bool)
    if n < 2 or not (np.isfinite(h[:2]).all() and np.isfinite(l[:2]).all()):
        return pd.Series(sar, index=high.index), pd.Series(up, index=high.index)

    uptrend = h[1] >= h[0]
    af = af_step
    ep = h[1] if uptrend else l[1]
    sar[1] = l[0] if uptrend else h[0]

    for i in range(2, n):
        if not (np.isfinite(h[i]) and np.isfinite(l[i])):
            sar[i] = sar[i - 1]
            up[i] = uptrend
            continue
        prev_sar = sar[i - 1]
        cur = prev_sar + af * (ep - prev_sar)
        if uptrend:
            cur = min(cur, l[i - 1], l[i - 2])
            if l[i] < cur:
                uptrend = False
                cur = ep
                ep = l[i]
                af = af_step
            elif h[i] > ep:
                ep = h[i]
                af = min(af + af_step, af_max)
        else:
            cur = max(cur, h[i - 1], h[i - 2])
            if h[i] > cur:
                uptrend = True
                cur = ep
                ep = h[i]
                af = af_step
            elif l[i] < ep:
                ep = l[i]
                af = min(af + af_step, af_max)
        sar[i] = cur
        up[i] = uptrend

    return pd.Series(sar, index=high.index), pd.Series(up, index=high.index)


OHLCV_COLUMNS: tuple[str, ...] = ("Open", "High", "Low", "Close", "Volume")

#: Fraction of rows allowed to be dropped as unusable before we refuse the frame.
MAX_DROPPED_ROW_FRACTION = 0.5

#: Relative tolerance for the High/Low bracket check. Feeds round-trip prices
#: through strings and differing float precisions, so `High >= Close` can fail
#: by ~1e-14 on a bar that is perfectly valid. Comparing exactly would discard
#: real bars as corrupt.
OHLC_BRACKET_RTOL = 1e-9


def validate_ohlcv(df: pd.DataFrame, *, repair: bool = True) -> pd.DataFrame:
    """Validate and normalise an OHLCV frame before indicator computation.

    Every downstream detector assumes: the required columns exist and are
    numeric, the index is a strictly increasing DatetimeIndex, and each row is
    internally consistent (``Low <= Open/Close <= High``, positive prices,
    non-negative volume). Nothing upstream guarantees that — a feed can return
    an unsorted frame, duplicate timestamps from a vendor retry, or a row of
    NaNs on a halted session. Rolling windows and ``.shift()`` silently produce
    nonsense on such input rather than raising, so the failure would surface as
    wrong signals rather than an error.

    Args:
        df: Raw OHLCV frame.
        repair: When True, fix what is safely fixable (coerce numerics, sort the
            index, drop duplicate timestamps keeping the last, drop unusable
            rows). When False, any defect raises instead.

    Returns:
        A validated copy containing exactly ``OHLCV_COLUMNS``, sorted ascending
        by a unique DatetimeIndex.

    Raises:
        InvalidPriceDataError: If the frame is empty, is missing columns, has a
            non-datetime index, cannot be repaired, or would lose more than
            :data:`MAX_DROPPED_ROW_FRACTION` of its rows to repair.
    """
    if df is None or len(df) == 0:
        raise InvalidPriceDataError("empty OHLCV frame")

    missing = [c for c in OHLCV_COLUMNS if c not in df.columns]
    if missing:
        raise InvalidPriceDataError(f"missing required columns: {missing}")

    out = df.loc[:, list(OHLCV_COLUMNS)].copy()

    if not isinstance(out.index, pd.DatetimeIndex):
        try:
            out.index = pd.to_datetime(out.index)
        except (TypeError, ValueError) as exc:
            raise InvalidPriceDataError(f"index is not datetime-convertible: {exc}") from exc

    for col in OHLCV_COLUMNS:
        out[col] = pd.to_numeric(out[col], errors="coerce")

    original_rows = len(out)

    if out.index.has_duplicates:
        if not repair:
            raise InvalidPriceDataError("duplicate timestamps in index")
        out = out[~out.index.duplicated(keep="last")]

    if not out.index.is_monotonic_increasing:
        if not repair:
            raise InvalidPriceDataError("index is not monotonically increasing")
        out = out.sort_index()

    # A row is usable only if every price is present and positive, volume is
    # present and non-negative, and the bar's own high/low bracket its bodies.
    # The bracket checks carry a relative tolerance — see OHLC_BRACKET_RTOL.
    prices = out[["Open", "High", "Low", "Close"]]
    body_high = out[["Open", "Close"]].max(axis=1)
    body_low = out[["Open", "Close"]].min(axis=1)
    slack_high = body_high.abs() * OHLC_BRACKET_RTOL
    slack_low = body_low.abs() * OHLC_BRACKET_RTOL
    usable = (
        prices.notna().all(axis=1)
        & (prices > 0.0).all(axis=1)
        & out["Volume"].notna()
        & (out["Volume"] >= 0.0)
        & (out["High"] >= out["Low"] - out["Low"].abs() * OHLC_BRACKET_RTOL)
        & (out["High"] >= body_high - slack_high)
        & (out["Low"] <= body_low + slack_low)
    )

    if not bool(usable.all()):
        bad_count = int((~usable).sum())
        if not repair:
            raise InvalidPriceDataError(f"{bad_count} structurally invalid OHLCV rows")
        logger.warning("dropping %d structurally invalid OHLCV rows", bad_count)
        out = out.loc[usable]

    if len(out) == 0:
        raise InvalidPriceDataError("no usable rows remain after validation")

    dropped_fraction = 1.0 - (len(out) / original_rows)
    if dropped_fraction > MAX_DROPPED_ROW_FRACTION:
        raise InvalidPriceDataError(
            f"validation dropped {dropped_fraction:.0%} of rows "
            f"({original_rows} -> {len(out)}); data is unreliable"
        )

    return out


def compute_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of ``df`` with every derived column the detectors need.

    All derived columns are built into a dict first and joined in a single
    ``pd.concat`` so the frame is never fragmented by repeated inserts.

    Assumes ``df`` has already passed :func:`validate_ohlcv`.
    """
    close, high, low, volume = df["Close"], df["High"], df["Low"], df["Volume"]
    cols: dict[str, pd.Series] = {}

    all_ma_periods = sorted(
        {p for pair in MA_CROSS_PAIRS for p in pair}
        | set(MA_DISTANCE_PERIODS)
        | {10, 20, 50, 100, 200}
    )
    for p in all_ma_periods:
        cols[f"sma_{p}"] = close.rolling(p).mean()
        cols[f"ema_{p}"] = close.ewm(span=p, adjust=False).mean()

    for p in RSI_PERIODS:
        cols[f"rsi_{p}"] = _rsi(close, p)

    for fast, slow, sig in MACD_PARAM_SETS:
        m, s, h = _macd(close, fast, slow, sig)
        tag = f"{fast}_{slow}_{sig}"
        cols[f"macd_{tag}"], cols[f"macdsig_{tag}"], cols[f"macdhist_{tag}"] = m, s, h

    for p in BB_PERIODS:
        for sd in BB_STDS:
            u, m, l = _bollinger(close, p, sd)
            tag = f"{p}_{sd}"
            cols[f"bb_up_{tag}"], cols[f"bb_mid_{tag}"], cols[f"bb_low_{tag}"] = u, m, l
            cols[f"bb_pctb_{tag}"] = _percent_b(close, u, l)

    for p in VOLUME_MA_PERIODS:
        cols[f"vol_ma_{p}"] = volume.rolling(p).mean()

    for lb in RANGE_LOOKBACKS:
        cols[f"roll_high_{lb}"] = high.rolling(lb).max()
        cols[f"roll_low_{lb}"] = low.rolling(lb).min()

    cols["stoch_k"], cols["stoch_d"] = _stochastic(high, low, close, STOCH_K_PERIOD, STOCH_D_PERIOD)
    cols["adx"], cols["plus_di"], cols["minus_di"] = _adx(high, low, close, ADX_PERIOD)
    cols["ichi_tenkan"], cols["ichi_kijun"], cols["ichi_span_a"], cols["ichi_span_b"] = _ichimoku(high, low)

    obv = _obv(close, volume)
    cols["obv"] = obv
    cols["obv_ema"] = obv.ewm(span=OBV_EMA_PERIOD, adjust=False).mean()
    cols["cmf"] = _cmf(high, low, close, volume, CMF_PERIOD)

    # --- new categories ---

    # ATR + volatility regime
    atr = _atr(high, low, close, ATR_PERIOD)
    cols["atr"] = atr
    cols["atr_pct"] = 100.0 * atr / close.replace(0.0, np.nan)
    cols["atr_ma"] = atr.rolling(ATR_REGIME_MA_PERIOD).mean()

    # MOMENTUM — ROC per horizon + acceleration of the shortest horizon
    for lb in MOMENTUM_LOOKBACKS:
        cols[f"roc_{lb}"] = _roc(close, lb)
    shortest = MOMENTUM_LOOKBACKS[0]
    cols["roc_accel"] = cols[f"roc_{shortest}"] - cols[f"roc_{shortest}"].shift(MOMENTUM_ACCEL_LOOKBACK)

    # SQUEEZE — Bollinger vs Keltner
    sq_mid = close.rolling(SQUEEZE_BB_PERIOD).mean()
    sq_sd = close.rolling(SQUEEZE_BB_PERIOD).std(ddof=0)
    cols["sq_bb_up"] = sq_mid + SQUEEZE_BB_STD * sq_sd
    cols["sq_bb_low"] = sq_mid - SQUEEZE_BB_STD * sq_sd
    kc_mid = close.ewm(span=SQUEEZE_KC_PERIOD, adjust=False).mean()
    kc_atr = _atr(high, low, close, SQUEEZE_KC_PERIOD)
    cols["sq_kc_up"] = kc_mid + SQUEEZE_KC_ATR_MULT * kc_atr
    cols["sq_kc_low"] = kc_mid - SQUEEZE_KC_ATR_MULT * kc_atr

    # VWAP
    cols["vwap"] = _vwap_rolling(high, low, close, volume, VWAP_WINDOW)

    # CCI / MFI / Williams %R
    cols["cci"] = _cci(high, low, close, CCI_PERIOD)
    cols["mfi"] = _mfi(high, low, close, volume, MFI_PERIOD)
    cols["williams_r"] = _williams_r(high, low, close, WILLIAMS_PERIOD)

    # AROON
    cols["aroon_up"], cols["aroon_down"] = _aroon(high, low, AROON_PERIOD)

    # PSAR
    cols["psar"], cols["psar_up"] = _psar(high, low, PSAR_AF_STEP, PSAR_AF_MAX)

    derived = pd.DataFrame(cols, index=df.index)
    return pd.concat([df, derived], axis=1)


# ---------------------------------------------------------------------------
# Support / resistance pivot cache
# ---------------------------------------------------------------------------
def _cluster_levels(levels: Sequence[float], tolerance_pct: float) -> list[float]:
    if not levels:
        return []
    ordered = sorted(levels)
    clusters: list[list[float]] = [[ordered[0]]]
    for lvl in ordered[1:]:
        anchor = clusters[-1][0]
        if anchor > 0.0 and abs(lvl - anchor) / anchor <= tolerance_pct / 100.0:
            clusters[-1].append(lvl)
        else:
            clusters.append([lvl])
    return [float(np.mean(c)) for c in clusters]


def _find_pivots(
    high: np.ndarray, low: np.ndarray, window: int, upto: int
) -> tuple[list[float], list[float]]:
    """Vectorised pivot-high / pivot-low detection over ``[0, upto]``.

    A bar ``j`` is a pivot low when its Low is the minimum of the symmetric
    ``2*window+1`` bars centred on it (pivot high, symmetrically, for the max).
    Only bars whose full right-hand window has already closed are considered, so
    the result never depends on data after ``upto`` — no look-ahead.
    """
    span = 2 * window + 1
    last_confirmed = upto - window  # exclusive upper bound for centre index
    if last_confirmed <= window or len(high) < span:
        return [], []

    end = min(last_confirmed, len(high) - window)
    centres = np.arange(window, end)
    if centres.size == 0:
        return [], []

    # Rolling min/max over the symmetric window, evaluated at each centre.
    lo_view = np.lib.stride_tricks.sliding_window_view(low[: end + window], span)
    hi_view = np.lib.stride_tricks.sliding_window_view(high[: end + window], span)
    lo_view = lo_view[: centres.size]
    hi_view = hi_view[: centres.size]

    is_piv_low = low[centres] == lo_view.min(axis=1)
    is_piv_high = high[centres] == hi_view.max(axis=1)

    return (
        [float(v) for v in low[centres][is_piv_low]],
        [float(v) for v in high[centres][is_piv_high]],
    )


@dataclass
class SupportResistanceCache:
    """Pivot-based S/R levels, recomputed every ``SR_CACHE_REFRESH_BARS`` bars.

    The *pivot set* is what gets cached and periodically refreshed; the split
    into support (below price) vs resistance (above price) is recomputed on
    every call against the current bar's close. Caching the split too would
    misclassify levels for up to ``SR_CACHE_REFRESH_BARS`` bars whenever price
    crossed a level between refreshes — a level price has fallen through is
    resistance now, not support.
    """

    df: pd.DataFrame
    _pivot_lows: dict[int, list[float]] = field(default_factory=dict)
    _pivot_highs: dict[int, list[float]] = field(default_factory=dict)
    _valid_until: int = -1

    def levels_at(self, i: int) -> tuple[dict[int, list[float]], dict[int, list[float]]]:
        """Return ``(support, resistance)`` maps keyed by pivot window."""
        if i > self._valid_until:
            self._recompute(i)

        close_now = float(self.df["Close"].iloc[i])
        support: dict[int, list[float]] = {}
        resistance: dict[int, list[float]] = {}
        for w in SR_PIVOT_WINDOWS:
            below = [lv for lv in self._pivot_lows.get(w, ()) if lv < close_now]
            above = [lv for lv in self._pivot_highs.get(w, ()) if lv > close_now]
            support[w] = sorted(below, reverse=True)[:SR_MAX_LEVELS_PER_SIDE]
            resistance[w] = sorted(above)[:SR_MAX_LEVELS_PER_SIDE]
        return support, resistance

    def _recompute(self, i: int) -> None:
        high = self.df["High"].to_numpy(dtype=float)
        low = self.df["Low"].to_numpy(dtype=float)
        self._pivot_lows, self._pivot_highs = {}, {}

        for w in SR_PIVOT_WINDOWS:
            piv_low, piv_high = _find_pivots(high, low, w, i)
            self._pivot_lows[w] = _cluster_levels(piv_low, SR_CLUSTER_TOLERANCE_PCT)
            self._pivot_highs[w] = _cluster_levels(piv_high, SR_CLUSTER_TOLERANCE_PCT)

        self._valid_until = i + SR_CACHE_REFRESH_BARS - 1


# ---------------------------------------------------------------------------
# Per-category detectors
# ---------------------------------------------------------------------------
def _crossed_above(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_below(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


def _mk(name: str, desc: str, strength: Strength, cat: Category, value: float, ts: str) -> Signal:
    return Signal(name, desc, strength, cat, value, ts)


def detect_ma_cross(row: pd.Series, prev: pd.Series, ts: str) -> list[Signal]:
    out: list[Signal] = []
    for fast, slow in MA_CROSS_PAIRS:
        f_now, s_now = row.get(f"sma_{fast}"), row.get(f"sma_{slow}")
        f_prev, s_prev = prev.get(f"sma_{fast}"), prev.get(f"sma_{slow}")
        if pd.isna(f_now) or pd.isna(s_now) or pd.isna(f_prev) or pd.isna(s_prev):
            continue
        is_golden_death = (fast, slow) == GOLDEN_DEATH_PAIR
        if _crossed_above(f_prev, s_prev, f_now, s_now):
            name = "GOLDEN CROSS" if is_golden_death else f"{fast}/{slow} MA BULL CROSS"
            strength = Strength.STRONG_BULLISH if is_golden_death else Strength.BULLISH
            out.append(_mk(name, f"{fast}SMA crossed above {slow}SMA", strength, Category.MA_CROSS, float(f_now - s_now), ts))
        elif _crossed_below(f_prev, s_prev, f_now, s_now):
            name = "DEATH CROSS" if is_golden_death else f"{fast}/{slow} MA BEAR CROSS"
            strength = Strength.STRONG_BEARISH if is_golden_death else Strength.BEARISH
            out.append(_mk(name, f"{fast}SMA crossed below {slow}SMA", strength, Category.MA_CROSS, float(f_now - s_now), ts))
    return out


def detect_rsi(row: pd.Series, prev: pd.Series, ts: str) -> list[Signal]:
    out: list[Signal] = []
    for p in RSI_PERIODS:
        rsi_now, rsi_prev = row.get(f"rsi_{p}"), prev.get(f"rsi_{p}")
        if pd.isna(rsi_now):
            continue
        for os_level, ob_level in RSI_OS_OB_PAIRS:
            if rsi_now < os_level:
                out.append(_mk(f"RSI{p} OVERSOLD (<{os_level})", f"RSI({p}): {rsi_now:.1f}", Strength.BULLISH, Category.RSI, float(rsi_now), ts))
            if rsi_now > ob_level:
                out.append(_mk(f"RSI{p} OVERBOUGHT (>{ob_level})", f"RSI({p}): {rsi_now:.1f}", Strength.BEARISH, Category.RSI, float(rsi_now), ts))
        if not pd.isna(rsi_prev):
            if rsi_prev <= RSI_MIDLINE < rsi_now:
                out.append(_mk(f"RSI{p} CROSSED 50 BULL", f"RSI({p}): {rsi_now:.1f}", Strength.BULLISH, Category.RSI, float(rsi_now), ts))
            elif rsi_prev >= RSI_MIDLINE > rsi_now:
                out.append(_mk(f"RSI{p} CROSSED 50 BEAR", f"RSI({p}): {rsi_now:.1f}", Strength.BEARISH, Category.RSI, float(rsi_now), ts))
    return out


def detect_macd(row: pd.Series, prev: pd.Series, ts: str) -> list[Signal]:
    out: list[Signal] = []
    for fast, slow, sig in MACD_PARAM_SETS:
        tag = f"{fast}_{slow}_{sig}"
        m, s = row.get(f"macd_{tag}"), row.get(f"macdsig_{tag}")
        mp, sp = prev.get(f"macd_{tag}"), prev.get(f"macdsig_{tag}")
        h, hp = row.get(f"macdhist_{tag}"), prev.get(f"macdhist_{tag}")
        label = f"MACD({fast},{slow},{sig})"
        if None in (m, s, mp, sp) or pd.isna(m) or pd.isna(s) or pd.isna(mp) or pd.isna(sp):
            continue
        if _crossed_above(mp, sp, m, s):
            out.append(_mk(f"{label} BULL CROSS", f"MACD {m:.4f} > signal {s:.4f}", Strength.STRONG_BULLISH, Category.MACD, float(m - s), ts))
        elif _crossed_below(mp, sp, m, s):
            out.append(_mk(f"{label} BEAR CROSS", f"MACD {m:.4f} < signal {s:.4f}", Strength.STRONG_BEARISH, Category.MACD, float(m - s), ts))
        if _crossed_above(mp, 0.0, m, 0.0):
            out.append(_mk(f"{label} ZERO BULL CROSS", f"MACD {m:.4f} crossed above zero", Strength.BULLISH, Category.MACD, float(m), ts))
        elif _crossed_below(mp, 0.0, m, 0.0):
            out.append(_mk(f"{label} ZERO BEAR CROSS", f"MACD {m:.4f} crossed below zero", Strength.BEARISH, Category.MACD, float(m), ts))
        if not pd.isna(h) and not pd.isna(hp):
            if hp <= 0.0 < h:
                out.append(_mk(f"{label} HIST BULL", f"histogram {h:.4f} turned positive", Strength.BULLISH, Category.MACD, float(h), ts))
            elif hp >= 0.0 > h:
                out.append(_mk(f"{label} HIST BEAR", f"histogram {h:.4f} turned negative", Strength.BEARISH, Category.MACD, float(h), ts))
    return out


def detect_bb_breakout(row: pd.Series, prev: pd.Series, ts: str) -> list[Signal]:
    out: list[Signal] = []
    close = float(row["Close"])
    prev_close = float(prev["Close"]) if not pd.isna(prev["Close"]) else close
    for p in BB_PERIODS:
        for sd in BB_STDS:
            tag = f"{p}_{sd}"
            up, low, pctb = row.get(f"bb_up_{tag}"), row.get(f"bb_low_{tag}"), row.get(f"bb_pctb_{tag}")
            up_prev = prev.get(f"bb_up_{tag}")
            if pd.isna(up) or pd.isna(low):
                continue
            if close > up:
                out.append(_mk(f"ABOVE UPPER BB({p},{sd})", f"close {close:.2f} > upper {up:.2f}", Strength.EXTREME_BULLISH, Category.BB_BREAKOUT, close - float(up), ts))
                if not pd.isna(up_prev) and prev_close > up_prev:
                    out.append(_mk(f"BB({p},{sd}) RIDING UPPER BAND", "2 consecutive closes above upper band", Strength.STRONG_BULLISH, Category.BB_BREAKOUT, close - float(up), ts))
            if close < low:
                out.append(_mk(f"BELOW LOWER BB({p},{sd})", f"close {close:.2f} < lower {low:.2f}", Strength.EXTREME_BEARISH, Category.BB_BREAKOUT, close - float(low), ts))
            if not pd.isna(pctb):
                if pctb > 1.0:
                    out.append(_mk(f"BB({p},{sd}) %B > 1", f"%B {pctb:.2f}", Strength.BEARISH, Category.BB_BREAKOUT, float(pctb), ts))
                elif pctb < 0.0:
                    out.append(_mk(f"BB({p},{sd}) %B < 0", f"%B {pctb:.2f}", Strength.BULLISH, Category.BB_BREAKOUT, float(pctb), ts))
    return out


def detect_volume(df: pd.DataFrame, i: int, row: pd.Series, ts: str) -> list[Signal]:
    out: list[Signal] = []
    volume = float(row["Volume"])
    for p in VOLUME_MA_PERIODS:
        vma = row.get(f"vol_ma_{p}")
        if pd.isna(vma) or vma == 0.0:
            continue
        ratio = volume / float(vma)
        for t in VOLUME_SPIKE_THRESHOLDS:
            if ratio > t:
                out.append(_mk(f"VOLUME SPIKE >{t}x (MA{p})", f"vol/{p}MA = {ratio:.2f}", Strength.SIGNIFICANT, Category.VOLUME, ratio, ts))
        for t in VOLUME_LOW_THRESHOLDS:
            if ratio < t:
                out.append(_mk(f"LOW VOLUME <{t}x (MA{p})", f"vol/{p}MA = {ratio:.2f}", Strength.NEUTRAL, Category.VOLUME, ratio, ts))

    lb = VOLUME_DIVERGENCE_LOOKBACK
    if i >= lb:
        price_chg = float(df["Close"].iloc[i]) - float(df["Close"].iloc[i - lb])
        vol_chg = float(df["Volume"].iloc[i]) - float(df["Volume"].iloc[i - lb])
        if price_chg < 0.0 and vol_chg > 0.0:
            out.append(_mk("VOLUME BULLISH DIVERGENCE (10b)", "price down, volume up over 10 bars", Strength.BULLISH, Category.VOLUME, vol_chg, ts))
        elif price_chg > 0.0 and vol_chg < 0.0:
            out.append(_mk("VOLUME BEARISH DIVERGENCE (10b)", "price up, volume down over 10 bars", Strength.BEARISH, Category.VOLUME, vol_chg, ts))
    return out


def detect_price_action(df: pd.DataFrame, i: int, ts: str) -> list[Signal]:
    out: list[Signal] = []
    close_now = float(df["Close"].iloc[i])
    for lb in PRICE_ACTION_LOOKBACKS:
        if i < lb:
            continue
        base = float(df["Close"].iloc[i - lb])
        if base == 0.0:
            continue
        pct = 100.0 * (close_now - base) / base
        for t in PRICE_ACTION_THRESHOLDS_PCT:
            if pct > t:
                strength = Strength.STRONG_BULLISH if pct > t * PRICE_ACTION_STRONG_MULTIPLE else Strength.BULLISH
                out.append(_mk(f"GAIN >{t:g}% ({lb}b)", f"{pct:+.2f}% over {lb} bars", strength, Category.PRICE_ACTION, pct, ts))
            elif pct < -t:
                strength = Strength.STRONG_BEARISH if pct < -t * PRICE_ACTION_STRONG_MULTIPLE else Strength.BEARISH
                out.append(_mk(f"LOSS <-{t:g}% ({lb}b)", f"{pct:+.2f}% over {lb} bars", strength, Category.PRICE_ACTION, pct, ts))
    return out


def detect_range(row: pd.Series, ts: str) -> list[Signal]:
    out: list[Signal] = []
    close = float(row["Close"])
    for lb in RANGE_LOOKBACKS:
        roll_high, roll_low = row.get(f"roll_high_{lb}"), row.get(f"roll_low_{lb}")
        if not pd.isna(roll_high) and roll_high > 0.0:
            for prox in RANGE_PROXIMITY_PCT:
                if close >= roll_high * (1.0 - prox / 100.0):
                    strength = Strength.EXTREME_BULLISH if prox <= RANGE_EXTREME_PROXIMITY_PCT else Strength.BULLISH
                    out.append(_mk(f"WITHIN {prox:g}% OF {lb}b HIGH", f"close {close:.2f} vs high {roll_high:.2f}", strength, Category.RANGE, close - float(roll_high), ts))
        if not pd.isna(roll_low) and roll_low > 0.0:
            for prox in RANGE_PROXIMITY_PCT:
                if close <= roll_low * (1.0 + prox / 100.0):
                    strength = Strength.EXTREME_BEARISH if prox <= RANGE_EXTREME_PROXIMITY_PCT else Strength.BEARISH
                    out.append(_mk(f"WITHIN {prox:g}% OF {lb}b LOW", f"close {close:.2f} vs low {roll_low:.2f}", strength, Category.RANGE, close - float(roll_low), ts))
    return out


def detect_ma_distance(row: pd.Series, ts: str) -> list[Signal]:
    out: list[Signal] = []
    close = float(row["Close"])
    for p in MA_DISTANCE_PERIODS:
        sma = row.get(f"sma_{p}")
        if pd.isna(sma) or sma == 0.0:
            continue
        dist_pct = 100.0 * (close - float(sma)) / float(sma)
        for t in MA_DISTANCE_THRESHOLDS_PCT:
            if dist_pct > t:
                out.append(_mk(f">{t:g}% ABOVE {p}SMA", f"{dist_pct:+.2f}% from {p}SMA", Strength.BEARISH, Category.MA_DISTANCE, dist_pct, ts))
            elif dist_pct < -t:
                out.append(_mk(f">{t:g}% BELOW {p}SMA", f"{dist_pct:+.2f}% from {p}SMA", Strength.BULLISH, Category.MA_DISTANCE, dist_pct, ts))
    return out


def detect_support_resistance(row: pd.Series, sr_cache: SupportResistanceCache, i: int, ts: str) -> list[Signal]:
    out: list[Signal] = []
    close = float(row["Close"])
    support_map, resistance_map = sr_cache.levels_at(i)
    for w in SR_PIVOT_WINDOWS:
        for lvl in support_map.get(w, []):
            if lvl <= 0.0:
                continue
            for prox in SR_PROXIMITY_PCT:
                if abs(close - lvl) / lvl <= prox / 100.0:
                    out.append(_mk(f"NEAR SUPPORT (w={w}, prox={prox:g}%)", f"close {close:.2f} near support {lvl:.2f}", Strength.BULLISH, Category.SUPPORT_RESISTANCE, close - lvl, ts))
                    break
        for lvl in resistance_map.get(w, []):
            if lvl <= 0.0:
                continue
            for prox in SR_PROXIMITY_PCT:
                if abs(close - lvl) / lvl <= prox / 100.0:
                    out.append(_mk(f"NEAR RESISTANCE (w={w}, prox={prox:g}%)", f"close {close:.2f} near resistance {lvl:.2f}", Strength.BEARISH, Category.SUPPORT_RESISTANCE, close - lvl, ts))
                    break
    return out


def detect_stochastic(row: pd.Series, prev: pd.Series, ts: str) -> list[Signal]:
    out: list[Signal] = []
    k, d = row.get("stoch_k"), row.get("stoch_d")
    kp, dp = prev.get("stoch_k"), prev.get("stoch_d")
    if pd.isna(k) or pd.isna(d):
        return out
    if k < STOCH_OVERSOLD:
        out.append(_mk("STOCHASTIC OVERSOLD", f"%K {k:.1f}", Strength.BULLISH, Category.STOCHASTIC, float(k), ts))
    if k > STOCH_OVERBOUGHT:
        out.append(_mk("STOCHASTIC OVERBOUGHT", f"%K {k:.1f}", Strength.BEARISH, Category.STOCHASTIC, float(k), ts))
    if not pd.isna(kp) and not pd.isna(dp):
        if _crossed_above(kp, dp, k, d) and k < STOCH_CROSS_OVERSOLD_ZONE:
            out.append(_mk("STOCH BULL CROSS (OVERSOLD)", f"%K {k:.1f} crossed above %D in oversold", Strength.STRONG_BULLISH, Category.STOCHASTIC, float(k - d), ts))
        elif _crossed_below(kp, dp, k, d) and k > STOCH_CROSS_OVERBOUGHT_ZONE:
            out.append(_mk("STOCH BEAR CROSS (OVERBOUGHT)", f"%K {k:.1f} crossed below %D in overbought", Strength.STRONG_BEARISH, Category.STOCHASTIC, float(k - d), ts))
    return out


def detect_adx(row: pd.Series, ts: str) -> list[Signal]:
    out: list[Signal] = []
    adx, plus_di, minus_di = row.get("adx"), row.get("plus_di"), row.get("minus_di")
    if pd.isna(adx) or pd.isna(plus_di) or pd.isna(minus_di):
        return out
    up = plus_di > minus_di
    if adx > ADX_VERY_STRONG:
        name = "VERY STRONG UPTREND" if up else "VERY STRONG DOWNTREND"
        out.append(_mk(name, f"ADX {adx:.1f}", Strength.TRENDING, Category.ADX, float(adx), ts))
    elif adx > ADX_STRONG:
        name = "STRONG UPTREND" if up else "STRONG DOWNTREND"
        out.append(_mk(name, f"ADX {adx:.1f}", Strength.TRENDING, Category.ADX, float(adx), ts))
    return out


def detect_ichimoku(row: pd.Series, prev: pd.Series, ts: str) -> list[Signal]:
    out: list[Signal] = []
    close = float(row["Close"])
    tenkan, kijun = row.get("ichi_tenkan"), row.get("ichi_kijun")
    tp, kp = prev.get("ichi_tenkan"), prev.get("ichi_kijun")
    span_a, span_b = row.get("ichi_span_a"), row.get("ichi_span_b")
    if pd.isna(span_a) or pd.isna(span_b):
        return out

    kumo_top = max(float(span_a), float(span_b))
    kumo_bottom = min(float(span_a), float(span_b))
    if close > kumo_top:
        out.append(_mk("PRICE ABOVE KUMO", f"close {close:.2f} > cloud {kumo_top:.2f}", Strength.BULLISH, Category.ICHIMOKU, close - kumo_top, ts))
    elif close < kumo_bottom:
        out.append(_mk("PRICE BELOW KUMO", f"close {close:.2f} < cloud {kumo_bottom:.2f}", Strength.BEARISH, Category.ICHIMOKU, close - kumo_bottom, ts))
    else:
        out.append(_mk("PRICE INSIDE KUMO", f"close {close:.2f} inside cloud", Strength.NEUTRAL, Category.ICHIMOKU, 0.0, ts))

    if span_a > span_b:
        out.append(_mk("BULLISH KUMO", "SpanA > SpanB (green cloud)", Strength.BULLISH, Category.ICHIMOKU, float(span_a - span_b), ts))
    elif span_a < span_b:
        out.append(_mk("BEARISH KUMO", "SpanA < SpanB (red cloud)", Strength.BEARISH, Category.ICHIMOKU, float(span_a - span_b), ts))

    if not pd.isna(tenkan) and not pd.isna(kijun) and not pd.isna(tp) and not pd.isna(kp):
        if _crossed_above(tp, kp, tenkan, kijun):
            out.append(_mk("ICHIMOKU TK BULL CROSS", "Tenkan crossed above Kijun", Strength.STRONG_BULLISH, Category.ICHIMOKU, float(tenkan - kijun), ts))
        elif _crossed_below(tp, kp, tenkan, kijun):
            out.append(_mk("ICHIMOKU TK BEAR CROSS", "Tenkan crossed below Kijun", Strength.STRONG_BEARISH, Category.ICHIMOKU, float(tenkan - kijun), ts))
    return out


def detect_obv_cmf(df: pd.DataFrame, i: int, row: pd.Series, prev: pd.Series, ts: str) -> list[Signal]:
    out: list[Signal] = []
    obv, obv_ema = row.get("obv"), row.get("obv_ema")
    obv_prev, obv_ema_prev = prev.get("obv"), prev.get("obv_ema")
    cmf, cmf_prev = row.get("cmf"), prev.get("cmf")

    lb = OBV_DIVERGENCE_LOOKBACK
    if i >= lb and not pd.isna(obv):
        price_chg = float(df["Close"].iloc[i]) - float(df["Close"].iloc[i - lb])
        obv_chg = float(obv) - float(df["obv"].iloc[i - lb])
        if price_chg < 0.0 and obv_chg > 0.0:
            out.append(_mk("OBV BULLISH DIVERGENCE", "price fell, OBV rose over 20 bars", Strength.STRONG_BULLISH, Category.OBV_CMF, obv_chg, ts))
        elif price_chg > 0.0 and obv_chg < 0.0:
            out.append(_mk("OBV BEARISH DIVERGENCE", "price rose, OBV fell over 20 bars", Strength.BEARISH, Category.OBV_CMF, obv_chg, ts))

    if not pd.isna(obv) and not pd.isna(obv_ema) and not pd.isna(obv_prev) and not pd.isna(obv_ema_prev):
        if _crossed_above(obv_prev, obv_ema_prev, obv, obv_ema):
            out.append(_mk("OBV BULL CROSS EMA", "OBV crossed above its 20 EMA", Strength.BULLISH, Category.OBV_CMF, float(obv - obv_ema), ts))
        elif _crossed_below(obv_prev, obv_ema_prev, obv, obv_ema):
            out.append(_mk("OBV BEAR CROSS EMA", "OBV crossed below its 20 EMA", Strength.BEARISH, Category.OBV_CMF, float(obv - obv_ema), ts))

    if not pd.isna(cmf):
        if cmf > CMF_STRONG_LEVEL:
            out.append(_mk("CMF STRONG BUYING PRESSURE", f"CMF {cmf:.3f}", Strength.BULLISH, Category.OBV_CMF, float(cmf), ts))
        elif cmf < -CMF_STRONG_LEVEL:
            out.append(_mk("CMF STRONG SELLING PRESSURE", f"CMF {cmf:.3f}", Strength.BEARISH, Category.OBV_CMF, float(cmf), ts))
        if not pd.isna(cmf_prev):
            if cmf_prev <= 0.0 < cmf:
                out.append(_mk("CMF CROSSED POSITIVE", f"CMF {cmf:.3f}", Strength.BULLISH, Category.OBV_CMF, float(cmf), ts))
            elif cmf_prev >= 0.0 > cmf:
                out.append(_mk("CMF CROSSED NEGATIVE", f"CMF {cmf:.3f}", Strength.BEARISH, Category.OBV_CMF, float(cmf), ts))
    return out


# ===========================================================================
# NEW CATEGORY DETECTORS (10)
# ===========================================================================
def detect_atr(row: pd.Series, prev: pd.Series, ts: str) -> list[Signal]:
    """Volatility regime (NEUTRAL/SIGNIFICANT — direction-agnostic) + expansion."""
    out: list[Signal] = []
    atr_pct = row.get("atr_pct")
    atr_now, atr_ma = row.get("atr"), row.get("atr_ma")
    if not pd.isna(atr_pct):
        if atr_pct < ATR_PCT_LOW:
            out.append(_mk("LOW VOLATILITY REGIME", f"ATR {atr_pct:.2f}% of price", Strength.NEUTRAL, Category.ATR, float(atr_pct), ts))
        elif atr_pct > ATR_PCT_HIGH:
            out.append(_mk("HIGH VOLATILITY REGIME", f"ATR {atr_pct:.2f}% of price", Strength.SIGNIFICANT, Category.ATR, float(atr_pct), ts))
    if not pd.isna(atr_now) and not pd.isna(atr_ma) and atr_ma > 0.0:
        ratio = float(atr_now) / float(atr_ma)
        if ratio > ATR_EXPANSION_RATIO:
            out.append(_mk("ATR EXPANSION", f"ATR {ratio:.2f}x its {ATR_REGIME_MA_PERIOD}-bar MA", Strength.SIGNIFICANT, Category.ATR, ratio, ts))
        elif ratio < ATR_CONTRACTION_RATIO:
            out.append(_mk("ATR CONTRACTION", f"ATR {ratio:.2f}x its {ATR_REGIME_MA_PERIOD}-bar MA", Strength.NEUTRAL, Category.ATR, ratio, ts))
    return out


def detect_momentum(row: pd.Series, ts: str) -> list[Signal]:
    """Multi-period ROC, acceleration, and cross-horizon consistency."""
    out: list[Signal] = []
    rocs: dict[int, float] = {}
    for lb in MOMENTUM_LOOKBACKS:
        val = row.get(f"roc_{lb}")
        if pd.isna(val):
            continue
        rocs[lb] = float(val)
        if abs(val) > MOMENTUM_STRONG_PCT:
            if val > 0.0:
                out.append(_mk(f"STRONG MOMENTUM UP ({lb}b)", f"ROC {val:+.2f}%", Strength.STRONG_BULLISH, Category.MOMENTUM, val, ts))
            else:
                out.append(_mk(f"STRONG MOMENTUM DOWN ({lb}b)", f"ROC {val:+.2f}%", Strength.STRONG_BEARISH, Category.MOMENTUM, val, ts))

    if len(rocs) == len(MOMENTUM_LOOKBACKS):
        pos = sum(1 for v in rocs.values() if v > 0.0)
        neg = sum(1 for v in rocs.values() if v < 0.0)
        total = len(rocs)
        if pos / total >= MOMENTUM_CONSISTENCY_MIN:
            out.append(_mk("MOMENTUM ALIGNED BULLISH", f"{pos}/{total} horizons positive", Strength.BULLISH, Category.MOMENTUM, float(pos), ts))
        elif neg / total >= MOMENTUM_CONSISTENCY_MIN:
            out.append(_mk("MOMENTUM ALIGNED BEARISH", f"{neg}/{total} horizons negative", Strength.BEARISH, Category.MOMENTUM, float(neg), ts))

    accel = row.get("roc_accel")
    shortest = MOMENTUM_LOOKBACKS[0]
    roc_short = rocs.get(shortest)
    if not pd.isna(accel) and roc_short is not None:
        if accel > 0.0 and roc_short > 0.0:
            out.append(_mk("MOMENTUM ACCELERATING UP", f"Δ ROC{shortest} {accel:+.2f}pp", Strength.BULLISH, Category.MOMENTUM, float(accel), ts))
        elif accel < 0.0 and roc_short < 0.0:
            out.append(_mk("MOMENTUM ACCELERATING DOWN", f"Δ ROC{shortest} {accel:+.2f}pp", Strength.BEARISH, Category.MOMENTUM, float(accel), ts))
        elif accel > 0.0 and roc_short < 0.0:
            out.append(_mk("MOMENTUM REVERSING UP", f"Δ ROC{shortest} {accel:+.2f}pp", Strength.BULLISH, Category.MOMENTUM, float(accel), ts))
        elif accel < 0.0 and roc_short > 0.0:
            out.append(_mk("MOMENTUM REVERSING DOWN", f"Δ ROC{shortest} {accel:+.2f}pp", Strength.BEARISH, Category.MOMENTUM, float(accel), ts))
    return out


def detect_candlestick(row: pd.Series, prev: pd.Series, ts: str) -> list[Signal]:
    """Single- and two-bar candlestick patterns."""
    out: list[Signal] = []
    o, h, l, c = (float(row["Open"]), float(row["High"]), float(row["Low"]), float(row["Close"]))
    rng = h - l
    if rng <= 0.0:
        return out
    body = abs(c - o)
    upper_wick = h - max(o, c)
    lower_wick = min(o, c) - l
    body_frac = body / rng
    bullish_bar = c >= o

    if body_frac <= CANDLE_DOJI_BODY_MAX_PCT:
        out.append(_mk("DOJI", f"body {body_frac:.0%} of range", Strength.NEUTRAL, Category.CANDLESTICK, body_frac, ts))

    if body > 0.0 and lower_wick >= CANDLE_HAMMER_WICK_RATIO * body and upper_wick <= CANDLE_HAMMER_OPP_WICK_MAX * rng:
        out.append(_mk("HAMMER", "long lower wick, small body near high", Strength.BULLISH, Category.CANDLESTICK, lower_wick / rng, ts))
    if body > 0.0 and upper_wick >= CANDLE_HAMMER_WICK_RATIO * body and lower_wick <= CANDLE_HAMMER_OPP_WICK_MAX * rng:
        out.append(_mk("SHOOTING STAR", "long upper wick, small body near low", Strength.BEARISH, Category.CANDLESTICK, upper_wick / rng, ts))

    if body_frac >= CANDLE_MARUBOZU_BODY_MIN_PCT:
        name = "BULLISH MARUBOZU" if bullish_bar else "BEARISH MARUBOZU"
        strength = Strength.STRONG_BULLISH if bullish_bar else Strength.STRONG_BEARISH
        out.append(_mk(name, f"body {body_frac:.0%} of range", strength, Category.CANDLESTICK, body_frac, ts))

    po, pc = prev.get("Open"), prev.get("Close")
    if not pd.isna(po) and not pd.isna(pc):
        po, pc = float(po), float(pc)
        prev_bullish = pc >= po
        if bullish_bar and not prev_bullish and c >= po and o <= pc:
            out.append(_mk("BULLISH ENGULFING", "up bar engulfs prior down bar body", Strength.STRONG_BULLISH, Category.CANDLESTICK, body, ts))
        elif not bullish_bar and prev_bullish and o >= pc and c <= po:
            out.append(_mk("BEARISH ENGULFING", "down bar engulfs prior up bar body", Strength.STRONG_BEARISH, Category.CANDLESTICK, body, ts))
    return out


def detect_squeeze(row: pd.Series, prev: pd.Series, ts: str) -> list[Signal]:
    """TTM-style squeeze: Bollinger inside Keltner => energy building; release => fire."""
    out: list[Signal] = []
    bb_up, bb_low = row.get("sq_bb_up"), row.get("sq_bb_low")
    kc_up, kc_low = row.get("sq_kc_up"), row.get("sq_kc_low")
    if any(pd.isna(v) for v in (bb_up, bb_low, kc_up, kc_low)):
        return out
    in_squeeze = bb_up < kc_up and bb_low > kc_low

    pb_up, pb_low = prev.get("sq_bb_up"), prev.get("sq_bb_low")
    pk_up, pk_low = prev.get("sq_kc_up"), prev.get("sq_kc_low")
    prev_squeeze = (
        not any(pd.isna(v) for v in (pb_up, pb_low, pk_up, pk_low))
        and pb_up < pk_up and pb_low > pk_low
    )

    if in_squeeze:
        out.append(_mk("SQUEEZE ON", "Bollinger inside Keltner — volatility compressed", Strength.NEUTRAL, Category.SQUEEZE, float(bb_up - bb_low), ts))
    elif prev_squeeze:
        close = float(row["Close"])
        mid = (float(bb_up) + float(bb_low)) / 2.0
        if close >= mid:
            out.append(_mk("SQUEEZE FIRE UP", "squeeze released, close above band mid", Strength.STRONG_BULLISH, Category.SQUEEZE, close - mid, ts))
        else:
            out.append(_mk("SQUEEZE FIRE DOWN", "squeeze released, close below band mid", Strength.STRONG_BEARISH, Category.SQUEEZE, close - mid, ts))
    return out


def detect_vwap(row: pd.Series, prev: pd.Series, ts: str) -> list[Signal]:
    out: list[Signal] = []
    vwap, close = row.get("vwap"), float(row["Close"])
    vwap_prev, close_prev = prev.get("vwap"), prev.get("Close")
    if pd.isna(vwap) or vwap == 0.0:
        return out
    vwap = float(vwap)
    if close > vwap:
        out.append(_mk("PRICE ABOVE VWAP", f"close {close:.2f} > VWAP {vwap:.2f}", Strength.BULLISH, Category.VWAP, close - vwap, ts))
    else:
        out.append(_mk("PRICE BELOW VWAP", f"close {close:.2f} < VWAP {vwap:.2f}", Strength.BEARISH, Category.VWAP, close - vwap, ts))

    if not pd.isna(vwap_prev) and not pd.isna(close_prev):
        if _crossed_above(float(close_prev), float(vwap_prev), close, vwap):
            out.append(_mk("VWAP BULL CROSS", "price crossed above VWAP", Strength.STRONG_BULLISH, Category.VWAP, close - vwap, ts))
        elif _crossed_below(float(close_prev), float(vwap_prev), close, vwap):
            out.append(_mk("VWAP BEAR CROSS", "price crossed below VWAP", Strength.STRONG_BEARISH, Category.VWAP, close - vwap, ts))

    stretch_pct = 100.0 * (close - vwap) / vwap
    if stretch_pct > VWAP_STRETCH_PCT:
        out.append(_mk("STRETCHED ABOVE VWAP", f"{stretch_pct:+.2f}% from VWAP", Strength.BEARISH, Category.VWAP, stretch_pct, ts))
    elif stretch_pct < -VWAP_STRETCH_PCT:
        out.append(_mk("STRETCHED BELOW VWAP", f"{stretch_pct:+.2f}% from VWAP", Strength.BULLISH, Category.VWAP, stretch_pct, ts))
    return out


def detect_cci(row: pd.Series, prev: pd.Series, ts: str) -> list[Signal]:
    out: list[Signal] = []
    cci, cci_prev = row.get("cci"), prev.get("cci")
    if pd.isna(cci):
        return out
    cci = float(cci)
    if cci > CCI_EXTREME:
        out.append(_mk("CCI EXTREME OVERBOUGHT (>200)", f"CCI {cci:.0f}", Strength.EXTREME_BEARISH, Category.CCI, cci, ts))
    elif cci > CCI_OVERBOUGHT:
        out.append(_mk("CCI OVERBOUGHT (>100)", f"CCI {cci:.0f}", Strength.BEARISH, Category.CCI, cci, ts))
    elif cci < -CCI_EXTREME:
        out.append(_mk("CCI EXTREME OVERSOLD (<-200)", f"CCI {cci:.0f}", Strength.EXTREME_BULLISH, Category.CCI, cci, ts))
    elif cci < CCI_OVERSOLD:
        out.append(_mk("CCI OVERSOLD (<-100)", f"CCI {cci:.0f}", Strength.BULLISH, Category.CCI, cci, ts))

    if not pd.isna(cci_prev):
        if float(cci_prev) <= 0.0 < cci:
            out.append(_mk("CCI CROSSED ZERO BULL", f"CCI {cci:.0f}", Strength.BULLISH, Category.CCI, cci, ts))
        elif float(cci_prev) >= 0.0 > cci:
            out.append(_mk("CCI CROSSED ZERO BEAR", f"CCI {cci:.0f}", Strength.BEARISH, Category.CCI, cci, ts))
    return out


def detect_mfi(row: pd.Series, prev: pd.Series, ts: str) -> list[Signal]:
    out: list[Signal] = []
    mfi, mfi_prev = row.get("mfi"), prev.get("mfi")
    if pd.isna(mfi):
        return out
    mfi = float(mfi)
    if mfi > MFI_EXTREME_OB:
        out.append(_mk("MFI EXTREME OVERBOUGHT (>90)", f"MFI {mfi:.1f}", Strength.EXTREME_BEARISH, Category.MFI, mfi, ts))
    elif mfi > MFI_OVERBOUGHT:
        out.append(_mk("MFI OVERBOUGHT (>80)", f"MFI {mfi:.1f}", Strength.BEARISH, Category.MFI, mfi, ts))
    elif mfi < MFI_EXTREME_OS:
        out.append(_mk("MFI EXTREME OVERSOLD (<10)", f"MFI {mfi:.1f}", Strength.EXTREME_BULLISH, Category.MFI, mfi, ts))
    elif mfi < MFI_OVERSOLD:
        out.append(_mk("MFI OVERSOLD (<20)", f"MFI {mfi:.1f}", Strength.BULLISH, Category.MFI, mfi, ts))

    if not pd.isna(mfi_prev):
        if float(mfi_prev) <= MFI_OVERSOLD < mfi:
            out.append(_mk("MFI EXITING OVERSOLD", f"MFI {mfi:.1f}", Strength.BULLISH, Category.MFI, mfi, ts))
        elif float(mfi_prev) >= MFI_OVERBOUGHT > mfi:
            out.append(_mk("MFI EXITING OVERBOUGHT", f"MFI {mfi:.1f}", Strength.BEARISH, Category.MFI, mfi, ts))
    return out


def detect_williams_r(row: pd.Series, prev: pd.Series, ts: str) -> list[Signal]:
    out: list[Signal] = []
    wr, wr_prev = row.get("williams_r"), prev.get("williams_r")
    if pd.isna(wr):
        return out
    wr = float(wr)
    if wr > WILLIAMS_OVERBOUGHT:
        out.append(_mk("WILLIAMS %R OVERBOUGHT", f"%R {wr:.1f}", Strength.BEARISH, Category.WILLIAMS_R, wr, ts))
    elif wr < WILLIAMS_OVERSOLD:
        out.append(_mk("WILLIAMS %R OVERSOLD", f"%R {wr:.1f}", Strength.BULLISH, Category.WILLIAMS_R, wr, ts))

    if not pd.isna(wr_prev):
        if float(wr_prev) <= WILLIAMS_MIDLINE < wr:
            out.append(_mk("WILLIAMS %R CROSSED -50 BULL", f"%R {wr:.1f}", Strength.BULLISH, Category.WILLIAMS_R, wr, ts))
        elif float(wr_prev) >= WILLIAMS_MIDLINE > wr:
            out.append(_mk("WILLIAMS %R CROSSED -50 BEAR", f"%R {wr:.1f}", Strength.BEARISH, Category.WILLIAMS_R, wr, ts))
    return out


def detect_aroon(row: pd.Series, prev: pd.Series, ts: str) -> list[Signal]:
    out: list[Signal] = []
    up, down = row.get("aroon_up"), row.get("aroon_down")
    up_prev, down_prev = prev.get("aroon_up"), prev.get("aroon_down")
    if pd.isna(up) or pd.isna(down):
        return out
    up, down = float(up), float(down)

    if not pd.isna(up_prev) and not pd.isna(down_prev):
        if _crossed_above(float(up_prev), float(down_prev), up, down):
            out.append(_mk("AROON BULL CROSS", f"Aroon up {up:.0f} > down {down:.0f}", Strength.STRONG_BULLISH, Category.AROON, up - down, ts))
        elif _crossed_below(float(up_prev), float(down_prev), up, down):
            out.append(_mk("AROON BEAR CROSS", f"Aroon down {down:.0f} > up {up:.0f}", Strength.STRONG_BEARISH, Category.AROON, up - down, ts))

    if up > AROON_STRONG_LEVEL and down < (100.0 - AROON_STRONG_LEVEL):
        out.append(_mk("AROON STRONG UPTREND", f"Aroon up {up:.0f}", Strength.TRENDING, Category.AROON, up, ts))
    elif down > AROON_STRONG_LEVEL and up < (100.0 - AROON_STRONG_LEVEL):
        out.append(_mk("AROON STRONG DOWNTREND", f"Aroon down {down:.0f}", Strength.TRENDING, Category.AROON, down, ts))
    elif up < AROON_CONSOLIDATION_MAX and down < AROON_CONSOLIDATION_MAX:
        out.append(_mk("AROON CONSOLIDATION", f"up {up:.0f} / down {down:.0f} both weak", Strength.NEUTRAL, Category.AROON, 0.0, ts))
    return out


def detect_psar(row: pd.Series, prev: pd.Series, ts: str) -> list[Signal]:
    out: list[Signal] = []
    up_now, up_prev = row.get("psar_up"), prev.get("psar_up")
    sar, close = row.get("psar"), float(row["Close"])
    if up_now is None or pd.isna(sar):
        return out
    up_now = bool(up_now)

    if up_prev is not None and not pd.isna(up_prev):
        up_prev = bool(up_prev)
        if up_now and not up_prev:
            out.append(_mk("PSAR FLIP BULLISH", f"SAR flipped below price ({float(sar):.2f})", Strength.STRONG_BULLISH, Category.PSAR, close - float(sar), ts))
        elif not up_now and up_prev:
            out.append(_mk("PSAR FLIP BEARISH", f"SAR flipped above price ({float(sar):.2f})", Strength.STRONG_BEARISH, Category.PSAR, close - float(sar), ts))

    if up_now:
        out.append(_mk("PSAR UPTREND", f"SAR {float(sar):.2f} below price", Strength.BULLISH, Category.PSAR, close - float(sar), ts))
    else:
        out.append(_mk("PSAR DOWNTREND", f"SAR {float(sar):.2f} above price", Strength.BEARISH, Category.PSAR, close - float(sar), ts))
    return out


# ---------------------------------------------------------------------------
# Confluence ranking (boll4-500c.md §2 / §5)
# ---------------------------------------------------------------------------
class Bias(str, Enum):
    BULLISH = "BULLISH"
    BEARISH = "BEARISH"
    NEUTRAL = "NEUTRAL"


class Confidence(str, Enum):
    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"


@dataclass(frozen=True)
class ConfluenceResult:
    bullish_score: float
    bearish_score: float
    net_score: float
    bias: Bias
    confidence: Confidence
    signal_count: int
    bullish_signal_count: int
    bearish_signal_count: int
    agreement_ratio: float

    def as_dict(self) -> dict:
        return {
            "bullish_score": _json_safe_number(self.bullish_score, 2),
            "bearish_score": _json_safe_number(self.bearish_score, 2),
            "net_score": _json_safe_number(self.net_score, 2),
            "bias": self.bias.value,
            "confidence": self.confidence.value,
            "signal_count": self.signal_count,
            "bullish_signal_count": self.bullish_signal_count,
            "bearish_signal_count": self.bearish_signal_count,
            "agreement_ratio": _json_safe_number(self.agreement_ratio, 3),
        }


class ConfluenceRanker:
    """Aggregate a bar's signals into a net bias and confidence score."""

    STRENGTH_SCORES: dict[Strength, float] = {
        Strength.EXTREME_BULLISH: 3.0,
        Strength.STRONG_BULLISH: 2.0,
        Strength.BULLISH: 1.0,
        Strength.TRENDING: 0.5,  # sign resolved from the signal name
        Strength.NEUTRAL: 0.0,
        Strength.SIGNIFICANT: 0.0,
        Strength.BEARISH: -1.0,
        Strength.STRONG_BEARISH: -2.0,
        Strength.EXTREME_BEARISH: -3.0,
    }

    BIAS_THRESHOLD = 0.5
    CONFIDENCE_HIGH_MIN = 5.0
    CONFIDENCE_MEDIUM_MIN = 2.0
    DEFAULT_AGREEMENT = 0.5

    @classmethod
    def score_signal(cls, sig: Signal) -> float:
        score = cls.STRENGTH_SCORES.get(sig.strength, 0.0)
        if sig.strength is Strength.TRENDING:
            name = sig.signal.upper()
            if "UPTREND" in name:
                return 0.5
            if "DOWNTREND" in name:
                return -0.5
            return 0.0
        return score

    @classmethod
    def rank(cls, signals: Iterable[Signal]) -> ConfluenceResult:
        """Aggregate ``signals`` into a net bias and confidence.

        Accepts any iterable (including a generator) and is safe on an empty
        one: the result is a NEUTRAL/LOW score with the default agreement ratio.
        """
        bullish_score = bearish_score = 0.0
        bullish_count = bearish_count = 0

        for sig in signals:
            s = cls.score_signal(sig)
            # A non-finite score would propagate through net/abs and make bias
            # and confidence meaningless; treat it as a non-vote.
            if not np.isfinite(s):
                logger.debug("non-finite score for signal %s; ignoring", sig.signal)
                continue
            if s > 0.0:
                bullish_score += s
                bullish_count += 1
            elif s < 0.0:
                bearish_score += abs(s)
                bearish_count += 1

        net = bullish_score - bearish_score
        directional = bullish_count + bearish_count

        if net > cls.BIAS_THRESHOLD:
            bias = Bias.BULLISH
        elif net < -cls.BIAS_THRESHOLD:
            bias = Bias.BEARISH
        else:
            bias = Bias.NEUTRAL

        abs_net = abs(net)
        majority_agrees = (
            bullish_count > bearish_count if net > 0.0 else bearish_count > bullish_count
        )
        if abs_net >= cls.CONFIDENCE_HIGH_MIN and majority_agrees:
            confidence = Confidence.HIGH
        elif abs_net >= cls.CONFIDENCE_MEDIUM_MIN:
            confidence = Confidence.MEDIUM
        else:
            confidence = Confidence.LOW

        agreement = (
            bullish_count / directional if directional > 0 else cls.DEFAULT_AGREEMENT
        )

        return ConfluenceResult(
            bullish_score=bullish_score,
            bearish_score=bearish_score,
            net_score=net,
            bias=bias,
            confidence=confidence,
            signal_count=directional,
            bullish_signal_count=bullish_count,
            bearish_signal_count=bearish_count,
            agreement_ratio=agreement,
        )


# ---------------------------------------------------------------------------
# Detector orchestrator
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class BarConfluence:
    timestamp: str
    result: ConfluenceResult

    def as_dict(self) -> dict:
        return {"timestamp": self.timestamp, **self.result.as_dict()}


#: Exceptions a single detector may raise without aborting the whole bar.
#: Deliberately broad on the *data* failure modes (a missing/all-NaN column, a
#: degenerate bar, an out-of-range index) while still letting genuine bugs
#: (NameError, ImportError) and control-flow exceptions propagate.
DETECTOR_RECOVERABLE_ERRORS = (
    KeyError,
    ValueError,
    TypeError,
    IndexError,
    AttributeError,
    ZeroDivisionError,
    ArithmeticError,
)


@dataclass
class DetectionRun:
    """Full output of a single symbol/period/interval detection pass."""

    symbol: str
    period: str
    interval: str
    bars_scanned: int
    latest_signals: list[Signal]
    latest_confluence: ConfluenceResult
    historical_signals: list[Signal]
    bar_confluence: list[BarConfluence]
    #: detector name -> number of bars on which it raised. Empty on a clean run.
    detector_failures: dict[str, int] = field(default_factory=dict)

    @property
    def degraded(self) -> bool:
        """True when at least one detector failed somewhere in the run."""
        return bool(self.detector_failures)

    def summary(self) -> dict:
        by_strength: dict[str, int] = {}
        by_category: dict[str, int] = {}
        for sig in self.historical_signals:
            by_strength[sig.strength.value] = by_strength.get(sig.strength.value, 0) + 1
            by_category[sig.category.value] = by_category.get(sig.category.value, 0) + 1
        return {
            "symbol": self.symbol,
            "period": self.period,
            "interval": self.interval,
            "bars_scanned": self.bars_scanned,
            "total_signals": len(self.historical_signals),
            "avg_signals_per_bar": round(
                len(self.historical_signals) / self.bars_scanned, 1
            ) if self.bars_scanned else 0.0,
            "categories_fired": len(by_category),
            "by_strength": by_strength,
            "by_category": by_category,
            "latest_confluence": self.latest_confluence.as_dict(),
            "degraded": self.degraded,
            "detector_failures": dict(self.detector_failures),
        }


class SignalDetector:
    """Runs every category detector bar-by-bar and ranks each bar's confluence."""

    #: bars of warm-up before the first detection, so slow indicators are valid
    DEFAULT_WARMUP_BARS = 260

    def __init__(self, feed: PriceDataFeed | None = None, warmup_bars: int | None = None) -> None:
        warmup = self.DEFAULT_WARMUP_BARS if warmup_bars is None else warmup_bars
        if warmup < 0:
            raise ValueError(f"warmup_bars must be non-negative, got {warmup}")
        self._feed = feed or YFinanceFeed()
        self._warmup = warmup

    def run(self, symbol: str, period: str = "3mo", interval: str = "1h") -> DetectionRun:
        raw = self._feed.fetch(symbol, period, interval)
        return self.run_on_frame(raw, symbol=symbol, period=period, interval=interval)

    def run_on_frame(
        self,
        raw: pd.DataFrame,
        *,
        symbol: str = "?",
        period: str = "?",
        interval: str = "?",
        validate: bool = True,
    ) -> DetectionRun:
        """Detect signals across every bar of ``raw`` after the warm-up.

        Args:
            raw: OHLCV frame.
            symbol / period / interval: Passed through to the result metadata.
            validate: Run :func:`validate_ohlcv` first (default). Disable only
                when the caller has already validated the frame.

        Raises:
            InvalidPriceDataError: If the frame is structurally unusable.
            InsufficientHistoryError: If too few bars remain to compute signals.
        """
        df_in = validate_ohlcv(raw) if validate else raw

        min_bars = ICHIMOKU_MIN_BARS + 2
        if len(df_in) < min_bars:
            raise InsufficientHistoryError(min_bars, len(df_in))

        df = compute_indicators(df_in)
        sr_cache = SupportResistanceCache(df)

        # Clamp the warm-up so at least one bar is always scanned, and so a
        # warm-up longer than the data does not silently produce zero bars.
        start = min(max(self._warmup, 1), len(df) - 1)

        historical: list[Signal] = []
        bar_confluences: list[BarConfluence] = []
        failures: dict[str, int] = {}
        latest_signals: list[Signal] = []

        for i in range(start, len(df)):
            ts = _iso_ts(df.index[i])
            bar_signals = self._detect_at_bar(df, i, ts, sr_cache, failures)
            historical.extend(bar_signals)
            bar_confluences.append(BarConfluence(ts, ConfluenceRanker.rank(bar_signals)))
            latest_signals = bar_signals  # final iteration is the latest bar

        # The loop always runs at least once (start <= len(df) - 1), so
        # latest_signals is the last bar's list — no second detection pass.
        latest_conf = ConfluenceRanker.rank(latest_signals)

        if failures:
            logger.warning(
                "detector failures during run: %s",
                ", ".join(f"{k}={v}" for k, v in sorted(failures.items())),
            )

        return DetectionRun(
            symbol=symbol,
            period=period,
            interval=interval,
            bars_scanned=len(df) - start,
            latest_signals=latest_signals,
            latest_confluence=latest_conf,
            historical_signals=historical,
            bar_confluence=bar_confluences,
            detector_failures=failures,
        )

    def _detect_at_bar(
        self,
        df: pd.DataFrame,
        i: int,
        ts: str,
        sr_cache: SupportResistanceCache,
        failures: dict[str, int] | None = None,
    ) -> list[Signal]:
        row = df.iloc[i]
        prev = df.iloc[i - 1]
        signals: list[Signal] = []
        # Each detector is isolated: one failure does not abort the rest.
        detectors = (
            ("ma_cross", lambda: detect_ma_cross(row, prev, ts)),
            ("rsi", lambda: detect_rsi(row, prev, ts)),
            ("macd", lambda: detect_macd(row, prev, ts)),
            ("bb_breakout", lambda: detect_bb_breakout(row, prev, ts)),
            ("volume", lambda: detect_volume(df, i, row, ts)),
            ("price_action", lambda: detect_price_action(df, i, ts)),
            ("range", lambda: detect_range(row, ts)),
            ("ma_distance", lambda: detect_ma_distance(row, ts)),
            ("support_resistance", lambda: detect_support_resistance(row, sr_cache, i, ts)),
            ("stochastic", lambda: detect_stochastic(row, prev, ts)),
            ("adx", lambda: detect_adx(row, ts)),
            ("ichimoku", lambda: detect_ichimoku(row, prev, ts)),
            ("obv_cmf", lambda: detect_obv_cmf(df, i, row, prev, ts)),
            # --- 10 new categories ---
            ("atr", lambda: detect_atr(row, prev, ts)),
            ("momentum", lambda: detect_momentum(row, ts)),
            ("candlestick", lambda: detect_candlestick(row, prev, ts)),
            ("squeeze", lambda: detect_squeeze(row, prev, ts)),
            ("vwap", lambda: detect_vwap(row, prev, ts)),
            ("cci", lambda: detect_cci(row, prev, ts)),
            ("mfi", lambda: detect_mfi(row, prev, ts)),
            ("williams_r", lambda: detect_williams_r(row, prev, ts)),
            ("aroon", lambda: detect_aroon(row, prev, ts)),
            ("psar", lambda: detect_psar(row, prev, ts)),
        )
        for name, detector in detectors:
            try:
                signals.extend(detector())
            except DETECTOR_RECOVERABLE_ERRORS as exc:
                # A detector reading a column that is all-NaN, or hitting a
                # degenerate bar, must not cost the other 22 categories.
                if failures is not None:
                    failures[name] = failures.get(name, 0) + 1
                logger.debug(
                    "detector %s failed at bar %d: %s: %s",
                    name, i, type(exc).__name__, exc,
                )
        return signals


def _iso_ts(value) -> str:
    if isinstance(value, (pd.Timestamp, datetime)):
        return value.isoformat()
    return str(value)


# ---------------------------------------------------------------------------
# Multi-timeframe outlook (boll4-500c.md §4 / §6)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class TimeframeSpec:
    label: str
    period: str
    interval: str
    weight_day: float
    weight_swing: float
    weight_invest: float


DEFAULT_TIMEFRAMES: tuple[TimeframeSpec, ...] = (
    TimeframeSpec("5m", "5d", "5m", 0.40, 0.10, 0.00),
    TimeframeSpec("15m", "1mo", "15m", 0.30, 0.20, 0.00),
    TimeframeSpec("1h", "3mo", "1h", 0.20, 0.40, 0.10),
    TimeframeSpec("1d", "1y", "1d", 0.10, 0.20, 0.40),
    TimeframeSpec("1wk", "5y", "1wk", 0.00, 0.10, 0.50),
)


@dataclass(frozen=True)
class TimeframeRow:
    label: str
    bias: Bias
    net_score: float
    confidence: Confidence

    def as_dict(self) -> dict:
        return {
            "timeframe": self.label,
            "bias": self.bias.value,
            "net_score": round(self.net_score, 2),
            "confidence": self.confidence.value,
        }


class MultiTimeframeOutlook:
    """Blend confluence scores across intervals into day/swing/invest composites."""

    def __init__(self, detector: SignalDetector | None = None) -> None:
        self._detector = detector or SignalDetector()

    def build(
        self, symbol: str, timeframes: Sequence[TimeframeSpec] = DEFAULT_TIMEFRAMES
    ) -> dict:
        rows: list[TimeframeRow] = []
        weighted = {"day_trade": 0.0, "swing": 0.0, "invest": 0.0}

        for tf in timeframes:
            try:
                run = self._detector.run(symbol, period=tf.period, interval=tf.interval)
            except (DataFeedError, InsufficientHistoryError) as exc:
                logger.warning("skipping timeframe %s: %s", tf.label, exc)
                continue
            conf = run.latest_confluence
            rows.append(TimeframeRow(tf.label, conf.bias, conf.net_score, conf.confidence))
            weighted["day_trade"] += tf.weight_day * conf.net_score
            weighted["swing"] += tf.weight_swing * conf.net_score
            weighted["invest"] += tf.weight_invest * conf.net_score

        return {
            "symbol": symbol,
            "timeframes": [r.as_dict() for r in rows],
            "composite": {
                horizon: {
                    "score": round(score, 2),
                    "bias": _score_to_bias(score).value,
                }
                for horizon, score in weighted.items()
            },
        }


def _score_to_bias(score: float) -> Bias:
    if score > ConfluenceRanker.BIAS_THRESHOLD:
        return Bias.BULLISH
    if score < -ConfluenceRanker.BIAS_THRESHOLD:
        return Bias.BEARISH
    return Bias.NEUTRAL


# ---------------------------------------------------------------------------
# Rendering helpers
# ---------------------------------------------------------------------------
def render_markdown(run: DetectionRun) -> str:
    summ = run.summary()
    conf = run.latest_confluence
    lines = [
        f"# {run.symbol} — Signal Report ({run.period} / {run.interval})",
        "",
        f"- Bars scanned: {summ['bars_scanned']}",
        f"- Total signals: {summ['total_signals']}",
        f"- Avg signals / bar: {summ['avg_signals_per_bar']}",
        "",
        "## Confluence Ranking (Latest Bar)",
        "",
        "| Metric | Value |",
        "|--------|-------|",
        f"| Net Score | {conf.net_score:+.2f} |",
        f"| Bias | {conf.bias.value} |",
        f"| Confidence | {conf.confidence.value} |",
        f"| Bullish Signals | {conf.bullish_signal_count} (score {conf.bullish_score:.2f}) |",
        f"| Bearish Signals | {conf.bearish_signal_count} (score {conf.bearish_score:.2f}) |",
        f"| Agreement Ratio | {conf.agreement_ratio:.3f} |",
        "",
        "## Detected Signals — Latest Bar",
        "",
    ]
    by_cat: dict[str, list[Signal]] = {}
    for sig in run.latest_signals:
        by_cat.setdefault(sig.category.value, []).append(sig)
    for cat in sorted(by_cat):
        lines.append(f"### {cat}")
        lines.append("")
        for sig in by_cat[cat]:
            lines.append(f"- **{sig.signal}** — {sig.description} _({sig.strength.value})_")
        lines.append("")
    lines.append(f"_Total historical signals: {summ['total_signals']}_")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Narrative report (descriptive prose, per-indicator Investopedia references)
# ---------------------------------------------------------------------------
#: Per-category reference: (display name, Investopedia article URL). Investopedia
#: is used rather than investor.com because it has one stable, canonical page per
#: indicator; the URLs below are the article slugs, not search queries, so they
#: do not rot as a site's search UI changes.
INDICATOR_REFERENCE: dict[Category, tuple[str, str]] = {
    Category.MA_CROSS: (
        "Moving Average Crossover",
        "https://www.investopedia.com/terms/c/crossover.asp",
    ),
    Category.RSI: (
        "Relative Strength Index (RSI)",
        "https://www.investopedia.com/terms/r/rsi.asp",
    ),
    Category.MACD: (
        "Moving Average Convergence Divergence (MACD)",
        "https://www.investopedia.com/terms/m/macd.asp",
    ),
    Category.BB_BREAKOUT: (
        "Bollinger Bands",
        "https://www.investopedia.com/terms/b/bollingerbands.asp",
    ),
    Category.VOLUME: (
        "Volume Analysis",
        "https://www.investopedia.com/terms/v/volume.asp",
    ),
    Category.PRICE_ACTION: (
        "Price Action",
        "https://www.investopedia.com/terms/p/price-action.asp",
    ),
    Category.RANGE: (
        "Trading Range",
        "https://www.investopedia.com/terms/t/tradingrange.asp",
    ),
    Category.MA_DISTANCE: (
        "Moving Average",
        "https://www.investopedia.com/terms/m/movingaverage.asp",
    ),
    Category.SUPPORT_RESISTANCE: (
        "Support and Resistance",
        "https://www.investopedia.com/trading/support-and-resistance-basics/",
    ),
    Category.STOCHASTIC: (
        "Stochastic Oscillator",
        "https://www.investopedia.com/terms/s/stochasticoscillator.asp",
    ),
    Category.ADX: (
        "Average Directional Index (ADX)",
        "https://www.investopedia.com/terms/a/adx.asp",
    ),
    Category.ICHIMOKU: (
        "Ichimoku Cloud",
        "https://www.investopedia.com/terms/i/ichimoku-cloud.asp",
    ),
    Category.OBV_CMF: (
        "On-Balance Volume (OBV) & Chaikin Money Flow",
        "https://www.investopedia.com/terms/o/onbalancevolume.asp",
    ),
    Category.ATR: (
        "Average True Range (ATR)",
        "https://www.investopedia.com/terms/a/atr.asp",
    ),
    Category.MOMENTUM: (
        "Momentum / Rate of Change (ROC)",
        "https://www.investopedia.com/terms/p/pricerateofchange.asp",
    ),
    Category.CANDLESTICK: (
        "Candlestick Patterns",
        "https://www.investopedia.com/trading/candlestick-charting-what-is-it/",
    ),
    Category.SQUEEZE: (
        "Bollinger Band Squeeze",
        "https://www.investopedia.com/terms/b/bollinger-band-squeeze.asp",
    ),
    Category.VWAP: (
        "Volume-Weighted Average Price (VWAP)",
        "https://www.investopedia.com/terms/v/vwap.asp",
    ),
    Category.CCI: (
        "Commodity Channel Index (CCI)",
        "https://www.investopedia.com/terms/c/commoditychannelindex.asp",
    ),
    Category.MFI: (
        "Money Flow Index (MFI)",
        "https://www.investopedia.com/terms/m/mfi.asp",
    ),
    Category.WILLIAMS_R: (
        "Williams %R",
        "https://www.investopedia.com/terms/w/williamsr.asp",
    ),
    Category.AROON: (
        "Aroon Indicator",
        "https://www.investopedia.com/terms/a/aroon.asp",
    ),
    Category.PSAR: (
        "Parabolic SAR",
        "https://www.investopedia.com/terms/p/parabolicindicator.asp",
    ),
}

#: Thematic grouping for the narrative: heading -> ordered list of categories
#: that belong under it. A category not listed here falls into "Other Signals".
NARRATIVE_THEMES: tuple[tuple[str, tuple[Category, ...]], ...] = (
    (
        "Trend & Structure",
        (Category.MA_CROSS, Category.MA_DISTANCE, Category.ADX,
         Category.ICHIMOKU, Category.PSAR, Category.AROON),
    ),
    (
        "Momentum & Oscillators",
        (Category.RSI, Category.MACD, Category.STOCHASTIC, Category.CCI,
         Category.WILLIAMS_R, Category.MOMENTUM),
    ),
    (
        "Price Action & Range",
        (Category.PRICE_ACTION, Category.RANGE, Category.SUPPORT_RESISTANCE,
         Category.BB_BREAKOUT),
    ),
    (
        "Volume & Volatility",
        (Category.VOLUME, Category.OBV_CMF, Category.MFI, Category.VWAP,
         Category.ATR, Category.SQUEEZE),
    ),
    (
        "Candlesticks",
        (Category.CANDLESTICK,),
    ),
)

#: Strength -> directional lean, for tallying a theme's overall tilt.
_STRENGTH_LEAN: dict[Strength, int] = {
    Strength.EXTREME_BULLISH: 2,
    Strength.STRONG_BULLISH: 2,
    Strength.BULLISH: 1,
    Strength.TRENDING: 0,      # resolved from the signal name below
    Strength.NEUTRAL: 0,
    Strength.SIGNIFICANT: 0,
    Strength.BEARISH: -1,
    Strength.STRONG_BEARISH: -2,
    Strength.EXTREME_BEARISH: -2,
}


def _signal_lean(sig: Signal) -> int:
    """-1 / 0 / +1 directional lean for a single signal (name-aware for TRENDING)."""
    if sig.strength is Strength.TRENDING:
        name = sig.signal.upper()
        if "UPTREND" in name:
            return 1
        if "DOWNTREND" in name:
            return -1
        return 0
    raw = _STRENGTH_LEAN.get(sig.strength, 0)
    return (raw > 0) - (raw < 0)


def _theme_tilt_label(signals: Sequence[Signal]) -> str:
    """Summarise a theme's net directional tilt as a short parenthetical."""
    net = sum(_signal_lean(s) for s in signals)
    bull = sum(1 for s in signals if _signal_lean(s) > 0)
    bear = sum(1 for s in signals if _signal_lean(s) < 0)
    if bull and bear:
        if net >= 2:
            return "Bullish, with warnings"
        if net <= -2:
            return "Bearish, with support"
        return "Mixed"
    if net > 0:
        return "Bullish"
    if net < 0:
        return "Bearish"
    return "Neutral"


def _verdict_phrase(conf: ConfluenceResult) -> str:
    """e.g. 'Bullish (High Confidence)'."""
    return f"{conf.bias.value.title()} ({conf.confidence.value.title()} Confidence)"


def _latest_price_from_signals(signals: Sequence[Signal]) -> float | None:
    """Recover the bar's close from any signal description that quotes it.

    Detectors embed ``close {price:.2f}`` in several descriptions; the narrative
    wants the price up top without threading the OHLCV frame through. Returns
    None when no signal quoted a close (rare — VWAP/range/S-R almost always do).
    """
    import re

    for sig in signals:
        m = re.search(r"close\s+(\d+(?:\.\d+)?)", sig.description)
        if m:
            return float(m.group(1))
    return None


def render_narrative(run: DetectionRun) -> str:
    """A descriptive, prose-style report with per-indicator Investopedia links.

    Unlike :func:`render_markdown` (a terse signal dump), this reads like an
    analyst note: a verdict sentence, thematic sections that explain what each
    fired indicator is saying, and a footer that explains the scoring mechanics.
    """
    conf = run.latest_confluence
    summ = run.summary()
    price = _latest_price_from_signals(run.latest_signals)
    price_str = f"${price:,.2f}" if price is not None else "n/a"
    directional = conf.bullish_signal_count + conf.bearish_signal_count
    agree_pct = f"{conf.agreement_ratio:.0%}" if directional else "n/a"

    by_cat: dict[Category, list[Signal]] = {}
    for sig in run.latest_signals:
        by_cat.setdefault(sig.category, []).append(sig)

    lines: list[str] = []
    lines.append(f"# {run.symbol} — Technical Analysis Report")
    lines.append("")
    bars_n = summ["bars_scanned"]
    lines.append(
        f"This is a quantitative technical analysis report evaluating **{run.symbol}** "
        f"on {'the most recent ' if bars_n == 1 else f'{bars_n} '}{run.interval} "
        f"trading bar{'s' if bars_n != 1 else ''} "
        f"(a {run.period} lookback feeding the indicator warmup). The engine aggregates "
        f"{len(Category.__members__)} categories of individual technical indicators — "
        f"thousands of individual signal checks — into a single actionable score. On this "
        f"run, {summ['total_signals']} raw signals fired across {summ['categories_fired']} "
        f"categories, and {directional} carried a directional vote into the confluence score."
    )
    lines.append("")
    lines.append(
        f"The overall verdict is **{_verdict_phrase(conf)}** with a net score of "
        f"**{conf.net_score:+.2f}** (bullish score {conf.bullish_score:.1f} vs. bearish "
        f"score {conf.bearish_score:.1f}). Among the {directional} directional signals on "
        f"the most recent {run.interval} bar, **{agree_pct} are in agreement** "
        f"({conf.bullish_signal_count} bullish vs. {conf.bearish_signal_count} bearish). "
        f"The last price is **{price_str}**."
    )
    lines.append("")
    if run.degraded:
        fails = ", ".join(f"{k}={v}" for k, v in sorted(run.detector_failures.items()))
        lines.append(f"> ⚠️ Degraded run — some detectors raised on one or more bars: {fails}")
        lines.append("")
    lines.append("Here is a breakdown of what the underlying metrics are signaling:")
    lines.append("")

    seen: set[Category] = set()
    section_no = 0
    for heading, cats in NARRATIVE_THEMES:
        present = [c for c in cats if c in by_cat]
        if not present:
            continue
        section_no += 1
        theme_signals = [s for c in present for s in by_cat[c]]
        tilt = _theme_tilt_label(theme_signals)
        lines.append(f"### {section_no}. {heading} ({tilt})")
        lines.append("")
        for cat in present:
            seen.add(cat)
            name, url = INDICATOR_REFERENCE.get(cat, (cat.value, ""))
            ref = f" — [{name}]({url})" if url else ""
            for sig in _sorted_signals(by_cat[cat]):
                lines.append(
                    f"* **{sig.signal}** ({sig.strength.value}): {sig.description}.{ref}"
                )
        lines.append("")

    other = [c for c in by_cat if c not in seen]
    if other:
        section_no += 1
        lines.append(f"### {section_no}. Other Signals")
        lines.append("")
        for cat in sorted(other, key=lambda c: c.value):
            name, url = INDICATOR_REFERENCE.get(cat, (cat.value, ""))
            ref = f" — [{name}]({url})" if url else ""
            for sig in _sorted_signals(by_cat[cat]):
                lines.append(
                    f"* **{sig.signal}** ({sig.strength.value}): {sig.description}.{ref}"
                )
        lines.append("")

    lines.append("---")
    lines.append("")
    lines.extend(_narrative_footer(run))
    return "\n".join(lines)


def _narrative_footer(run: DetectionRun) -> list[str]:
    """The 5-paragraph explainer of how the confluence score is built."""
    conf = run.latest_confluence
    directional = conf.bullish_signal_count + conf.bearish_signal_count
    n_cats = len(Category.__members__)
    if conf.net_score >= 0:
        win_n, lose_n = conf.bullish_signal_count, conf.bearish_signal_count
    else:
        win_n, lose_n = conf.bearish_signal_count, conf.bullish_signal_count
    return [
        "## How to read this score",
        "",
        (
            f"**1 — The engine is a voting machine, not a forecast.** Each of the "
            f"{n_cats} signal categories is a small, independent rule set: RSI thresholds, "
            f"moving-average crossovers, Ichimoku geometry, candlestick shapes, volume "
            f"ratios, and so on. On each bar every category is evaluated against the "
            f"precomputed indicator columns and emits zero or more `Signal` objects, each "
            f"tagged with a `Strength` (from `EXTREME BEARISH` through `NEUTRAL` to "
            f"`EXTREME BULLISH`) and a `Category`. The `ConfluenceRanker` then collapses "
            f"that list into three numbers: a bullish score, a bearish score, and their "
            f"difference — the net score of **{conf.net_score:+.2f}** here. It is "
            f"deliberately not a price target or a probability; it is a weighted tally of "
            f"how many independent technical lenses currently point the same way. "
            f"Aggregating {n_cats} categories means no single indicator dominates — a "
            f"stock has to look bullish through many unrelated methodologies before the "
            f"net score gets large."
        ),
        "",
        (
            f"**2 — How the scores are weighted.** Not every signal counts equally. The "
            f"ranker maps each `Strength` bucket to a point value: ordinary "
            f"`BULLISH`/`BEARISH` signals contribute one unit in their direction, "
            f"`STRONG` variants two, `EXTREME` variants three, and "
            f"`NEUTRAL`/`TRENDING`/`SIGNIFICANT` signals contribute little or nothing to "
            f"the directional tally — a squeeze or a low-volume flag describes market "
            f"*state*, not *direction*. That is why the bullish score "
            f"({conf.bullish_score:.1f}) and the raw bullish signal count "
            f"({conf.bullish_signal_count}) are not identical: strong and extreme signals "
            f"lift the score above the count. The scoring table is fixed in code with no "
            f"magic numbers inline, so the same signal mix always produces the same score; "
            f"there is no per-symbol tuning."
        ),
        "",
        (
            f"**3 — The agreement ratio and why it gates confidence.** The agreement ratio "
            f"is the share of *directional* signals that side with the winning direction: "
            f"here {conf.bullish_signal_count} bullish out of {directional} directional "
            f"signals = {conf.agreement_ratio:.2f}. This is a breadth measure, separate "
            f"from the score's magnitude. The engine assigns `HIGH` confidence only when "
            f"the absolute net score clears its threshold (≥ "
            f"{ConfluenceRanker.CONFIDENCE_HIGH_MIN:g}) *and* the winning direction has "
            f"more signals than the losing one ({win_n} vs. {lose_n} here); "
            f"`MEDIUM` needs only the score threshold "
            f"(≥ {ConfluenceRanker.CONFIDENCE_MEDIUM_MIN:g}); otherwise `LOW`. This run "
            f"reads **{conf.confidence.value}**. The agreement ratio is reported "
            f"alongside so a technically-strong score built on a thin edge is still "
            f"visible for what it is."
        ),
        "",
        (
            f"**4 — What the bar count means.** This report scanned "
            f"**{run.bars_scanned} bar{'s' if run.bars_scanned != 1 else ''}**. "
            f"`signals.py` needs a warmup window — a few hundred bars — before it will "
            f"emit signals, because indicators like the 200-period moving average, the "
            f"52-period Ichimoku span and the 50-period ATR baseline are undefined until "
            f"enough history exists. A short `--period` at a fine `--interval` can leave "
            f"only the final bar to score once warmup is consumed; the indicators "
            f"themselves are still computed over all available history, so the latest-bar "
            f"verdict is sound, but you get no bar-by-bar history of how the score "
            f"evolved. Widen `--period` (e.g. `3mo`, `1y`) or coarsen `--interval` "
            f"(e.g. `1d`) for a scored series."
        ),
        "",
        (
            f"**5 — How to act on it, and the built-in caveats.** A "
            f"**{_verdict_phrase(conf)}** reading says the weight of technical evidence, "
            f"across many independent methods, currently leans that way on this "
            f"timeframe — it is not a trade instruction and carries no position sizing, "
            f"stop, or horizon. The report prints the counter-evidence next to the "
            f"verdict on purpose, so the score is never read in isolation. The engine has "
            f"no knowledge of fundamentals, news, earnings dates, sector rotation, or "
            f"macro conditions — a stock can gap on a headline no price-derived indicator "
            f"anticipates. Treat the score as one high-quality input, and treat the "
            f"fraction of signals that disagree as the risk you accept if you follow it. "
            f"Every indicator above links to its Investopedia reference so the mechanics "
            f"behind each signal can be checked."
        ),
        "",
        (
            f"_Symbol {run.symbol} · period {run.period} · interval {run.interval} · "
            f"bars scanned {run.bars_scanned} · generated "
            f"{datetime.now().isoformat(timespec='seconds')} · "
            f"engine: signals.py ({n_cats}-category ConfluenceRanker). "
            f"Not investment advice; technical signals only._"
        ),
    ]


def run_to_json_dict(run: DetectionRun) -> dict:
    return {
        "metadata": {
            "symbol": run.symbol,
            "period": run.period,
            "interval": run.interval,
            "bars_scanned": run.bars_scanned,
            "generated_at": datetime.now().isoformat(timespec="seconds"),
        },
        "signals": [s.as_dict() for s in run.latest_signals],
        "confluence_rank": run.latest_confluence.as_dict(),
        "signal_summary": run.summary(),
        "bar_confluence": [b.as_dict() for b in run.bar_confluence],
        "historical_signal_count": len(run.historical_signals),
    }


# ---------------------------------------------------------------------------
# HTML / TSX rendering
# ---------------------------------------------------------------------------
#: Strength -> (css class, sort rank). Rank orders signals most-bullish-first.
_STRENGTH_STYLE: dict[Strength, tuple[str, int]] = {
    Strength.EXTREME_BULLISH: ("xbull", 0),
    Strength.STRONG_BULLISH: ("sbull", 1),
    Strength.BULLISH: ("bull", 2),
    Strength.TRENDING: ("trend", 3),
    Strength.SIGNIFICANT: ("sig", 4),
    Strength.NEUTRAL: ("neut", 5),
    Strength.BEARISH: ("bear", 6),
    Strength.STRONG_BEARISH: ("sbear", 7),
    Strength.EXTREME_BEARISH: ("xbear", 8),
}


def _escape(text: object) -> str:
    """HTML-escape a value for safe interpolation into markup."""
    import html as _html

    return _html.escape(str(text), quote=True)


def _sorted_signals(signals: Sequence[Signal]) -> list[Signal]:
    """Most-bullish-first, then by category, then by name — a stable order."""
    return sorted(
        signals,
        key=lambda s: (_STRENGTH_STYLE.get(s.strength, ("", 99))[1], s.category.value, s.signal),
    )


def _sparkline_points(run: DetectionRun, width: float = 100.0, height: float = 28.0) -> str:
    """Return an SVG polyline `points` string for the net-score history."""
    scores = [b.result.net_score for b in run.bar_confluence]
    if len(scores) < 2:
        return ""
    lo, hi = min(scores), max(scores)
    span = (hi - lo) or 1.0
    step = width / (len(scores) - 1)
    return " ".join(
        f"{i * step:.2f},{height - ((v - lo) / span) * height:.2f}"
        for i, v in enumerate(scores)
    )


def render_html(run: DetectionRun) -> str:
    """Render a standalone, self-contained HTML report.

    No external assets: the CSS is inlined and the only graphic is an inline
    SVG sparkline, so the file works offline from ``file://`` and is safe to
    publish as-is.
    """
    summ = run.summary()
    conf = run.latest_confluence
    bias_class = {
        Bias.BULLISH: "bull", Bias.BEARISH: "bear", Bias.NEUTRAL: "neut",
    }[conf.bias]

    by_cat: dict[str, list[Signal]] = {}
    for sig in run.latest_signals:
        by_cat.setdefault(sig.category.value, []).append(sig)

    cards = "\n".join(
        f"""      <section class="cat">
        <h3>{_escape(cat)} <span class="count">{len(by_cat[cat])}</span></h3>
        <ul>
{chr(10).join(
    f'          <li><span class="pill {_STRENGTH_STYLE.get(s.strength, ("neut", 9))[0]}">'
    f'{_escape(s.strength.value)}</span>'
    f'<span class="name">{_escape(s.signal)}</span>'
    f'<span class="desc">{_escape(s.description)}</span></li>'
    for s in _sorted_signals(by_cat[cat])
)}
        </ul>
      </section>"""
        for cat in sorted(by_cat)
    )

    cat_rows = "\n".join(
        f"          <tr><td>{_escape(c)}</td><td class=\"num\">{n}</td></tr>"
        for c, n in sorted(summ["by_category"].items(), key=lambda kv: -kv[1])
    )
    strength_rows = "\n".join(
        f"          <tr><td><span class=\"pill {_STRENGTH_STYLE.get(Strength(k), ('neut', 9))[0]}\">"
        f"{_escape(k)}</span></td><td class=\"num\">{v}</td></tr>"
        for k, v in sorted(summ["by_strength"].items(), key=lambda kv: -kv[1])
    )

    points = _sparkline_points(run)
    spark = (
        f'<svg class="spark" viewBox="0 0 100 28" preserveAspectRatio="none" '
        f'role="img" aria-label="Net confluence score across scanned bars">'
        f'<polyline points="{points}" /></svg>'
        if points else ""
    )

    degraded_banner = (
        f'<p class="warn">Degraded run — detector failures: '
        f'{_escape(", ".join(f"{k}={v}" for k, v in sorted(run.detector_failures.items())))}</p>'
        if run.degraded else ""
    )

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{_escape(run.symbol)} Signal Report</title>
<style>
  :root {{
    --bg:#fbfbfd; --panel:#fff; --ink:#14161a; --muted:#6b7280; --line:#e5e7eb;
    --bull:#0f7b4f; --bull-bg:#e7f6ee; --bear:#b4232b; --bear-bg:#fdecec;
    --neut:#4b5563; --neut-bg:#f1f3f5; --accent:#2563eb;
  }}
  @media (prefers-color-scheme: dark) {{
    :root {{
      --bg:#0e1013; --panel:#16191e; --ink:#e8eaed; --muted:#9aa1ab; --line:#272c33;
      --bull:#4ade80; --bull-bg:#0f2a1d; --bear:#f87171; --bear-bg:#2c1417;
      --neut:#9aa1ab; --neut-bg:#1d2127; --accent:#60a5fa;
    }}
  }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; padding:2rem 1.25rem 4rem; background:var(--bg); color:var(--ink);
    font:15px/1.55 ui-sans-serif,-apple-system,"Segoe UI",Roboto,Helvetica,Arial,sans-serif; }}
  main {{ max-width:1080px; margin:0 auto; }}
  h1 {{ font-size:1.6rem; margin:0 0 .25rem; letter-spacing:-.01em; }}
  h2 {{ font-size:1.05rem; margin:2.25rem 0 .75rem; }}
  h3 {{ font-size:.9rem; margin:0 0 .6rem; display:flex; align-items:center; gap:.5rem; }}
  .sub {{ color:var(--muted); margin:0 0 1.5rem; font-size:.9rem; }}
  .warn {{ background:var(--bear-bg); color:var(--bear); padding:.6rem .9rem;
    border-radius:8px; font-size:.85rem; margin:0 0 1.25rem; }}
  .hero {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(150px,1fr));
    gap:.75rem; margin-bottom:1rem; }}
  .stat {{ background:var(--panel); border:1px solid var(--line); border-radius:10px;
    padding:.85rem 1rem; }}
  .stat .k {{ color:var(--muted); font-size:.72rem; text-transform:uppercase;
    letter-spacing:.06em; }}
  .stat .v {{ font-size:1.5rem; font-weight:650; font-variant-numeric:tabular-nums;
    margin-top:.15rem; }}
  .v.bull {{ color:var(--bull); }} .v.bear {{ color:var(--bear); }} .v.neut {{ color:var(--neut); }}
  .spark {{ width:100%; height:38px; margin:.25rem 0 1.5rem; display:block; }}
  .spark polyline {{ fill:none; stroke:var(--accent); stroke-width:1.4;
    vector-effect:non-scaling-stroke; }}
  .grid {{ display:grid; grid-template-columns:repeat(auto-fill,minmax(320px,1fr)); gap:.85rem; }}
  .cat {{ background:var(--panel); border:1px solid var(--line); border-radius:10px;
    padding:.9rem 1rem; }}
  .count {{ color:var(--muted); font-weight:500; font-size:.78rem; }}
  .cat ul {{ list-style:none; margin:0; padding:0; display:grid; gap:.4rem; }}
  .cat li {{ display:grid; grid-template-columns:auto 1fr; gap:.45rem .55rem;
    align-items:baseline; font-size:.83rem; }}
  .name {{ font-weight:600; }}
  .desc {{ grid-column:2; color:var(--muted); font-size:.78rem; }}
  .pill {{ font-size:.62rem; font-weight:700; letter-spacing:.04em; padding:.16rem .42rem;
    border-radius:999px; white-space:nowrap; text-transform:uppercase; }}
  .xbull,.sbull,.bull {{ background:var(--bull-bg); color:var(--bull); }}
  .xbear,.sbear,.bear {{ background:var(--bear-bg); color:var(--bear); }}
  .trend,.sig,.neut {{ background:var(--neut-bg); color:var(--neut); }}
  .tables {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(260px,1fr)); gap:.85rem; }}
  table {{ width:100%; border-collapse:collapse; background:var(--panel);
    border:1px solid var(--line); border-radius:10px; overflow:hidden; font-size:.83rem; }}
  th,td {{ text-align:left; padding:.45rem .8rem; border-bottom:1px solid var(--line); }}
  th {{ color:var(--muted); font-size:.7rem; text-transform:uppercase; letter-spacing:.05em; }}
  tr:last-child td {{ border-bottom:0; }}
  .num {{ text-align:right; font-variant-numeric:tabular-nums; }}
  footer {{ color:var(--muted); font-size:.76rem; margin-top:2.5rem;
    border-top:1px solid var(--line); padding-top:1rem; }}
</style>
</head>
<body>
<main>
  <h1>{_escape(run.symbol)} — Signal Report</h1>
  <p class="sub">{_escape(run.period)} / {_escape(run.interval)} ·
    {summ['bars_scanned']} bars scanned · {summ['total_signals']} signals ·
    {summ['categories_fired']} categories</p>
  {degraded_banner}

  <div class="hero">
    <div class="stat"><div class="k">Net Score</div>
      <div class="v {bias_class}">{conf.net_score:+.2f}</div></div>
    <div class="stat"><div class="k">Bias</div>
      <div class="v {bias_class}">{_escape(conf.bias.value)}</div></div>
    <div class="stat"><div class="k">Confidence</div>
      <div class="v">{_escape(conf.confidence.value)}</div></div>
    <div class="stat"><div class="k">Bullish / Bearish</div>
      <div class="v">{conf.bullish_signal_count}<span style="color:var(--muted)"> / </span>{conf.bearish_signal_count}</div></div>
    <div class="stat"><div class="k">Agreement</div>
      <div class="v">{conf.agreement_ratio:.0%}</div></div>
  </div>
  {spark}

  <h2>Latest-bar signals</h2>
  <div class="grid">
{cards}
  </div>

  <h2>Historical distribution</h2>
  <div class="tables">
    <table><thead><tr><th>Category</th><th class="num">Count</th></tr></thead>
      <tbody>
{cat_rows}
      </tbody></table>
    <table><thead><tr><th>Strength</th><th class="num">Count</th></tr></thead>
      <tbody>
{strength_rows}
      </tbody></table>
  </div>

  <footer>Generated {_escape(datetime.now().isoformat(timespec='seconds'))} ·
    avg {summ['avg_signals_per_bar']} signals/bar ·
    latest bar {_escape(run.bar_confluence[-1].timestamp if run.bar_confluence else 'n/a')}</footer>
</main>
</body>
</html>"""


def render_tsx(run: DetectionRun, component_name: str = "SignalReport") -> str:
    """Render a self-contained React (TSX) component with the run data embedded.

    The payload is inlined as a typed const rather than fetched, so the file
    drops into any React app with no props, no data layer, and no network. It
    ships its own scoped styles via a ``<style>`` tag for the same reason.
    """
    import json as _json

    payload = _json.dumps(run_to_json_dict(run), indent=2, allow_nan=False)
    # Guard against a literal `</script>`-style break-out in any string field.
    payload = payload.replace("</", "<\\/")

    # The symbol is echoed into the header comment. A `*/` there would end the
    # comment early and a `</script>` would break out of a host script block,
    # so keep only characters that are safe in both contexts.
    safe_symbol = "".join(ch for ch in run.symbol if ch.isalnum() or ch in "-_.^=") or "SCAN"

    by_cat: dict[str, list[dict]] = {}
    for sig in _sorted_signals(run.latest_signals):
        by_cat.setdefault(sig.category.value, []).append(
            {**sig.as_dict(), "cls": _STRENGTH_STYLE.get(sig.strength, ("neut", 9))[0]}
        )
    grouped = _json.dumps(by_cat, indent=2, allow_nan=False).replace("</", "<\\/")
    spark = _sparkline_points(run)

    return f"""// Auto-generated by signals.py — do not edit by hand.
// Regenerate: python signals.py {safe_symbol} --format tsx --out-dir scans2
//
// Self-contained: the scan payload is embedded, so this component takes no
// props and performs no data fetching. Drop it anywhere in a React app.

export interface SignalRow {{
  signal: string;
  description: string;
  strength: string;
  category: string;
  value: number | null;
  timestamp: string;
  cls: string;
}}

export interface ConfluenceRank {{
  bullish_score: number | null;
  bearish_score: number | null;
  net_score: number | null;
  bias: "BULLISH" | "BEARISH" | "NEUTRAL";
  confidence: "HIGH" | "MEDIUM" | "LOW";
  signal_count: number;
  bullish_signal_count: number;
  bearish_signal_count: number;
  agreement_ratio: number | null;
}}

/** One scanned bar: its timestamp plus that bar's full confluence result. */
export interface BarConfluence extends ConfluenceRank {{
  timestamp: string;
}}

export interface ScanPayload {{
  metadata: {{
    symbol: string;
    period: string;
    interval: string;
    bars_scanned: number;
    generated_at: string;
  }};
  signals: Omit<SignalRow, "cls">[];
  confluence_rank: ConfluenceRank;
  signal_summary: {{
    symbol: string;
    period: string;
    interval: string;
    bars_scanned: number;
    total_signals: number;
    avg_signals_per_bar: number;
    categories_fired: number;
    by_strength: Record<string, number>;
    by_category: Record<string, number>;
    latest_confluence: ConfluenceRank;
    degraded: boolean;
    detector_failures: Record<string, number>;
  }};
  bar_confluence: BarConfluence[];
  historical_signal_count: number;
}}

export const scan: ScanPayload = {payload};

export const signalsByCategory: Record<string, SignalRow[]> = {grouped};

const SPARKLINE_POINTS = {_json.dumps(spark)};

const fmt = (n: number | null | undefined, digits = 2) =>
  n === null || n === undefined ? "—" : n.toFixed(digits);

const biasClass = (bias: string) =>
  bias === "BULLISH" ? "bull" : bias === "BEARISH" ? "bear" : "neut";

export default function {component_name}() {{
  const {{ metadata: meta, confluence_rank: conf, signal_summary: summary }} = scan;
  const categories = Object.keys(signalsByCategory).sort();

  return (
    <div className="sr-root">
      <style>{{`
        .sr-root {{
          --bg:#fbfbfd; --panel:#fff; --ink:#14161a; --muted:#6b7280; --line:#e5e7eb;
          --bull:#0f7b4f; --bull-bg:#e7f6ee; --bear:#b4232b; --bear-bg:#fdecec;
          --neut:#4b5563; --neut-bg:#f1f3f5; --accent:#2563eb;
          background:var(--bg); color:var(--ink); padding:2rem 1.25rem 4rem;
          font:15px/1.55 ui-sans-serif,-apple-system,"Segoe UI",Roboto,Helvetica,Arial,sans-serif;
        }}
        @media (prefers-color-scheme: dark) {{
          .sr-root {{
            --bg:#0e1013; --panel:#16191e; --ink:#e8eaed; --muted:#9aa1ab; --line:#272c33;
            --bull:#4ade80; --bull-bg:#0f2a1d; --bear:#f87171; --bear-bg:#2c1417;
            --neut:#9aa1ab; --neut-bg:#1d2127; --accent:#60a5fa;
          }}
        }}
        .sr-root * {{ box-sizing:border-box; }}
        .sr-wrap {{ max-width:1080px; margin:0 auto; }}
        .sr-root h1 {{ font-size:1.6rem; margin:0 0 .25rem; letter-spacing:-.01em; }}
        .sr-root h2 {{ font-size:1.05rem; margin:2.25rem 0 .75rem; }}
        .sr-root h3 {{ font-size:.9rem; margin:0 0 .6rem; display:flex; gap:.5rem;
          align-items:center; }}
        .sr-sub {{ color:var(--muted); margin:0 0 1.5rem; font-size:.9rem; }}
        .sr-warn {{ background:var(--bear-bg); color:var(--bear); padding:.6rem .9rem;
          border-radius:8px; font-size:.85rem; margin:0 0 1.25rem; }}
        .sr-hero {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(150px,1fr));
          gap:.75rem; margin-bottom:1rem; }}
        .sr-stat {{ background:var(--panel); border:1px solid var(--line);
          border-radius:10px; padding:.85rem 1rem; }}
        .sr-k {{ color:var(--muted); font-size:.72rem; text-transform:uppercase;
          letter-spacing:.06em; }}
        .sr-v {{ font-size:1.5rem; font-weight:650; font-variant-numeric:tabular-nums;
          margin-top:.15rem; }}
        .sr-v.bull {{ color:var(--bull); }} .sr-v.bear {{ color:var(--bear); }}
        .sr-v.neut {{ color:var(--neut); }}
        .sr-spark {{ width:100%; height:38px; margin:.25rem 0 1.5rem; display:block; }}
        .sr-spark polyline {{ fill:none; stroke:var(--accent); stroke-width:1.4;
          vectorEffect:non-scaling-stroke; }}
        .sr-grid {{ display:grid; gap:.85rem;
          grid-template-columns:repeat(auto-fill,minmax(320px,1fr)); }}
        .sr-cat {{ background:var(--panel); border:1px solid var(--line);
          border-radius:10px; padding:.9rem 1rem; }}
        .sr-count {{ color:var(--muted); font-weight:500; font-size:.78rem; }}
        .sr-cat ul {{ list-style:none; margin:0; padding:0; display:grid; gap:.4rem; }}
        .sr-cat li {{ display:grid; grid-template-columns:auto 1fr; gap:.45rem .55rem;
          align-items:baseline; font-size:.83rem; }}
        .sr-name {{ font-weight:600; }}
        .sr-desc {{ grid-column:2; color:var(--muted); font-size:.78rem; }}
        .sr-pill {{ font-size:.62rem; font-weight:700; letter-spacing:.04em;
          padding:.16rem .42rem; border-radius:999px; white-space:nowrap;
          text-transform:uppercase; }}
        .sr-pill.xbull,.sr-pill.sbull,.sr-pill.bull {{ background:var(--bull-bg); color:var(--bull); }}
        .sr-pill.xbear,.sr-pill.sbear,.sr-pill.bear {{ background:var(--bear-bg); color:var(--bear); }}
        .sr-pill.trend,.sr-pill.sig,.sr-pill.neut {{ background:var(--neut-bg); color:var(--neut); }}
        .sr-tables {{ display:grid; gap:.85rem;
          grid-template-columns:repeat(auto-fit,minmax(260px,1fr)); }}
        .sr-root table {{ width:100%; border-collapse:collapse; background:var(--panel);
          border:1px solid var(--line); border-radius:10px; overflow:hidden; font-size:.83rem; }}
        .sr-root th, .sr-root td {{ text-align:left; padding:.45rem .8rem;
          border-bottom:1px solid var(--line); }}
        .sr-root th {{ color:var(--muted); font-size:.7rem; text-transform:uppercase;
          letter-spacing:.05em; }}
        .sr-root tr:last-child td {{ border-bottom:0; }}
        .sr-num {{ text-align:right; font-variant-numeric:tabular-nums; }}
        .sr-foot {{ color:var(--muted); font-size:.76rem; margin-top:2.5rem;
          border-top:1px solid var(--line); padding-top:1rem; }}
      `}}</style>

      <div className="sr-wrap">
        <h1>{{meta.symbol}} — Signal Report</h1>
        <p className="sr-sub">
          {{meta.period}} / {{meta.interval}} · {{meta.bars_scanned}} bars scanned ·{{" "}}
          {{summary.total_signals}} signals · {{summary.categories_fired}} categories
        </p>

        {{summary.degraded && (
          <p className="sr-warn">
            Degraded run — detector failures:{{" "}}
            {{Object.entries(summary.detector_failures)
              .map(([k, v]) => `${{k}}=${{v}}`)
              .join(", ")}}
          </p>
        )}}

        <div className="sr-hero">
          <div className="sr-stat">
            <div className="sr-k">Net Score</div>
            <div className={{`sr-v ${{biasClass(conf.bias)}}`}}>
              {{conf.net_score !== null && conf.net_score >= 0 ? "+" : ""}}
              {{fmt(conf.net_score)}}
            </div>
          </div>
          <div className="sr-stat">
            <div className="sr-k">Bias</div>
            <div className={{`sr-v ${{biasClass(conf.bias)}}`}}>{{conf.bias}}</div>
          </div>
          <div className="sr-stat">
            <div className="sr-k">Confidence</div>
            <div className="sr-v">{{conf.confidence}}</div>
          </div>
          <div className="sr-stat">
            <div className="sr-k">Bullish / Bearish</div>
            <div className="sr-v">
              {{conf.bullish_signal_count}} / {{conf.bearish_signal_count}}
            </div>
          </div>
          <div className="sr-stat">
            <div className="sr-k">Agreement</div>
            <div className="sr-v">
              {{conf.agreement_ratio === null
                ? "—"
                : `${{Math.round(conf.agreement_ratio * 100)}}%`}}
            </div>
          </div>
        </div>

        {{SPARKLINE_POINTS && (
          <svg
            className="sr-spark"
            viewBox="0 0 100 28"
            preserveAspectRatio="none"
            role="img"
            aria-label="Net confluence score across scanned bars"
          >
            <polyline points={{SPARKLINE_POINTS}} />
          </svg>
        )}}

        <h2>Latest-bar signals</h2>
        <div className="sr-grid">
          {{categories.map((cat) => (
            <section className="sr-cat" key={{cat}}>
              <h3>
                {{cat}} <span className="sr-count">{{signalsByCategory[cat].length}}</span>
              </h3>
              <ul>
                {{signalsByCategory[cat].map((s, i) => (
                  <li key={{`${{cat}}-${{i}}`}}>
                    <span className={{`sr-pill ${{s.cls}}`}}>{{s.strength}}</span>
                    <span className="sr-name">{{s.signal}}</span>
                    <span className="sr-desc">{{s.description}}</span>
                  </li>
                ))}}
              </ul>
            </section>
          ))}}
        </div>

        <h2>Historical distribution</h2>
        <div className="sr-tables">
          <table>
            <thead>
              <tr>
                <th>Category</th>
                <th className="sr-num">Count</th>
              </tr>
            </thead>
            <tbody>
              {{Object.entries(summary.by_category)
                .sort((a, b) => b[1] - a[1])
                .map(([cat, n]) => (
                  <tr key={{cat}}>
                    <td>{{cat}}</td>
                    <td className="sr-num">{{n}}</td>
                  </tr>
                ))}}
            </tbody>
          </table>
          <table>
            <thead>
              <tr>
                <th>Strength</th>
                <th className="sr-num">Count</th>
              </tr>
            </thead>
            <tbody>
              {{Object.entries(summary.by_strength)
                .sort((a, b) => b[1] - a[1])
                .map(([strength, n]) => (
                  <tr key={{strength}}>
                    <td>{{strength}}</td>
                    <td className="sr-num">{{n}}</td>
                  </tr>
                ))}}
            </tbody>
          </table>
        </div>

        <footer className="sr-foot">
          Generated {{meta.generated_at}} · avg {{summary.avg_signals_per_bar}} signals/bar
        </footer>
      </div>
    </div>
  );
}}
"""


#: Where CLI-written report files land by default, relative to this module.
DEFAULT_OUTPUT_DIR = "scans2"


def write_reports(
    run: DetectionRun,
    out_dir: str | Path,
    *,
    formats: Sequence[str] = ("html", "tsx", "json", "markdown", "narrative"),
) -> dict[str, Path]:
    """Write the run to ``out_dir`` in each requested format.

    Filenames are ``{SYMBOL}_{YYYYmmdd-HHMMSS}.{ext}`` so repeated scans of the
    same symbol accumulate rather than overwrite.

    Returns:
        Mapping of format name to the path written.
    """
    import json as _json

    directory = Path(out_dir)
    directory.mkdir(parents=True, exist_ok=True)

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    safe_symbol = "".join(ch for ch in run.symbol if ch.isalnum() or ch in "-_") or "SCAN"
    stem = f"{safe_symbol}_{stamp}"

    renderers: dict[str, tuple[str, str]] = {
        "html": (".html", render_html(run)),
        "tsx": (".tsx", render_tsx(run)),
        "json": (".json", _json.dumps(run_to_json_dict(run), indent=2, allow_nan=False)),
        "markdown": (".md", render_markdown(run)),
        "narrative": (".narrative.md", render_narrative(run)),
    }

    unknown = [f for f in formats if f not in renderers]
    if unknown:
        raise ValueError(f"unknown output format(s): {unknown}")

    written: dict[str, Path] = {}
    for fmt in formats:
        suffix, content = renderers[fmt]
        path = directory / f"{stem}{suffix}"
        path.write_text(content, encoding="utf-8")
        written[fmt] = path
    return written


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _main(argv: Sequence[str] | None = None) -> int:
    import argparse
    import json

    parser = argparse.ArgumentParser(description="April 500 signal detector")
    parser.add_argument("symbol")
    parser.add_argument("--period", default="3mo")
    parser.add_argument("--interval", default="1h")
    parser.add_argument("--warmup", type=int, default=SignalDetector.DEFAULT_WARMUP_BARS)
    parser.add_argument(
        "--format",
        choices=("markdown", "narrative", "json", "html", "tsx", "all"),
        default="markdown",
        help=(
            "output format; 'narrative' is a prose analyst-note with per-indicator "
            "Investopedia links; 'all' writes every format to --out-dir"
        ),
    )
    parser.add_argument(
        "--out-dir",
        metavar="DIR",
        help=(
            "write the report to files in DIR instead of stdout "
            f"(default when --format is html/tsx/all: {DEFAULT_OUTPUT_DIR}/)"
        ),
    )
    parser.add_argument("--mtf", action="store_true", help="build multi-timeframe outlook")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
    detector = SignalDetector(warmup_bars=args.warmup)

    try:
        if args.mtf:
            outlook = MultiTimeframeOutlook(detector).build(args.symbol)
            print(json.dumps(outlook, indent=2))
            return 0
        run = detector.run(args.symbol, period=args.period, interval=args.interval)
    except SignalError as exc:
        print(f"error: {exc}")
        return 1

    # html/tsx are files, not terminal output — default them to the scans dir
    # so `--format html` alone does something useful.
    file_formats = ("html", "tsx", "all")
    out_dir = args.out_dir
    if out_dir is None and args.format in file_formats:
        out_dir = str(Path(__file__).resolve().parent / DEFAULT_OUTPUT_DIR)

    if out_dir is not None:
        formats = (
            ("html", "tsx", "json", "markdown", "narrative")
            if args.format == "all"
            else (args.format,)
        )
        written = write_reports(run, out_dir, formats=formats)
        for fmt, path in written.items():
            print(f"{fmt:9s} -> {path}")
        return 0

    if args.format == "json":
        print(json.dumps(run_to_json_dict(run), indent=2))
    elif args.format == "narrative":
        print(render_narrative(run))
    else:
        print(render_markdown(run))
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
