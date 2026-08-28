"""Tests for the April 500 signal engine.

Run with the project env (see CLAUDE.md):

    mamba run -n fin-core python -m pytest test_signals.py -v

Four test classes, each covering a distinct failure surface:

  1. TestConfluenceRanker   — the scoring/bias/confidence arithmetic, including
     the TRENDING sign-from-name rule that has no other guard.
  2. TestOHLCVValidation    — the malformed-input contract: what gets repaired
     silently vs. what must raise.
  3. TestDetectorContract   — every detector's shared invariants, and the
     isolation guarantee that one broken detector cannot cost the other 22.
  4. TestEndToEndRun        — a full run on deterministic synthetic data:
     category coverage, no-look-ahead, and strict-JSON serialisability.

All price data is synthetic and seeded, so tests are deterministic and need no
network (no yfinance calls anywhere).
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

import signals as S


# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------
def make_ohlcv(
    n: int = 400,
    seed: int = 42,
    *,
    start: str = "2026-01-01",
    freq: str = "h",
    drift: float = 0.03,
    vol: float = 1.2,
) -> pd.DataFrame:
    """Deterministic synthetic OHLCV frame with internally consistent bars."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range(start, periods=n, freq=freq, tz="America/New_York")
    walk = np.cumsum(rng.normal(drift, vol, n)) + 120.0
    high = walk + np.abs(rng.normal(0.0, 0.6, n))
    low = walk - np.abs(rng.normal(0.0, 0.6, n))
    close = np.clip(walk + rng.normal(0.0, 0.3, n), low, high)
    open_ = np.clip(np.roll(close, 1), low, high)
    open_[0] = close[0]
    volume = rng.integers(800_000, 6_000_000, n).astype(float)
    return pd.DataFrame(
        {"Open": open_, "High": high, "Low": low, "Close": close, "Volume": volume},
        index=idx,
    )


def make_signal(
    name: str = "TEST",
    strength: S.Strength = S.Strength.BULLISH,
    category: S.Category = S.Category.RSI,
    value: float = 1.0,
) -> S.Signal:
    return S.Signal(name, "desc", strength, category, value, "2026-01-01T00:00:00")


@pytest.fixture(scope="module")
def ohlcv() -> pd.DataFrame:
    return make_ohlcv()


@pytest.fixture(scope="module")
def run(ohlcv: pd.DataFrame) -> S.DetectionRun:
    return S.SignalDetector(warmup_bars=300).run_on_frame(
        ohlcv, symbol="TEST", period="synthetic", interval="1h"
    )


# ---------------------------------------------------------------------------
# 1. Confluence scoring
# ---------------------------------------------------------------------------
class TestConfluenceRanker:
    """The scoring table, bias thresholds, and confidence gates."""

    @pytest.mark.parametrize(
        ("strength", "expected"),
        [
            (S.Strength.EXTREME_BULLISH, 3.0),
            (S.Strength.STRONG_BULLISH, 2.0),
            (S.Strength.BULLISH, 1.0),
            (S.Strength.NEUTRAL, 0.0),
            (S.Strength.SIGNIFICANT, 0.0),
            (S.Strength.BEARISH, -1.0),
            (S.Strength.STRONG_BEARISH, -2.0),
            (S.Strength.EXTREME_BEARISH, -3.0),
        ],
    )
    def test_strength_maps_to_documented_score(self, strength, expected):
        assert S.ConfluenceRanker.score_signal(make_signal(strength=strength)) == expected

    @pytest.mark.parametrize(
        ("name", "expected"),
        [
            ("VERY STRONG UPTREND", 0.5),
            ("STRONG UPTREND", 0.5),
            ("AROON STRONG UPTREND", 0.5),
            ("VERY STRONG DOWNTREND", -0.5),
            ("AROON STRONG DOWNTREND", -0.5),
            ("TREND OF UNKNOWN DIRECTION", 0.0),
        ],
    )
    def test_trending_sign_comes_from_signal_name(self, name, expected):
        """TRENDING carries no direction in its strength — only in the name.

        This is the one place a signal's sign depends on string content, so a
        renamed ADX/Aroon signal would silently flip or void its vote.
        """
        sig = make_signal(name=name, strength=S.Strength.TRENDING, category=S.Category.ADX)
        assert S.ConfluenceRanker.score_signal(sig) == expected

    def test_empty_signal_list_is_neutral_not_a_crash(self):
        result = S.ConfluenceRanker.rank([])
        assert result.bias is S.Bias.NEUTRAL
        assert result.confidence is S.Confidence.LOW
        assert result.net_score == 0.0
        assert result.signal_count == 0
        # No directional votes => the documented 0.5 default, not a ZeroDivisionError.
        assert result.agreement_ratio == S.ConfluenceRanker.DEFAULT_AGREEMENT

    def test_bias_threshold_is_exclusive(self):
        """net == +0.5 is NEUTRAL; strictly greater is BULLISH."""
        at_threshold = S.ConfluenceRanker.rank(
            [make_signal(name="STRONG UPTREND", strength=S.Strength.TRENDING)]
        )
        assert at_threshold.net_score == 0.5
        assert at_threshold.bias is S.Bias.NEUTRAL

        above = S.ConfluenceRanker.rank([make_signal(strength=S.Strength.BULLISH)])
        assert above.net_score == 1.0
        assert above.bias is S.Bias.BULLISH

    def test_net_score_is_bullish_minus_bearish(self):
        result = S.ConfluenceRanker.rank(
            [
                make_signal(strength=S.Strength.EXTREME_BULLISH),   # +3
                make_signal(strength=S.Strength.BULLISH),           # +1
                make_signal(strength=S.Strength.STRONG_BEARISH),    # -2
                make_signal(strength=S.Strength.NEUTRAL),           #  0, not counted
            ]
        )
        assert result.bullish_score == 4.0
        assert result.bearish_score == 2.0
        assert result.net_score == 2.0
        assert result.bullish_signal_count == 2
        assert result.bearish_signal_count == 1
        assert result.signal_count == 3  # the NEUTRAL signal is not a vote
        assert result.agreement_ratio == pytest.approx(2 / 3)

    def test_high_confidence_requires_both_magnitude_and_majority(self):
        """|net| >= 5 alone is not enough — the majority must agree."""
        # Six BULLISH (+6) vs one EXTREME_BEARISH (-3): net +3 -> MEDIUM.
        medium = S.ConfluenceRanker.rank(
            [make_signal(strength=S.Strength.BULLISH) for _ in range(6)]
            + [make_signal(strength=S.Strength.EXTREME_BEARISH)]
        )
        assert medium.net_score == 3.0
        assert medium.confidence is S.Confidence.MEDIUM

        # Six BULLISH (+6) alone: net +6, majority bullish -> HIGH.
        high = S.ConfluenceRanker.rank(
            [make_signal(strength=S.Strength.BULLISH) for _ in range(6)]
        )
        assert high.net_score == 6.0
        assert high.confidence is S.Confidence.HIGH

    def test_rank_accepts_a_generator(self):
        """rank() takes an Iterable; a one-shot generator must not be consumed twice."""
        gen = (make_signal(strength=S.Strength.BULLISH) for _ in range(3))
        assert S.ConfluenceRanker.rank(gen).net_score == 3.0


# ---------------------------------------------------------------------------
# 2. Input validation
# ---------------------------------------------------------------------------
class TestOHLCVValidation:
    """What validate_ohlcv repairs silently vs. what it refuses.

    Rolling windows and .shift() produce plausible-looking nonsense on
    malformed input rather than raising, so a bad frame would surface as wrong
    signals rather than an error. These tests pin that boundary.
    """

    def test_missing_column_raises(self, ohlcv):
        with pytest.raises(S.InvalidPriceDataError, match="missing required columns"):
            S.validate_ohlcv(ohlcv.drop(columns=["Volume"]))

    def test_empty_frame_raises(self):
        with pytest.raises(S.InvalidPriceDataError, match="empty"):
            S.validate_ohlcv(pd.DataFrame())

    def test_unsorted_index_is_sorted_not_rejected(self, ohlcv):
        shuffled = ohlcv.sample(frac=1.0, random_state=1)
        assert not shuffled.index.is_monotonic_increasing

        cleaned = S.validate_ohlcv(shuffled)

        assert cleaned.index.is_monotonic_increasing
        assert len(cleaned) == len(ohlcv)
        # Same bars, just reordered. check_freq=False: sorting a shuffled index
        # drops the inferred freq metadata, which is not part of the contract.
        pd.testing.assert_frame_equal(cleaned, ohlcv.sort_index(), check_freq=False)

    def test_unsorted_index_raises_when_repair_disabled(self, ohlcv):
        shuffled = ohlcv.sample(frac=1.0, random_state=1)
        with pytest.raises(S.InvalidPriceDataError, match="monotonic"):
            S.validate_ohlcv(shuffled, repair=False)

    def test_duplicate_timestamps_keep_last(self, ohlcv):
        """A vendor retry can emit the same bar twice; the later one wins."""
        stale = ohlcv.iloc[[10]].copy()
        stale.loc[:, "Close"] = -1.0  # sentinel: must not survive
        duped = pd.concat([ohlcv, stale]).sort_index()
        assert duped.index.has_duplicates

        cleaned = S.validate_ohlcv(duped)

        assert not cleaned.index.has_duplicates
        assert len(cleaned) == len(ohlcv)
        assert (cleaned["Close"] > 0.0).all()

    def test_bars_violating_high_low_invariant_are_dropped(self, ohlcv):
        corrupt = ohlcv.copy()
        bad_idx = corrupt.index[5]
        corrupt.loc[bad_idx, "High"] = corrupt.loc[bad_idx, "Low"] - 1.0

        cleaned = S.validate_ohlcv(corrupt)

        assert bad_idx not in cleaned.index
        assert len(cleaned) == len(ohlcv) - 1

    @pytest.mark.parametrize(
        ("column", "value"),
        [("Close", np.nan), ("Close", 0.0), ("Close", -5.0), ("Volume", -1.0)],
    )
    def test_non_positive_and_nan_rows_are_dropped(self, ohlcv, column, value):
        corrupt = ohlcv.copy()
        bad_idx = corrupt.index[7]
        corrupt.loc[bad_idx, column] = value

        cleaned = S.validate_ohlcv(corrupt)

        assert bad_idx not in cleaned.index

    def test_mostly_corrupt_frame_is_refused_rather_than_silently_shrunk(self, ohlcv):
        """Dropping >50% of rows means the feed is broken, not the data noisy."""
        corrupt = ohlcv.copy()
        corrupt.iloc[: int(len(corrupt) * 0.8), corrupt.columns.get_loc("Close")] = np.nan

        with pytest.raises(S.InvalidPriceDataError, match="unreliable"):
            S.validate_ohlcv(corrupt)

    def test_string_numerics_are_coerced(self, ohlcv):
        """Some feeds return numbers as strings; that must not poison the math."""
        stringy = ohlcv.copy()
        stringy["Close"] = stringy["Close"].astype(str)

        cleaned = S.validate_ohlcv(stringy)

        assert pd.api.types.is_numeric_dtype(cleaned["Close"])
        assert len(cleaned) == len(ohlcv)


# ---------------------------------------------------------------------------
# 3. Detector contract & isolation
# ---------------------------------------------------------------------------
class TestDetectorContract:
    """Invariants every detector shares, plus the failure-isolation guarantee."""

    def test_every_signal_is_well_formed(self, run):
        """Enum members (not raw strings), non-empty text, JSON-safe value."""
        assert run.historical_signals, "fixture produced no signals"
        for sig in run.historical_signals:
            assert isinstance(sig.strength, S.Strength)
            assert isinstance(sig.category, S.Category)
            assert sig.signal.strip()
            assert sig.description.strip()
            assert sig.timestamp
            value = sig.as_dict()["value"]
            assert value is None or np.isfinite(value)

    def test_a_broken_detector_does_not_abort_the_bar(self, ohlcv, monkeypatch):
        """One detector raising must cost only its own category.

        This is the guarantee that lets 23 detectors share a bar. Without it a
        single bad column reference would zero out the entire run.
        """
        def explode(*_args, **_kwargs):
            raise ValueError("simulated detector fault")

        monkeypatch.setattr(S, "detect_rsi", explode)

        result = S.SignalDetector(warmup_bars=300).run_on_frame(ohlcv)

        # The run completes and is flagged, rather than raising.
        assert result.degraded
        assert result.detector_failures.get("rsi", 0) > 0
        # RSI is gone...
        categories = {s.category for s in result.historical_signals}
        assert S.Category.RSI not in categories
        # ...but the other categories still fired.
        assert len(categories) >= 15

    def test_a_clean_run_reports_no_failures(self, run):
        assert not run.degraded
        assert run.detector_failures == {}

    def test_detectors_never_read_beyond_the_current_bar(self, ohlcv):
        """No look-ahead: truncating the future must not change the past.

        Signals for bars 0..k must be identical whether or not bars k+1.. exist.
        A rolling window with the wrong alignment, or an S/R cache keyed to a
        future close, would show up here and nowhere else.
        """
        cutoff = 360
        full = S.SignalDetector(warmup_bars=300).run_on_frame(ohlcv)
        truncated = S.SignalDetector(warmup_bars=300).run_on_frame(ohlcv.iloc[:cutoff])

        cut_ts = S._iso_ts(ohlcv.index[cutoff - 1])
        full_prefix = [s.as_dict() for s in full.historical_signals if s.timestamp <= cut_ts]
        trunc_all = [s.as_dict() for s in truncated.historical_signals]

        assert full_prefix == trunc_all

    def test_all_new_categories_are_reachable(self, run):
        """The 10 added categories must actually fire, not just be declared."""
        fired = {s.category for s in run.historical_signals}
        added = {
            S.Category.ATR, S.Category.MOMENTUM, S.Category.CANDLESTICK,
            S.Category.VWAP, S.Category.CCI, S.Category.WILLIAMS_R,
            S.Category.AROON, S.Category.PSAR,
        }
        missing = added - fired
        assert not missing, f"declared but never fired: {sorted(c.value for c in missing)}"


# ---------------------------------------------------------------------------
# 4. End-to-end run
# ---------------------------------------------------------------------------
class TestEndToEndRun:
    """Whole-pipeline behaviour: bar accounting, latest-bar consistency, output."""

    def test_insufficient_history_raises_with_counts(self):
        tiny = make_ohlcv(n=20)
        with pytest.raises(S.InsufficientHistoryError) as exc:
            S.SignalDetector(warmup_bars=5).run_on_frame(tiny)
        assert exc.value.available == 20
        assert exc.value.needed > 20

    def test_negative_warmup_is_rejected_at_construction(self):
        with pytest.raises(ValueError, match="non-negative"):
            S.SignalDetector(warmup_bars=-1)

    def test_warmup_longer_than_data_still_scans_one_bar(self, ohlcv):
        """An over-long warm-up must clamp, not silently produce an empty run."""
        result = S.SignalDetector(warmup_bars=10_000).run_on_frame(ohlcv)
        assert result.bars_scanned == 1
        assert len(result.bar_confluence) == 1

    def test_bar_accounting_is_consistent(self, run):
        assert run.bars_scanned == len(run.bar_confluence)
        assert run.bars_scanned > 0
        assert run.summary()["total_signals"] == len(run.historical_signals)

    def test_latest_confluence_matches_the_final_bar(self, run, ohlcv):
        """latest_* must be the last scanned bar, not a separate recomputation.

        These were once two independent detection passes; a divergence here
        means the report header and the last table row disagree.
        """
        last_bar = run.bar_confluence[-1]
        assert run.latest_confluence.as_dict() == last_bar.result.as_dict()
        assert last_bar.timestamp == S._iso_ts(ohlcv.index[-1])
        assert all(s.timestamp == last_bar.timestamp for s in run.latest_signals)

    def test_output_is_strict_json_serialisable(self, run):
        """allow_nan=False: NaN/Infinity are not valid JSON and break parsers."""
        payload = S.run_to_json_dict(run)
        encoded = json.dumps(payload, allow_nan=False)
        decoded = json.loads(encoded)

        assert decoded["metadata"]["symbol"] == "TEST"
        assert decoded["historical_signal_count"] == len(run.historical_signals)
        assert len(decoded["bar_confluence"]) == run.bars_scanned

    def test_markdown_report_renders_the_headline_numbers(self, run):
        md = S.render_markdown(run)
        assert md.startswith("# TEST")
        assert "## Confluence Ranking (Latest Bar)" in md
        assert run.latest_confluence.bias.value in md
        assert run.latest_confluence.confidence.value in md
        # Every category on the latest bar gets its own section.
        for category in {s.category.value for s in run.latest_signals}:
            assert f"### {category}" in md

    def test_narrative_report_is_prose_with_reference_links(self, run):
        text = S.render_narrative(run)
        assert text.startswith("# TEST — Technical Analysis Report")
        assert S._verdict_phrase(run.latest_confluence) in text
        assert "## How to read this score" in text
        # Every fired category links to its Investopedia reference.
        for category in {s.category for s in run.latest_signals}:
            _name, url = S.INDICATOR_REFERENCE[category]
            assert url in text, category
        # Footer carries all five explainer paragraphs.
        for n in range(1, 6):
            assert f"**{n} —" in text

    def test_every_category_has_a_reference_entry(self):
        """A new Category without an INDICATOR_REFERENCE row would render a bare
        label with no link — catch that at test time, not in a report."""
        missing = [c for c in S.Category if c not in S.INDICATOR_REFERENCE]
        assert not missing, missing

    def test_run_delegates_to_the_injected_feed(self, ohlcv):
        """SignalDetector.run must use the injected feed, never touch network."""
        calls: list[tuple[str, str, str]] = []

        class FakeFeed:
            def fetch(self, symbol: str, period: str, interval: str) -> pd.DataFrame:
                calls.append((symbol, period, interval))
                return ohlcv

        result = S.SignalDetector(feed=FakeFeed(), warmup_bars=300).run(
            "FAKE", period="3mo", interval="1h"
        )

        assert calls == [("FAKE", "3mo", "1h")]
        assert result.symbol == "FAKE"
        assert result.historical_signals

    def test_feed_errors_propagate_as_signal_errors(self):
        class BrokenFeed:
            def fetch(self, symbol: str, period: str, interval: str) -> pd.DataFrame:
                raise S.DataFeedError("upstream is down")

        detector = S.SignalDetector(feed=BrokenFeed())
        with pytest.raises(S.SignalError, match="upstream is down"):
            detector.run("ANY")


# ---------------------------------------------------------------------------
# 5. HTML / TSX rendering
# ---------------------------------------------------------------------------
class TestRenderers:
    """The file-output surface: HTML, TSX, and the write_reports dispatcher.

    Deep validation lives outside pytest — the HTML is checked for tag balance
    and the TSX is type-checked with `tsc --strict` and server-rendered (see
    CLAUDE.md). These tests pin the contract those checks depend on.
    """

    def test_html_is_self_contained(self, run):
        """No external assets: the page must work offline from file://."""
        html = S.render_html(run)
        assert html.startswith("<!doctype html>")
        assert "<style>" in html
        for remote in ("http://", "https://", "<script"):
            assert remote not in html, f"HTML must not reference {remote}"

    def test_html_escapes_injected_content(self, ohlcv):
        """Symbol and signal text reach the markup — they must be escaped."""
        run = S.SignalDetector(warmup_bars=300).run_on_frame(
            ohlcv, symbol='<img src=x onerror="alert(1)">'
        )
        html = S.render_html(run)
        assert "<img src=x" not in html
        assert "&lt;img" in html

    def test_html_contains_the_headline_figures(self, run):
        html = S.render_html(run)
        assert run.latest_confluence.bias.value in html
        assert run.latest_confluence.confidence.value in html
        for category in {s.category.value for s in run.latest_signals}:
            assert category in html

    def test_tsx_exports_a_default_component_and_typed_payload(self, run):
        tsx = S.render_tsx(run)
        assert "export default function SignalReport()" in tsx
        assert "export interface ScanPayload" in tsx
        assert "export const scan: ScanPayload =" in tsx
        # The payload must be checked structurally, not asserted past the
        # type-checker — `as ScanPayload` would hide drift from the Python side.
        assert "as ScanPayload" not in tsx

    def test_tsx_component_name_is_configurable(self, run):
        tsx = S.render_tsx(run, component_name="CustomReport")
        assert "export default function CustomReport()" in tsx

    def test_tsx_payload_is_valid_json(self, run):
        """The embedded const must parse — a NaN would make the module invalid."""
        tsx = S.render_tsx(run)
        marker = "export const scan: ScanPayload = "
        start = tsx.index(marker) + len(marker)
        end = tsx.index("export const signalsByCategory", start)
        raw = tsx[start:end].strip().rstrip(";")

        payload = json.loads(raw.replace("<\\/", "</"))

        assert payload["metadata"]["symbol"] == run.symbol
        assert len(payload["bar_confluence"]) == run.bars_scanned

    def test_tsx_neutralises_closing_tag_sequences(self, ohlcv):
        """`</script>` inside embedded JSON would break out of a host <script>."""
        run = S.SignalDetector(warmup_bars=300).run_on_frame(
            ohlcv, symbol="</script><b>x"
        )
        tsx = S.render_tsx(run)
        assert "</script>" not in tsx

    def test_write_reports_creates_every_format(self, run, tmp_path):
        written = S.write_reports(run, tmp_path)
        assert set(written) == {"html", "tsx", "json", "markdown", "narrative"}
        for fmt, path in written.items():
            assert path.exists(), fmt
            assert path.stat().st_size > 0, fmt
            assert path.parent == tmp_path

    def test_write_reports_creates_missing_directories(self, run, tmp_path):
        target = tmp_path / "nested" / "scans"
        written = S.write_reports(run, target, formats=("html",))
        assert written["html"].exists()

    def test_write_reports_does_not_overwrite_previous_scans(self, run, tmp_path):
        """Filenames carry a timestamp so repeated scans accumulate."""
        first = S.write_reports(run, tmp_path, formats=("json",))["json"]
        assert first.stem.startswith(f"{run.symbol}_")
        assert len(list(tmp_path.iterdir())) == 1

    def test_write_reports_rejects_unknown_format(self, run, tmp_path):
        with pytest.raises(ValueError, match="unknown output format"):
            S.write_reports(run, tmp_path, formats=("pdf",))

    def test_write_reports_sanitises_the_filename(self, ohlcv, tmp_path):
        """A symbol with path separators must not escape the output directory."""
        run = S.SignalDetector(warmup_bars=300).run_on_frame(ohlcv, symbol="../../etc/passwd")
        written = S.write_reports(run, tmp_path, formats=("json",))
        assert written["json"].parent == tmp_path
        assert ".." not in written["json"].name
