from __future__ import annotations

import pandas as pd

from marketreportkit.correlation import align_close_prices, correlation_report
from marketreportkit.levels import daily_state, key_levels, projected_range
from marketreportkit.market_types import equity_factor_snapshot, futures_term_structure, fx_session_report, macro_series_snapshot
from marketreportkit.profiles import classify_profile, gap_events, open_interest_trend_matrix, volume_profile
from marketreportkit.seasonality import hourly_report, session_breakdown, weekday_report
from marketreportkit.signals import active_signal_table, rsi
from marketreportkit.synthetic import make_ohlcv


def test_seasonality_reports_include_expected_groups() -> None:
    frame = make_ohlcv(periods=240, seed=9)
    weekday = weekday_report(frame, simulations=20)
    hourly = hourly_report(frame, simulations=20)
    sessions = session_breakdown(frame)

    assert len(weekday["summary"]) == 7
    assert len(hourly["summary"]) == 24
    assert set(sessions["group"]) == {"Open", "Asia", "West", "Late"}


def test_levels_signals_profiles_and_gaps_are_generated() -> None:
    frame = make_ohlcv(periods=240, seed=5)

    assert {"latest", "relative", "percentile"}.issubset(daily_state(frame).columns)
    assert {"method", "low", "high"}.issubset(projected_range(frame).columns)
    assert {"level", "price", "distance_pct"}.issubset(key_levels(frame).columns)
    assert rsi(frame["close"]).between(0, 100).all()
    assert "signal" in active_signal_table(frame).columns

    profile = volume_profile(frame, bins=12)
    assert profile["volume_share"].sum() > 0.99
    assert classify_profile(profile) in {"balanced", "wide_balanced", "upper_acceptance", "lower_acceptance", "double_distribution", "unknown"}

    gapped = frame.copy()
    gapped.iloc[40, gapped.columns.get_loc("open")] = gapped.iloc[39]["close"] * 1.04
    assert "gap_pct" in gap_events(gapped, min_gap_pct=0.01).columns


def test_correlation_and_open_interest_reports() -> None:
    base = make_ohlcv(periods=160, seed=1)
    alt = make_ohlcv(periods=160, seed=2)
    prices = align_close_prices({"BTC/USDT": base, "ETH/USDT": alt["close"]})
    report = correlation_report(prices, base="BTC/USDT", window=20)

    assert "ETH/USDT" in report["correlations"].index
    assert "ETH/USDT" in report["rolling"].columns

    open_interest = pd.Series(range(len(base)), index=base.index, dtype=float)
    matrix = open_interest_trend_matrix(base["close"], open_interest)
    assert {"price_trend", "open_interest_trend"}.issubset(matrix.columns)


def test_cross_market_lens_reports() -> None:
    frame = make_ohlcv(periods=260, seed=11)
    benchmark = make_ohlcv(periods=260, seed=12)
    macro = pd.Series([4.0, 4.1, 4.2, 4.15], index=pd.date_range("2024-01-01", periods=4, tz="UTC"))

    equity = equity_factor_snapshot(frame, benchmark_close=benchmark["close"])
    fx = fx_session_report(frame)
    macro_table = macro_series_snapshot(macro)
    curve = futures_term_structure({"M1": 100.0, "M2": 101.5, "M3": 100.5})

    assert "total_return_pct" in set(equity["metric"])
    assert "benchmark_beta" in set(equity["metric"])
    assert {"Asia", "Europe", "US", "Rollover"}.issubset(set(fx["session"].astype(str)))
    assert "latest" in set(macro_table["metric"])
    assert {"contract", "carry_pct_to_front", "structure"}.issubset(curve.columns)