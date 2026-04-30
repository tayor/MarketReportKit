from __future__ import annotations

import numpy as np
import pandas as pd

from marketreportkit.metrics import average_true_range, historical_percentile, realized_range_pct


def daily_state(frame: pd.DataFrame, lookback: int = 30) -> pd.DataFrame:
    volume = frame["volume"]
    range_abs = frame["high"] - frame["low"]
    rows = [
        _state_row("volume", volume, lookback),
        _state_row("range", range_abs, lookback),
        _state_row("range_pct", realized_range_pct(frame), lookback),
    ]
    state = pd.DataFrame(rows).set_index("metric")
    state["activity_percentile"] = state["percentile"].mean()
    return state


def projected_range(frame: pd.DataFrame, atr_window: int = 5, volatility_window: int = 30) -> pd.DataFrame:
    close = float(frame["close"].iloc[-1])
    atr = float(average_true_range(frame, window=atr_window).iloc[-1])
    daily_vol = frame["close"].pct_change().rolling(volatility_window, min_periods=max(5, volatility_window // 3)).std().iloc[-1]
    volatility_points = float(close * daily_vol) if pd.notna(daily_vol) else np.nan
    blended_move = np.nanmean([atr, volatility_points])
    return pd.DataFrame(
        [
            {"method": "ATR", "move": atr, "low": close - atr, "high": close + atr},
            {"method": "Realized volatility", "move": volatility_points, "low": close - volatility_points, "high": close + volatility_points},
            {"method": "Blended", "move": blended_move, "low": close - blended_move, "high": close + blended_move},
        ]
    )


def key_levels(frame: pd.DataFrame, swing_window: int = 20) -> pd.DataFrame:
    close = float(frame["close"].iloc[-1])
    levels = {
        "Previous close": close,
        "Week open": _period_open(frame, "W"),
        "Month open": _period_open(frame, "MS"),
        "Rolling VWAP": _rolling_vwap(frame, swing_window),
        "Swing high": frame["high"].tail(swing_window).max(),
        "Swing low": frame["low"].tail(swing_window).min(),
        "High-volume close": frame.loc[frame["volume"].tail(swing_window).idxmax(), "close"],
    }
    forward_abs = frame["close"].pct_change().abs().dropna()
    rows = []
    for name, level in levels.items():
        distance = (float(level) / close - 1) if close else np.nan
        probability = float((forward_abs >= abs(distance)).mean() * 100) if len(forward_abs) else np.nan
        rows.append({"level": name, "price": float(level), "distance_pct": distance * 100, "reach_probability_pct": probability})
    return pd.DataFrame(rows)


def _state_row(name: str, series: pd.Series, lookback: int) -> dict[str, float | str]:
    recent = float(series.iloc[-1])
    average = float(series.rolling(lookback, min_periods=max(3, lookback // 3)).mean().iloc[-1])
    return {
        "metric": name,
        "latest": recent,
        "lookback_average": average,
        "relative": recent / average if average else np.nan,
        "percentile": historical_percentile(series),
    }


def _period_open(frame: pd.DataFrame, rule: str) -> float:
    grouped = frame["open"].resample(rule).first().dropna()
    if grouped.empty:
        return float(frame["open"].iloc[0])
    return float(grouped.iloc[-1])


def _rolling_vwap(frame: pd.DataFrame, window: int) -> float:
    subset = frame.tail(window)
    denominator = subset["volume"].sum()
    if denominator == 0:
        return float(subset["close"].iloc[-1])
    typical = (subset["high"] + subset["low"] + subset["close"]) / 3
    return float((typical * subset["volume"]).sum() / denominator)