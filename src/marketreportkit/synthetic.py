from __future__ import annotations

from datetime import datetime

import numpy as np
import pandas as pd


def make_ohlcv(
    periods: int = 720,
    start: str | datetime = "2024-01-01",
    timeframe: str = "1h",
    seed: int = 42,
    start_price: float = 40_000.0,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    index = pd.date_range(start=start, periods=periods, freq=_to_pandas_freq(timeframe), tz="UTC")

    hour = index.hour.to_numpy()
    weekday = index.dayofweek.to_numpy()
    intraday_wave = 0.0007 * np.sin((hour - 8) / 24 * 2 * np.pi)
    weekend_drag = np.where(weekday >= 5, -0.00025, 0.00015)
    shocks = rng.normal(0, 0.010 if _is_intraday(timeframe) else 0.035, periods)
    returns = intraday_wave + weekend_drag + shocks

    close = start_price * np.exp(np.cumsum(returns))
    open_ = np.r_[start_price, close[:-1]]
    spread = np.maximum(np.abs(close - open_), close * rng.uniform(0.001, 0.015, periods))
    high = np.maximum(open_, close) + spread * rng.uniform(0.35, 1.2, periods)
    low = np.minimum(open_, close) - spread * rng.uniform(0.35, 1.2, periods)

    volume_base = rng.lognormal(mean=12.0, sigma=0.45, size=periods)
    session_boost = np.where((hour >= 12) & (hour <= 17), 1.45, 1.0)
    open_boost = np.where(hour == 0, 1.25, 1.0)
    weekend_discount = np.where(weekday >= 5, 0.72, 1.0)
    volume = volume_base * session_boost * open_boost * weekend_discount

    frame = pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close, "volume": volume},
        index=index,
    )
    frame.index.name = "timestamp"
    return frame


def _is_intraday(timeframe: str) -> bool:
    return not timeframe.lower().endswith("d")


def _to_pandas_freq(timeframe: str) -> str:
    value = timeframe.strip().lower()
    if value.endswith("m"):
        return f"{int(value[:-1])}min"
    if value.endswith("h"):
        return f"{int(value[:-1])}h"
    if value.endswith("d"):
        return f"{int(value[:-1])}D"
    return value