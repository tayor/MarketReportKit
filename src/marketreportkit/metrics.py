from __future__ import annotations

import math

import numpy as np
import pandas as pd


def simple_returns(close: pd.Series) -> pd.Series:
    return close.astype(float).pct_change().replace([np.inf, -np.inf], np.nan)


def log_returns(close: pd.Series) -> pd.Series:
    close = close.astype(float)
    return np.log(close / close.shift(1)).replace([np.inf, -np.inf], np.nan)


def true_range(frame: pd.DataFrame) -> pd.Series:
    high = frame["high"].astype(float)
    low = frame["low"].astype(float)
    close = frame["close"].astype(float)
    previous_close = close.shift(1)
    ranges = pd.concat([(high - low), (high - previous_close).abs(), (low - previous_close).abs()], axis=1)
    return ranges.max(axis=1)


def average_true_range(frame: pd.DataFrame, window: int = 14) -> pd.Series:
    return true_range(frame).rolling(window=window, min_periods=max(2, window // 3)).mean()


def realized_range_pct(frame: pd.DataFrame) -> pd.Series:
    return ((frame["high"] - frame["low"]) / frame["open"].replace(0, np.nan)).replace([np.inf, -np.inf], np.nan)


def candle_body_ratio(frame: pd.DataFrame) -> pd.Series:
    denominator = (frame["high"] - frame["low"]).replace(0, np.nan)
    ratio = (frame["close"] - frame["open"]).abs() / denominator
    return ratio.clip(lower=0, upper=1).fillna(0)


def efficiency_ratio(frame: pd.DataFrame) -> float:
    if frame.empty:
        return float("nan")
    tape_length = (frame["close"] - frame["open"]).abs().sum()
    if tape_length == 0:
        return 0.0
    directional_move = abs(float(frame["close"].iloc[-1]) - float(frame["open"].iloc[0]))
    return float(np.clip(directional_move / tape_length, 0, 1))


def rolling_efficiency_ratio(frame: pd.DataFrame, window: int = 24) -> pd.Series:
    values = []
    index = frame.index
    for position in range(len(frame)):
        start = max(0, position - window + 1)
        subset = frame.iloc[start : position + 1]
        values.append(efficiency_ratio(subset) if len(subset) >= 2 else np.nan)
    return pd.Series(values, index=index, name="efficiency_ratio")


def relative_activity(series: pd.Series, window: int = 30, min_periods: int | None = None) -> pd.Series:
    min_periods = min_periods or max(3, window // 3)
    baseline = series.rolling(window=window, min_periods=min_periods).mean().shift(1)
    return (np.log(series.replace(0, np.nan)) - np.log(baseline.replace(0, np.nan))).replace([np.inf, -np.inf], np.nan)


def historical_percentile(series: pd.Series, value: float | None = None) -> float:
    clean = series.dropna().astype(float)
    if clean.empty:
        return float("nan")
    observed = float(clean.iloc[-1] if value is None else value)
    return float((clean <= observed).mean() * 100)


def sharpe_ratio(returns: pd.Series, annualization: float = 365.0) -> float:
    clean = returns.dropna().astype(float)
    if len(clean) < 2:
        return float("nan")
    std = clean.std(ddof=1)
    if std == 0 or math.isnan(std):
        return float("nan")
    return float(clean.mean() / std * math.sqrt(annualization))


def performance_summary(returns: pd.Series, annualization: float = 365.0) -> pd.Series:
    clean = returns.dropna().astype(float)
    gains = clean[clean > 0]
    losses = clean[clean < 0]
    mean_loss = losses.mean() if len(losses) else np.nan
    return pd.Series(
        {
            "# returns": float(len(clean)),
            "mean return %": clean.mean() * 100 if len(clean) else np.nan,
            "mean abs return %": clean.abs().mean() * 100 if len(clean) else np.nan,
            "return std %": clean.std(ddof=1) * 100 if len(clean) > 1 else np.nan,
            "sharpe ratio": sharpe_ratio(clean, annualization=annualization),
            "# gains": float(len(gains)),
            "# losses": float(len(losses)),
            "win %": len(gains) / len(clean) * 100 if len(clean) else np.nan,
            "mean gain %": gains.mean() * 100 if len(gains) else np.nan,
            "mean loss %": mean_loss * 100 if len(losses) else np.nan,
            "win/loss": abs(gains.mean() / mean_loss) if len(gains) and len(losses) and mean_loss != 0 else np.nan,
        }
    )


def forward_returns(close: pd.Series, horizon: int = 1) -> pd.Series:
    return (close.shift(-horizon) / close - 1).replace([np.inf, -np.inf], np.nan)


def permutation_bands(values: pd.Series, labels: pd.Series, simulations: int = 500, seed: int = 42) -> pd.DataFrame:
    data = pd.DataFrame({"value": values, "label": labels}).dropna()
    if data.empty:
        return pd.DataFrame(columns=["label", "lower", "upper"])
    rng = np.random.default_rng(seed)
    group_sizes = data.groupby("label").size().to_dict()
    simulated_means: dict[object, list[float]] = {label: [] for label in group_sizes}
    raw_values = data["value"].to_numpy(dtype=float)
    for _ in range(simulations):
        shuffled = rng.permutation(raw_values)
        start = 0
        for label, size in group_sizes.items():
            simulated_means[label].append(float(np.nanmean(shuffled[start : start + size])))
            start += size
    return pd.DataFrame(
        {
            "label": list(simulated_means),
            "lower": [np.nanpercentile(items, 5) for items in simulated_means.values()],
            "upper": [np.nanpercentile(items, 95) for items in simulated_means.values()],
        }
    )


def resample_ohlcv(frame: pd.DataFrame, rule: str) -> pd.DataFrame:
    return frame.resample(rule).agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}).dropna()