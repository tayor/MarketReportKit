from __future__ import annotations

import numpy as np
import pandas as pd

from marketreportkit.metrics import performance_summary


def volume_profile(frame: pd.DataFrame, bins: int = 24) -> pd.DataFrame:
    typical_price = (frame["high"] + frame["low"] + frame["close"]) / 3
    categories = pd.cut(typical_price, bins=bins, duplicates="drop")
    profile = frame.groupby(categories, observed=True)["volume"].sum().reset_index()
    profile.columns = ["price_bin", "volume"]
    total = profile["volume"].sum()
    profile["volume_share"] = profile["volume"] / total if total else 0
    profile["mid_price"] = profile["price_bin"].apply(lambda interval: float(interval.mid))
    return profile


def classify_profile(profile: pd.DataFrame) -> str:
    if profile.empty or profile["volume_share"].sum() == 0:
        return "unknown"
    shares = profile["volume_share"].to_numpy(dtype=float)
    center = np.average(np.linspace(0, 1, len(shares)), weights=shares)
    concentration = shares.max()
    if _has_separated_peaks(shares):
        return "double_distribution"
    if center >= 0.58:
        return "upper_acceptance"
    if center <= 0.42:
        return "lower_acceptance"
    if concentration >= 0.18:
        return "balanced"
    return "wide_balanced"


def gap_events(frame: pd.DataFrame, min_gap_pct: float = 0.005, lookahead: int = 7) -> pd.DataFrame:
    rows = []
    previous_close = frame["close"].shift(1)
    gaps = frame["open"] / previous_close - 1
    for timestamp, gap in gaps.dropna().items():
        if abs(gap) < min_gap_pct:
            continue
        position = frame.index.get_loc(timestamp)
        future = frame.iloc[position : position + lookahead + 1]
        target = previous_close.loc[timestamp]
        if gap > 0:
            filled = bool((future["low"] <= target).any())
        else:
            filled = bool((future["high"] >= target).any())
        rows.append({"timestamp": timestamp, "gap_pct": float(gap * 100), "filled": filled, "bars_checked": len(future)})
    return pd.DataFrame(rows)


def open_interest_trend_matrix(price: pd.Series, open_interest: pd.Series, lookback: int = 5, horizon: int = 1) -> pd.DataFrame:
    aligned = pd.DataFrame({"price": price, "open_interest": open_interest}).dropna()
    price_trend = np.where(aligned["price"] > aligned["price"].shift(lookback), "rising", "falling")
    oi_trend = np.where(aligned["open_interest"] > aligned["open_interest"].shift(lookback), "rising", "falling")
    returns = aligned["price"].shift(-horizon) / aligned["price"] - 1
    rows = []
    for price_label in ["rising", "falling"]:
        for oi_label in ["rising", "falling"]:
            mask = (price_trend == price_label) & (oi_trend == oi_label)
            summary = performance_summary(returns[mask], annualization=max(1, 365 / horizon))
            rows.append({"price_trend": price_label, "open_interest_trend": oi_label, **summary.to_dict()})
    return pd.DataFrame(rows)


def _has_separated_peaks(shares: np.ndarray) -> bool:
    if len(shares) < 6:
        return False
    peak_indices = np.argpartition(shares, -2)[-2:]
    peak_indices.sort()
    if peak_indices[1] - peak_indices[0] < max(2, len(shares) // 4):
        return False
    valley = shares[peak_indices[0] : peak_indices[1] + 1].min()
    return bool(valley < min(shares[peak_indices[0]], shares[peak_indices[1]]) * 0.55)