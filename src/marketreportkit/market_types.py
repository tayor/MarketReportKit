from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd

from marketreportkit.metrics import simple_returns


def equity_factor_snapshot(
    frame: pd.DataFrame | pd.Series,
    benchmark_close: pd.Series | None = None,
    annualization: float = 252.0,
) -> pd.DataFrame:
    close = _close_series(frame)
    returns = simple_returns(close).dropna()
    rows = [
        ("total_return_pct", _total_return(close) * 100),
        ("annualized_vol_pct", returns.std(ddof=1) * np.sqrt(annualization) * 100 if len(returns) > 1 else np.nan),
        ("max_drawdown_pct", max_drawdown(close) * 100),
        ("distance_to_200ma_pct", _distance_to_moving_average(close, window=200) * 100),
        ("positive_days_pct", (returns > 0).mean() * 100 if len(returns) else np.nan),
    ]

    if benchmark_close is not None:
        aligned = pd.concat({"asset": returns, "benchmark": simple_returns(benchmark_close)}, axis=1, sort=False).dropna()
        if len(aligned) > 2:
            benchmark_variance = aligned["benchmark"].var(ddof=1)
            beta = aligned["asset"].cov(aligned["benchmark"]) / benchmark_variance if benchmark_variance else np.nan
            rows.extend(
                [
                    ("benchmark_correlation", aligned["asset"].corr(aligned["benchmark"])),
                    ("benchmark_beta", beta),
                    ("relative_return_pct", (aligned["asset"].sum() - aligned["benchmark"].sum()) * 100),
                ]
            )

    return pd.DataFrame(rows, columns=["metric", "value"])


def macro_series_snapshot(series: pd.Series) -> pd.DataFrame:
    clean = series.dropna().astype(float).sort_index()
    if clean.empty:
        return pd.DataFrame(columns=["metric", "value"])

    rows = [
        ("latest", float(clean.iloc[-1])),
        ("change_1_observation", _absolute_change(clean, 1)),
        ("change_21_observations", _absolute_change(clean, 21)),
        ("change_63_observations", _absolute_change(clean, 63)),
        ("zscore_1y", _rolling_zscore(clean, window=min(252, len(clean)))),
    ]
    return pd.DataFrame(rows, columns=["metric", "value"])


def futures_term_structure(curve: Mapping[str, float] | pd.Series, front_contract: str | None = None) -> pd.DataFrame:
    prices = pd.Series(curve, dtype=float).dropna()
    if prices.empty:
        return pd.DataFrame(columns=["contract", "price", "carry_pct_to_front", "slope_pct_to_previous", "structure"])

    front = front_contract if front_contract in prices.index else str(prices.index[0])
    front_price = float(prices.loc[front])
    table = pd.DataFrame({"contract": prices.index.astype(str), "price": prices.values})
    table["carry_pct_to_front"] = (table["price"] / front_price - 1) * 100 if front_price else np.nan
    table["slope_pct_to_previous"] = table["price"].pct_change() * 100
    table["structure"] = np.select(
        [table["slope_pct_to_previous"] > 0, table["slope_pct_to_previous"] < 0],
        ["contango", "backwardation"],
        default="flat",
    )
    return table


def fx_session_report(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty or len(pd.Index(frame.index.hour).unique()) < 2:
        return pd.DataFrame(columns=["session", "observations", "avg_return_pct", "hit_rate_pct", "avg_range_pct", "volume_share_pct"])

    sessions = pd.Series([_fx_session(hour) for hour in frame.index.hour], index=frame.index, name="session")
    returns = simple_returns(frame["close"]) * 100
    range_pct = (frame["high"] - frame["low"]) / frame["open"].replace(0, np.nan) * 100
    data = pd.DataFrame({"session": sessions, "return_pct": returns, "range_pct": range_pct, "volume": frame["volume"]}).dropna(subset=["session"])
    total_volume = data["volume"].sum()
    grouped = data.groupby("session", observed=True)
    summary = grouped.agg(
        observations=("return_pct", "count"),
        avg_return_pct=("return_pct", "mean"),
        hit_rate_pct=("return_pct", lambda values: (values > 0).mean() * 100),
        avg_range_pct=("range_pct", "mean"),
        volume=("volume", "sum"),
    ).reset_index()
    summary["volume_share_pct"] = summary["volume"] / total_volume * 100 if total_volume else np.nan
    summary = summary.drop(columns=["volume"])
    order = ["Asia", "Europe", "US", "Rollover"]
    summary["session"] = pd.Categorical(summary["session"], categories=order, ordered=True)
    return summary.sort_values("session").reset_index(drop=True)


def max_drawdown(close: pd.Series) -> float:
    clean = close.dropna().astype(float)
    if clean.empty:
        return float("nan")
    drawdown = clean / clean.cummax() - 1
    return float(drawdown.min())


def _close_series(frame: pd.DataFrame | pd.Series) -> pd.Series:
    if isinstance(frame, pd.Series):
        return frame.dropna().astype(float)
    return frame["close"].dropna().astype(float)


def _total_return(close: pd.Series) -> float:
    clean = close.dropna().astype(float)
    if len(clean) < 2 or clean.iloc[0] == 0:
        return float("nan")
    return float(clean.iloc[-1] / clean.iloc[0] - 1)


def _distance_to_moving_average(close: pd.Series, window: int) -> float:
    clean = close.dropna().astype(float)
    if clean.empty:
        return float("nan")
    min_periods = min(window, max(5, len(clean) // 3))
    average = clean.rolling(window=window, min_periods=min_periods).mean().iloc[-1]
    return float(clean.iloc[-1] / average - 1) if average else float("nan")


def _absolute_change(series: pd.Series, periods: int) -> float:
    if len(series) <= periods:
        return float("nan")
    return float(series.iloc[-1] - series.iloc[-periods - 1])


def _rolling_zscore(series: pd.Series, window: int) -> float:
    if window < 3:
        return float("nan")
    sample = series.tail(window)
    std = sample.std(ddof=1)
    return float((sample.iloc[-1] - sample.mean()) / std) if std else float("nan")


def _fx_session(hour: int) -> str:
    if 0 <= hour < 7:
        return "Asia"
    if 7 <= hour < 13:
        return "Europe"
    if 13 <= hour < 20:
        return "US"
    return "Rollover"