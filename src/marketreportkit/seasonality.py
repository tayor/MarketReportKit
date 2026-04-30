from __future__ import annotations

import numpy as np
import pandas as pd

from marketreportkit.metrics import candle_body_ratio, log_returns, performance_summary, permutation_bands, realized_range_pct

WEEKDAY_ORDER = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
SESSION_ORDER = ["Open", "Asia", "West", "Late"]


def weekday_report(frame: pd.DataFrame, simulations: int = 500, seed: int = 42) -> dict[str, pd.DataFrame]:
    data = _metric_frame(frame)
    data["group"] = data.index.day_name()
    summary = _group_summary(data, "group", WEEKDAY_ORDER)
    bands = _bands_for_metrics(data, "group", simulations=simulations, seed=seed)
    return {
        "summary": summary,
        "bands": bands,
        "returns_heatmap": _calendar_heatmap(log_returns(frame["close"]), group="weekday"),
        "volume_heatmap": _calendar_heatmap(frame["volume"], group="weekday"),
    }


def hourly_report(frame: pd.DataFrame, simulations: int = 500, seed: int = 42) -> dict[str, pd.DataFrame]:
    data = _metric_frame(frame)
    data["group"] = data.index.hour
    order = list(range(24))
    summary = _group_summary(data, "group", order)
    bands = _bands_for_metrics(data, "group", simulations=simulations, seed=seed)
    return {
        "summary": summary,
        "bands": bands,
        "returns_heatmap": _calendar_heatmap(log_returns(frame["close"]), group="hour"),
        "volume_heatmap": _calendar_heatmap(frame["volume"], group="hour"),
        "sessions": session_breakdown(frame),
    }


def session_breakdown(frame: pd.DataFrame) -> pd.DataFrame:
    data = _metric_frame(frame)
    data["session"] = session_labels(data.index)
    return _group_summary(data, "session", SESSION_ORDER)


def session_labels(index: pd.DatetimeIndex) -> pd.Series:
    hours = index.hour
    labels = np.select(
        [hours == 0, (hours >= 1) & (hours <= 9), (hours >= 10) & (hours <= 16)],
        ["Open", "Asia", "West"],
        default="Late",
    )
    return pd.Series(labels, index=index, name="session")


def _metric_frame(frame: pd.DataFrame) -> pd.DataFrame:
    returns = log_returns(frame["close"])
    return pd.DataFrame(
        {
            "volume": frame["volume"].astype(float),
            "volatility": realized_range_pct(frame) * 100,
            "performance": returns,
            "trend": candle_body_ratio(frame),
        },
        index=frame.index,
    )


def _group_summary(data: pd.DataFrame, group_column: str, order: list[object]) -> pd.DataFrame:
    rows = []
    for group in order:
        subset = data[data[group_column] == group]
        perf = performance_summary(subset["performance"], annualization=max(len(subset), 1))
        rows.append(
            {
                "group": group,
                "volume": subset["volume"].mean(),
                "volatility": subset["volatility"].mean(),
                "performance": perf["sharpe ratio"],
                "trend": subset["trend"].mean(),
                "observations": len(subset),
            }
        )
    return pd.DataFrame(rows)


def _bands_for_metrics(data: pd.DataFrame, group_column: str, simulations: int, seed: int) -> pd.DataFrame:
    frames = []
    for offset, metric in enumerate(["volume", "volatility", "performance", "trend"]):
        bands = permutation_bands(data[metric], data[group_column], simulations=simulations, seed=seed + offset)
        bands.insert(0, "metric", metric)
        frames.append(bands)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def _calendar_heatmap(series: pd.Series, group: str) -> pd.DataFrame:
    clean = series.dropna()
    if clean.empty:
        return pd.DataFrame()
    if group == "hour":
        table = pd.DataFrame({"date": clean.index.floor("D"), "hour": clean.index.hour, "value": clean.values})
        return table.pivot_table(index="date", columns="hour", values="value", aggfunc="sum").sort_index()
    index = clean.index.tz_convert(None) if clean.index.tz is not None else clean.index
    table = pd.DataFrame(
        {
            "week": index.to_period("W").start_time,
            "weekday": clean.index.day_name(),
            "value": clean.values,
        }
    )
    heatmap = table.pivot_table(index="week", columns="weekday", values="value", aggfunc="sum")
    return heatmap.reindex(columns=WEEKDAY_ORDER).sort_index()