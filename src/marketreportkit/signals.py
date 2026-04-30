from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from marketreportkit.metrics import forward_returns, performance_summary, relative_activity


@dataclass(frozen=True)
class Signal:
    name: str
    condition: pd.Series


def default_daily_signals(frame: pd.DataFrame) -> list[Signal]:
    close = frame["close"]
    volume_rel = relative_activity(frame["volume"], window=30)
    range_rel = relative_activity(frame["high"] - frame["low"], window=30)
    rsi_14 = rsi(close, window=14)
    range_position = (close - frame["low"]) / (frame["high"] - frame["low"]).replace(0, np.nan)
    return [
        Signal("Close above 20-period average", close > close.rolling(20, min_periods=5).mean()),
        Signal("Close above 50-period average", close > close.rolling(50, min_periods=10).mean()),
        Signal("Upper half of range", range_position > 0.5),
        Signal("Lower half of range", range_position < 0.5),
        Signal("RSI above 70", rsi_14 > 70),
        Signal("RSI below 30", rsi_14 < 30),
        Signal("Low relative volume", volume_rel < volume_rel.quantile(0.2)),
        Signal("High relative volume", volume_rel > volume_rel.quantile(0.8)),
        Signal("Low relative range", range_rel < range_rel.quantile(0.2)),
        Signal("High relative range", range_rel > range_rel.quantile(0.8)),
    ]


def active_signal_table(frame: pd.DataFrame, horizon: int = 1) -> pd.DataFrame:
    returns = forward_returns(frame["close"], horizon=horizon)
    rows = []
    for signal in default_daily_signals(frame):
        aligned = signal.condition.reindex(frame.index).fillna(False).astype(bool)
        if not bool(aligned.iloc[-1]):
            continue
        summary = performance_summary(returns[aligned], annualization=max(1, 365 / horizon))
        row = {"signal": signal.name, **summary.to_dict()}
        rows.append(row)
    if not rows:
        return pd.DataFrame(columns=["signal", "# returns", "mean return %", "sharpe ratio", "win %"])
    return pd.DataFrame(rows).sort_values(["# returns", "sharpe ratio"], ascending=[False, False])


def rsi(close: pd.Series, window: int = 14) -> pd.Series:
    diff = close.diff()
    gains = diff.clip(lower=0)
    losses = -diff.clip(upper=0)
    avg_gain = gains.ewm(alpha=1 / window, min_periods=window, adjust=False).mean()
    avg_loss = losses.ewm(alpha=1 / window, min_periods=window, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return (100 - (100 / (1 + rs))).fillna(50)