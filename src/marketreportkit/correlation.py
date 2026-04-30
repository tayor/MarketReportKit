from __future__ import annotations

import numpy as np
import pandas as pd

from marketreportkit.metrics import log_returns


def align_close_prices(markets: dict[str, pd.DataFrame | pd.Series]) -> pd.DataFrame:
    columns = {}
    for name, data in markets.items():
        if isinstance(data, pd.Series):
            columns[name] = data.astype(float)
        else:
            columns[name] = data["close"].astype(float)
    return pd.DataFrame(columns).dropna(how="all").sort_index()


def correlation_report(prices: pd.DataFrame, base: str, window: int = 30) -> dict[str, pd.DataFrame | pd.Series]:
    returns = prices.apply(log_returns).dropna(how="all")
    correlations = returns.corr()[base].drop(labels=[base], errors="ignore").sort_values()
    return {
        "returns": returns,
        "correlations": correlations,
        "rolling": rolling_correlations(returns, base=base, window=window),
        "volatility_adjusted": volatility_adjusted_performance(returns, window=window),
    }


def rolling_correlations(returns: pd.DataFrame, base: str, window: int = 30) -> pd.DataFrame:
    result = pd.DataFrame(index=returns.index)
    for column in returns.columns:
        if column != base:
            result[column] = returns[base].rolling(window=window, min_periods=max(5, window // 3)).corr(returns[column])
    return result.dropna(how="all")


def volatility_adjusted_performance(returns: pd.DataFrame, window: int = 30) -> pd.DataFrame:
    cumulative = returns.fillna(0).cumsum()
    volatility = returns.rolling(window=window, min_periods=max(5, window // 3)).std().replace(0, np.nan)
    return (cumulative / volatility).replace([np.inf, -np.inf], np.nan)