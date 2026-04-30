from __future__ import annotations

import json
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from typing import Any, Iterable, Mapping
from urllib.error import URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import pandas as pd

OHLCV_COLUMNS = ("open", "high", "low", "close", "volume")


@dataclass(frozen=True)
class MarketData:
    frame: pd.DataFrame
    symbol: str
    timeframe: str
    source: str


@dataclass(frozen=True)
class SeriesData:
    series: pd.Series
    symbol: str
    source: str
    frequency: str = "unknown"


def normalize_ohlcv(data: pd.DataFrame | Iterable[Iterable[Any]], timestamp_unit: str | None = None) -> pd.DataFrame:
    """Normalize common OHLCV shapes to a UTC-indexed DataFrame."""

    if isinstance(data, pd.DataFrame):
        frame = data.copy()
    else:
        frame = pd.DataFrame(data, columns=["timestamp", *OHLCV_COLUMNS])

    rename_map = {column: str(column).strip().lower() for column in frame.columns}
    frame = frame.rename(columns=rename_map)

    if "date" in frame.columns and "timestamp" not in frame.columns:
        frame = frame.rename(columns={"date": "timestamp"})
    if "datetime" in frame.columns and "timestamp" not in frame.columns:
        frame = frame.rename(columns={"datetime": "timestamp"})
    if "time" in frame.columns and "timestamp" not in frame.columns:
        frame = frame.rename(columns={"time": "timestamp"})

    if "timestamp" in frame.columns:
        timestamps = frame.pop("timestamp")
        unit = timestamp_unit or _infer_timestamp_unit(timestamps)
        frame.index = pd.to_datetime(timestamps, utc=True, unit=unit, errors="coerce")
    else:
        frame.index = pd.to_datetime(frame.index, utc=True, errors="coerce")

    missing = [column for column in OHLCV_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(f"Missing OHLCV columns: {', '.join(missing)}")

    frame = frame.loc[frame.index.notna(), list(OHLCV_COLUMNS)]
    for column in OHLCV_COLUMNS:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")

    frame = frame.dropna(subset=OHLCV_COLUMNS)
    frame = frame[~frame.index.duplicated(keep="last")]
    frame = frame.sort_index()
    frame.index.name = "timestamp"
    return frame


def normalize_series(data: pd.DataFrame | pd.Series, name: str | None = None, timestamp_unit: str | None = None) -> pd.Series:
    """Normalize a one-column market or macro series to a UTC-indexed numeric Series."""

    if isinstance(data, pd.Series):
        series = data.copy()
        series.index = pd.to_datetime(series.index, utc=True, errors="coerce")
        series = pd.to_numeric(series.replace(".", pd.NA), errors="coerce")
        series = series.loc[series.index.notna()].dropna()
        series = series[~series.index.duplicated(keep="last")].sort_index()
        series.name = name or series.name or "value"
        return series

    frame = data.copy()
    rename_map = {column: str(column).strip().lower() for column in frame.columns}
    frame = frame.rename(columns=rename_map)
    timestamp_column = next((column for column in ("timestamp", "date", "datetime", "time", "observation_date") if column in frame.columns), None)

    if timestamp_column is not None:
        timestamps = frame.pop(timestamp_column)
    else:
        timestamps = frame.index

    ignored_columns = {"realtime_start", "realtime_end"}
    value_columns = [column for column in frame.columns if column not in ignored_columns]
    if not value_columns:
        raise ValueError("No value column found for series data")

    requested_name = name.lower() if name else None
    value_column = requested_name if requested_name in value_columns else value_columns[0]
    timestamp_sample = timestamps if isinstance(timestamps, pd.Series) else pd.Series(timestamps)
    unit = timestamp_unit or _infer_timestamp_unit(timestamp_sample)
    index = pd.to_datetime(timestamps, utc=True, unit=unit, errors="coerce")
    values = pd.to_numeric(frame[value_column].replace(".", pd.NA), errors="coerce")
    series = pd.Series(values.to_numpy(), index=index, name=name or value_column)
    series = series.loc[series.index.notna()].dropna()
    series = series[~series.index.duplicated(keep="last")].sort_index()
    series.index.name = "timestamp"
    return series


def _infer_timestamp_unit(values: pd.Series) -> str | None:
    if not pd.api.types.is_numeric_dtype(values):
        return None
    sample = pd.to_numeric(values.dropna().head(10), errors="coerce").dropna()
    if sample.empty:
        return None
    median = sample.abs().median()
    if median > 10**14:
        return "us"
    if median > 10**11:
        return "ms"
    if median > 10**8:
        return "s"
    return None


class CSVSource:
    def __init__(self, path: str | Path, symbol: str = "UNKNOWN", timeframe: str = "unknown") -> None:
        self.path = Path(path)
        self.symbol = symbol
        self.timeframe = timeframe

    def fetch_ohlcv(self) -> MarketData:
        frame = normalize_ohlcv(pd.read_csv(self.path))
        return MarketData(frame=frame, symbol=self.symbol, timeframe=self.timeframe, source=str(self.path))


class SyntheticDataSource:
    def __init__(self, seed: int = 42, start: str | datetime = "2024-01-01", start_price: float = 100.0) -> None:
        self.seed = seed
        self.start = start
        self.start_price = start_price

    def fetch_ohlcv(self, symbol: str = "SPY", timeframe: str = "1h", limit: int = 720) -> MarketData:
        from marketreportkit.synthetic import make_ohlcv

        frame = make_ohlcv(periods=limit, start=self.start, timeframe=timeframe, seed=self.seed, start_price=self.start_price)
        return MarketData(frame=frame, symbol=symbol, timeframe=timeframe, source="synthetic")


class YFinanceOHLCVSource:
    def __init__(self, auto_adjust: bool = False) -> None:
        self.auto_adjust = auto_adjust

    def fetch_ohlcv(
        self,
        symbol: str,
        timeframe: str = "1d",
        limit: int | None = None,
        period: str = "1y",
        start: datetime | str | None = None,
        end: datetime | str | None = None,
        params: Mapping[str, Any] | None = None,
    ) -> MarketData:
        try:
            import yfinance as yf
        except ImportError as exc:
            raise RuntimeError("Install yfinance to use YFinanceOHLCVSource") from exc

        history_kwargs = {
            "interval": _normalize_yfinance_timeframe(timeframe),
            "auto_adjust": self.auto_adjust,
            "actions": False,
            **dict(params or {}),
        }
        start_value = _to_timestamp(start)
        end_value = _to_timestamp(end)
        if start_value is not None or end_value is not None:
            history_kwargs["start"] = start_value
            history_kwargs["end"] = end_value
        else:
            history_kwargs["period"] = period

        history = yf.Ticker(symbol).history(**history_kwargs)
        if history.empty:
            raise ValueError(f"No data returned for symbol {symbol!r}")

        frame = history.reset_index()
        if "Volume" not in frame.columns:
            frame["Volume"] = 0.0
        frame = normalize_ohlcv(frame)
        if limit is not None:
            frame = frame.tail(limit)
        return MarketData(frame=frame, symbol=symbol, timeframe=timeframe, source="yfinance")


class StooqOHLCVSource:
    def __init__(self, api_key: str | None = None, base_url: str = "https://stooq.com/q/d/l/", timeout: int = 20) -> None:
        self.api_key = api_key or os.getenv("STOOQ_API_KEY")
        self.base_url = base_url
        self.timeout = timeout

    def fetch_ohlcv(
        self,
        symbol: str,
        timeframe: str = "1d",
        limit: int | None = None,
        start: datetime | str | None = None,
        end: datetime | str | None = None,
        params: Mapping[str, Any] | None = None,
    ) -> MarketData:
        query = {
            "s": symbol.lower(),
            "i": _normalize_stooq_timeframe(timeframe),
            **dict(params or {}),
        }
        if start is not None:
            query["d1"] = _format_yyyymmdd(start)
        if end is not None:
            query["d2"] = _format_yyyymmdd(end)
        if self.api_key:
            query["apikey"] = self.api_key

        try:
            raw = _read_remote_csv(f"{self.base_url}?{urlencode(query)}", timeout=self.timeout)
        except RuntimeError as exc:
            if "free API key" in str(exc):
                raise RuntimeError("Stooq requires a free API key; pass api_key or set STOOQ_API_KEY") from exc
            raise
        if raw.empty:
            raise ValueError(f"No Stooq data returned for symbol {symbol!r}")
        if "Volume" not in raw.columns and "volume" not in raw.columns:
            raw["Volume"] = 0.0
        frame = normalize_ohlcv(raw)
        if limit is not None:
            frame = frame.tail(limit)
        return MarketData(frame=frame, symbol=symbol, timeframe=timeframe, source="stooq")


class FREDSeriesSource:
    def __init__(self, base_url: str = "https://fred.stlouisfed.org/graph/fredgraph.csv", timeout: int = 20) -> None:
        self.base_url = base_url
        self.timeout = timeout

    def fetch_series(
        self,
        series_id: str,
        start: datetime | str | None = None,
        end: datetime | str | None = None,
        params: Mapping[str, Any] | None = None,
    ) -> SeriesData:
        query = {"id": series_id.upper(), **dict(params or {})}
        raw = _read_remote_csv(f"{self.base_url}?{urlencode(query)}", timeout=self.timeout)
        series = normalize_series(raw, name=series_id.upper())
        series = _filter_series_date_range(series, start=start, end=end)
        if series.empty:
            raise ValueError(f"No FRED data returned for series {series_id!r}")
        return SeriesData(series=series, symbol=series_id.upper(), source="fred")


class AlphaVantageOHLCVSource:
    def __init__(self, api_key: str | None = None, base_url: str = "https://www.alphavantage.co/query", timeout: int = 30) -> None:
        self.api_key = api_key or os.getenv("ALPHAVANTAGE_API_KEY")
        self.base_url = base_url
        self.timeout = timeout

    def fetch_ohlcv(
        self,
        symbol: str,
        timeframe: str = "1d",
        limit: int | None = None,
        outputsize: str = "compact",
        params: Mapping[str, Any] | None = None,
    ) -> MarketData:
        if not self.api_key:
            raise RuntimeError("Pass api_key or set ALPHAVANTAGE_API_KEY to use AlphaVantageOHLCVSource")

        query = {
            **_alpha_vantage_query(symbol=symbol, timeframe=timeframe, outputsize=outputsize, api_key=self.api_key),
            **dict(params or {}),
        }
        with urlopen(f"{self.base_url}?{urlencode(query)}", timeout=self.timeout) as response:
            payload = json.loads(response.read().decode("utf-8"))

        frame = _alpha_vantage_payload_to_frame(payload)
        if limit is not None:
            frame = frame.tail(limit)
        return MarketData(frame=frame, symbol=symbol, timeframe=timeframe, source="alpha_vantage")


def _filter_series_date_range(series: pd.Series, start: datetime | str | None = None, end: datetime | str | None = None) -> pd.Series:
    result = series
    if start is not None:
        result = result[result.index >= _to_timestamp(start)]
    if end is not None:
        result = result[result.index <= _to_timestamp(end)]
    return result


def _read_remote_csv(url: str, timeout: int) -> pd.DataFrame:
    request = Request(url, headers={"User-Agent": "MarketReportKit/0.1"})
    try:
        with urlopen(request, timeout=timeout) as response:
            content = response.read()
    except TimeoutError as exc:
        raise RuntimeError(f"Timed out fetching remote CSV after {timeout} seconds") from exc
    except URLError as exc:
        raise RuntimeError(f"Could not fetch remote CSV: {exc.reason}") from exc
    preview = content[:512].decode("utf-8", errors="ignore").lower()
    if "get your apikey" in preview:
        raise RuntimeError("Remote CSV source requires a free API key; pass api_key or set the provider environment variable")
    if "<html" in preview:
        raise ValueError("Remote source returned HTML instead of CSV")
    try:
        return pd.read_csv(BytesIO(content))
    except pd.errors.ParserError as exc:
        raise ValueError("Remote source did not return parseable CSV data") from exc


def _format_yyyymmdd(value: datetime | str) -> str:
    return pd.Timestamp(value).strftime("%Y%m%d")


def _normalize_stooq_timeframe(value: str) -> str:
    normalized = value.lower()
    mapping = {
        "d": "d",
        "1d": "d",
        "daily": "d",
        "w": "w",
        "1w": "w",
        "1wk": "w",
        "weekly": "w",
        "m": "m",
        "1mo": "m",
        "monthly": "m",
    }
    if normalized not in mapping:
        raise ValueError("Stooq supports daily, weekly, and monthly intervals")
    return mapping[normalized]


def _alpha_vantage_query(symbol: str, timeframe: str, outputsize: str, api_key: str) -> dict[str, str]:
    normalized = timeframe.lower()
    if normalized in {"1d", "d", "daily"}:
        return {"function": "TIME_SERIES_DAILY", "symbol": symbol, "outputsize": outputsize, "apikey": api_key}
    if normalized in {"1w", "1wk", "w", "weekly"}:
        return {"function": "TIME_SERIES_WEEKLY", "symbol": symbol, "apikey": api_key}
    if normalized in {"1mo", "mo", "monthly"}:
        return {"function": "TIME_SERIES_MONTHLY", "symbol": symbol, "apikey": api_key}

    interval_map = {
        "1m": "1min",
        "1min": "1min",
        "5m": "5min",
        "5min": "5min",
        "15m": "15min",
        "15min": "15min",
        "30m": "30min",
        "30min": "30min",
        "60m": "60min",
        "1h": "60min",
        "60min": "60min",
    }
    if normalized not in interval_map:
        raise ValueError("Alpha Vantage supports 1m, 5m, 15m, 30m, 1h, daily, weekly, and monthly intervals")
    return {
        "function": "TIME_SERIES_INTRADAY",
        "symbol": symbol,
        "interval": interval_map[normalized],
        "outputsize": outputsize,
        "apikey": api_key,
    }


def _alpha_vantage_payload_to_frame(payload: Mapping[str, Any]) -> pd.DataFrame:
    for error_key in ("Error Message", "Note", "Information"):
        if error_key in payload:
            raise ValueError(str(payload[error_key]))

    series_key = next((key for key, value in payload.items() if key.lower().startswith("time series") and isinstance(value, dict)), None)
    if series_key is None:
        raise ValueError("Alpha Vantage response did not contain a time series")

    rows = []
    for timestamp, values in payload[series_key].items():
        row: dict[str, Any] = {"timestamp": timestamp}
        for raw_name, raw_value in values.items():
            field_name = raw_name.split(". ", 1)[-1].strip().lower().replace("adjusted close", "close")
            if field_name in OHLCV_COLUMNS:
                row[field_name] = raw_value
        if "volume" not in row:
            row["volume"] = 0.0
        rows.append(row)

    return normalize_ohlcv(pd.DataFrame(rows))


def _to_timestamp(value: datetime | str | None) -> pd.Timestamp | None:
    if value is None:
        return None
    timestamp = pd.Timestamp(value)
    if timestamp.tzinfo is None:
        return timestamp.tz_localize("UTC")
    return timestamp.tz_convert("UTC")


def _normalize_yfinance_timeframe(value: str) -> str:
    return {"1h": "60m"}.get(value, value)