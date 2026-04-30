from __future__ import annotations

import io
import json

import pandas as pd

import marketreportkit.data as data_module
from marketreportkit.data import (
    AlphaVantageOHLCVSource,
    CSVSource,
    FREDSeriesSource,
    StooqOHLCVSource,
    SyntheticDataSource,
    YFinanceOHLCVSource,
    normalize_ohlcv,
    normalize_series,
)


def test_normalize_ohlcv_sorts_deduplicates_and_uses_utc_index() -> None:
    rows = [
        [1_700_000_060_000, 11, 13, 10, 12, 100],
        [1_700_000_000_000, 10, 12, 9, 11, 90],
        [1_700_000_000_000, 10, 12, 9, 11.5, 95],
    ]

    frame = normalize_ohlcv(rows, timestamp_unit="ms")

    assert list(frame.columns) == ["open", "high", "low", "close", "volume"]
    assert frame.index.is_monotonic_increasing
    assert str(frame.index.tz) == "UTC"
    assert len(frame) == 2
    assert frame.iloc[0]["close"] == 11.5


def test_csv_source_reads_common_timestamp_column(tmp_path) -> None:
    path = tmp_path / "ohlcv.csv"
    pd.DataFrame(
        {
            "date": ["2024-01-01", "2024-01-02"],
            "open": [1, 2],
            "high": [3, 4],
            "low": [0.5, 1.5],
            "close": [2, 3],
            "volume": [100, 120],
        }
    ).to_csv(path, index=False)

    market = CSVSource(path, symbol="ETH/USDT", timeframe="1d").fetch_ohlcv()

    assert market.symbol == "ETH/USDT"
    assert market.timeframe == "1d"
    assert len(market.frame) == 2


def test_synthetic_source_is_deterministic() -> None:
    first = SyntheticDataSource(seed=123).fetch_ohlcv(limit=48).frame
    second = SyntheticDataSource(seed=123).fetch_ohlcv(limit=48).frame

    pd.testing.assert_frame_equal(first, second)
    assert (first["high"] >= first[["open", "close"]].max(axis=1)).all()
    assert (first["low"] <= first[["open", "close"]].min(axis=1)).all()


def test_yfinance_source_normalizes_history_shape(monkeypatch) -> None:
    history = pd.DataFrame(
        {
            "Date": pd.date_range("2024-01-01", periods=3, tz="UTC"),
            "Open": [100, 101, 102],
            "High": [101, 102, 103],
            "Low": [99, 100, 101],
            "Close": [100.5, 101.5, 102.5],
            "Volume": [1_000, 1_100, 1_200],
        }
    )

    class DummyTicker:
        def __init__(self, symbol: str) -> None:
            self.symbol = symbol

        def history(self, **kwargs):
            return history.set_index("Date")

    class DummyYF:
        @staticmethod
        def Ticker(symbol: str) -> DummyTicker:
            return DummyTicker(symbol)

    import sys

    monkeypatch.setitem(sys.modules, "yfinance", DummyYF)
    market = YFinanceOHLCVSource().fetch_ohlcv("SPY", timeframe="1d", period="1mo")

    assert market.symbol == "SPY"
    assert market.source == "yfinance"
    assert list(market.frame.columns) == ["open", "high", "low", "close", "volume"]


def test_stooq_source_normalizes_csv_response(monkeypatch) -> None:
    def fake_read_remote_csv(url: str, timeout: int):
        assert "stooq.com" in url
        assert "s=spy.us" in url
        assert "apikey=secret" in url
        assert timeout == 20
        return pd.DataFrame(
            {
                "Date": ["2024-01-01", "2024-01-02", "2024-01-03"],
                "Open": [100, 101, 102],
                "High": [101, 102, 103],
                "Low": [99, 100, 101],
                "Close": [100.5, 101.5, 102.5],
                "Volume": [1_000, 1_100, 1_200],
            }
        )

    monkeypatch.setattr(data_module, "_read_remote_csv", fake_read_remote_csv)
    market = StooqOHLCVSource(api_key="secret").fetch_ohlcv("SPY.US", timeframe="1d", limit=2)

    assert market.source == "stooq"
    assert market.symbol == "SPY.US"
    assert len(market.frame) == 2


def test_fred_series_source_normalizes_macro_csv(monkeypatch) -> None:
    def fake_read_remote_csv(url: str, timeout: int):
        assert "fredgraph.csv" in url
        assert "DGS10" in url
        assert timeout == 20
        return pd.DataFrame({"observation_date": ["2024-01-01", "2024-01-02", "2024-01-03"], "DGS10": [4.1, ".", 4.2]})

    monkeypatch.setattr(data_module, "_read_remote_csv", fake_read_remote_csv)
    data = FREDSeriesSource().fetch_series("DGS10")

    assert data.source == "fred"
    assert data.symbol == "DGS10"
    assert len(data.series) == 2
    assert str(data.series.index.tz) == "UTC"


def test_alpha_vantage_source_normalizes_json_payload(monkeypatch) -> None:
    payload = {
        "Meta Data": {"2. Symbol": "IBM"},
        "Time Series (Daily)": {
            "2024-01-02": {"1. open": "101", "2. high": "103", "3. low": "100", "4. close": "102", "5. volume": "1200"},
            "2024-01-01": {"1. open": "100", "2. high": "102", "3. low": "99", "4. close": "101", "5. volume": "1100"},
        },
    }

    def fake_urlopen(url: str, timeout: int):
        assert "TIME_SERIES_DAILY" in url
        assert "apikey=demo" in url
        return io.BytesIO(json.dumps(payload).encode("utf-8"))

    monkeypatch.setattr(data_module, "urlopen", fake_urlopen)
    market = AlphaVantageOHLCVSource(api_key="demo").fetch_ohlcv("IBM", timeframe="1d")

    assert market.source == "alpha_vantage"
    assert market.frame.iloc[-1]["close"] == 102


def test_normalize_series_reads_common_date_shapes() -> None:
    series = normalize_series(pd.DataFrame({"DATE": ["2024-01-01", "2024-01-02"], "VALUE": [1.5, 1.7]}), name="VALUE")

    assert list(series) == [1.5, 1.7]
    assert series.name == "VALUE"