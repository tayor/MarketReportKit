"""Market analytics and report generation."""

from marketreportkit.data import (
    AlphaVantageOHLCVSource,
    CSVSource,
    FREDSeriesSource,
    MarketData,
    SeriesData,
    StooqOHLCVSource,
    SyntheticDataSource,
    YFinanceOHLCVSource,
    normalize_ohlcv,
    normalize_series,
)
from marketreportkit.reports import HTMLReport, generate_html_report

YahooFinanceOHLCVSource = YFinanceOHLCVSource

__all__ = [
    "AlphaVantageOHLCVSource",
    "CSVSource",
    "FREDSeriesSource",
    "HTMLReport",
    "MarketData",
    "SeriesData",
    "StooqOHLCVSource",
    "SyntheticDataSource",
    "YahooFinanceOHLCVSource",
    "YFinanceOHLCVSource",
    "generate_html_report",
    "normalize_ohlcv",
    "normalize_series",
]

__version__ = "0.1.0"