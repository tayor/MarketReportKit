from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from marketreportkit.data import (
    AlphaVantageOHLCVSource,
    CSVSource,
    FREDSeriesSource,
    StooqOHLCVSource,
    SyntheticDataSource,
    YFinanceOHLCVSource,
    normalize_series,
)
from marketreportkit.reports import generate_html_report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="marketreportkit", description="Generate market analysis reports.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    sample = subparsers.add_parser("sample", help="Generate a report from deterministic synthetic data.")
    sample.add_argument("--symbol", default="SPY")
    sample.add_argument("--timeframe", default="1h")
    sample.add_argument("--periods", type=int, default=720)
    sample.add_argument("--seed", type=int, default=42)
    sample.add_argument("--output", required=True)
    sample.set_defaults(func=_sample)

    download = subparsers.add_parser(
        "download",
        aliases=["fetch"],
        help="Download OHLCV data through yfinance and generate a report.",
    )
    download.add_argument("--symbol", default="SPY")
    download.add_argument("--source", choices=["yfinance", "stooq", "alpha-vantage", "alphavantage"], default="yfinance")
    download.add_argument("--interval", default="1d")
    download.add_argument("--period", default="1y")
    download.add_argument("--start")
    download.add_argument("--end")
    download.add_argument("--limit", type=int)
    download.add_argument("--api-key")
    download.add_argument("--output", required=True)
    download.set_defaults(func=_download)

    report = subparsers.add_parser("report", help="Generate a report from a CSV file.")
    report.add_argument("--csv", required=True)
    report.add_argument("--symbol", default="SPY")
    report.add_argument("--timeframe", default="unknown")
    report.add_argument("--macro-csv", action="append", default=[], help="Attach a macro CSV as LABEL=path or path.")
    report.add_argument("--futures-curve", action="append", default=[], help="Attach a curve point as CONTRACT=price.")
    report.add_argument("--output", required=True)
    report.set_defaults(func=_report)

    macro = subparsers.add_parser("macro", help="Download a free FRED macro series to CSV.")
    macro.add_argument("--series", required=True)
    macro.add_argument("--start")
    macro.add_argument("--end")
    macro.add_argument("--output", required=True)
    macro.set_defaults(func=_macro)

    args = parser.parse_args(argv)
    try:
        args.func(args)
    except Exception as exc:
        parser.exit(1, f"marketreportkit: error: {exc}\n")
    return 0


def _sample(args: argparse.Namespace) -> None:
    source = SyntheticDataSource(seed=args.seed)
    market = source.fetch_ohlcv(symbol=args.symbol, timeframe=args.timeframe, limit=args.periods)
    _write_report(market.frame, market.symbol, args.output)


def _download(args: argparse.Namespace) -> None:
    if args.source == "yfinance":
        source = YFinanceOHLCVSource()
        market = source.fetch_ohlcv(
            symbol=args.symbol,
            timeframe=args.interval,
            limit=args.limit,
            period=args.period,
            start=args.start,
            end=args.end,
        )
    elif args.source == "stooq":
        source = StooqOHLCVSource(api_key=args.api_key)
        market = source.fetch_ohlcv(symbol=args.symbol, timeframe=args.interval, limit=args.limit, start=args.start, end=args.end)
    else:
        source = AlphaVantageOHLCVSource(api_key=args.api_key)
        market = source.fetch_ohlcv(symbol=args.symbol, timeframe=args.interval, limit=args.limit)
    _write_report(market.frame, market.symbol, args.output)


def _report(args: argparse.Namespace) -> None:
    market = CSVSource(args.csv, symbol=args.symbol, timeframe=args.timeframe).fetch_ohlcv()
    _write_report(
        market.frame,
        market.symbol,
        args.output,
        macro_series=_read_macro_csvs(args.macro_csv),
        futures_curve=_parse_futures_curve(args.futures_curve),
    )


def _macro(args: argparse.Namespace) -> None:
    data = FREDSeriesSource().fetch_series(args.series, start=args.start, end=args.end)
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    data.series.rename(args.series).to_frame().to_csv(path, index_label="timestamp")
    print(path)


def _read_macro_csvs(items: list[str]) -> dict[str, pd.Series]:
    series_map = {}
    for item in items:
        if "=" in item:
            label, path_text = item.split("=", 1)
            path = Path(path_text)
        else:
            path = Path(item)
            label = path.stem
        series_map[label] = normalize_series(pd.read_csv(path), name=label)
    return series_map


def _parse_futures_curve(items: list[str]) -> dict[str, float]:
    curve = {}
    for item in items:
        contract, price = item.split("=", 1)
        curve[contract] = float(price)
    return curve


def _write_report(frame, symbol: str, output: str, macro_series=None, futures_curve=None) -> None:
    path = Path(output)
    report = generate_html_report(frame, symbol=symbol, macro_series=macro_series or None, futures_curve=futures_curve or None)
    report.write(path)
    print(path)


if __name__ == "__main__":
    raise SystemExit(main())