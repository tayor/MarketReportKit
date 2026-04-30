from __future__ import annotations

from pathlib import Path

import pandas as pd

from marketreportkit.cli import main
from marketreportkit.reports import generate_html_report
from marketreportkit.synthetic import make_ohlcv


def test_generate_html_report_contains_sections_and_writes_file(tmp_path) -> None:
    frame = make_ohlcv(periods=180, seed=21)
    macro = pd.Series([4.0, 4.1, 4.2], index=pd.date_range("2024-01-01", periods=3, tz="UTC"))
    report = generate_html_report(
        frame,
        symbol="SPY",
        macro_series={"DGS10": macro},
        futures_curve={"M1": 100.0, "M2": 101.0},
        include_plotlyjs=False,
    )
    output = report.write(tmp_path / "report.html")

    assert output.exists()
    html = output.read_text(encoding="utf-8")
    assert "SPY Market Report" in html
    assert "Market State" in html
    assert "Market Lenses" in html
    assert "Macro Context" in html
    assert "Term Structure" in html
    assert "Seasonality" in html
    assert "Profiles And Gaps" in html


def test_cli_sample_writes_report(tmp_path) -> None:
    output = tmp_path / "sample.html"
    exit_code = main(["sample", "--output", str(output), "--periods", "120", "--seed", "12"])

    assert exit_code == 0
    assert output.exists()
    assert output.stat().st_size > 10_000


def test_cli_report_reads_csv(tmp_path) -> None:
    frame = make_ohlcv(periods=80, seed=3)
    csv_path = tmp_path / "input.csv"
    frame.reset_index().to_csv(csv_path, index=False)
    macro_path = tmp_path / "macro.csv"
    pd.DataFrame({"date": ["2024-01-01", "2024-01-02"], "value": [4.0, 4.1]}).to_csv(macro_path, index=False)
    output = tmp_path / "csv-report.html"

    main(
        [
            "report",
            "--csv",
            str(csv_path),
            "--symbol",
            "AAPL",
            "--macro-csv",
            f"DGS10={macro_path}",
            "--futures-curve",
            "M1=100",
            "--futures-curve",
            "M2=101",
            "--output",
            str(output),
        ]
    )

    assert Path(output).exists()
    html = output.read_text(encoding="utf-8")
    assert "AAPL Market Report" in html
    assert "Macro Context" in html
    assert "Term Structure" in html