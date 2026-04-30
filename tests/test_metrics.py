from __future__ import annotations

import numpy as np
import pandas as pd

from marketreportkit.metrics import (
    average_true_range,
    candle_body_ratio,
    efficiency_ratio,
    forward_returns,
    log_returns,
    performance_summary,
    relative_activity,
    true_range,
)
from marketreportkit.synthetic import make_ohlcv


def test_core_metrics_have_expected_shape_and_ranges() -> None:
    frame = make_ohlcv(periods=120, seed=4)

    assert len(true_range(frame)) == len(frame)
    assert average_true_range(frame).dropna().gt(0).all()
    assert candle_body_ratio(frame).between(0, 1).all()
    assert 0 <= efficiency_ratio(frame.tail(24)) <= 1
    assert relative_activity(frame["volume"]).dropna().notna().all()


def test_return_helpers_and_summary() -> None:
    close = pd.Series([100.0, 110.0, 99.0, 108.9])

    logs = log_returns(close)
    forwards = forward_returns(close)
    summary = performance_summary(forwards)

    assert np.isclose(logs.iloc[1], np.log(1.1))
    assert np.isclose(forwards.iloc[0], 0.1)
    assert summary["# returns"] == 3
    assert "sharpe ratio" in summary.index