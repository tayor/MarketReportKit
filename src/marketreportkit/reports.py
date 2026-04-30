from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from jinja2 import Template
from plotly.subplots import make_subplots

from marketreportkit.correlation import correlation_report
from marketreportkit.levels import daily_state, key_levels, projected_range
from marketreportkit.market_types import equity_factor_snapshot, futures_term_structure, fx_session_report, macro_series_snapshot
from marketreportkit.metrics import average_true_range, log_returns, rolling_efficiency_ratio
from marketreportkit.profiles import classify_profile, gap_events, volume_profile
from marketreportkit.seasonality import hourly_report, session_breakdown, weekday_report
from marketreportkit.signals import active_signal_table


@dataclass(frozen=True)
class HTMLReport:
    html: str
    symbol: str
    title: str

    def write(self, path: str | Path) -> Path:
        output = Path(path)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(self.html, encoding="utf-8")
        return output


def generate_html_report(
    frame: pd.DataFrame,
    symbol: str = "SPY",
    title: str | None = None,
    correlation_prices: pd.DataFrame | None = None,
    correlation_base: str | None = None,
    benchmark_close: pd.Series | None = None,
    macro_series: Mapping[str, pd.Series] | None = None,
    futures_curve: Mapping[str, float] | pd.Series | None = None,
    include_plotlyjs: bool = True,
) -> HTMLReport:
    if frame.empty:
        raise ValueError("Cannot generate a report from an empty OHLCV frame")

    frame = frame.sort_index().copy()
    report_title = title or f"{symbol} Market Report"
    state = daily_state(frame)
    projection = projected_range(frame)
    levels = key_levels(frame)
    weekday = weekday_report(frame, simulations=200)
    hourly = hourly_report(frame, simulations=200)
    sessions = session_breakdown(frame)
    signals = active_signal_table(frame)
    profile = volume_profile(frame.tail(min(len(frame), 240)))
    profile_label = classify_profile(profile)
    gaps = gap_events(frame)
    correlation = correlation_report(correlation_prices, correlation_base or symbol) if correlation_prices is not None else None
    market_lens = equity_factor_snapshot(frame, benchmark_close=benchmark_close)
    fx_sessions = fx_session_report(frame)
    macro_table = _macro_context_table(macro_series or {})
    term_structure = futures_term_structure(futures_curve) if futures_curve is not None else pd.DataFrame()

    charts = _build_charts(
        frame,
        projection,
        weekday,
        hourly,
        profile,
        correlation,
        macro_series=macro_series,
        term_structure=term_structure,
        include_plotlyjs=include_plotlyjs,
    )
    html = Template(_TEMPLATE).render(
        title=report_title,
        symbol=symbol,
        generated_at=pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%d %H:%M UTC"),
        start=frame.index.min().strftime("%Y-%m-%d %H:%M UTC"),
        end=frame.index.max().strftime("%Y-%m-%d %H:%M UTC"),
        rows=len(frame),
        last_close=float(frame["close"].iloc[-1]),
        atr=float(average_true_range(frame).iloc[-1]),
        realized_vol=float(log_returns(frame["close"]).tail(30).std() * np.sqrt(365) * 100),
        efficiency=float(rolling_efficiency_ratio(frame).iloc[-1]),
        profile_label=profile_label.replace("_", " ").title(),
        charts=charts,
        state_table=_table(state.reset_index()),
        projection_table=_table(projection),
        levels_table=_table(levels),
        signals_table=_table(signals),
        market_lens_table=_table(market_lens),
        fx_sessions_table=_table(fx_sessions) if not fx_sessions.empty else None,
        macro_table=_table(macro_table) if not macro_table.empty else None,
        term_structure_table=_table(term_structure) if not term_structure.empty else None,
        weekday_table=_table(weekday["summary"]),
        hourly_table=_table(hourly["summary"]),
        sessions_table=_table(sessions),
        gaps_table=_table(gaps.tail(15)) if not gaps.empty else "<p>No qualifying gaps found.</p>",
        correlation_table=_table(correlation["correlations"].rename("correlation").reset_index().rename(columns={"index": "market"})) if correlation else None,
    )
    return HTMLReport(html=html, symbol=symbol, title=report_title)


def _build_charts(
    frame: pd.DataFrame,
    projection: pd.DataFrame,
    weekday: dict[str, pd.DataFrame],
    hourly: dict[str, pd.DataFrame],
    profile: pd.DataFrame,
    correlation: dict[str, Any] | None,
    macro_series: Mapping[str, pd.Series] | None,
    term_structure: pd.DataFrame,
    include_plotlyjs: bool,
) -> dict[str, str]:
    include_flag: bool | str = True if include_plotlyjs else "cdn"
    charts = {
        "price": _figure_html(_price_chart(frame, projection), include_flag),
        "weekday": _figure_html(_seasonality_chart(weekday["summary"], "Weekday Seasonality"), False),
        "hourly": _figure_html(_seasonality_chart(hourly["summary"], "Hour-of-Day Seasonality"), False),
        "hourly_heatmap": _figure_html(_heatmap_chart(hourly["returns_heatmap"], "Hour-of-Day Return Heatmap"), False),
        "profile": _figure_html(_profile_chart(profile), False),
    }
    if correlation is not None:
        charts["correlation"] = _figure_html(_correlation_chart(correlation), False)
    if macro_series:
        charts["macro"] = _figure_html(_macro_chart(macro_series), False)
    if not term_structure.empty:
        charts["term_structure"] = _figure_html(_term_structure_chart(term_structure), False)
    return charts


def _price_chart(frame: pd.DataFrame, projection: pd.DataFrame) -> go.Figure:
    figure = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.72, 0.28], vertical_spacing=0.04)
    figure.add_trace(
        go.Candlestick(
            x=frame.index,
            open=frame["open"],
            high=frame["high"],
            low=frame["low"],
            close=frame["close"],
            name="OHLC",
        ),
        row=1,
        col=1,
    )
    for window, color in [(20, "#2563eb"), (50, "#7c3aed")]:
        average = frame["close"].rolling(window, min_periods=max(5, window // 4)).mean()
        figure.add_trace(go.Scatter(x=frame.index, y=average, name=f"MA {window}", line={"color": color, "width": 1.6}), row=1, col=1)
    blended = projection[projection["method"] == "Blended"].iloc[0]
    for label, price, color in [("Projected high", blended["high"], "#16a34a"), ("Projected low", blended["low"], "#dc2626")]:
        figure.add_trace(
            go.Scatter(x=[frame.index.min(), frame.index.max()], y=[price, price], name=label, line={"color": color, "dash": "dot"}),
            row=1,
            col=1,
        )
    figure.add_trace(go.Bar(x=frame.index, y=frame["volume"], name="Volume", marker_color="#64748b"), row=2, col=1)
    figure.update_layout(template="plotly_white", height=620, margin={"l": 40, "r": 20, "t": 30, "b": 20}, xaxis_rangeslider_visible=False)
    return figure


def _seasonality_chart(summary: pd.DataFrame, title: str) -> go.Figure:
    figure = make_subplots(specs=[[{"secondary_y": True}]])
    figure.add_trace(go.Bar(x=summary["group"].astype(str), y=summary["volatility"], name="Range %", marker_color="#0891b2"), secondary_y=False)
    figure.add_trace(go.Scatter(x=summary["group"].astype(str), y=summary["performance"], name="Sharpe", mode="lines+markers", line={"color": "#ea580c"}), secondary_y=True)
    figure.update_layout(template="plotly_white", title=title, height=420, margin={"l": 40, "r": 40, "t": 50, "b": 40})
    figure.update_yaxes(title_text="Average Range %", secondary_y=False)
    figure.update_yaxes(title_text="Sharpe", secondary_y=True)
    return figure


def _heatmap_chart(heatmap: pd.DataFrame, title: str) -> go.Figure:
    if heatmap.empty:
        figure = go.Figure()
        figure.add_annotation(text="No intraday heatmap available", showarrow=False)
        return figure
    figure = go.Figure(data=go.Heatmap(z=heatmap.to_numpy(), x=list(heatmap.columns), y=[str(item)[:10] for item in heatmap.index], colorscale="RdBu", zmid=0))
    figure.update_layout(template="plotly_white", title=title, height=420, margin={"l": 70, "r": 20, "t": 50, "b": 40})
    return figure


def _profile_chart(profile: pd.DataFrame) -> go.Figure:
    figure = px.bar(profile, x="volume_share", y="mid_price", orientation="h", title="Recent Volume Profile", template="plotly_white")
    figure.update_layout(height=430, margin={"l": 50, "r": 20, "t": 50, "b": 40})
    figure.update_xaxes(tickformat=".0%")
    return figure


def _correlation_chart(correlation: dict[str, Any]) -> go.Figure:
    correlations = correlation["correlations"]
    figure = go.Figure(go.Bar(x=correlations.index.astype(str), y=correlations.values, marker_color="#0f766e"))
    figure.update_layout(template="plotly_white", title="Return Correlations", height=420, margin={"l": 40, "r": 20, "t": 50, "b": 70})
    figure.update_yaxes(range=[-1, 1])
    return figure


def _macro_context_table(series_map: Mapping[str, pd.Series]) -> pd.DataFrame:
    rows = []
    for name, series in series_map.items():
        for _, row in macro_series_snapshot(series).iterrows():
            rows.append({"series": name, "metric": row["metric"], "value": row["value"]})
    return pd.DataFrame(rows)


def _macro_chart(series_map: Mapping[str, pd.Series]) -> go.Figure:
    figure = go.Figure()
    for name, series in series_map.items():
        clean = series.dropna().astype(float).sort_index()
        figure.add_trace(go.Scatter(x=clean.index, y=clean.values, mode="lines", name=name))
    figure.update_layout(template="plotly_white", title="Macro Series", height=420, margin={"l": 40, "r": 20, "t": 50, "b": 40})
    return figure


def _term_structure_chart(term_structure: pd.DataFrame) -> go.Figure:
    figure = go.Figure(go.Scatter(x=term_structure["contract"], y=term_structure["price"], mode="lines+markers", name="Curve"))
    figure.update_layout(template="plotly_white", title="Futures Term Structure", height=420, margin={"l": 40, "r": 20, "t": 50, "b": 50})
    return figure


def _figure_html(figure: go.Figure, include_plotlyjs: bool | str) -> str:
    return figure.to_html(full_html=False, include_plotlyjs=include_plotlyjs, config={"displaylogo": False, "responsive": True})


def _table(frame: pd.DataFrame, max_rows: int = 30) -> str:
    if frame.empty:
        return "<p>No rows available.</p>"
    table = frame.head(max_rows).copy()
    for column in table.columns:
        if pd.api.types.is_datetime64_any_dtype(table[column]):
            table[column] = table[column].dt.strftime("%Y-%m-%d %H:%M")
        elif pd.api.types.is_numeric_dtype(table[column]):
            table[column] = table[column].map(lambda value: "" if pd.isna(value) else f"{value:,.4f}")
    return table.to_html(index=False, classes="data-table", border=0, escape=True)


_TEMPLATE = """
<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{{ title }}</title>
  <style>
    :root { color-scheme: light; --ink: #172033; --muted: #5b6678; --line: #d7dee8; --panel: #f7f9fc; --accent: #0f766e; }
    * { box-sizing: border-box; }
    body { margin: 0; font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; color: var(--ink); background: #ffffff; }
    header { padding: 28px 32px 18px; border-bottom: 1px solid var(--line); background: linear-gradient(180deg, #f7fbff 0%, #ffffff 100%); }
    main { padding: 24px 32px 42px; max-width: 1380px; margin: 0 auto; }
    h1 { margin: 0 0 8px; font-size: 30px; font-weight: 720; letter-spacing: 0; }
    h2 { margin: 34px 0 14px; font-size: 20px; letter-spacing: 0; }
    h3 { margin: 22px 0 10px; font-size: 16px; letter-spacing: 0; }
    p { color: var(--muted); line-height: 1.55; }
    .meta { display: flex; flex-wrap: wrap; gap: 12px 18px; color: var(--muted); font-size: 13px; }
    .kpis { display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 12px; margin: 22px 0; }
    .kpi { border: 1px solid var(--line); border-radius: 8px; padding: 14px 16px; background: #fff; }
    .kpi span { display: block; color: var(--muted); font-size: 12px; text-transform: uppercase; letter-spacing: .06em; }
    .kpi strong { display: block; margin-top: 6px; font-size: 20px; }
    .section-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(420px, 1fr)); gap: 18px; align-items: start; }
    .panel { border: 1px solid var(--line); border-radius: 8px; padding: 16px; background: var(--panel); overflow-x: auto; }
    .chart { border: 1px solid var(--line); border-radius: 8px; padding: 8px; background: #fff; overflow: hidden; }
    .data-table { width: 100%; border-collapse: collapse; font-size: 13px; background: #fff; }
    .data-table th, .data-table td { border-bottom: 1px solid #e6ebf2; padding: 8px 10px; text-align: right; white-space: nowrap; }
    .data-table th:first-child, .data-table td:first-child { text-align: left; }
    .data-table th { color: #334155; background: #eef3f8; font-weight: 650; }
    footer { color: var(--muted); border-top: 1px solid var(--line); padding: 20px 32px 34px; font-size: 12px; }
    @media (max-width: 720px) { header, main, footer { padding-left: 16px; padding-right: 16px; } .section-grid { grid-template-columns: 1fr; } .kpi strong { font-size: 18px; } }
  </style>
</head>
<body>
  <header>
    <h1>{{ title }}</h1>
    <div class="meta">
      <span>{{ symbol }}</span>
      <span>{{ rows }} rows</span>
      <span>{{ start }} to {{ end }}</span>
      <span>Generated {{ generated_at }}</span>
    </div>
  </header>
  <main>
    <section class="kpis">
      <div class="kpi"><span>Last Close</span><strong>{{ "{:,.2f}".format(last_close) }}</strong></div>
      <div class="kpi"><span>ATR</span><strong>{{ "{:,.2f}".format(atr) }}</strong></div>
      <div class="kpi"><span>Realized Vol</span><strong>{{ "{:,.2f}%".format(realized_vol) }}</strong></div>
      <div class="kpi"><span>Efficiency</span><strong>{{ "{:.2f}".format(efficiency) }}</strong></div>
      <div class="kpi"><span>Profile</span><strong>{{ profile_label }}</strong></div>
    </section>

    <section class="chart">{{ charts.price | safe }}</section>

    <h2>Market State</h2>
    <div class="section-grid">
      <div class="panel"><h3>Relative Activity</h3>{{ state_table | safe }}</div>
      <div class="panel"><h3>Projected Range</h3>{{ projection_table | safe }}</div>
      <div class="panel"><h3>Key Levels</h3>{{ levels_table | safe }}</div>
      <div class="panel"><h3>Active Signals</h3>{{ signals_table | safe }}</div>
    </div>

        <h2>Market Lenses</h2>
        <div class="section-grid">
            <div class="panel"><h3>Risk Snapshot</h3>{{ market_lens_table | safe }}</div>
            {% if fx_sessions_table %}<div class="panel"><h3>FX Session Lens</h3>{{ fx_sessions_table | safe }}</div>{% endif %}
            {% if macro_table %}<div class="chart">{{ charts.macro | safe }}</div><div class="panel"><h3>Macro Context</h3>{{ macro_table | safe }}</div>{% endif %}
            {% if term_structure_table %}<div class="chart">{{ charts.term_structure | safe }}</div><div class="panel"><h3>Term Structure</h3>{{ term_structure_table | safe }}</div>{% endif %}
        </div>

    <h2>Seasonality</h2>
    <div class="section-grid">
      <div class="chart">{{ charts.weekday | safe }}</div>
      <div class="panel"><h3>Weekday Metrics</h3>{{ weekday_table | safe }}</div>
      <div class="chart">{{ charts.hourly | safe }}</div>
      <div class="panel"><h3>Hour Metrics</h3>{{ hourly_table | safe }}</div>
      <div class="chart">{{ charts.hourly_heatmap | safe }}</div>
      <div class="panel"><h3>Session Metrics</h3>{{ sessions_table | safe }}</div>
    </div>

    <h2>Profiles And Gaps</h2>
    <div class="section-grid">
      <div class="chart">{{ charts.profile | safe }}</div>
      <div class="panel"><h3>Recent Gap Events</h3>{{ gaps_table | safe }}</div>
    </div>

    {% if correlation_table %}
    <h2>Correlations</h2>
    <div class="section-grid">
      <div class="chart">{{ charts.correlation | safe }}</div>
      <div class="panel"><h3>Return Correlations</h3>{{ correlation_table | safe }}</div>
    </div>
    {% endif %}
  </main>
    <footer>Generated by MarketReportKit.</footer>
</body>
</html>
"""