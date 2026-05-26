from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from utils.risk_metrics import calculate_drawdown, monthly_returns


BLUE = "#2563EB"
GREEN = "#10B981"
RED = "#EF4444"
ORANGE = "#F97316"
GRAY = "#64748B"


def apply_layout(fig: go.Figure, height: int = 380) -> go.Figure:
    fig.update_layout(
        height=height,
        template="plotly_white",
        margin=dict(l=24, r=24, t=52, b=28),
        font=dict(family="Arial, Microsoft YaHei, sans-serif", size=13, color="#111827"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        hovermode="x unified",
        plot_bgcolor="white",
        paper_bgcolor="white",
    )
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor="#E5E7EB")
    return fig


def candlestick_chart(backtest_df: pd.DataFrame) -> go.Figure:
    fig = go.Figure(
        data=[
            go.Candlestick(
                x=backtest_df["date"],
                open=backtest_df["open"],
                high=backtest_df["high"],
                low=backtest_df["low"],
                close=backtest_df["close"],
                name="K线",
                increasing_line_color=GREEN,
                decreasing_line_color=RED,
            )
        ]
    )
    fig.update_layout(title="价格 K 线图", xaxis_rangeslider_visible=False, yaxis_title="价格")
    return apply_layout(fig, height=430)


def signal_chart(backtest_df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=backtest_df["date"], y=backtest_df["close"], mode="lines", name="收盘价", line=dict(color=BLUE, width=2)))

    buys = backtest_df[backtest_df["buy_signal"]]
    sells = backtest_df[backtest_df["sell_signal"]]
    fig.add_trace(go.Scatter(x=buys["date"], y=buys["close"], mode="markers", name="买入", marker=dict(color=GREEN, size=10, symbol="triangle-up")))
    fig.add_trace(go.Scatter(x=sells["date"], y=sells["close"], mode="markers", name="卖出", marker=dict(color=RED, size=10, symbol="triangle-down")))

    if "short_ma" in backtest_df.columns:
        fig.add_trace(go.Scatter(x=backtest_df["date"], y=backtest_df["short_ma"], mode="lines", name="短均线", line=dict(color=ORANGE, width=1.5)))
    if "long_ma" in backtest_df.columns:
        fig.add_trace(go.Scatter(x=backtest_df["date"], y=backtest_df["long_ma"], mode="lines", name="长均线", line=dict(color=GRAY, width=1.5)))
    if "rolling_high" in backtest_df.columns:
        fig.add_trace(go.Scatter(x=backtest_df["date"], y=backtest_df["rolling_high"], mode="lines", name="突破上轨", line=dict(color=GREEN, width=1, dash="dot")))
        fig.add_trace(go.Scatter(x=backtest_df["date"], y=backtest_df["rolling_low"], mode="lines", name="跌破下轨", line=dict(color=RED, width=1, dash="dot")))

    fig.update_layout(title="买卖点信号图", yaxis_title="价格")
    return apply_layout(fig)


def nav_chart(backtest_df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=backtest_df["date"], y=backtest_df["strategy_nav"], mode="lines", name="策略净值", line=dict(color=BLUE, width=3)))
    fig.add_trace(go.Scatter(x=backtest_df["date"], y=backtest_df["benchmark_nav"], mode="lines", name="买入持有净值", line=dict(color=GRAY, width=2)))
    fig.update_layout(title="策略净值曲线 vs 买入持有净值曲线", yaxis_title="净值")
    return apply_layout(fig)


def drawdown_chart(backtest_df: pd.DataFrame) -> go.Figure:
    drawdown = calculate_drawdown(backtest_df["strategy_nav"])
    fig = px.area(
        x=backtest_df["date"],
        y=drawdown,
        title="回撤曲线",
        labels={"x": "日期", "y": "回撤"},
        color_discrete_sequence=[RED],
    )
    fig.update_yaxes(tickformat=".0%")
    return apply_layout(fig)


def monthly_heatmap(backtest_df: pd.DataFrame) -> go.Figure:
    monthly = monthly_returns(backtest_df)
    pivot = monthly.pivot(index="year", columns="month_num", values="monthly_return").sort_index()
    month_labels = ["1月", "2月", "3月", "4月", "5月", "6月", "7月", "8月", "9月", "10月", "11月", "12月"]
    fig = go.Figure(
        data=go.Heatmap(
            z=pivot.values,
            x=month_labels,
            y=pivot.index.astype(str),
            colorscale=[[0, RED], [0.5, "#F8FAFC"], [1, GREEN]],
            zmid=0,
            text=[[f"{v:.1%}" if pd.notna(v) else "" for v in row] for row in pivot.values],
            texttemplate="%{text}",
            hovertemplate="年份 %{y}<br>月份 %{x}<br>收益 %{z:.2%}<extra></extra>",
        )
    )
    fig.update_layout(title="月度收益热力图", xaxis_title="月份", yaxis_title="年份")
    return apply_layout(fig)


def return_distribution(backtest_df: pd.DataFrame) -> go.Figure:
    fig = px.histogram(
        backtest_df,
        x="daily_return",
        nbins=50,
        title="收益率分布图",
        labels={"daily_return": "日收益率", "count": "频数"},
        color_discrete_sequence=[BLUE],
    )
    fig.update_xaxes(tickformat=".1%")
    return apply_layout(fig)
