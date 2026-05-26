from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from utils.backtest import INITIAL_CAPITAL, run_backtest
from utils.charts import (
    candlestick_chart,
    drawdown_chart,
    monthly_heatmap,
    nav_chart,
    return_distribution,
    signal_chart,
)
from utils.data_loader import filter_symbol_data, load_price_data
from utils.risk_metrics import calculate_metrics, format_metric


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "sample_price_data.csv"


st.set_page_config(
    page_title="金融资产收益回测与风险分析系统",
    page_icon="📈",
    layout="wide",
)


def inject_style() -> None:
    st.markdown(
        """
        <style>
        .stApp {
            background: #F5F7FA;
            color: #111827;
        }
        .block-container {
            padding-top: 2rem;
            padding-bottom: 2.5rem;
        }
        [data-testid="stSidebar"] {
            background: #FFFFFF;
            border-right: 1px solid #E5E7EB;
        }
        .hero {
            background: #FFFFFF;
            border: 1px solid #E5E7EB;
            border-radius: 18px;
            padding: 1.2rem 1.4rem;
            margin-bottom: 1rem;
            box-shadow: 0 12px 30px rgba(15, 23, 42, 0.06);
        }
        .hero h1 {
            margin: 0 0 0.35rem 0;
            font-size: 2rem;
            letter-spacing: 0;
        }
        .hero p {
            margin: 0;
            color: #64748B;
            font-size: 0.98rem;
        }
        .metric-card {
            background: #FFFFFF;
            border: 1px solid #E5E7EB;
            border-radius: 16px;
            padding: 1rem;
            min-height: 112px;
            box-shadow: 0 10px 24px rgba(15, 23, 42, 0.05);
        }
        .metric-label {
            color: #64748B;
            font-size: 0.9rem;
            margin-bottom: 0.5rem;
        }
        .metric-value {
            color: #111827;
            font-size: 1.35rem;
            font-weight: 700;
            word-break: break-word;
        }
        div[data-testid="stPlotlyChart"] {
            background: #FFFFFF;
            border: 1px solid #E5E7EB;
            border-radius: 16px;
            padding: 0.55rem;
            box-shadow: 0 10px 24px rgba(15, 23, 42, 0.04);
        }
        .risk-warning {
            background: #FFF7ED;
            border: 1px solid #FDBA74;
            border-radius: 16px;
            padding: 1rem;
            color: #9A3412;
            font-weight: 600;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_data
def get_data() -> pd.DataFrame:
    return load_price_data(DATA_PATH)


def metric_card(label: str, value: str) -> None:
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def generate_strategy_report(
    symbol: str,
    strategy: str,
    metrics: dict[str, float],
    start_date: pd.Timestamp,
    end_date: pd.Timestamp,
) -> str:
    trend_style = "趋势性较强、回撤可控的行情" if metrics["total_return"] > 0 and metrics["max_drawdown"] > -0.25 else "震荡或快速反转较多的行情"
    weakness = {
        "Buy and Hold": "无法主动规避下跌阶段，收益和回撤高度依赖资产本身趋势。",
        "双均线策略": "均线信号存在滞后，在横盘震荡阶段容易出现反复买卖和假信号。",
        "突破策略": "突破策略依赖趋势延续，若突破后快速回落，可能产生较大回撤。",
    }.get(strategy, "策略参数较简单，仍需更多样本和压力测试验证。")

    return f"""# 策略分析报告

## 策略概况
本次回测资产为 {symbol}，策略类型为 {strategy}，回测区间为 {start_date:%Y-%m-%d} 至 {end_date:%Y-%m-%d}，初始资金为 {INITIAL_CAPITAL:,.0f}。

## 收益表现
策略总收益率为 {format_metric(metrics["total_return"])}，年化收益率为 {format_metric(metrics["annual_return"])}。若与买入持有基准对比，可重点观察净值曲线在上涨和回撤阶段的相对表现。

## 回撤与波动
策略年化波动率为 {format_metric(metrics["annual_volatility"])}，最大回撤为 {format_metric(metrics["max_drawdown"])}，最大单日亏损为 {format_metric(metrics["max_daily_loss"])}。回撤越大，说明策略在极端或连续不利行情中的资金压力越高。

## 交易质量
交易次数为 {metrics["trade_count"]} 次，胜率为 {format_metric(metrics["win_rate"])}，盈亏比为 {format_metric(metrics["profit_loss_ratio"], "number")}，夏普比率为 {format_metric(metrics["sharpe"], "number")}。这些指标需要结合交易次数一起看，样本过少时结论稳定性有限。

## 适合行情
从本次回测结果看，该策略更适合 {trend_style}。趋势跟随类策略通常需要资产价格具备较清晰的阶段性方向。

## 不足之处
{weakness}

## 风险提示
本项目仅为学习展示，不构成投资建议，不承诺收益。历史回测不代表未来表现，真实交易还需考虑手续费、滑点、流动性、交易限制和极端市场风险。"""


inject_style()
all_data = get_data()

st.markdown(
    """
    <div class="hero">
        <h1>金融资产收益回测与风险分析系统</h1>
        <p>用于展示金融资产收益分析、策略回测、风险指标计算和可视化的数据产品能力。</p>
    </div>
    """,
    unsafe_allow_html=True,
)

symbols = sorted(all_data["symbol"].unique().tolist())
min_date = all_data["date"].min().to_pydatetime()
max_date = all_data["date"].max().to_pydatetime()

with st.sidebar:
    st.header("回测设置")
    symbol = st.selectbox("资产 symbol", symbols, index=0)
    date_range = st.slider(
        "日期范围",
        min_value=min_date,
        max_value=max_date,
        value=(min_date, max_date),
        format="YYYY-MM-DD",
    )
    strategy = st.selectbox(
        "策略类型",
        ["Buy and Hold", "双均线策略", "突破策略"],
    )
    fee_rate = st.number_input("单次交易手续费率", min_value=0.0, max_value=0.01, value=0.0005, step=0.0001, format="%.4f")

    short_window = 20
    long_window = 60
    breakout_window = 55
    if strategy == "双均线策略":
        short_window = st.slider("短均线窗口", min_value=5, max_value=80, value=20, step=1)
        long_window = st.slider("长均线窗口", min_value=20, max_value=200, value=60, step=1)
        if short_window >= long_window:
            st.warning("短均线窗口应小于长均线窗口。")
    elif strategy == "突破策略":
        breakout_window = st.slider("突破观察窗口 N", min_value=10, max_value=160, value=55, step=1)

    st.divider()
    st.caption("数据为项目内置模拟行情，适合作品集演示和策略逻辑说明。")

price_data = filter_symbol_data(all_data, symbol, pd.Timestamp(date_range[0]), pd.Timestamp(date_range[1]))
if len(price_data) < 60:
    st.warning("当前区间数据较少，建议选择更长日期范围。")
    st.stop()

backtest_df, trades = run_backtest(
    price_data,
    strategy,
    initial_capital=INITIAL_CAPITAL,
    fee_rate=fee_rate,
    short_window=short_window,
    long_window=long_window,
    breakout_window=breakout_window,
)
metrics = calculate_metrics(backtest_df, trades, initial_capital=INITIAL_CAPITAL)
report = generate_strategy_report(symbol, strategy, metrics, price_data["date"].min(), price_data["date"].max())

st.markdown(
    '<div class="risk-warning">本项目仅为学习展示，不构成投资建议，不承诺收益。</div>',
    unsafe_allow_html=True,
)

st.subheader("风险收益指标")
row1 = st.columns(5)
with row1[0]:
    metric_card("总收益率", format_metric(metrics["total_return"]))
with row1[1]:
    metric_card("年化收益率", format_metric(metrics["annual_return"]))
with row1[2]:
    metric_card("年化波动率", format_metric(metrics["annual_volatility"]))
with row1[3]:
    metric_card("最大回撤", format_metric(metrics["max_drawdown"]))
with row1[4]:
    metric_card("夏普比率", format_metric(metrics["sharpe"], "number"))

row2 = st.columns(4)
with row2[0]:
    metric_card("胜率", format_metric(metrics["win_rate"]))
with row2[1]:
    metric_card("盈亏比", format_metric(metrics["profit_loss_ratio"], "number"))
with row2[2]:
    metric_card("交易次数", format_metric(metrics["trade_count"], "integer"))
with row2[3]:
    metric_card("最大单日亏损", format_metric(metrics["max_daily_loss"]))

st.subheader("行情与信号")
chart_left, chart_right = st.columns(2)
with chart_left:
    st.plotly_chart(candlestick_chart(backtest_df), use_container_width=True)
with chart_right:
    st.plotly_chart(signal_chart(backtest_df), use_container_width=True)

st.subheader("收益与风险可视化")
chart_left, chart_right = st.columns(2)
with chart_left:
    st.plotly_chart(nav_chart(backtest_df), use_container_width=True)
with chart_right:
    st.plotly_chart(drawdown_chart(backtest_df), use_container_width=True)

chart_left, chart_right = st.columns(2)
with chart_left:
    st.plotly_chart(monthly_heatmap(backtest_df), use_container_width=True)
with chart_right:
    st.plotly_chart(return_distribution(backtest_df), use_container_width=True)

st.subheader("策略表现解读")
with st.container(border=True):
    st.markdown(report)

with st.expander("查看交易明细"):
    if trades.empty:
        st.info("当前策略在所选区间内没有形成完整交易。")
    else:
        trade_view = trades.copy()
        trade_view["entry_date"] = trade_view["entry_date"].dt.strftime("%Y-%m-%d")
        trade_view["exit_date"] = trade_view["exit_date"].dt.strftime("%Y-%m-%d")
        trade_view["return"] = trade_view["return"].map(lambda x: f"{x:.2%}")
        st.dataframe(trade_view, use_container_width=True, hide_index=True)

download_df = backtest_df.copy()
download_df["date"] = download_df["date"].dt.strftime("%Y-%m-%d")
csv_bytes = download_df.to_csv(index=False, encoding="utf-8-sig").encode("utf-8-sig")
report_bytes = report.encode("utf-8")

download_left, download_right = st.columns(2)
with download_left:
    st.download_button(
        "下载回测结果 CSV",
        data=csv_bytes,
        file_name=f"{symbol}_{strategy}_backtest.csv",
        mime="text/csv",
        use_container_width=True,
    )
with download_right:
    st.download_button(
        "下载策略分析报告 TXT",
        data=report_bytes,
        file_name=f"{symbol}_{strategy}_report.txt",
        mime="text/plain",
        use_container_width=True,
    )

with st.expander("查看回测结果明细"):
    st.dataframe(download_df, use_container_width=True, hide_index=True)
