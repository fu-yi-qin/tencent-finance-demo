from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from utils.charts import (
    ar_ap_trend,
    cash_flow_trend,
    cost_expense_structure,
    gross_margin_trend,
    revenue_share,
    revenue_trend,
)
from utils.finance_metrics import (
    build_summary_dict,
    business_line_aggregate,
    calculate_kpis,
    detect_anomalies,
    filter_finance_data,
    monthly_aggregate,
    prepare_finance_data,
)
from utils.report_generator import generate_report


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "sample_finance_data.csv"


st.set_page_config(
    page_title="财务指标与经营分析 AI Copilot",
    page_icon="📊",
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
            font-size: 1.45rem;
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
        .report-box {
            background: #FFFFFF;
            border: 1px solid #E5E7EB;
            border-radius: 16px;
            padding: 1.2rem;
            box-shadow: 0 10px 24px rgba(15, 23, 42, 0.05);
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_data
def load_data() -> pd.DataFrame:
    return prepare_finance_data(pd.read_csv(DATA_PATH))


def money(value: float) -> str:
    return f"{value / 10000:,.2f} 万"


def percent(value: float) -> str:
    return f"{value:.1%}"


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


inject_style()
df = load_data()

st.markdown(
    """
    <div class="hero">
        <h1>财务指标与经营分析 AI Copilot</h1>
        <p>面向财经线分析岗位的财务数据处理、经营看板、异常识别与报告生成作品集项目。</p>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.header("筛选条件")
    min_month = df["month"].min().to_pydatetime()
    max_month = df["month"].max().to_pydatetime()
    selected_range = st.slider(
        "月份范围",
        min_value=min_month,
        max_value=max_month,
        value=(min_month, max_month),
        format="YYYY-MM",
    )
    lines = sorted(df["business_line"].unique().tolist())
    selected_lines = st.multiselect("业务线", lines, default=lines)
    st.divider()
    st.caption("提示：设置 `OPENAI_API_KEY` 后，报告会自动切换为 AI 生成；未设置时使用本地规则模板。")

if not selected_lines:
    st.warning("请至少选择一条业务线。")
    st.stop()

filtered_df = filter_finance_data(
    df,
    pd.Timestamp(selected_range[0]).replace(day=1),
    pd.Timestamp(selected_range[1]).replace(day=1),
    selected_lines,
)

if filtered_df.empty:
    st.warning("当前筛选条件下没有数据，请调整月份或业务线。")
    st.stop()

monthly_df = monthly_aggregate(filtered_df)
business_df = business_line_aggregate(filtered_df)
anomalies = detect_anomalies(monthly_df)
kpis = calculate_kpis(filtered_df)
summary = build_summary_dict(filtered_df, monthly_df, anomalies)

st.subheader("核心指标")
row1 = st.columns(4)
with row1[0]:
    metric_card("总收入", money(kpis.total_revenue))
with row1[1]:
    metric_card("总成本", money(kpis.total_cost))
with row1[2]:
    metric_card("毛利润", money(kpis.gross_profit))
with row1[3]:
    metric_card("毛利率", percent(kpis.gross_margin))

row2 = st.columns(4)
with row2[0]:
    metric_card("净经营现金流", money(kpis.net_operating_cash_flow))
with row2[1]:
    metric_card("费用率", percent(kpis.expense_ratio))
with row2[2]:
    metric_card("应收账款", money(kpis.ar))
with row2[3]:
    metric_card("应付账款", money(kpis.ap))

st.subheader("经营图表")
chart_left, chart_right = st.columns(2)
with chart_left:
    st.plotly_chart(revenue_trend(monthly_df), use_container_width=True)
with chart_right:
    st.plotly_chart(revenue_share(business_df), use_container_width=True)

chart_left, chart_right = st.columns(2)
with chart_left:
    st.plotly_chart(cost_expense_structure(monthly_df), use_container_width=True)
with chart_right:
    st.plotly_chart(gross_margin_trend(monthly_df), use_container_width=True)

chart_left, chart_right = st.columns(2)
with chart_left:
    st.plotly_chart(cash_flow_trend(monthly_df), use_container_width=True)
with chart_right:
    st.plotly_chart(ar_ap_trend(monthly_df), use_container_width=True)

st.subheader("异常波动识别")
if anomalies.empty:
    st.success("未发现收入、成本、费用、毛利率或现金流环比变化超过 20% 的异常波动。")
else:
    display_anomalies = anomalies.copy()
    display_anomalies["变化幅度"] = display_anomalies["变化幅度"].map(lambda x: f"{x:.1%}")
    st.dataframe(display_anomalies, use_container_width=True, hide_index=True)

st.subheader("AI 经营分析报告")
report, report_source = generate_report(summary)
st.caption(f"报告来源：{report_source}")
with st.container(border=True):
    st.markdown(report)

download_df = filtered_df.copy()
download_df["month"] = download_df["month"].dt.strftime("%Y-%m")
csv_bytes = download_df.to_csv(index=False, encoding="utf-8-sig").encode("utf-8-sig")
report_bytes = report.encode("utf-8")

download_left, download_right = st.columns(2)
with download_left:
    st.download_button(
        "下载筛选后数据 CSV",
        data=csv_bytes,
        file_name="filtered_finance_data.csv",
        mime="text/csv",
        use_container_width=True,
    )
with download_right:
    st.download_button(
        "下载经营分析报告 TXT",
        data=report_bytes,
        file_name="finance_analysis_report.txt",
        mime="text/plain",
        use_container_width=True,
    )

with st.expander("查看筛选后的明细数据"):
    preview_df = download_df.copy()
    st.dataframe(preview_df, use_container_width=True, hide_index=True)
