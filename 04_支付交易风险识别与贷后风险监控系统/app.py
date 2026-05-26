from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from utils import charts
from utils.explain import explain_transaction, loan_management_advice
from utils.ml_model import train_risk_model
from utils.report_generator import DISCLAIMER, build_report_summary, generate_report
from utils.risk_rules import DEFAULT_THRESHOLDS, load_rules
from utils.risk_score import apply_loan_scores, apply_transaction_scores


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"


st.set_page_config(page_title="支付交易风险识别与贷后风险监控系统", page_icon="🛡️", layout="wide")


def inject_style() -> None:
    st.markdown(
        """
        <style>
        .stApp { background: #F5F7FA; color: #111827; }
        .block-container { padding-top: 2rem; padding-bottom: 2.5rem; }
        [data-testid="stSidebar"] { background: #FFFFFF; border-right: 1px solid #E5E7EB; }
        .hero,.metric-card {
            background:#FFFFFF; border:1px solid #E5E7EB; border-radius:18px;
            box-shadow:0 12px 30px rgba(15,23,42,.06);
        }
        .hero { padding:1.2rem 1.4rem; margin-bottom:1rem; }
        .hero h1 { margin:0 0 .35rem 0; font-size:2rem; letter-spacing:0; }
        .hero p { margin:0; color:#64748B; }
        .metric-card { padding:1rem; min-height:112px; }
        .metric-label { color:#64748B; font-size:.88rem; margin-bottom:.45rem; }
        .metric-value { color:#111827; font-size:1.3rem; font-weight:700; word-break:break-word; }
        .risk-warning { background:#FFF7ED; border:1px solid #FDBA74; border-radius:16px; padding:1rem; color:#9A3412; font-weight:600; margin-bottom:1rem; }
        div[data-testid="stPlotlyChart"] { background:#FFFFFF; border:1px solid #E5E7EB; border-radius:16px; padding:.55rem; box-shadow:0 10px 24px rgba(15,23,42,.04); }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_data
def load_data(mtime_txn: float, mtime_loan: float, mtime_rules: float):
    txns = pd.read_csv(DATA_DIR / "sample_transactions.csv")
    txns["transaction_time"] = pd.to_datetime(txns["transaction_time"])
    loans = pd.read_csv(DATA_DIR / "sample_loans.csv")
    rules = load_rules(DATA_DIR / "risk_rules.csv")
    return txns, loans, rules


def card(label: str, value: str) -> None:
    st.markdown(f'<div class="metric-card"><div class="metric-label">{label}</div><div class="metric-value">{value}</div></div>', unsafe_allow_html=True)


def money(value: float) -> str:
    return f"{value / 10000:,.2f} 万"


def pct(value: float) -> str:
    return f"{value:.2%}"


def risk_filter(df: pd.DataFrame, levels: list[str]) -> pd.DataFrame:
    return df[df["risk_level"].isin(levels)] if levels else df


inject_style()
txns_raw, loans_raw, rules_df = load_data(
    (DATA_DIR / "sample_transactions.csv").stat().st_mtime,
    (DATA_DIR / "sample_loans.csv").stat().st_mtime,
    (DATA_DIR / "risk_rules.csv").stat().st_mtime,
)

st.markdown(
    """
    <div class="hero">
        <h1>支付交易风险识别与贷后风险监控系统</h1>
        <p>面向支付风控、信用卡风控、贷后风险管理和金融科技数据分析的作品集 Demo。</p>
    </div>
    """,
    unsafe_allow_html=True,
)
st.markdown(f'<div class="risk-warning">{DISCLAIMER}</div>', unsafe_allow_html=True)

with st.sidebar:
    st.header("规则阈值")
    thresholds = {
        "large_amount": st.number_input("大额交易阈值", 1000.0, 50000.0, DEFAULT_THRESHOLDS["large_amount"], 500.0),
        "high_freq_1h": st.slider("1小时高频阈值", 2, 20, int(DEFAULT_THRESHOLDS["high_freq_1h"])),
        "high_freq_24h": st.slider("24小时高频阈值", 5, 50, int(DEFAULT_THRESHOLDS["high_freq_24h"])),
        "amount_ratio": st.slider("金额倍数阈值", 2.0, 15.0, float(DEFAULT_THRESHOLDS["amount_ratio"]), 0.5),
        "device_user_count": st.slider("设备关联用户阈值", 2, 10, int(DEFAULT_THRESHOLDS["device_user_count"])),
        "many_counterparties": st.slider("交易对手数量阈值", 2, 15, int(DEFAULT_THRESHOLDS["many_counterparties"])),
    }
    thresholds["new_card_large_amount"] = min(3000.0, thresholds["large_amount"])
    thresholds["crypto_amount"] = 3000.0
    thresholds["crypto_freq_24h"] = 8
    thresholds["cross_city_amount"] = 3000.0

txns = apply_transaction_scores(txns_raw, thresholds)
loans = apply_loan_scores(loans_raw)

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(["风险驾驶舱", "支付交易风险识别", "信用卡 / 支付风控规则引擎", "贷后风险监控", "机器学习风险模型", "AI 风控分析报告"])

with tab1:
    st.subheader("风险驾驶舱")
    high_txns = txns[txns["risk_level"] == "高风险"]
    high_loans = loans[loans["loan_risk_level"].isin(["次级", "高危"])]
    row = st.columns(6)
    metrics = [
        ("总交易笔数", f"{len(txns):,}"),
        ("总交易金额", money(txns["amount"].sum())),
        ("高风险交易数", f"{len(high_txns):,}"),
        ("高风险交易占比", pct(len(high_txns) / len(txns))),
        ("平均风险分", f"{txns['risk_score'].mean():.1f}"),
        ("虚拟资产相关占比", pct(txns["is_crypto_related"].mean())),
    ]
    for col, (label, value) in zip(row, metrics):
        with col:
            card(label, value)
    row = st.columns(4)
    for col, (label, value) in zip(row, [("贷款总数", f"{len(loans):,}"), ("贷后高风险贷款数", f"{len(high_loans):,}"), ("平均 DPD", f"{loans['days_past_due'].mean():.2f}"), ("逾期率", pct((loans["days_past_due"] > 0).mean()))]):
        with col:
            card(label, value)
    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(charts.daily_amount_trend(txns), use_container_width=True, key="dash_daily_amount")
        st.plotly_chart(charts.category_risk_share(txns, "merchant_category", "不同商户类型风险占比"), use_container_width=True, key="dash_merchant_risk")
        st.plotly_chart(charts.dpd_distribution(loans), use_container_width=True, key="dash_dpd_distribution")
    with c2:
        st.plotly_chart(charts.daily_risk_count(txns), use_container_width=True, key="dash_daily_risk_count")
        st.plotly_chart(charts.category_risk_share(txns, "payment_method", "支付方式风险占比"), use_container_width=True, key="dash_payment_risk")
        st.plotly_chart(charts.loan_level_chart(loans), use_container_width=True, key="dash_loan_level")

with tab2:
    st.subheader("支付交易风险识别")
    f1, f2, f3, f4, f5 = st.columns(5)
    with f1:
        date_range = st.date_input("交易时间", value=(txns["transaction_time"].dt.date.min(), txns["transaction_time"].dt.date.max()))
    with f2:
        methods = st.multiselect("支付方式", sorted(txns["payment_method"].unique()), default=sorted(txns["payment_method"].unique()))
    with f3:
        merchants = st.multiselect("商户类型", sorted(txns["merchant_category"].unique()), default=sorted(txns["merchant_category"].unique()))
    with f4:
        crypto_opt = st.selectbox("虚拟资产相关", ["全部", "是", "否"])
    with f5:
        levels = st.multiselect("风险等级", ["低风险", "中风险", "高风险"], default=["中风险", "高风险"])
    filtered = txns.copy()
    if len(date_range) == 2:
        filtered = filtered[(filtered["transaction_time"].dt.date >= date_range[0]) & (filtered["transaction_time"].dt.date <= date_range[1])]
    filtered = filtered[filtered["payment_method"].isin(methods) & filtered["merchant_category"].isin(merchants)]
    if crypto_opt != "全部":
        filtered = filtered[filtered["is_crypto_related"] == (1 if crypto_opt == "是" else 0)]
    filtered = risk_filter(filtered, levels)
    display_cols = ["transaction_id", "user_id", "amount", "merchant_category", "risk_score", "risk_level", "risk_reasons"]
    st.dataframe(filtered[display_cols].sort_values("risk_score", ascending=False).head(500), use_container_width=True, hide_index=True)
    selected_id = st.selectbox("选择交易查看解释", filtered["transaction_id"].head(500).tolist() if len(filtered) else [])
    if selected_id:
        selected = filtered[filtered["transaction_id"] == selected_id].iloc[0]
        with st.container(border=True):
            st.markdown(explain_transaction(selected))

with tab3:
    st.subheader("信用卡 / 支付风控规则引擎")
    st.dataframe(rules_df, use_container_width=True, hide_index=True)
    dist = txns["risk_level"].value_counts().rename_axis("risk_level").reset_index(name="count")
    st.plotly_chart(charts.layout(px.bar(dist, x="risk_level", y="count", color="risk_level", title="调整阈值后的风险分布")), use_container_width=True, key="rules_risk_distribution")
    st.info("阈值可在左侧侧边栏调整，调整后会重新计算交易风险分布。规则用于合规风险识别，不用于规避风控。")

with tab4:
    st.subheader("贷后风险监控")
    loan_cols = ["loan_id", "user_id", "outstanding_balance", "days_past_due", "debt_to_income", "utilization_rate", "credit_score", "loan_risk_score", "loan_risk_level", "loan_risk_reasons"]
    st.dataframe(loans[loan_cols].sort_values("loan_risk_score", ascending=False).head(800), use_container_width=True, hide_index=True)
    selected_loan = st.selectbox("选择贷款查看贷后建议", loans["loan_id"].head(800).tolist())
    loan_row = loans[loans["loan_id"] == selected_loan].iloc[0]
    st.info(f"贷后管理建议：{loan_management_advice(loan_row['loan_risk_level'])}")
    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(charts.dpd_distribution(loans), use_container_width=True, key="loan_dpd_distribution")
        st.plotly_chart(charts.dti_by_level(loans), use_container_width=True, key="loan_dti_by_level")
        st.plotly_chart(charts.amount_by_loan_level(loans), use_container_width=True, key="loan_amount_by_level")
    with c2:
        st.plotly_chart(charts.balance_by_level(loans), use_container_width=True, key="loan_balance_by_level")
        st.plotly_chart(charts.overdue_score_scatter(loans), use_container_width=True, key="loan_overdue_score_scatter")

with tab5:
    st.subheader("机器学习风险模型")
    threshold = st.slider("模型判定阈值", 0.05, 0.95, 0.50, 0.05)
    model_result = train_risk_model(txns_raw, threshold)
    if not model_result.get("available"):
        st.warning(f"当前环境缺少 scikit-learn，安装 requirements 后可训练模型。错误：{model_result.get('error')}")
    else:
        cols = st.columns(5)
        for col, (name, value) in zip(cols, model_result["metrics"].items()):
            with col:
                card(name, f"{value:.3f}")
        st.plotly_chart(charts.confusion_matrix_chart(model_result["confusion_matrix"]), use_container_width=True, key="ml_confusion_matrix")
        st.plotly_chart(charts.layout(px.bar(model_result["importance"], x="importance", y="feature", orientation="h", title="特征重要性")), use_container_width=True, key="ml_feature_importance")
        st.markdown(
            """
            - Precision 高代表误杀少，即被判为高风险的样本中真实高风险比例更高。
            - Recall 高代表漏放少，即真实高风险样本被识别出来的比例更高。
            - F1 综合 Precision 和 Recall，适合观察二者平衡。
            - ROC-AUC 衡量模型整体区分能力，越接近 1 越好。
            - 风控中误杀和漏放需要结合用户体验、欺诈损失、人工审核产能和合规要求平衡。
            """
        )

with tab6:
    st.subheader("AI 风控分析报告")
    model_result = train_risk_model(txns_raw, 0.5)
    summary = build_report_summary(txns, loans, model_result)
    report, source = generate_report(summary)
    st.caption(f"报告生成方式：{source}")
    with st.container(border=True):
        st.markdown(report)
    st.download_button("下载 TXT 报告", data=report.encode("utf-8"), file_name="risk_analysis_report.txt", mime="text/plain", use_container_width=True)
