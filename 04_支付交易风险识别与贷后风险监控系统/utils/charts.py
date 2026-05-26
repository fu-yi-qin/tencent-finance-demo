from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


COLORS = ["#2563EB", "#14B8A6", "#F97316", "#EF4444", "#8B5CF6", "#64748B"]


def layout(fig: go.Figure, height: int = 360) -> go.Figure:
    fig.update_layout(
        height=height,
        template="plotly_white",
        margin=dict(l=24, r=24, t=48, b=28),
        font=dict(family="Arial, Microsoft YaHei, sans-serif", size=13, color="#111827"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        hovermode="x unified",
        plot_bgcolor="white",
        paper_bgcolor="white",
    )
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor="#E5E7EB")
    return fig


def daily_amount_trend(txn: pd.DataFrame) -> go.Figure:
    data = txn.assign(date=txn["transaction_time"].dt.date).groupby("date", as_index=False)["amount"].sum()
    return layout(px.line(data, x="date", y="amount", markers=True, title="每日交易金额趋势", color_discrete_sequence=[COLORS[0]]))


def daily_risk_count(txn: pd.DataFrame) -> go.Figure:
    data = txn.assign(date=txn["transaction_time"].dt.date).groupby("date", as_index=False)["risk_label"].sum()
    return layout(px.bar(data, x="date", y="risk_label", title="风险交易数量趋势", labels={"risk_label": "高风险交易数"}, color_discrete_sequence=[COLORS[3]]))


def category_risk_share(txn: pd.DataFrame, col: str, title: str) -> go.Figure:
    data = txn.groupby(col).agg(total=("transaction_id", "count"), high=("risk_label", "sum")).reset_index()
    data["risk_rate"] = data["high"] / data["total"]
    fig = px.bar(data.sort_values("risk_rate", ascending=False), x=col, y="risk_rate", title=title, color="risk_rate", color_continuous_scale="Reds")
    fig.update_yaxes(tickformat=".0%")
    return layout(fig)


def dpd_distribution(loans: pd.DataFrame) -> go.Figure:
    fig = px.histogram(loans, x="days_past_due", nbins=20, title="贷款 DPD 分布", color_discrete_sequence=[COLORS[0]])
    return layout(fig)


def loan_level_chart(loans: pd.DataFrame) -> go.Figure:
    data = loans.groupby("loan_risk_level", as_index=False)["loan_id"].count()
    return layout(px.pie(data, names="loan_risk_level", values="loan_id", title="贷后风险分层", hole=0.45, color_discrete_sequence=COLORS))


def balance_by_level(loans: pd.DataFrame) -> go.Figure:
    data = loans.groupby("loan_risk_level", as_index=False)["outstanding_balance"].sum()
    return layout(px.bar(data, x="loan_risk_level", y="outstanding_balance", title="不同风险等级贷款余额", color="loan_risk_level", color_discrete_sequence=COLORS))


def dti_by_level(loans: pd.DataFrame) -> go.Figure:
    return layout(px.box(loans, x="loan_risk_level", y="debt_to_income", title="风险等级与债务收入比关系", color="loan_risk_level", color_discrete_sequence=COLORS))


def overdue_score_scatter(loans: pd.DataFrame) -> go.Figure:
    return layout(px.scatter(loans, x="overdue_count_12m", y="loan_risk_score", color="loan_risk_level", title="逾期次数和风险分关系", color_discrete_sequence=COLORS))


def amount_by_loan_level(loans: pd.DataFrame) -> go.Figure:
    return layout(px.box(loans, x="loan_risk_level", y="outstanding_balance", color="loan_risk_level", title="剩余本金按风险等级分布", color_discrete_sequence=COLORS))


def confusion_matrix_chart(cm) -> go.Figure:
    fig = px.imshow(cm, text_auto=True, color_continuous_scale="Blues", title="Confusion Matrix", labels=dict(x="预测", y="真实"))
    fig.update_xaxes(ticktext=["低风险", "高风险"], tickvals=[0, 1])
    fig.update_yaxes(ticktext=["低风险", "高风险"], tickvals=[0, 1])
    return layout(fig, height=330)
