from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


COLOR_SEQUENCE = ["#2563EB", "#14B8A6", "#F97316", "#8B5CF6", "#64748B", "#E11D48"]


def apply_layout(fig: go.Figure, height: int = 360) -> go.Figure:
    fig.update_layout(
        height=height,
        template="plotly_white",
        margin=dict(l=24, r=24, t=48, b=24),
        font=dict(family="Arial, Microsoft YaHei, sans-serif", size=13, color="#111827"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        hovermode="x unified",
        plot_bgcolor="white",
        paper_bgcolor="white",
    )
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor="#E5E7EB")
    return fig


def revenue_trend(monthly_df: pd.DataFrame) -> go.Figure:
    fig = px.line(
        monthly_df,
        x="month",
        y="revenue",
        markers=True,
        title="月度收入趋势",
        labels={"month": "月份", "revenue": "收入"},
        color_discrete_sequence=[COLOR_SEQUENCE[0]],
    )
    fig.update_traces(line=dict(width=3))
    return apply_layout(fig)


def revenue_share(business_df: pd.DataFrame) -> go.Figure:
    fig = px.pie(
        business_df,
        names="business_line",
        values="revenue",
        title="各业务线收入占比",
        hole=0.45,
        color_discrete_sequence=COLOR_SEQUENCE,
    )
    fig.update_traces(textposition="inside", textinfo="percent+label")
    return apply_layout(fig)


def cost_expense_structure(monthly_df: pd.DataFrame) -> go.Figure:
    chart_df = monthly_df.melt(
        id_vars="month",
        value_vars=["cost", "sales_expense", "admin_expense", "rd_expense"],
        var_name="type",
        value_name="amount",
    )
    name_map = {
        "cost": "成本",
        "sales_expense": "销售费用",
        "admin_expense": "管理费用",
        "rd_expense": "研发费用",
    }
    chart_df["type"] = chart_df["type"].map(name_map)
    fig = px.bar(
        chart_df,
        x="month",
        y="amount",
        color="type",
        title="成本与费用结构",
        labels={"month": "月份", "amount": "金额", "type": "类型"},
        color_discrete_sequence=COLOR_SEQUENCE,
    )
    return apply_layout(fig, height=390)


def gross_margin_trend(monthly_df: pd.DataFrame) -> go.Figure:
    fig = px.line(
        monthly_df,
        x="month",
        y="gross_margin",
        markers=True,
        title="毛利率变化",
        labels={"month": "月份", "gross_margin": "毛利率"},
        color_discrete_sequence=[COLOR_SEQUENCE[1]],
    )
    fig.update_yaxes(tickformat=".0%")
    fig.update_traces(line=dict(width=3))
    return apply_layout(fig)


def cash_flow_trend(monthly_df: pd.DataFrame) -> go.Figure:
    fig = px.bar(
        monthly_df,
        x="month",
        y="net_operating_cash_flow",
        title="经营现金流趋势",
        labels={"month": "月份", "net_operating_cash_flow": "净经营现金流"},
        color="net_operating_cash_flow",
        color_continuous_scale=["#EF4444", "#F8FAFC", "#10B981"],
    )
    fig.update_layout(coloraxis_showscale=False)
    return apply_layout(fig)


def ar_ap_trend(monthly_df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=monthly_df["month"], y=monthly_df["ar"], mode="lines+markers", name="应收账款"))
    fig.add_trace(go.Scatter(x=monthly_df["month"], y=monthly_df["ap"], mode="lines+markers", name="应付账款"))
    fig.update_traces(line=dict(width=3))
    fig.update_layout(title="应收账款 / 应付账款变化", xaxis_title="月份", yaxis_title="金额")
    return apply_layout(fig)
