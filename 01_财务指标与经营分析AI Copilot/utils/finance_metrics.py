from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


MONEY_COLUMNS = [
    "revenue",
    "cost",
    "sales_expense",
    "admin_expense",
    "rd_expense",
    "cash_inflow",
    "cash_outflow",
    "ar",
    "ap",
]


@dataclass(frozen=True)
class KpiSnapshot:
    total_revenue: float
    total_cost: float
    gross_profit: float
    gross_margin: float
    net_operating_cash_flow: float
    expense_ratio: float
    ar: float
    ap: float
    average_order_value: float
    revenue_per_customer: float


def prepare_finance_data(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize data types and derive reusable financial metrics."""
    data = df.copy()
    data["month"] = pd.to_datetime(data["month"])

    for column in MONEY_COLUMNS + ["customer_count", "order_count"]:
        data[column] = pd.to_numeric(data[column], errors="coerce").fillna(0)

    data["gross_profit"] = data["revenue"] - data["cost"]
    data["total_expense"] = (
        data["sales_expense"] + data["admin_expense"] + data["rd_expense"]
    )
    data["net_operating_cash_flow"] = data["cash_inflow"] - data["cash_outflow"]
    data["gross_margin"] = safe_divide(data["gross_profit"], data["revenue"])
    data["expense_ratio"] = safe_divide(data["total_expense"], data["revenue"])
    data["average_order_value"] = safe_divide(data["revenue"], data["order_count"])
    data["revenue_per_customer"] = safe_divide(data["revenue"], data["customer_count"])
    return data


def safe_divide(numerator: pd.Series | float, denominator: pd.Series | float) -> pd.Series | float:
    if isinstance(denominator, pd.Series):
        result = numerator / denominator.replace(0, np.nan)
        return result.replace([np.inf, -np.inf], np.nan).fillna(0)
    return 0 if denominator == 0 else numerator / denominator


def filter_finance_data(
    df: pd.DataFrame,
    start_month: pd.Timestamp,
    end_month: pd.Timestamp,
    business_lines: list[str],
) -> pd.DataFrame:
    mask = (
        (df["month"] >= pd.to_datetime(start_month))
        & (df["month"] <= pd.to_datetime(end_month))
        & (df["business_line"].isin(business_lines))
    )
    return df.loc[mask].copy()


def monthly_aggregate(df: pd.DataFrame) -> pd.DataFrame:
    monthly = (
        df.groupby("month", as_index=False)
        .agg(
            revenue=("revenue", "sum"),
            cost=("cost", "sum"),
            sales_expense=("sales_expense", "sum"),
            admin_expense=("admin_expense", "sum"),
            rd_expense=("rd_expense", "sum"),
            cash_inflow=("cash_inflow", "sum"),
            cash_outflow=("cash_outflow", "sum"),
            ar=("ar", "sum"),
            ap=("ap", "sum"),
            customer_count=("customer_count", "sum"),
            order_count=("order_count", "sum"),
        )
        .sort_values("month")
    )
    return prepare_finance_data(monthly)


def business_line_aggregate(df: pd.DataFrame) -> pd.DataFrame:
    grouped = (
        df.groupby("business_line", as_index=False)
        .agg(
            revenue=("revenue", "sum"),
            cost=("cost", "sum"),
            sales_expense=("sales_expense", "sum"),
            admin_expense=("admin_expense", "sum"),
            rd_expense=("rd_expense", "sum"),
            cash_inflow=("cash_inflow", "sum"),
            cash_outflow=("cash_outflow", "sum"),
            ar=("ar", "sum"),
            ap=("ap", "sum"),
            customer_count=("customer_count", "sum"),
            order_count=("order_count", "sum"),
        )
        .sort_values("revenue", ascending=False)
    )
    return prepare_finance_data(grouped.assign(month=pd.Timestamp("2000-01-01")))


def calculate_kpis(df: pd.DataFrame) -> KpiSnapshot:
    total_revenue = float(df["revenue"].sum())
    total_cost = float(df["cost"].sum())
    gross_profit = total_revenue - total_cost
    total_expense = float(df["total_expense"].sum())
    cash_flow = float(df["net_operating_cash_flow"].sum())
    customer_count = float(df["customer_count"].sum())
    order_count = float(df["order_count"].sum())

    return KpiSnapshot(
        total_revenue=total_revenue,
        total_cost=total_cost,
        gross_profit=gross_profit,
        gross_margin=safe_divide(gross_profit, total_revenue),
        net_operating_cash_flow=cash_flow,
        expense_ratio=safe_divide(total_expense, total_revenue),
        ar=float(df["ar"].sum()),
        ap=float(df["ap"].sum()),
        average_order_value=safe_divide(total_revenue, order_count),
        revenue_per_customer=safe_divide(total_revenue, customer_count),
    )


def detect_anomalies(monthly_df: pd.DataFrame, threshold: float = 0.2) -> pd.DataFrame:
    metric_map = {
        "revenue": "收入",
        "cost": "成本",
        "total_expense": "费用",
        "gross_margin": "毛利率",
        "net_operating_cash_flow": "现金流",
    }
    rows: list[dict[str, object]] = []
    ordered = monthly_df.sort_values("month").copy()

    for metric, label in metric_map.items():
        change = ordered[metric].pct_change()
        for idx, value in change.items():
            if pd.isna(value) or np.isinf(value) or abs(value) <= threshold:
                continue
            rows.append(
                {
                    "异常月份": ordered.loc[idx, "month"].strftime("%Y-%m"),
                    "异常指标": label,
                    "变化幅度": value,
                    "可能解释": explain_anomaly(label, value),
                }
            )

    result = pd.DataFrame(rows)
    if result.empty:
        return pd.DataFrame(columns=["异常月份", "异常指标", "变化幅度", "可能解释"])
    return result.sort_values(["异常月份", "异常指标"]).reset_index(drop=True)


def explain_anomaly(metric_label: str, change: float) -> str:
    direction = "上升" if change > 0 else "下降"
    templates = {
        "收入": f"收入环比{direction}明显，可能与大客户项目、活动周期或业务季节性有关。",
        "成本": f"成本环比{direction}明显，建议拆分云资源、内容采购、人力及履约成本进一步核查。",
        "费用": f"费用环比{direction}明显，可能来自投放节奏、研发投入或管理支出阶段性变化。",
        "毛利率": f"毛利率环比{direction}明显，需关注收入结构、成本单价和促销折扣变化。",
        "现金流": f"经营现金流环比{direction}明显，建议结合回款、预付、应收应付账期变化分析。",
    }
    return templates.get(metric_label, "指标波动超过阈值，建议结合业务事件进一步验证。")


def build_summary_dict(df: pd.DataFrame, monthly_df: pd.DataFrame, anomalies: pd.DataFrame) -> dict[str, object]:
    kpis = calculate_kpis(df)
    latest = monthly_df.sort_values("month").tail(1).to_dict("records")
    earliest = monthly_df.sort_values("month").head(1).to_dict("records")
    business_rank = business_line_aggregate(df)[
        ["business_line", "revenue", "gross_margin", "expense_ratio"]
    ].to_dict("records")

    return {
        "period": {
            "start": df["month"].min().strftime("%Y-%m"),
            "end": df["month"].max().strftime("%Y-%m"),
        },
        "business_lines": sorted(df["business_line"].unique().tolist()),
        "kpis": kpis.__dict__,
        "latest_month": latest[0] if latest else {},
        "earliest_month": earliest[0] if earliest else {},
        "business_line_rank": business_rank,
        "anomalies": anomalies.head(8).to_dict("records"),
    }
