from __future__ import annotations

import json
import os
from typing import Any


def format_money(value: float) -> str:
    return f"{value / 10000:.2f} 万元"


def format_percent(value: float) -> str:
    return f"{value:.1%}"


def generate_report(summary: dict[str, Any]) -> tuple[str, str]:
    """Generate a business report using OpenAI when configured, otherwise local rules."""
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        return generate_local_report(summary), "本地规则模板"

    try:
        return generate_openai_report(summary, api_key), "OpenAI API"
    except Exception as exc:  # Keep the dashboard usable even when the API is unavailable.
        fallback = generate_local_report(summary)
        note = f"\n\n注：OpenAI API 调用失败，已自动切换为本地规则模板。错误信息：{exc}"
        return fallback + note, "本地规则模板"


def generate_openai_report(summary: dict[str, Any], api_key: str) -> str:
    from openai import OpenAI

    client = OpenAI(api_key=api_key)
    model = os.getenv("OPENAI_MODEL", "gpt-4.1-mini")
    prompt = f"""
你是一名财经线经营分析 Copilot。请基于以下 JSON 摘要，输出中文经营分析报告。
要求：
1. 使用专业但清晰的分析语言。
2. 保留以下六个小标题：整体经营概况、收入变化分析、成本费用分析、现金流分析、异常波动提示、后续关注建议。
3. 不编造摘要之外的事实；金额可换算为万元；结论要面向经营决策。

JSON 摘要：
{json.dumps(summary, ensure_ascii=False, default=str)}
"""
    response = client.responses.create(
        model=model,
        input=prompt,
        max_output_tokens=1200,
    )
    return response.output_text


def generate_local_report(summary: dict[str, Any]) -> str:
    kpis = summary["kpis"]
    period = summary["period"]
    rank = summary["business_line_rank"]
    anomalies = summary["anomalies"]
    latest = summary["latest_month"]
    earliest = summary["earliest_month"]

    top_line = rank[0] if rank else {"business_line": "暂无", "revenue": 0}
    revenue_change = _rate_change(latest.get("revenue", 0), earliest.get("revenue", 0))
    cash_flow = kpis["net_operating_cash_flow"]
    anomaly_text = (
        "筛选区间内未发现环比超过 20% 的重点指标波动。"
        if not anomalies
        else "；".join(
            f"{item['异常月份']} {item['异常指标']}变化{format_percent(item['变化幅度'])}"
            for item in anomalies[:5]
        )
    )

    return f"""# 财务指标与经营分析报告

## 1）整体经营概况
分析区间为 {period['start']} 至 {period['end']}，覆盖业务线：{"、".join(summary["business_lines"])}。区间内总收入为 {format_money(kpis["total_revenue"])}，毛利润为 {format_money(kpis["gross_profit"])}，毛利率为 {format_percent(kpis["gross_margin"])}，费用率为 {format_percent(kpis["expense_ratio"])}。收入贡献最高的业务线为 {top_line["business_line"]}，贡献收入 {format_money(top_line["revenue"])}。

## 2）收入变化分析
从期初到最新月份，月度收入变化为 {format_percent(revenue_change)}。若收入增长，建议重点复盘高贡献业务线的客户增长、订单转化和客单价表现；若收入回落，则需要结合客户数、订单数及大客户项目节奏识别原因。当前整体客单价为 {format_money(kpis["average_order_value"])}，单客户收入为 {format_money(kpis["revenue_per_customer"])}。

## 3）成本费用分析
区间内总成本为 {format_money(kpis["total_cost"])}，总费用率为 {format_percent(kpis["expense_ratio"])}。建议将成本拆分为履约、带宽、内容采购、渠道投放和研发投入等维度，观察费用投入是否与收入增长同步，避免收入放缓时费用刚性拖累利润。

## 4）现金流分析
净经营现金流为 {format_money(cash_flow)}。当前应收账款余额合计 {format_money(kpis["ar"])}，应付账款余额合计 {format_money(kpis["ap"])}。若现金流弱于利润表现，应优先检查回款周期、账期政策和预付款安排。

## 5）异常波动提示
{anomaly_text}

## 6）后续关注建议
建议后续围绕三类问题持续跟踪：第一，收入增长是否由客户数、订单数或客单价驱动；第二，毛利率波动是否来自业务结构变化或成本单价变化；第三，应收账款和经营现金流是否匹配收入确认节奏。对超过阈值的异常月份，可进一步下钻到业务线和项目维度做归因。"""


def _rate_change(new_value: float, old_value: float) -> float:
    if old_value == 0:
        return 0
    return (new_value - old_value) / old_value
