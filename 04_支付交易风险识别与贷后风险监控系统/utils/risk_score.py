from __future__ import annotations

import pandas as pd

from utils.risk_rules import DEFAULT_THRESHOLDS


def risk_level(score: float) -> str:
    if score >= 70:
        return "高风险"
    if score >= 40:
        return "中风险"
    return "低风险"


def loan_risk_level(score: float) -> str:
    if score >= 75:
        return "高危"
    if score >= 55:
        return "次级"
    if score >= 30:
        return "关注"
    return "正常"


def score_transaction(row: pd.Series, thresholds: dict[str, float] | None = None) -> tuple[int, list[dict[str, object]]]:
    t = {**DEFAULT_THRESHOLDS, **(thresholds or {})}
    hits: list[dict[str, object]] = []

    def add(rule_id: str, name: str, score: int, why: str) -> None:
        hits.append({"rule_id": rule_id, "rule_name": name, "score": score, "reason": why})

    if row["account_age_days"] < 30 and row["amount"] > t["large_amount"]:
        add("R001", "新账户大额交易", 20, "账户注册时间较短且发生大额交易。")
    if row["card_age_days"] < 7 and row["amount"] > t["new_card_large_amount"]:
        add("R002", "新绑卡大额交易", 15, "银行卡绑定时间较短且交易金额较高。")
    if row["is_night_txn"] == 1 and row["txn_count_1h"] >= t["high_freq_1h"]:
        add("R003", "夜间高频交易", 15, "夜间时段短时间内交易频次较高。")
    if row["amount_sum_24h"] >= t["large_amount"] * 3:
        add("R004", "24小时内交易金额异常", 15, "24小时累计交易金额明显偏高。")
    if row["amount_to_avg_ratio"] >= t["amount_ratio"]:
        add("R005", "金额超过历史均值倍数", 20, "交易金额显著高于用户历史平均交易金额。")
    if row["unique_counterparties_24h"] >= t["many_counterparties"]:
        add("R006", "短时间多个交易对手", 15, "24小时内出现多个交易对手。")
    if row["device_user_count"] >= t["device_user_count"]:
        add("R007", "同一设备关联多个用户", 20, "同一设备关联多个用户，需关注账户安全和团伙风险。")
    if row["is_cross_city"] == 1 and row["amount"] > t["cross_city_amount"]:
        add("R008", "交易城市与常用城市不一致", 10, "交易城市与用户常用城市或绑卡城市不一致且金额较高。")
    if row["failed_payment_count_24h"] >= 3 and row["amount"] > t["new_card_large_amount"]:
        add("R009", "多次支付失败后成功大额交易", 10, "短期多次支付失败后出现较高金额交易。")
    if row["is_crypto_related"] == 1 and row["amount"] > t["crypto_amount"]:
        add("R010", "虚拟资产相关大额交易", 15, "虚拟资产相关场景叠加较高交易金额。")
    if row["is_crypto_related"] == 1 and row["txn_count_24h"] >= t["crypto_freq_24h"]:
        add("R010", "虚拟资产相关高频交易", 15, "虚拟资产相关场景叠加较高交易频次。")
    if row["merchant_category"] == "unknown" and row["amount"] > t["new_card_large_amount"]:
        add("R011", "未知商户类型较高金额", 10, "商户类型未知且金额较高。")
    if row["chargeback_count_90d"] >= 2:
        add("R012", "90天内拒付争议较多", 15, "近期拒付或争议次数较多。")
    if row["is_new_counterparty"] == 1 and row["amount"] > t["large_amount"]:
        add("R013", "新交易对手大额交易", 15, "新交易对手出现大额交易。")
    if row["ip_user_count"] >= 5:
        add("R014", "同一IP关联多个用户", 10, "同一IP关联用户数较高。")
    if row["transaction_hour"] <= 5 and row["amount"] > t["cross_city_amount"]:
        add("R015", "夜间大额交易", 10, "夜间时段发生较高金额交易。")

    score = min(100, sum(int(item["score"]) for item in hits))
    return score, hits


def apply_transaction_scores(df: pd.DataFrame, thresholds: dict[str, float] | None = None) -> pd.DataFrame:
    data = df.copy()
    scored = data.apply(lambda row: score_transaction(row, thresholds), axis=1)
    data["risk_score"] = scored.map(lambda item: item[0])
    data["risk_hits"] = scored.map(lambda item: item[1])
    data["risk_level"] = data["risk_score"].map(risk_level)
    data["risk_reasons"] = data["risk_hits"].map(lambda hits: "；".join(hit["rule_name"] for hit in hits) if hits else "未命中高风险规则")
    return data


def score_loan(row: pd.Series) -> tuple[int, list[str]]:
    score = 0
    reasons: list[str] = []

    def add(points: int, reason: str) -> None:
        nonlocal score
        score += points
        reasons.append(reason)

    if row["days_past_due"] >= 30:
        add(35, "逾期天数达到 30 天及以上")
    elif row["days_past_due"] >= 7:
        add(20, "逾期天数达到 7 天及以上")
    if row["overdue_count_12m"] >= 3:
        add(20, "近12个月多次逾期")
    if row["debt_to_income"] >= 0.6:
        add(20, "债务收入比较高")
    if row["utilization_rate"] >= 0.8:
        add(15, "授信使用率较高")
    if row["repayment_amount_paid"] < row["repayment_amount_due"]:
        add(15, "本期还款不足")
    if row["recent_income_drop"] == 1:
        add(15, "近期收入下降")
    if row["credit_score"] < 600:
        add(20, "信用分较低")
    if row["contact_change_count"] >= 2:
        add(10, "联系方式频繁变更")
    return min(100, score), reasons


def apply_loan_scores(df: pd.DataFrame) -> pd.DataFrame:
    data = df.copy()
    scored = data.apply(score_loan, axis=1)
    data["loan_risk_score"] = scored.map(lambda item: item[0])
    data["loan_risk_reasons"] = scored.map(lambda item: "；".join(item[1]) if item[1] else "未命中显著贷后风险因子")
    data["loan_risk_level"] = data["loan_risk_score"].map(loan_risk_level)
    data["is_overdue"] = (data["days_past_due"] > 0).astype(int)
    return data
