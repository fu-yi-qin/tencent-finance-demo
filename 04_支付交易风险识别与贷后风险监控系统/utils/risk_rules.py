from __future__ import annotations

import pandas as pd


DEFAULT_THRESHOLDS = {
    "large_amount": 5000.0,
    "new_card_large_amount": 3000.0,
    "high_freq_1h": 5,
    "high_freq_24h": 15,
    "amount_ratio": 5.0,
    "many_counterparties": 5,
    "device_user_count": 3,
    "crypto_amount": 3000.0,
    "crypto_freq_24h": 8,
    "cross_city_amount": 3000.0,
}


RULES = [
    ("R001", "新账户大额交易", "account_age_days < 30 且 amount > 大额交易阈值", 20, "fraud"),
    ("R002", "新绑卡大额交易", "card_age_days < 7 且 amount > 新绑卡大额阈值", 15, "account_takeover"),
    ("R003", "夜间高频交易", "0-5 点交易且 1 小时交易次数较高", 15, "abnormal_behavior"),
    ("R004", "24小时内交易金额异常", "24小时累计金额超过大额阈值的 3 倍", 15, "abnormal_behavior"),
    ("R005", "金额超过历史均值倍数", "本次金额 / 历史平均金额超过阈值", 20, "fraud"),
    ("R006", "短时间多个交易对手", "24小时内交易对手数量较高", 15, "aml"),
    ("R007", "同一设备关联多个用户", "同一设备关联用户数超过阈值", 20, "account_takeover"),
    ("R008", "IP城市与常用城市不一致", "IP城市、绑卡城市或用户常用城市不一致且金额较高", 10, "abnormal_behavior"),
    ("R009", "多次支付失败后成功大额交易", "24小时失败支付次数较多且金额较高", 10, "fraud"),
    ("R010", "虚拟资产相关交易叠加高频大额", "虚拟资产相关交易且高频或大额", 15, "aml"),
    ("R011", "未知商户类型较高金额", "商户类型 unknown 且金额较高", 10, "fraud"),
    ("R012", "90天内拒付争议较多", "90天内拒付或争议次数较多", 15, "credit_card_cashout"),
    ("R013", "新交易对手大额交易", "新交易对手且金额较高", 15, "aml"),
    ("R014", "同一IP关联多个用户", "同一IP关联用户数较高", 10, "abnormal_behavior"),
    ("R015", "夜间大额交易", "0-5 点交易且金额较高", 10, "fraud"),
]


def default_rules_df() -> pd.DataFrame:
    return pd.DataFrame(
        RULES,
        columns=["rule_id", "rule_name", "rule_description", "score", "risk_type"],
    )


def load_rules(path: str) -> pd.DataFrame:
    return pd.read_csv(path)
