from __future__ import annotations

import pandas as pd


COMPLIANT_ACTIONS = [
    "加强身份验证",
    "二次确认交易意图",
    "临时人工审核",
    "降低单笔/单日限额",
    "持续监控后续交易",
    "触发反欺诈或反洗钱人工复核",
]


LOAN_ACTION_MAP = {
    "正常": "常规监控，保持自动化提醒和还款记录跟踪。",
    "关注": "提醒还款，关注收入变化和授信使用率变化。",
    "次级": "人工跟进，审慎评估新增授信并加强贷后回访。",
    "高危": "重点催收、风险预警、资产保全评估，处理过程应合法、审慎、留痕。",
}


def explain_transaction(row: pd.Series) -> str:
    hits = row.get("risk_hits", [])
    if not hits:
        hit_text = "- 未命中主要高风险规则。"
    else:
        hit_text = "\n".join(
            f"- {hit['rule_id']} {hit['rule_name']}：+{hit['score']} 分。{hit['reason']}"
            for hit in hits
        )
    actions = "\n".join(f"- {action}" for action in COMPLIANT_ACTIONS)
    return f"""### 风险解释
交易 `{row['transaction_id']}` 的规则风险分为 **{row['risk_score']}**，风险等级为 **{row['risk_level']}**。

### 命中的风险规则
{hit_text}

### 为什么这笔交易可疑
该交易金额为 {row['amount']:,.2f}，交易类型为 {row['transaction_type']}，商户类型为 {row['merchant_category']}。系统仅从合规风控角度识别异常组合，例如账户状态、交易频率、设备/IP 关联、交易城市差异、拒付争议历史和虚拟资产相关场景叠加风险。

### 合规处理建议
{actions}

### 合规边界
本解释仅用于反欺诈、反洗钱、贷后监控和用户保护，不提供任何规避银行、支付机构或平台风控的方法。"""


def loan_management_advice(level: str) -> str:
    return LOAN_ACTION_MAP.get(level, "常规监控。")
