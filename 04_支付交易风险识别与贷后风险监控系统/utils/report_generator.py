from __future__ import annotations

import json
import os
from typing import Any


DISCLAIMER = "本项目仅为风控分析 Demo，不构成支付、信贷、投资、虚拟资产交易或规避风控建议。"


def build_report_summary(txn, loans, model_result: dict[str, Any]) -> dict[str, Any]:
    high_txn = txn[txn["risk_level"] == "高风险"]
    crypto = txn[txn["is_crypto_related"] == 1]
    high_loans = loans[loans["loan_risk_level"].isin(["次级", "高危"])]
    return {
        "transaction_count": int(len(txn)),
        "transaction_amount": float(txn["amount"].sum()),
        "high_risk_transaction_count": int(len(high_txn)),
        "high_risk_transaction_rate": float(len(high_txn) / max(len(txn), 1)),
        "avg_risk_score": float(txn["risk_score"].mean()),
        "crypto_related_rate": float(len(crypto) / max(len(txn), 1)),
        "loan_count": int(len(loans)),
        "high_risk_loan_count": int(len(high_loans)),
        "avg_dpd": float(loans["days_past_due"].mean()),
        "overdue_rate": float((loans["days_past_due"] > 0).mean()),
        "top_merchant_risk": txn.groupby("merchant_category")["risk_score"].mean().sort_values(ascending=False).head(5).round(2).to_dict(),
        "loan_level_balance": loans.groupby("loan_risk_level")["outstanding_balance"].sum().round(2).to_dict(),
        "model_metrics": model_result.get("metrics", {}) if model_result.get("available") else {},
    }


def generate_report(summary: dict[str, Any]) -> tuple[str, str]:
    api_key = os.getenv("OPENAI_API_KEY")
    if api_key:
        try:
            return _openai_report(summary, api_key), "OpenAI API"
        except Exception as exc:
            return _local_report(summary) + f"\n\n注：OpenAI API 调用失败，已切换为本地模板。错误信息：{exc}", "本地模板"
    return _local_report(summary), "本地模板"


def _openai_report(summary: dict[str, Any], api_key: str) -> str:
    from openai import OpenAI

    client = OpenAI(api_key=api_key)
    prompt = f"""
你是金融机构风控分析师。请只基于以下 JSON 摘要生成审慎、合规的风控分析报告。
必须包含：本期风险概况、支付交易风险特征、虚拟资产相关交易风险观察、信用卡/支付异常行为观察、贷后风险观察、模型指标解读、风控策略建议、合规与用户体验平衡。
禁止提供任何规避银行、支付机构、反洗钱系统或平台风控的方法。
JSON：{json.dumps(summary, ensure_ascii=False)}
免责声明：{DISCLAIMER}
"""
    response = client.responses.create(model=os.getenv("OPENAI_MODEL", "gpt-4.1-mini"), input=prompt, max_output_tokens=1200)
    return response.output_text


def _local_report(summary: dict[str, Any]) -> str:
    metrics = summary.get("model_metrics", {})
    return f"""# 风控分析报告

## 1. 本期风险概况
本期共分析交易 {summary['transaction_count']:,} 笔，交易金额 {summary['transaction_amount']:,.2f}。高风险交易 {summary['high_risk_transaction_count']:,} 笔，占比 {summary['high_risk_transaction_rate']:.2%}，平均规则风险分为 {summary['avg_risk_score']:.2f}。

## 2. 支付交易风险特征
高风险交易主要由大额、短期高频、新账户/新绑卡、设备或 IP 关联、多交易对手、拒付争议历史等特征组合触发。建议用于合规反欺诈和用户保护场景，不应作为单一拒绝依据。

## 3. 虚拟资产相关交易风险观察
虚拟资产相关交易占比为 {summary['crypto_related_rate']:.2%}。该类交易在大额、高频、新交易对手等特征叠加时，应触发更审慎的反洗钱和反欺诈人工复核。

## 4. 信用卡/支付异常行为观察
商户平均风险分 Top 项为：{summary['top_merchant_risk']}。未知商户、现金服务、虚拟资产相关和高频转账场景需要重点监控。

## 5. 贷后风险观察
贷款样本 {summary['loan_count']:,} 笔，次级及高危贷款 {summary['high_risk_loan_count']:,} 笔，平均 DPD 为 {summary['avg_dpd']:.2f}，逾期率为 {summary['overdue_rate']:.2%}。不同风险等级余额分布为：{summary['loan_level_balance']}。

## 6. 模型指标解读
当前模型指标：{metrics}。Precision 高代表误杀少，Recall 高代表漏放少，F1 反映二者平衡，ROC-AUC 反映模型整体区分能力。风控中应结合业务成本平衡误杀和漏放。

## 7. 风控策略建议
建议对高风险交易采取加强身份验证、二次确认交易意图、临时人工审核、限额管理、持续监控和反欺诈/反洗钱人工复核。贷后高风险客户应采取合法审慎的提醒、人工跟进、风险预警和资产保全评估。

## 8. 合规与用户体验平衡
风控策略应避免一刀切，重视解释、复核、申诉和用户体验。所有处置建议均应服务于合规风险管理、反欺诈、反洗钱、贷后监控和用户保护。

## 免责声明
{DISCLAIMER}"""
