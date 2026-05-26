from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from utils.risk_rules import default_rules_df
from utils.risk_score import apply_loan_scores, apply_transaction_scores


PAYMENT_METHODS = ["debit_card", "credit_card", "bank_transfer", "wallet"]
TRANSACTION_TYPES = ["online_payment", "offline_payment", "transfer", "cash_withdrawal", "card_purchase"]
MERCHANT_CATEGORIES = ["grocery", "restaurant", "travel", "electronics", "gaming", "crypto_related", "cash_service", "unknown"]
CITIES = ["深圳", "北京", "上海", "广州", "杭州", "成都", "武汉", "南京", "重庆", "西安"]


def generate_all(output_dir: str | Path, n_transactions: int = 6000, n_loans: int = 1500, seed: int = 20260526) -> None:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    txns = generate_transactions(n_transactions, seed)
    loans = generate_loans(n_loans, seed + 7)
    rules = default_rules_df()
    txns.to_csv(output / "sample_transactions.csv", index=False, encoding="utf-8-sig")
    loans.to_csv(output / "sample_loans.csv", index=False, encoding="utf-8-sig")
    rules.to_csv(output / "risk_rules.csv", index=False, encoding="utf-8-sig")


def generate_transactions(n: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    user_ids = [f"U{idx:05d}" for idx in rng.integers(1, 1800, size=n)]
    base_time = pd.Timestamp("2025-01-01")
    transaction_time = base_time + pd.to_timedelta(rng.integers(0, 120 * 24 * 60, size=n), unit="m")
    risk_seed = rng.random(n) < 0.12

    historical_avg = rng.lognormal(mean=6.0, sigma=0.75, size=n)
    amount = rng.lognormal(mean=6.2, sigma=0.9, size=n)
    amount[risk_seed] *= rng.uniform(4.5, 11.0, size=risk_seed.sum())

    account_age = rng.integers(35, 1800, size=n)
    card_age = rng.integers(15, 1200, size=n)
    new_account_mask = risk_seed & (rng.random(n) < 0.45)
    new_card_mask = risk_seed & (rng.random(n) < 0.35)
    account_age[new_account_mask] = rng.integers(1, 30, size=new_account_mask.sum())
    card_age[new_card_mask] = rng.integers(1, 7, size=new_card_mask.sum())

    txn_count_1h = rng.poisson(1.2, size=n) + 1
    txn_count_24h = rng.poisson(5, size=n) + 1
    txn_count_1h[risk_seed] += rng.integers(1, 8, size=risk_seed.sum())
    txn_count_24h[risk_seed] += rng.integers(3, 18, size=risk_seed.sum())

    merchant = rng.choice(MERCHANT_CATEGORIES, size=n, p=[0.22, 0.18, 0.11, 0.14, 0.12, 0.05, 0.06, 0.12])
    merchant[risk_seed & (rng.random(n) < 0.28)] = "crypto_related"
    merchant[risk_seed & (rng.random(n) < 0.18)] = "unknown"

    user_city = rng.choice(CITIES, size=n)
    card_city = user_city.copy()
    ip_city = user_city.copy()
    cross = risk_seed & (rng.random(n) < 0.48)
    ip_city[cross] = rng.choice(CITIES, size=cross.sum())
    card_cross_mask = cross & (rng.random(n) < 0.45)
    card_city[card_cross_mask] = rng.choice(CITIES, size=card_cross_mask.sum())

    hour = pd.Series(transaction_time).dt.hour.to_numpy().copy()
    night_mask = risk_seed & (rng.random(n) < 0.32)
    hour[night_mask] = rng.integers(0, 6, size=night_mask.sum())
    adjusted_date = pd.Series(transaction_time).dt.normalize() + pd.to_timedelta(hour, unit="h") + pd.to_timedelta(rng.integers(0, 60, size=n), unit="m")

    data = pd.DataFrame(
        {
            "transaction_id": [f"T{idx:08d}" for idx in range(1, n + 1)],
            "user_id": user_ids,
            "transaction_time": adjusted_date.dt.strftime("%Y-%m-%d %H:%M:%S"),
            "amount": np.round(amount, 2),
            "payment_method": rng.choice(PAYMENT_METHODS, size=n, p=[0.28, 0.34, 0.2, 0.18]),
            "transaction_type": rng.choice(TRANSACTION_TYPES, size=n, p=[0.35, 0.22, 0.2, 0.07, 0.16]),
            "merchant_category": merchant,
            "counterparty_id": [f"C{idx:05d}" for idx in rng.integers(1, 3000, size=n)],
            "device_id": [f"D{idx:05d}" for idx in rng.integers(1, 2600, size=n)],
            "ip_city": ip_city,
            "card_city": card_city,
            "user_city": user_city,
            "account_age_days": account_age,
            "card_age_days": card_age,
            "kyc_level": rng.choice([1, 2, 3], size=n, p=[0.18, 0.36, 0.46]),
            "transaction_hour": hour,
            "is_night_txn": ((hour >= 0) & (hour <= 5)).astype(int),
            "txn_count_1h": txn_count_1h,
            "txn_count_24h": txn_count_24h,
            "amount_sum_24h": np.round(amount * rng.uniform(1.0, 3.2, size=n) + txn_count_24h * rng.uniform(30, 350, size=n), 2),
            "unique_counterparties_24h": rng.poisson(1.8, size=n) + 1,
            "failed_payment_count_24h": rng.poisson(0.35, size=n),
            "chargeback_count_90d": rng.poisson(0.18, size=n),
            "device_user_count": rng.poisson(0.6, size=n) + 1,
            "ip_user_count": rng.poisson(1.2, size=n) + 1,
            "is_crypto_related": (merchant == "crypto_related").astype(int),
            "is_new_counterparty": (rng.random(n) < 0.22).astype(int),
            "is_cross_city": ((ip_city != user_city) | (card_city != user_city)).astype(int),
            "historical_avg_amount": np.round(historical_avg, 2),
        }
    )
    data.loc[risk_seed, "unique_counterparties_24h"] += rng.integers(2, 7, size=risk_seed.sum())
    data.loc[risk_seed, "failed_payment_count_24h"] += rng.integers(0, 5, size=risk_seed.sum())
    data.loc[risk_seed, "chargeback_count_90d"] += rng.integers(0, 4, size=risk_seed.sum())
    data.loc[risk_seed, "device_user_count"] += rng.integers(0, 5, size=risk_seed.sum())
    data.loc[risk_seed, "ip_user_count"] += rng.integers(0, 7, size=risk_seed.sum())
    data.loc[risk_seed & (rng.random(n) < 0.45), "is_new_counterparty"] = 1
    data["amount_to_avg_ratio"] = np.round(data["amount"] / data["historical_avg_amount"].clip(lower=1), 2)

    scored = apply_transaction_scores(data)
    data["risk_label"] = ((scored["risk_score"] >= 55) | risk_seed).astype(int)
    target_high = data["risk_label"].mean()
    if target_high > 0.15:
        data.loc[scored["risk_score"] < 60, "risk_label"] = 0
    return data.sort_values("transaction_time").reset_index(drop=True)


def generate_loans(n: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    high = rng.random(n) < 0.15
    loan_amount = rng.lognormal(mean=10.3, sigma=0.55, size=n)
    outstanding = loan_amount * rng.uniform(0.18, 0.95, size=n)
    income = rng.lognormal(mean=9.1, sigma=0.45, size=n)
    dti = rng.beta(2.2, 4.8, size=n)
    dti[high] = rng.uniform(0.58, 0.95, size=high.sum())
    dpd = rng.choice([0, 1, 3, 7, 15, 30, 60], size=n, p=[0.68, 0.08, 0.07, 0.06, 0.05, 0.04, 0.02])
    dpd[high] = rng.choice([7, 15, 30, 60, 90], size=high.sum(), p=[0.18, 0.22, 0.28, 0.22, 0.10])
    due = loan_amount / rng.integers(12, 60, size=n) * rng.uniform(0.9, 1.25, size=n)
    paid = due * rng.uniform(0.88, 1.05, size=n)
    paid[high] = due[high] * rng.uniform(0.05, 0.92, size=high.sum())

    data = pd.DataFrame(
        {
            "loan_id": [f"L{idx:07d}" for idx in range(1, n + 1)],
            "user_id": [f"U{idx:05d}" for idx in rng.integers(1, 1800, size=n)],
            "loan_amount": np.round(loan_amount, 2),
            "outstanding_balance": np.round(outstanding, 2),
            "interest_rate": np.round(rng.uniform(0.045, 0.18, size=n), 4),
            "loan_term_months": rng.choice([12, 24, 36, 48, 60], size=n, p=[0.14, 0.26, 0.32, 0.18, 0.10]),
            "months_on_book": rng.integers(1, 49, size=n),
            "monthly_income": np.round(income, 2),
            "debt_to_income": np.round(dti, 3),
            "repayment_amount_due": np.round(due, 2),
            "repayment_amount_paid": np.round(paid, 2),
            "days_past_due": dpd,
            "overdue_count_12m": rng.poisson(0.7, size=n),
            "utilization_rate": np.round(rng.beta(3.0, 2.6, size=n), 3),
            "credit_score": rng.normal(690, 65, size=n).astype(int),
            "recent_income_drop": (rng.random(n) < 0.16).astype(int),
            "recent_large_spending": (rng.random(n) < 0.22).astype(int),
            "contact_change_count": rng.poisson(0.35, size=n),
        }
    )
    data.loc[high, "overdue_count_12m"] += rng.integers(2, 6, size=high.sum())
    data.loc[high, "utilization_rate"] = rng.uniform(0.78, 1.0, size=high.sum())
    data.loc[high, "credit_score"] = rng.integers(480, 620, size=high.sum())
    data.loc[high, "recent_income_drop"] = 1
    data.loc[high, "contact_change_count"] += rng.integers(1, 4, size=high.sum())
    scored = apply_loan_scores(data)
    data["risk_label"] = ((scored["loan_risk_score"] >= 55) | high).astype(int)
    return data


if __name__ == "__main__":
    generate_all(Path(__file__).resolve().parents[1] / "data")
