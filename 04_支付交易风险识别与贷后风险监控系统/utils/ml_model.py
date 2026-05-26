from __future__ import annotations

import pandas as pd


FEATURE_COLUMNS = [
    "amount",
    "account_age_days",
    "card_age_days",
    "txn_count_1h",
    "txn_count_24h",
    "amount_sum_24h",
    "unique_counterparties_24h",
    "failed_payment_count_24h",
    "chargeback_count_90d",
    "device_user_count",
    "ip_user_count",
    "is_crypto_related",
    "is_new_counterparty",
    "is_cross_city",
    "amount_to_avg_ratio",
]


def train_risk_model(data: pd.DataFrame, threshold: float = 0.5) -> dict[str, object]:
    try:
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
        from sklearn.model_selection import train_test_split
    except ModuleNotFoundError as exc:
        return {"available": False, "error": str(exc)}

    x = data[FEATURE_COLUMNS]
    y = data["risk_label"]
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.3, random_state=42, stratify=y)
    model = RandomForestClassifier(n_estimators=160, max_depth=7, min_samples_leaf=20, random_state=42, class_weight="balanced")
    model.fit(x_train, y_train)
    proba = model.predict_proba(x_test)[:, 1]
    pred = (proba >= threshold).astype(int)
    metrics = {
        "Accuracy": accuracy_score(y_test, pred),
        "Precision": precision_score(y_test, pred, zero_division=0),
        "Recall": recall_score(y_test, pred, zero_division=0),
        "F1 Score": f1_score(y_test, pred, zero_division=0),
        "ROC-AUC": roc_auc_score(y_test, proba),
    }
    importance = pd.DataFrame({"feature": FEATURE_COLUMNS, "importance": model.feature_importances_}).sort_values("importance", ascending=False)
    return {
        "available": True,
        "model": model,
        "metrics": metrics,
        "confusion_matrix": confusion_matrix(y_test, pred),
        "importance": importance,
        "threshold": threshold,
        "test_size": len(y_test),
        "positive_rate": float(y.mean()),
    }
