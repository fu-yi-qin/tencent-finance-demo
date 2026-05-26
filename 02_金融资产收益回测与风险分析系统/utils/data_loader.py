from __future__ import annotations

from pathlib import Path

import pandas as pd


REQUIRED_COLUMNS = ["date", "symbol", "open", "high", "low", "close", "volume"]


def load_price_data(path: str | Path) -> pd.DataFrame:
    data = pd.read_csv(path)
    missing = [col for col in REQUIRED_COLUMNS if col not in data.columns]
    if missing:
        raise ValueError(f"行情数据缺少字段：{', '.join(missing)}")

    data["date"] = pd.to_datetime(data["date"])
    for column in ["open", "high", "low", "close", "volume"]:
        data[column] = pd.to_numeric(data[column], errors="coerce")

    data = data.dropna(subset=REQUIRED_COLUMNS).sort_values(["symbol", "date"])
    return data.reset_index(drop=True)


def filter_symbol_data(
    data: pd.DataFrame,
    symbol: str,
    start_date: pd.Timestamp,
    end_date: pd.Timestamp,
) -> pd.DataFrame:
    mask = (
        (data["symbol"] == symbol)
        & (data["date"] >= pd.to_datetime(start_date))
        & (data["date"] <= pd.to_datetime(end_date))
    )
    return data.loc[mask].sort_values("date").reset_index(drop=True)
