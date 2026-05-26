from __future__ import annotations

import pandas as pd


def load_life_table(path: str) -> pd.DataFrame:
    data = pd.read_csv(path)
    required = ["age", "lx", "qx", "px", "ex"]
    missing = [col for col in required if col not in data.columns]
    if missing:
        raise ValueError(f"生命表缺少字段：{', '.join(missing)}")
    data["age"] = pd.to_numeric(data["age"], errors="coerce").astype(int)
    for col in ["lx", "qx", "px", "ex"]:
        data[col] = pd.to_numeric(data[col], errors="coerce")
    return data.dropna().sort_values("age").reset_index(drop=True)


def lookup_age(life_table: pd.DataFrame, age: int) -> dict[str, float]:
    matched = life_table.loc[life_table["age"] == age]
    if matched.empty:
        nearest_idx = (life_table["age"] - age).abs().idxmin()
        row = life_table.loc[nearest_idx]
    else:
        row = matched.iloc[0]
    return {
        "age": int(row["age"]),
        "lx": float(row["lx"]),
        "qx": float(row["qx"]),
        "px": float(row["px"]),
        "ex": float(row["ex"]),
    }


def explain_life_table_row(row: dict[str, float]) -> str:
    return (
        f"{int(row['age'])} 岁对应的 lx 为 {row['lx']:,.0f}，表示在假设初始人数下仍生存至该年龄的人数；"
        f"qx 为 {row['qx']:.4%}，表示该年龄到下一年龄之间的死亡概率；"
        f"px 为 {row['px']:.4%}，表示继续生存一年的概率；"
        f"ex 为 {row['ex']:.2f} 年，表示该年龄的剩余预期寿命。"
    )
