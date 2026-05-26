from __future__ import annotations

import numpy as np
import pandas as pd


INITIAL_CAPITAL = 100000.0


def generate_signals(
    price_data: pd.DataFrame,
    strategy: str,
    short_window: int = 20,
    long_window: int = 60,
    breakout_window: int = 55,
) -> pd.DataFrame:
    data = price_data.copy().sort_values("date").reset_index(drop=True)
    data["signal"] = 0
    data["strategy_label"] = strategy

    if strategy == "Buy and Hold":
        data["signal"] = 1
        return data

    if strategy == "双均线策略":
        short_ma = data["close"].rolling(short_window, min_periods=short_window).mean()
        long_ma = data["close"].rolling(long_window, min_periods=long_window).mean()
        data["short_ma"] = short_ma
        data["long_ma"] = long_ma
        data.loc[short_ma > long_ma, "signal"] = 1
        return data

    if strategy == "突破策略":
        rolling_high = data["close"].rolling(breakout_window, min_periods=breakout_window).max().shift(1)
        rolling_low = data["close"].rolling(breakout_window, min_periods=breakout_window).min().shift(1)
        data["rolling_high"] = rolling_high
        data["rolling_low"] = rolling_low

        position = 0
        signals: list[int] = []
        for _, row in data.iterrows():
            if pd.notna(row["rolling_high"]) and row["close"] > row["rolling_high"]:
                position = 1
            elif pd.notna(row["rolling_low"]) and row["close"] < row["rolling_low"]:
                position = 0
            signals.append(position)
        data["signal"] = signals
        return data

    raise ValueError(f"不支持的策略类型：{strategy}")


def run_backtest(
    price_data: pd.DataFrame,
    strategy: str,
    initial_capital: float = INITIAL_CAPITAL,
    fee_rate: float = 0.0,
    short_window: int = 20,
    long_window: int = 60,
    breakout_window: int = 55,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    signals = generate_signals(
        price_data,
        strategy,
        short_window=short_window,
        long_window=long_window,
        breakout_window=breakout_window,
    )
    data = signals.copy()
    data["asset_return"] = data["close"].pct_change().fillna(0)
    data["position"] = data["signal"].shift(1).fillna(0)
    if strategy == "Buy and Hold" and len(data) > 0:
        data.loc[data.index[0], "position"] = 1

    data["trade_flag"] = data["signal"].diff().fillna(data["signal"]).abs()
    data["fee"] = data["trade_flag"] * fee_rate
    data["strategy_return"] = data["position"] * data["asset_return"] - data["fee"]
    data["strategy_nav"] = initial_capital * (1 + data["strategy_return"]).cumprod()
    data["benchmark_return"] = data["asset_return"]
    data["benchmark_nav"] = initial_capital * (1 + data["benchmark_return"]).cumprod()

    data["cash"] = np.where(data["signal"] == 1, 0.0, data["strategy_nav"])
    data["holding_value"] = np.where(data["signal"] == 1, data["strategy_nav"], 0.0)
    data["daily_return"] = data["strategy_nav"].pct_change().fillna(0)
    data["buy_signal"] = (data["signal"].diff().fillna(data["signal"]) == 1)
    data["sell_signal"] = (data["signal"].diff().fillna(data["signal"]) == -1)

    trades = _build_trades(data)
    return data, trades


def _build_trades(data: pd.DataFrame) -> pd.DataFrame:
    trades: list[dict[str, object]] = []
    entry_date = None
    entry_price = None

    for _, row in data.iterrows():
        if row["buy_signal"]:
            entry_date = row["date"]
            entry_price = row["close"]
        elif row["sell_signal"] and entry_date is not None and entry_price is not None:
            exit_price = row["close"]
            trades.append(
                {
                    "entry_date": entry_date,
                    "exit_date": row["date"],
                    "entry_price": entry_price,
                    "exit_price": exit_price,
                    "return": exit_price / entry_price - 1,
                    "holding_days": (row["date"] - entry_date).days,
                }
            )
            entry_date = None
            entry_price = None

    if entry_date is not None and entry_price is not None and not data.empty:
        last = data.iloc[-1]
        trades.append(
            {
                "entry_date": entry_date,
                "exit_date": last["date"],
                "entry_price": entry_price,
                "exit_price": last["close"],
                "return": last["close"] / entry_price - 1,
                "holding_days": (last["date"] - entry_date).days,
            }
        )

    return pd.DataFrame(
        trades,
        columns=["entry_date", "exit_date", "entry_price", "exit_price", "return", "holding_days"],
    )
