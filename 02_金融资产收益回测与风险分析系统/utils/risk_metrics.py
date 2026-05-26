from __future__ import annotations

import math

import numpy as np
import pandas as pd


TRADING_DAYS = 252


def calculate_drawdown(nav: pd.Series) -> pd.Series:
    running_max = nav.cummax()
    return nav / running_max - 1


def calculate_metrics(
    backtest_df: pd.DataFrame,
    trades: pd.DataFrame,
    initial_capital: float = 100000.0,
) -> dict[str, float]:
    if backtest_df.empty:
        return _empty_metrics()

    nav = backtest_df["strategy_nav"]
    daily_returns = backtest_df["daily_return"].fillna(0)
    total_return = nav.iloc[-1] / initial_capital - 1
    day_count = max(len(backtest_df), 1)
    annual_return = (1 + total_return) ** (TRADING_DAYS / day_count) - 1
    annual_volatility = daily_returns.std(ddof=0) * math.sqrt(TRADING_DAYS)
    sharpe = annual_return / annual_volatility if annual_volatility != 0 else 0
    drawdown = calculate_drawdown(nav)
    max_drawdown = drawdown.min()
    max_daily_loss = daily_returns.min()

    if trades.empty:
        win_rate = 0.0
        profit_loss_ratio = 0.0
        trade_count = 0
    else:
        wins = trades.loc[trades["return"] > 0, "return"]
        losses = trades.loc[trades["return"] < 0, "return"]
        win_rate = len(wins) / len(trades)
        avg_win = wins.mean() if len(wins) else 0
        avg_loss = abs(losses.mean()) if len(losses) else 0
        profit_loss_ratio = avg_win / avg_loss if avg_loss != 0 else (np.inf if avg_win > 0 else 0)
        trade_count = len(trades)

    return {
        "total_return": float(total_return),
        "annual_return": float(annual_return),
        "annual_volatility": float(annual_volatility),
        "max_drawdown": float(max_drawdown),
        "sharpe": float(sharpe),
        "win_rate": float(win_rate),
        "profit_loss_ratio": float(profit_loss_ratio),
        "trade_count": int(trade_count),
        "max_daily_loss": float(max_daily_loss),
    }


def monthly_returns(backtest_df: pd.DataFrame) -> pd.DataFrame:
    data = backtest_df.copy()
    data["month"] = data["date"].dt.to_period("M")
    monthly = data.groupby("month")["strategy_nav"].last().pct_change().fillna(
        data.groupby("month")["strategy_nav"].last().iloc[0] / data["strategy_nav"].iloc[0] - 1
    )
    result = monthly.reset_index(name="monthly_return")
    result["year"] = result["month"].dt.year
    result["month_num"] = result["month"].dt.month
    return result


def format_metric(value: float, metric_type: str = "percent") -> str:
    if metric_type == "number":
        if np.isinf(value):
            return "∞"
        return f"{value:.2f}"
    if metric_type == "integer":
        return f"{int(value)}"
    return f"{value:.2%}"


def _empty_metrics() -> dict[str, float]:
    return {
        "total_return": 0.0,
        "annual_return": 0.0,
        "annual_volatility": 0.0,
        "max_drawdown": 0.0,
        "sharpe": 0.0,
        "win_rate": 0.0,
        "profit_loss_ratio": 0.0,
        "trade_count": 0,
        "max_daily_loss": 0.0,
    }
