"""
strategy.py
-----------
Z-score mean reversion strategy and backtesting engine
for basis swap spreads.

The logic follows Piterbarg §11.62.1: compute a rolling z-score,
enter when the spread deviates beyond a threshold, exit when it
reverts to normal.
"""

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Z-score signal generation
# ---------------------------------------------------------------------------

def compute_zscore(series: pd.Series, lookback: int = 60):
    """
    Compute the rolling z-score of a time series.
    """
    roll_mean = series.rolling(lookback, min_periods=lookback).mean()
    roll_std = series.rolling(lookback, min_periods=lookback).std()

    z = (series - roll_mean) / roll_std
    z.name = "zscore"
    return z




def generate_positions(zscore: pd.Series, entry_threshold: float = 2.0, exit_threshold: float = 0.0):
    """
    Generate trading positions from a z-score signal.
    - Enter SHORT (position = -1) when z > +entry_threshold
    - Enter LONG  (position = +1) when z < -entry_threshold
    - EXIT (position = 0) when z crosses exit_threshold toward zero

    """
    position = pd.Series(0.0, index=zscore.index)

    current_pos = 0.0
    for i in range(len(zscore)):
        z = zscore.iloc[i]

        if np.isnan(z):
            position.iloc[i] = 0.0
            continue

        if current_pos == 0:
            # Not in a trade -> check for entry
            if z > entry_threshold:
                current_pos = -1.0  # spread too high, sell
            elif z < -entry_threshold:
                current_pos = 1.0   # spread too low, buy
        elif current_pos == -1:
            # Short —> check for exit
            if z <= exit_threshold:
                current_pos = 0.0
        elif current_pos == 1:
            # Long —> check for exit
            if z >= -exit_threshold:
                current_pos = 0.0

        position.iloc[i] = current_pos

    position.name = "position"
    return position




def compute_pnl(spread: pd.Series, position: pd.Series, transaction_cost_bp: float = 0.0):
    """
    Compute daily PnL from positions and spread changes.
    PnL_t = position_t * (spread_{t+1} - spread_t) - cost
    Transaction costs are charged on each position change.
    """

    df = pd.DataFrame({
        "spread": spread,
        "position": position,
    })

    df["spread_change"] = df["spread"].diff()

    # Gross PnL: position * next day's change
    df["gross_pnl"] = df["position"].shift(1) * df["spread_change"]

    df["pos_change"] = df["position"].diff().abs()
    df["cost"] = df["pos_change"] * transaction_cost_bp

    df["net_pnl"] = df["gross_pnl"] - df["cost"]
    df = df.fillna(0)                                
    df["cumulative_pnl"] = df["net_pnl"].cumsum()

    return df


# ---------------------------------------------------------------------------
# Performance metrics
# ---------------------------------------------------------------------------

def compute_metrics(pnl_df: pd.DataFrame):
    """
    Compute standard performance metrics from a PnL DataFrame.
    """

    daily_pnl = pnl_df["net_pnl"]
    positions = pnl_df["position"]

    # Annualisation factor
    ann = np.sqrt(252)

    total_pnl = daily_pnl.sum()
    mean_daily = daily_pnl.mean()
    std_daily = daily_pnl.std()
    sharpe = (mean_daily / std_daily * ann) if std_daily > 0 else 0.0

    # Drawdown
    cum = pnl_df["cumulative_pnl"]
    running_max = cum.cummax()
    drawdown = cum - running_max
    max_drawdown = drawdown.min()

    pos_changes = positions.diff().fillna(0)
    entries = (pos_changes != 0) & (positions != 0)
    exits = (pos_changes != 0) & (positions == 0)

    n_trades = exits.sum()

    # Win rate from daily PnL on active days
    active_pnl = daily_pnl[positions.shift(1) != 0]
    if len(active_pnl) > 0:
        win_rate = (active_pnl > 0).mean()
        avg_win = active_pnl[active_pnl > 0].mean() if (active_pnl > 0).any() else 0
        avg_loss = active_pnl[active_pnl < 0].mean() if (active_pnl < 0).any() else 0
    else:
        win_rate = 0
        avg_win = 0
        avg_loss = 0

    # Time in market
    pct_invested = (positions != 0).mean()

    # Total transaction costs
    total_costs = pnl_df["cost"].sum()

    return {
        "total_pnl_bp": round(total_pnl, 2),
        "annualised_return_bp": round(mean_daily * 252, 2),
        "annualised_vol_bp": round(std_daily * ann, 2),
        "sharpe_ratio": round(sharpe, 3),
        "max_drawdown_bp": round(max_drawdown, 2),
        "n_trades": int(n_trades),
        "win_rate": round(win_rate, 4),
        "avg_win_bp": round(avg_win, 4),
        "avg_loss_bp": round(avg_loss, 4),
        "pct_time_invested": round(pct_invested, 4),
        "total_costs_bp": round(total_costs, 2),
    }


# ---------------------------------------------------------------------------
# Full backtest runner
# ---------------------------------------------------------------------------

def run_backtest(spread: pd.Series, lookback: int = 60, entry_threshold: float = 2.0, exit_threshold: float = 0.0, transaction_cost_bp: float = 0.0):
    """
    Run a complete z-score mean reversion backtest.
    """

    z = compute_zscore(spread, lookback)
    pos = generate_positions(z, entry_threshold, exit_threshold)
    pnl = compute_pnl(spread, pos, transaction_cost_bp)
    metrics = compute_metrics(pnl)

    return {
        "zscore": z,
        "position": pos,
        "pnl_df": pnl,
        "metrics": metrics,
        "params": {
            "lookback": lookback,
            "entry_threshold": entry_threshold,
            "exit_threshold": exit_threshold,
            "transaction_cost_bp": transaction_cost_bp,
        },
    }


# ---------------------------------------------------------------------------
# In-sample / out-of-sample split
# ---------------------------------------------------------------------------

def run_backtest_split(spread: pd.Series, train_frac: float = 0.7, **kwargs):
    """
    Run backtest with in-sample / out-of-sample split.
    """

    n = len(spread)
    split = int(n * train_frac)

    # In-sample: first 70%
    is_result = run_backtest(spread.iloc[:split], **kwargs)

    # Out-of-sample: full series, but metrics only on the last 30%
    # We run on full series so the rolling z-score has history
    full_result = run_backtest(spread, **kwargs)

    oos_pnl = full_result["pnl_df"].iloc[split:].copy()
    oos_pnl["cumulative_pnl"] = oos_pnl["net_pnl"].cumsum()
    oos_metrics = compute_metrics(oos_pnl)

    return {
        "in_sample": is_result,
        "out_of_sample": {
            "pnl_df": oos_pnl,
            "metrics": oos_metrics,
            "params": full_result["params"],
        },
        "split_date": spread.index[split],
        "full": full_result,
    }

