"""
hurst.py
--------
For a time series X(t), we compute the empirical variance of τ-increments for various lags τ. 
If:
    Var(X(t+τ) - X(t)) ≈ C · τ^(2H)
then:
    H ≈ 0.5 → random walk
    H < 0.5 → mean reversion
    H > 0.5 → trending / momentum
"""

import numpy as np
import pandas as pd
from scipy import stats




def estimate_hurst(series: pd.Series, lags: list = None, overlap: bool = True):
    """
    Estimate the Hurst exponent by regressing log(variance) on log(lag).
    """

    if lags is None:
        lags = [1, 2, 5, 10, 20, 40, 60]

    x = series.dropna().values
    n = len(x)

    # we keep lags that leave enough data
    min_increments = 30
    lags = [tau for tau in lags if tau < n - min_increments]

    if len(lags) < 3:
        raise ValueError(f"Not enough usable lags. Series length: {n}, ")

    variances = []
    for tau in lags:
        if overlap:
            # compute X(t+τ) - X(t) for every t
            increments = x[tau:] - x[:-tau]
        else:
            # step by τ
            increments = x[::tau][1:] - x[::tau][:-1]

        variances.append(np.var(increments, ddof=1))

    variances = np.array(variances)
    lags_arr = np.array(lags, dtype=float)

    # Log-log regression
    log_lags = np.log(lags_arr)
    log_vars = np.log(variances)

    slope, intercept, r_value, p_value, std_err = stats.linregress(log_lags, log_vars)

    H = slope / 2.0
    H_se = std_err / 2.0

    return {
        "H": H,
        "H_se": H_se,
        "slope": slope,
        "intercept": intercept,
        "r_squared": r_value ** 2,
        "lags": lags_arr,
        "log_lags": log_lags,
        "log_vars": log_vars,
        "variances": variances,
        "n_obs": n,
    }




def estimate_hurst_multiscale(series: pd.Series) -> dict:
    """
    we extend the above by estimating H at three different time scales to detect
    scale-dependent behaviour.
    """
    return {
        "fast":   estimate_hurst(series, lags=[1, 2, 3, 4, 5]),
        "medium": estimate_hurst(series, lags=[5, 10, 15, 20]),
        "slow":   estimate_hurst(series, lags=[20, 40, 60, 80, 100]),
    }


# ---------------------------------------------------------------------------
# Monte Carlo significance test
# ---------------------------------------------------------------------------

def hurst_significance(series: pd.Series, lags: list = None, n_simulations: int = 10000, seed: int = 42):
    """
    Check whether the observed H is significantly different from 0.5
    using a Monte Carlo simulation under the null hypothesis of a
    random walk.
    """
    if lags is None:
        lags = [1, 2, 5, 10, 20, 40, 60]

    # Observed H
    obs = estimate_hurst(series, lags=lags)
    H_obs = obs["H"]

    # Simulate random walks
    x = series.dropna().values
    n = len(x)
    daily_std = np.std(np.diff(x), ddof=1)

    rng = np.random.default_rng(seed)
    sim_H = np.empty(n_simulations)

    for i in range(n_simulations):
        increments = rng.normal(0, daily_std, size=n - 1)
        sim_walk = np.concatenate([[0], np.cumsum(increments)])

        sim_series = pd.Series(sim_walk)
        try:
            sim_result = estimate_hurst(sim_series, lags=lags)
            sim_H[i] = sim_result["H"]
        except ValueError:
            sim_H[i] = np.nan

    sim_H = sim_H[~np.isnan(sim_H)]

    # Empirical p-values
    p_left = np.mean(sim_H <= H_obs)   
    p_right = np.mean(sim_H >= H_obs)  
    p_two_sided = 2 * min(p_left, p_right)
    p_two_sided = min(p_two_sided, 1.0)

    return {
        "observed_H": H_obs,
        "null_H_mean": np.mean(sim_H),
        "null_H_std": np.std(sim_H),
        "p_value": p_two_sided,
        "p_value_left": p_left,
        "p_value_right": p_right,
        "null_H_dist": sim_H,
        "significant_5pct": p_two_sided < 0.05,
    }


# ---------------------------------------------------------------------------
# Half-life conversion
# ---------------------------------------------------------------------------

def hurst_to_halflife(H: float, tau_0: float = 1.0) -> float:
    """
    Convert a Hurst exponent to a mean-reversion half-life.
    Uses the relationship from eq. (100):
        H = κ·τ₀ · exp(-2κτ₀) / (1 - exp(-2κτ₀))

    We solve for κ numerically, then compute:
        half_life = ln(2) / κ

    """
    if H >= 0.5:
        return np.inf

    from scipy.optimize import brentq

    def equation(kappa):
        kt = kappa * tau_0
        e = np.exp(-2 * kt)
        return H - kt * e / (1 - e)

    try:
        # κ must be positive; search in a reasonable range
        kappa = brentq(equation, 1e-6, 50000.0)
        return np.log(2) / kappa
    except ValueError:
        return np.inf


# ---------------------------------------------------------------------------
# Convenience: run Hurst across all tenors
# ---------------------------------------------------------------------------

def hurst_table(spreads: pd.DataFrame, lags: list = None) -> pd.DataFrame:
    rows = []
    for tenor in spreads.columns:
        try:
            result = estimate_hurst(spreads[tenor], lags=lags)
            rows.append({
                "tenor": tenor,
                "H": round(result["H"], 4),
                "H_se": round(result["H_se"], 4),
                "r_squared": round(result["r_squared"], 4),
                "n_obs": result["n_obs"],
            })
        except ValueError as e:
            print(f"  Skipping {tenor}: {e}")

    return pd.DataFrame(rows).set_index("tenor")


