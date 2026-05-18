"""
combinations.py
----------------
Construct steepeners, butterflies, and PCA-based combinations
from a panel of basis swap spreads across tenors.
"""

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from itertools import combinations



def _tenor_to_years(tenor: str):
    """Convert '10Y' -> 10 for sorting purposes."""
    return int(tenor.replace("Y", ""))


# ---------------------------------------------------------------------------
# Steepeners
# ---------------------------------------------------------------------------

def build_steepener(spreads: pd.DataFrame, short_tenor: str, long_tenor: str):
    """
    Compute a steepener: spread(long) - spread(short).

    """
    s = spreads[long_tenor] - spreads[short_tenor]
    s.name = f"{short_tenor}/{long_tenor}"
    return s.dropna()


def build_all_steepeners(spreads: pd.DataFrame) -> pd.DataFrame:
    """
    Build steepeners for all pairs of tenors.
    """
    tenors = sorted(spreads.columns, key=_tenor_to_years)
    result = {}

    for short, long in combinations(tenors, 2):
        name = f"{short}/{long}"
        result[name] = spreads[long] - spreads[short]

    df = pd.DataFrame(result)
    return df.dropna()


# ---------------------------------------------------------------------------
# Butterflies 
# ---------------------------------------------------------------------------

def build_fly(spreads: pd.DataFrame, short_tenor: str, mid_tenor: str, long_tenor: str):
    """
    Compute a butterfly: 0.5 * spread(short) + 0.5 * spread(long) - spread(mid).

    Positive value = concave curve at the mid tenor (wings above belly).
    Mean reversion implies curvature dislocations are temporary.

    """
    s = 0.5 * spreads[short_tenor] + 0.5 * spreads[long_tenor] - spreads[mid_tenor]
    s.name = f"{short_tenor}/{mid_tenor}/{long_tenor}"
    return s.dropna()


def build_standard_flies(spreads: pd.DataFrame):
    tenors = sorted(spreads.columns, key=_tenor_to_years)

    result = {}
    # For each mid tenor, pick symmetric and standard wings
    for i, mid in enumerate(tenors):
        mid_y = _tenor_to_years(mid)
        for j in range(i):
            short = tenors[j]
            short_y = _tenor_to_years(short)
            target_long_y = 2 * mid_y - short_y
            # Find the closest available tenor
            for long in tenors[i+1:]:
                long_y = _tenor_to_years(long)
                if long_y >= target_long_y - 2 and long_y <= target_long_y + 2:
                    name = f"{short}/{mid}/{long}"
                    if name not in result:
                        result[name] = (
                            0.5 * spreads[short]
                            + 0.5 * spreads[long]
                            - spreads[mid]
                        )
                    break

    df = pd.DataFrame(result)
    return df.dropna()


def build_all_flies(spreads: pd.DataFrame):
    """
    Build flies for all triples of tenors. 
    """
    tenors = sorted(spreads.columns, key=_tenor_to_years)
    result = {}

    for short, mid, long in combinations(tenors, 3):
        name = f"{short}/{mid}/{long}"
        result[name] = 0.5 * spreads[short] + 0.5 * spreads[long] - spreads[mid]

    df = pd.DataFrame(result)
    return df.dropna()


# ---------------------------------------------------------------------------
# PCA
# ---------------------------------------------------------------------------

def run_pca(spreads: pd.DataFrame, n_components: int = 5, on_changes: bool = True):
    """
    Run PCA on the basis spread panel.
    """
    clean = spreads.dropna()
    tenors = list(clean.columns)

    if on_changes:
        data = clean.diff().dropna()
    else:
        data = clean

    pca = PCA(n_components=n_components)
    scores = pca.fit_transform(data.values)

    loadings = pd.DataFrame(pca.components_, columns=tenors, index=[f"PC{i+1}" for i in range(n_components)])


    scores_changes = pd.DataFrame(scores, index=data.index, columns=[f"PC{i+1}" for i in range(n_components)])

    levels_centered = clean - clean.mean()
    scores_levels = pd.DataFrame(levels_centered.values @ pca.components_.T, index=clean.index, columns=[f"PC{i+1}" for i in range(n_components)])

    return {
        "pca": pca,
        "loadings": loadings,
        "explained_var": pca.explained_variance_ratio_,
        "scores_changes": scores_changes,
        "scores_levels": scores_levels,
        "tenors": tenors,
        "input_data": data,
    }




def scan_hurst(combinations_df: pd.DataFrame, lags: list = None, top_n: int = 20):
    """
    Run Hurst estimation on every column of a DataFrame and return
    the results sorted by H (most mean-reverting first).
    """
    # Import here to avoid circular dependency
    from src.hurst import estimate_hurst

    rows = []
    for col in combinations_df.columns:
        try:
            res = estimate_hurst(combinations_df[col], lags=lags)
            rows.append({
                "name": col,
                "H": round(res["H"], 4),
                "H_se": round(res["H_se"], 4),
                "r_squared": round(res["r_squared"], 4),
                "n_obs": res["n_obs"],
            })
        except (ValueError, Exception):
            pass

    df = pd.DataFrame(rows).sort_values("H").reset_index(drop=True)

    if top_n and len(df) > top_n:
        df = df.head(top_n)

    return df

