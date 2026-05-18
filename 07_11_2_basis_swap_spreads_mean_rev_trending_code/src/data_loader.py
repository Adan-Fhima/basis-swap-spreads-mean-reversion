"""
data_loader.py
--------------
in this file, we load Bloomberg EUR swap rate data and compute basis swap spreads.
"""

import pandas as pd
import numpy as np
import re

def _parse_mixed_dates(values):
    """
    Handle mixed date formats from Bloomberg Excel files.
    - Text dates in European format (day/month/year): "30/1/2023"
    - Excel serial numbers: 45735
    - Already-converted datetime objects
    """
    result = []
    for val in values:
        if pd.isna(val):
            result.append(pd.NaT)
        elif isinstance(val, (int, float)) and 30000 < val < 60000:
            # Excel serial number
            result.append(pd.Timestamp('1899-12-30') + pd.Timedelta(days=int(val)))
        elif isinstance(val, str):
            # Text date in European format (day/month/year)
            try:
                result.append(pd.to_datetime(val, dayfirst=True))
            except:
                result.append(pd.NaT)
        else:
            # Already a datetime object
            try:
                result.append(pd.Timestamp(val))
            except:
                result.append(pd.NaT)
    return result

def _parse_tenor_from_ticker(ticker: str):
    """
    Extract a tenor string like '10Y' from a Bloomberg ticker.

    from the sheets here are some patterns examples
    ESTR swaps:   EESWE{n} Curncy   -> {n}Y     (e.g. EESWE10 -> 10Y)
    EUR 6M swaps: EUSA{n} Curncy    -> {n}Y     (e.g. EUSA10  -> 10Y)
    EUR 3M swaps: EUSW{n}V3 Curncy  -> {n}Y     (e.g. EUSW10V3 -> 10Y)

    ESTR weeks:   EESWE{n}Z         -> {n}W
    ESTR months:  EESWEA..EESWEK    -> 1M..11M
    ESTR 18M:     EESWE1F           -> 18M

    """
    clean = ticker.replace(" Curncy", "").replace(" Index", "").strip()

    # Yearly swap tenors 

    m = re.fullmatch(r"EESWE(\d+)", clean)
    if m:
        return f"{m.group(1)}Y"

    m = re.fullmatch(r"EUSA(\d+)", clean)
    if m:
        return f"{m.group(1)}Y"

    m = re.fullmatch(r"EUSW(\d+)V3", clean)
    if m:
        return f"{m.group(1)}Y"

    # Sub-year ESTR tenors 

    m = re.fullmatch(r"EESWE(\d+)Z", clean)
    if m:
        return f"{m.group(1)}W"

    m = re.fullmatch(r"EESWE([A-K])", clean)
    if m:
        month_num = ord(m.group(1)) - ord("A") + 1
        return f"{month_num}M"

    # 18 months
    if clean == "EESWE1F":
        return "18M"

    # Everything else (FRAs, fixings, futures) we remove
    return None



def _tenor_sort_key(tenor: str):
    """Sort tenors in order: weeks, months, years; numerically within each."""
    unit = tenor[-1]
    num = int(tenor[:-1])
    unit_order = {"W": 0, "M": 1, "Y": 2}
    return (unit_order.get(unit, 9), num)




def load_curve(filepath: str, sheet_name: str):

    raw = pd.read_excel(filepath, sheet_name=sheet_name, header=None)
    header_row = raw.iloc[0]

    ticker_info = {}
    for col_idx, val in enumerate(header_row):
        if isinstance(val, str) and ("Curncy" in val or "Index" in val):
            ticker_info[col_idx] = {"ticker": val.strip(), "date_col": col_idx - 1,}

    # Extract each instrument into a Series keyed by tenor
    series_dict = {}
    skipped = []

    for val_col, info in ticker_info.items():
        ticker = info["ticker"]
        date_col = info["date_col"]

        tenor = _parse_tenor_from_ticker(ticker)
        if tenor is None:
            skipped.append(ticker)
            continue

        dates = raw.iloc[1:, date_col].copy()
        values = raw.iloc[1:, val_col].copy()

        temp = pd.DataFrame({"date": dates, "value": values})
        temp = temp.dropna(subset=["date", "value"])


        temp["date"] = _parse_mixed_dates(temp["date"].values)
        temp = temp.dropna(subset=["date"])

        temp["value"] = pd.to_numeric(temp["value"], errors="coerce")
        temp = temp.dropna(subset=["value"])

        temp = temp.set_index("date")["value"]
        temp.name = tenor
        series_dict[tenor] = temp

    if skipped:
        print(f"  [{sheet_name}] Skipped {len(skipped)} non-swap tickers "
              f"(FRAs/fixings/futures)")

    # Combine into a single DataFrame
    df = pd.DataFrame(series_dict)
    df.index.name = "date"
    df = df.sort_index()

    # Sort by tenor
    df = df[sorted(df.columns, key=_tenor_sort_key)]

    print(f"  [{sheet_name}] Loaded {df.shape[0]} dates x {df.shape[1]} tenors")
    print(f"  Tenors: {list(df.columns)}")
    print(f"  Range:  {df.index[0].date()} -> {df.index[-1].date()}")

    return df



def compute_basis_spread(curve_a: pd.DataFrame, curve_b: pd.DataFrame, tenor_filter: str = "Y",):
    """
    Compute basis swap spreads:  curve_a - curve_b.
    it should return spread in basis points
    """
    common = sorted(set(curve_a.columns) & set(curve_b.columns), key=_tenor_sort_key,)

    if tenor_filter:
        common = [t for t in common if t.endswith(tenor_filter)]

    if not common:
        raise ValueError("No common tenors found between the two curves.")

    # Inner join on dates
    common_dates = curve_a.index.intersection(curve_b.index)

    a = curve_a.loc[common_dates, common]
    b = curve_b.loc[common_dates, common]

    # Subtract; convert from percent to basis points
    spread = (a - b) * 100

    print(f"  Common tenors ({len(common)}): {common}")
    print(f"  Dates — A: {len(curve_a)}, B: {len(curve_b)}, "
          f"common: {len(common_dates)}, "
          f"dropped: {len(curve_a) + len(curve_b) - 2 * len(common_dates)}")
    print(f"  Range: {common_dates.min().date()} -> {common_dates.max().date()}")

    return spread




def load_all_spreads(filepath: str):
    """
    Load all three EUR curves and compute the three basis spread pairs.
    """

    print("=== Loading curves ===\n")
    estr  = load_curve(filepath, "eur estr results")
    print()
    eur3m = load_curve(filepath, "eur 3m results")
    print()
    eur6m = load_curve(filepath, "eur 6m results")

    print("\n=== Computing basis spreads (in bp) ===\n")

    print("EUR 6M - ESTR:")
    s_6m_estr = compute_basis_spread(eur6m, estr)
    print()

    print("EUR 3M - ESTR:")
    s_3m_estr = compute_basis_spread(eur3m, estr)
    print()

    print("EUR 6M - EUR 3M:")
    s_6m_3m = compute_basis_spread(eur6m, eur3m)

    return {
        "curves": {"estr": estr, "eur3m": eur3m, "eur6m": eur6m},
        "spreads": {
            "6m_vs_estr": s_6m_estr,
            "3m_vs_estr": s_3m_estr,
            "6m_vs_3m": s_6m_3m,
        },
    }

