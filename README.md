# Mean Reversion in EUR Basis Swap Spreads

Statistical analysis and trading strategy on EUR single-currency basis swap spreads, using Hurst exponent estimation, PCA, and a z-score mean reversion strategy.

Course project for **MATH70121 — Topics in Derivative Pricing**, Imperial College London (MSc Mathematics & Finance, April 2026).
Authors: **Adan Fhima**, **Orkhan Ashrafov**.

## Summary

We test three EUR curve pairs (**6M vs ESTR**, **3M vs ESTR**, **6M vs 3M**) across 17 tenors (2Y–50Y) on Bloomberg daily data, 2023–2026.

- **Every spread mean-reverts**: Hurst H ∈ [0.03, 0.38], Monte Carlo *p* < 0.05 in all 51 cases.
- Signal is strongest at **short maturities (2Y–6Y)** and **fast time scales (1–5 days)**.
- A z-score strategy calibrated to estimated half-lives is **profitable in 13 of 18 OOS configurations**.
- Best result: **EUR 3M vs ESTR steepeners, 60-day lookback — OOS Sharpe 2.17**.

## Methodology

1. **Spread construction** — par-rate differences across aligned dates and common tenors.
2. **Hurst exponent** via variance scaling: *Var(Δ_τ X) ≈ C · τ^(2H)*. H < 0.5 ⇒ mean reversion.
3. **Multi-scale + Monte Carlo** significance testing; half-life estimation via OU and AR(1).
4. **PCA** on the 17-tenor panel — drives strategy design (outrights ↔ level, steepeners ↔ slope).
5. **Z-score strategy** with lookback = 2–4× half-life, entry at z = ±2, exit at z = 0. Costs: 0.25 bp outrights / 0.50 bp steepeners.


## Repository structure

```
data/         # Bloomberg par swap rates (not redistributed — licensing)
notebooks/    # Analysis, figures, backtests
src/          # Reusable modules: spreads, Hurst, PCA, backtest
outputs/      # Generated figures and tables
report.pdf    # Full write-up
```

## Tech stack

Python · `numpy` · `pandas` · `scipy` · `statsmodels` · `scikit-learn` · `matplotlib`

## Run

```bash
pip install -r requirements.txt
jupyter notebook notebooks/
```

## Reference

V. V. Piterbarg, *Lecture Notes on Topics in Derivatives Pricing*, MATH70121, Imperial College London, 2026.

---

**Authors**: [Adan Fhima](https://github.com/Adan-Fhima), Orkhan Ashrafov — MSc Mathematics & Finance, Imperial College London.
