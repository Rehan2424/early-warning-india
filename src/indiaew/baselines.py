"""Classic one-number distress measures, used as baselines in notebook 08.

    merton_dd   Merton's distance to default, from the equity's market value and volatility and
                the face value of debt (asset value and volatility solved for, KMV-style)
    beneish_m   Beneish's M-score for earnings manipulation (8-variable version, 1999)
    altman_z2   Altman's Z''-score for emerging markets (2005, uses book equity)

They all take DataFrame columns and give NaN wherever an input is missing.
"""
import numpy as np
import pandas as pd
from scipy.optimize import fsolve
from scipy.stats import norm

RISK_FREE = 0.065  # roughly the Indian 1-year T-bill yield over 2017-2025


def _merton_one(equity: float, sigma_e: float, debt: float, r: float, horizon: float) -> tuple[float, float]:
    """Asset value and volatility that reproduce the equity's value and volatility (NaN if the solver fails)."""
    def gap(x):
        v, s = x
        d1 = (np.log(v / debt) + (r + s * s / 2) * horizon) / (s * np.sqrt(horizon))
        d2 = d1 - s * np.sqrt(horizon)
        return [v * norm.cdf(d1) - debt * np.exp(-r * horizon) * norm.cdf(d2) - equity,
                norm.cdf(d1) * s * v - sigma_e * equity]
    start = [equity + debt, sigma_e * equity / (equity + debt)]  # rough guess: assets = equity + debt
    (v, s), info, ok, _ = fsolve(gap, start, full_output=True)
    return (v, s) if ok == 1 and v > 0 and s > 0 else (np.nan, np.nan)


def merton_dd(equity: pd.Series, sigma_e: pd.Series, debt: pd.Series, r: float = RISK_FREE,
              horizon: float = 1.0) -> pd.Series:
    """Distance to default, in standard deviations of asset value. Higher is safer.

    `equity` is the market value of equity, `sigma_e` its annual volatility, `debt` the face value
    of debt due within the horizon. No debt means nothing to default on, so those get +inf.
    """
    out = pd.Series(np.nan, index=equity.index)
    known = equity.notna() & sigma_e.notna() & debt.notna() & (equity > 0) & (sigma_e > 0) & (debt >= 0)
    out[known & (debt == 0)] = np.inf
    for i in equity.index[known & (debt > 0)]:
        v, s = _merton_one(equity[i], sigma_e[i], debt[i], r, horizon)
        if np.isfinite(v):
            out[i] = (np.log(v / debt[i]) + (r - s * s / 2) * horizon) / (s * np.sqrt(horizon))
    return out


def beneish_m(cur: pd.DataFrame, prev: pd.DataFrame) -> pd.Series:
    """Beneish's 8-variable M-score from this year's and last year's figures (rows lined up).

    Needs revenue, cogs, receivables, current_assets, ppe, total_assets, depreciation, sga,
    liabilities, net_profit and cfo. Beneish's cut-off for likely manipulation is about -1.78.
    """
    def safe(a, b):  # a / b, but NaN rather than inf when b is 0
        return a / b.where(b != 0)
    dsri = safe(safe(cur["receivables"], cur["revenue"]), safe(prev["receivables"], prev["revenue"]))
    gmi = safe(safe(prev["revenue"] - prev["cogs"], prev["revenue"]), safe(cur["revenue"] - cur["cogs"], cur["revenue"]))
    aqi = safe(1 - safe(cur["current_assets"] + cur["ppe"], cur["total_assets"]),
               1 - safe(prev["current_assets"] + prev["ppe"], prev["total_assets"]))
    sgi = safe(cur["revenue"], prev["revenue"])
    depi = safe(safe(prev["depreciation"], prev["depreciation"] + prev["ppe"]),
                safe(cur["depreciation"], cur["depreciation"] + cur["ppe"]))
    sgai = safe(safe(cur["sga"], cur["revenue"]), safe(prev["sga"], prev["revenue"]))
    lvgi = safe(safe(cur["liabilities"], cur["total_assets"]), safe(prev["liabilities"], prev["total_assets"]))
    tata = safe(cur["net_profit"] - cur["cfo"], cur["total_assets"])
    return (-4.84 + 0.920 * dsri + 0.528 * gmi + 0.404 * aqi + 0.892 * sgi + 0.115 * depi
            - 0.172 * sgai + 4.679 * tata - 0.327 * lvgi)


def altman_z2(working_capital, retained, ebit, book_equity, liabilities, total_assets) -> pd.Series:
    """Altman's Z''-score (emerging-markets version, book equity). Under 1.1 is the distress zone."""
    ta = total_assets.where(total_assets > 0)
    return (3.25 + 6.56 * working_capital / ta + 3.26 * retained / ta + 6.72 * ebit / ta
            + 1.05 * book_equity / liabilities.where(liabilities > 0))
