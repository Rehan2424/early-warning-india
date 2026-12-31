"""The classic distress measures, checked against worked examples."""
import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from indiaew import baselines


def test_merton_matches_the_textbook_example():
    # Hull, Options, Futures and Other Derivatives: equity 3, equity volatility 80%, debt 10 due in a
    # year, risk-free 5%: assets 12.40, asset volatility 21.23%, risk-neutral default probability 12.7%
    dd = baselines.merton_dd(pd.Series([3.0]), pd.Series([0.80]), pd.Series([10.0]), r=0.05)
    assert norm.cdf(-dd.iloc[0]) == pytest.approx(0.127, abs=0.002)
    v, s = baselines._merton_one(3.0, 0.80, 10.0, 0.05, 1.0)
    assert v == pytest.approx(12.40, abs=0.01) and s == pytest.approx(0.2123, abs=0.001)


def test_merton_edge_cases():
    dd = baselines.merton_dd(pd.Series([5.0, 5.0, np.nan, 5.0]), pd.Series([0.4, 0.4, 0.4, 0.4]),
                             pd.Series([0.0, 2.0, 2.0, np.nan]))
    assert dd.iloc[0] == np.inf            # no debt: cannot default on it
    assert np.isfinite(dd.iloc[1]) and dd.iloc[1] > 2
    assert dd.iloc[2:].isna().all()        # missing inputs stay missing


def test_more_debt_means_closer_to_default():
    dd = baselines.merton_dd(pd.Series([5.0, 5.0]), pd.Series([0.5, 0.5]), pd.Series([2.0, 20.0]))
    assert dd.iloc[0] > dd.iloc[1]


YEAR = {"revenue": 100.0, "cogs": 60.0, "receivables": 20.0, "current_assets": 40.0, "ppe": 30.0,
        "total_assets": 100.0, "depreciation": 5.0, "sga": 10.0, "liabilities": 50.0, "net_profit": 8.0, "cfo": 8.0}


def test_beneish_of_an_unchanged_company():
    # every index is 1 and accruals are zero: M = -4.84 + .920 + .528 + .404 + .892 + .115 - .172 - .327
    same = pd.DataFrame([YEAR])
    assert baselines.beneish_m(same, same).iloc[0] == pytest.approx(-2.48, abs=1e-9)


def test_beneish_rises_with_receivables_and_accruals():
    cur = pd.DataFrame([dict(YEAR, receivables=40.0, net_profit=20.0, cfo=0.0)])
    m = baselines.beneish_m(cur, pd.DataFrame([YEAR])).iloc[0]
    assert m > -1.78   # receivables doubled and profit with no cash behind it


def test_beneish_needs_every_input():
    cur = pd.DataFrame([dict(YEAR, receivables=np.nan)])
    assert np.isnan(baselines.beneish_m(cur, pd.DataFrame([YEAR])).iloc[0])


def test_altman_z2():
    z = baselines.altman_z2(pd.Series([10.0]), pd.Series([20.0]), pd.Series([5.0]), pd.Series([40.0]),
                            pd.Series([60.0]), pd.Series([100.0]))
    assert z.iloc[0] == pytest.approx(3.25 + 0.656 + 0.652 + 0.336 + 0.7)
