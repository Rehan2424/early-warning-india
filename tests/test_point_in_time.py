"""Leakage checks. No feature may use anything dated after its prediction date, and filings that
report something that's already happened (symptoms) are never features.

The synthetic tests check the feature code itself: features at t mustn't change if everything after
t is deleted. The data tests check the saved panel, and are skipped if it hasn't been built.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from indiaew import features

T = pd.Timestamp("2020-03-31")
PROCESSED = Path(__file__).resolve().parents[1] / "data" / "processed"


def synthetic_prices() -> tuple[pd.DataFrame, np.ndarray]:
    days = pd.bdate_range("2018-01-01", "2020-12-31")
    frames = []
    for issuer, price in [("A", 100.0), ("B", 20.0)]:
        close = pd.Series(price, index=days)
        if issuer == "A":
            close[close.index >= "2020-06-15"] = 10.0  # a crash after T
        frames.append(pd.DataFrame({"issuer": issuer, "date": days, "close": close.to_numpy(),
                                    "adj_close": close.to_numpy(), "turnover_all": 500_000.0, "series": "EQ"}))
    prices = pd.concat(frames, ignore_index=True)
    prices["ret"] = prices.groupby("issuer")["close"].pct_change().fillna(0.0)
    return prices.sort_values(["issuer", "date"]).reset_index(drop=True), np.sort(days.to_numpy())


def synthetic_signals() -> pd.DataFrame:
    rows = [("A", "2019-03-31 00:00:00", "cfo_exit"),    # exactly 12 months before T: outside the window
            ("A", "2019-04-01 09:00:00", "cfo_exit"),    # inside
            ("A", "2020-03-30 18:00:00", "auditor_resigned"),  # the day before T: inside
            ("A", "2020-03-31 18:00:00", "auditor_resigned"),  # T is midnight, so later that day is outside
            ("A", "2020-02-10 12:00:00", "fraud_or_arrest"),   # a symptom: never a feature
            ("A", "2020-02-11 12:00:00", "debt_settlement"),
            ("A", "2020-02-12 12:00:00", "insolvency_update"),
            ("B", "2020-05-05 10:00:00", "cfo_exit")]   # after T
    return pd.DataFrame(rows, columns=["issuer", "time", "signal"]).assign(time=lambda d: pd.to_datetime(d["time"]))


def test_price_features_ignore_the_future():
    prices, days = synthetic_prices()
    full = features.price_features(prices, T, days)
    cut = features.price_features(prices[prices["date"] <= T], T, days)
    pd.testing.assert_frame_equal(full, cut)
    assert full.loc["A", "drawdown_12m"] == 0.0   # the crash of June 2020 is not visible at T
    assert (full["days_since_trade"] >= 0).all()


def test_filing_counts_ignore_the_future():
    signals = synthetic_signals()
    allowed = features.feature_signals(signals)   # one fixed list of columns for every quarter-end
    full = features.filing_features(signals, T, ["A", "B"], allowed=allowed)
    cut = features.filing_features(signals[signals["time"] <= T], T, ["A", "B"], allowed=allowed)
    pd.testing.assert_frame_equal(full, cut)
    assert full.loc["A", "cfo_exit_12m"] == 1          # the window is (T - 12 months, T]
    assert full.loc["A", "auditor_resigned_12m"] == 1  # the day before T counts, the evening of T does not
    assert full.loc["B"].sum() == 0


def test_latest_filed_ignores_results_filed_later():
    results = pd.DataFrame({"issuer": ["A", "A", "A"],
                            "period_end": pd.to_datetime(["2018-03-31", "2019-03-31", "2020-03-31"]),
                            "filed": pd.to_datetime(["2018-05-20", "2019-05-28", "2020-06-30"]),
                            "revenue": [100.0, 80.0, 10.0]})
    row = features.latest_filed(results, T)
    # the year to March 2020 ended on T, but its results were filed in June: not known at T
    assert row.loc["A", "period_end"] == pd.Timestamp("2019-03-31") and row.loc["A", "revenue"] == 80.0


def test_symptoms_are_never_features():
    signals = synthetic_signals()
    used = features.feature_signals(signals)
    assert not set(used) & set(features.SYMPTOMS)
    columns = features.filing_features(signals, T, ["A"]).columns
    assert not {f"{s}_12m" for s in features.SYMPTOMS} & set(columns)


def test_alive_needs_both_trading_days_and_turnover():
    prices, days = synthetic_prices()
    thin = prices.assign(turnover_all=np.where(prices["issuer"].eq("B"), 5_000.0, 500_000.0))
    f = features.price_features(thin, T, days)
    assert f.loc["A", "alive"] and not f.loc["B", "alive"]   # B trades every day but for Rs 5,000
    rare = prices[(prices["issuer"] == "A") | (prices["date"].dt.day <= 7)]  # B trades about a week a month
    assert not features.price_features(rare, T, days).loc["B", "alive"]


# ---------------------------------------------------------------- the saved panel

panel_file = PROCESSED / "panel.parquet"
needs_data = pytest.mark.skipif(not panel_file.exists(), reason="data/processed not built")


@needs_data
def test_panel_has_no_symptom_features():
    columns = pd.read_parquet(panel_file).columns
    assert not {f"{s}_12m" for s in features.SYMPTOMS} & set(columns)


@needs_data
def test_panel_filing_counts_match_a_recount_from_the_past_only():
    panel = pd.read_parquet(panel_file)
    signals = pd.read_parquet(PROCESSED / "nse_signals.parquet")
    allowed = features.feature_signals(signals)
    for t in pd.to_datetime(["2018-12-31", "2021-06-30", "2024-03-31"]):
        rows = panel[(panel["quarter_end"] == t) & panel["nse_covered"]].set_index("issuer")
        recount = features.filing_features(signals[signals["time"] <= t], t, rows.index, allowed=allowed)
        pd.testing.assert_frame_equal(rows[recount.columns].astype(int), recount.astype(int), check_names=False)


@needs_data
def test_panel_uses_only_results_filed_before_the_quarter_end():
    panel = pd.read_parquet(panel_file, columns=["months_since_results", "days_since_trade"])
    assert (panel["months_since_results"].dropna() >= 0).all()
    assert (panel["days_since_trade"] >= 0).all()
