"""Point-in-time features for the company-quarter panel (notebook 07).

Every function takes a prediction date t and only looks at records dated on or before t.
tests/test_point_in_time.py checks that on synthetic data, and on the real panel once it's built.
"""
import numpy as np
import pandas as pd

# Filing types that report something that has already happened. They're a symptom of the collapse,
# not a warning of it, so they stay in the event data but never become features.
SYMPTOMS = {
    "fraud_or_arrest": "NSE's 'Frauds/Default' category, often the company reporting its own default",
    "debt_settlement": "a one-time settlement or debt restructuring, which follows a default",
    "insolvency_update": "a creditor's insolvency petition or hearing, which needs a default to be filed",
}
# Pledge filings stop after 2022 (notebook 02), so a pledge count would mean different things in
# different years. "audit_unmodified" is just a routine statement, not a warning.
NOT_FEATURES = {"pledge_created", "pledge_invoked", "audit_unmodified"}

# A company counts as alive at t if, over the 12 months to t, it traded on at least half the market
# days, with a median daily turnover of at least Rs 1 lakh. Round numbers picked by looking at the
# spread over all company-quarters (they keep 60% of them). Not tuned on the collapses.
MIN_TRADE_SHARE = 0.5
MIN_TURNOVER = 100_000

SURVEILLANCE = {"BE", "BZ", "ST", "SZ", "T", "XT", "MT", "TS", "Z", "ZP"}  # trade-for-trade or non-compliant
NON_COMPLIANT = {"BZ", "SZ", "Z", "ZP"}


def window(events: pd.DataFrame, t: pd.Timestamp, months: int, time_col: str = "time") -> pd.DataFrame:
    """Rows dated in (t - months, t]."""
    when = events[time_col]
    return events[(when > t - pd.DateOffset(months=months)) & (when <= t)]


def window_counts(events: pd.DataFrame, t: pd.Timestamp, months: int, by: str,
                  time_col: str = "time") -> pd.DataFrame:
    """Number of rows per issuer and per value of `by`, in (t - months, t]."""
    return window(events, t, months, time_col).groupby(["issuer", by]).size().unstack(fill_value=0)


def latest_filed(table: pd.DataFrame, t: pd.Timestamp, filed_col: str = "filed") -> pd.DataFrame:
    """Each issuer's latest row filed on or before t. Whole rows, so figures from different periods
    never get mixed. `table` has to be sorted by period within each issuer."""
    return table[table[filed_col] <= t].groupby("issuer").tail(1).set_index("issuer")


def feature_signals(signals: pd.DataFrame) -> list[str]:
    """Filing signals allowed as features (no symptoms, nothing from NOT_FEATURES)."""
    return sorted(set(signals["signal"].unique()) - set(SYMPTOMS) - NOT_FEATURES)


def filing_features(signals: pd.DataFrame, t: pd.Timestamp, issuers, months: int = 12,
                    allowed: list[str] | None = None) -> pd.DataFrame:
    """How many of each allowed filing signal each issuer filed in the `months` to t (0 if none).

    Symptoms are left out. Quarter-ends are midnight timestamps, so a filing made later on a
    quarter's last day only counts from the next quarter, which is the safe way round.
    """
    allowed = feature_signals(signals) if allowed is None else [s for s in allowed if s not in SYMPTOMS]
    counts = window_counts(signals[signals["signal"].isin(allowed)], t, months, "signal")
    return counts.reindex(issuers, fill_value=0).reindex(columns=allowed, fill_value=0).add_suffix(f"_{months}m")


def price_features(prices: pd.DataFrame, t: pd.Timestamp, market_days: np.ndarray) -> pd.DataFrame:
    """Price and trading features at t, for every company that traded in the quarter up to t.

    `prices` has one row per company per trading day (issuer, date, close, adj_close, ret,
    turnover_all, series), sorted by issuer and date. `market_days` is every trading day.
    """
    w12 = window(prices, t, 12, "date")
    w3 = w12[w12["date"] > t - pd.DateOffset(months=3)]
    g12, g3 = w12.groupby("issuer"), w3.groupby("issuer")
    f = pd.DataFrame({"adj_close": g12["adj_close"].last(), "close": g12["close"].last(),
                      "last_trade": g12["date"].max(), "series": g12["series"].last()})
    f = f[f.index.isin(w3["issuer"].unique())]  # the panel only covers companies that traded this quarter
    upto = prices[prices["date"] <= t]
    for months in (3, 6, 12):
        ref = upto[upto["date"] <= t - pd.DateOffset(months=months)].groupby("issuer")["adj_close"].last()
        f[f"ret_{months}m"] = f["adj_close"] / ref.reindex(f.index) - 1
    logret = np.log1p(w12["ret"].astype("float64")).clip(-1, 1)  # clipped so one re-pricing doesn't dominate
    f["vol_12m"] = logret.groupby(w12["issuer"]).std()
    f["vol_3m"] = logret[w12["date"] > t - pd.DateOffset(months=3)].groupby(w12["issuer"]).std()
    f["drawdown_12m"] = f["adj_close"] / g12["adj_close"].max() - 1
    f["log_price"] = np.log(f["close"].astype("float64"))
    in_window = lambda months: ((market_days > np.datetime64(t - pd.DateOffset(months=months)))
                                & (market_days <= np.datetime64(t))).sum()
    f["trade_share_3m"] = g3.size() / in_window(3)
    f["log_turnover_3m"] = np.log1p(g3["turnover_all"].median())
    f["days_since_trade"] = (t - f["last_trade"]).dt.days
    f["surveillance_3m"] = w3["series"].isin(SURVEILLANCE).groupby(w3["issuer"]).mean()
    f["non_compliant"] = f["series"].isin(NON_COMPLIANT)
    # liveness over the whole year, to keep dead shells out of the panel
    f["trade_share_12m"] = g12.size() / in_window(12)
    f["median_turnover_12m"] = g12["turnover_all"].median()
    f["alive"] = (f["trade_share_12m"] >= MIN_TRADE_SHARE) & (f["median_turnover_12m"] >= MIN_TURNOVER)
    return f.drop(columns=["adj_close", "close", "last_trade", "series"]).assign(quarter_end=t)
