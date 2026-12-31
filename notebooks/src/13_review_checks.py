# %% [markdown]
# # 13 · Review checks on the benchmark's headline numbers
#
# Stage 7 read the project the way a strict interviewer would, and asked three questions that notebook 08
# doesn't answer:
#
# 1. **How much of the "median warning of 9 months" comes from the measure itself?** Warning time is
#    counted from the first quarter-end flagged *inside the 12-month label window*, so it can't exceed
#    12 months, and even a random ranking gets some.
# 2. **How many false alarms come with each catch?** "Caught in the riskiest 5%" says nothing about
#    the other companies in that 5%.
# 3. **Is the best model's 61% a fair headline?** It is the best of 15 model and feature combinations,
#    all scored on the same test years.
#
# Everything here reuses saved outputs (notebook 08's ranks for the companies that collapsed, and the
# panel), so no model is refitted. The model checked is the one the dashboard shows: logistic regression
# on everything. Its caught share and median warning must match notebook 08 exactly, which is the first
# check below.

# %%
from pathlib import Path

import numpy as np
import pandas as pd

PROCESSED = Path("../data/processed")
TEST_YEARS = {"A": range(2019, 2026), "B": range(2019, 2025)}
TEST_ROWS = {"A": 69_418, "B": 38_660}  # live company-quarters in the test years (notebook 08, section 3)
TOP, DRAWS, SEED = 0.05, 2000, 2026
rng = np.random.default_rng(SEED)

panel = pd.read_parquet(PROCESSED / "panel.parquet",
                        columns=["issuer", "quarter_end", "insolvency_date", "credit_date", "y_insolvency", "y_credit"])
ranks = pd.read_parquet(PROCESSED / "collapse_ranks.parquet")
SETUPS = {"A": ("y_insolvency", "insolvency_date"), "B": ("y_credit", "credit_date")}


def window_rows(s: str) -> pd.DataFrame:
    """Each collapsed company's quarter-ends in the test years whose event came within the next 12 months."""
    y, date = SETUPS[s]
    d = ranks[ranks["setup"].eq(s)].merge(panel[["issuer", "quarter_end", y, date]], on=["issuer", "quarter_end"])
    d = d[d["quarter_end"].dt.year.isin(TEST_YEARS[s])].rename(columns={date: "event_date"})
    return d.assign(in_window=d[y].eq(1), flag=d["riskiest_pct"].le(TOP))


def warning(rows: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """Whether each collapse was caught, and the months from its first flagged quarter-end to the event."""
    events = rows.groupby("issuer")["event_date"].first()
    first = rows[rows["flag"]].groupby("issuer")["quarter_end"].min()
    return events.index.isin(first.index), (events.reindex(first.index) - first).dt.days / 30.4


# %% [markdown]
# ## 1. Warning time against a random ranking

# %%
rows = {s: window_rows(s) for s in "AB"}
summary = {}
for s, d in rows.items():
    w = d[d["in_window"]]
    caught, lead = warning(w)
    # a random ranking flags each of the same company-quarters with probability 5%
    sims = [warning(w.assign(flag=rng.random(len(w)) < TOP)) for _ in range(DRAWS)]
    rand_caught = np.array([c.mean() for c, _ in sims])
    rand_lead = np.array([lead_r.median() for _, lead_r in sims])
    first_q = w.groupby("issuer")["quarter_end"].min()
    flagged_first = w[w["flag"]].groupby("issuer")["quarter_end"].min()
    at_start = (flagged_first == first_q.reindex(flagged_first.index)).mean()
    # the quarter-end just before the window: was the company already flagged more than 12 months ahead?
    before = d[~d["in_window"] & d["quarter_end"].lt(d["event_date"])].sort_values("quarter_end")
    before = before.groupby("issuer").tail(1).set_index("issuer")["flag"].reindex(flagged_first.index).dropna()
    summary[s] = {"collapses": len(caught), "caught": caught.mean(), "median warning": lead.median(),
                  "random: caught": rand_caught.mean(), "random: median warning": np.median(rand_lead),
                  "random: warning 90% range": f"{np.quantile(rand_lead, .05):.1f}-{np.quantile(rand_lead, .95):.1f}",
                  "caught already at the window's first quarter-end": at_start,
                  "caught with a quarter-end before the window": len(before),
                  "of those, flagged there too": before.astype(bool).mean()}
summary = pd.DataFrame(summary)
print(summary.to_string())

# %% [markdown]
# The model's caught share and median warning match notebook 08 (A: 52.3%, 9.3 months; B: 44.0%, 7.9
# months), so the saved ranks are the right ones.
#
# **What it shows.** A random ranking that happens to flag a collapse gives a median warning of about
# 6 months in A (5.5 in B), not zero: most of a 12-month window lies far from the event. So the model's
# 9 months is about 3 months more than chance, not 9. And the measure is capped: 78% of the collapses
# the model caught in A were already flagged at the window's first quarter-end, and most of those that
# can be checked were flagged at the quarter-end before too, more than 12 months ahead. The real warning
# is often longer than the measure can show, and differences between feature sets have little room to
# appear. "No feature set warns earlier than prices" should be read as "none was found to", with this
# limit stated.

# %% [markdown]
# ## 2. False alarms: precision in the riskiest 5%

# %%
prec = {}
for s, d in rows.items():
    hits = int(d.loc[d["in_window"], "flag"].sum())
    flagged = round(TOP * TEST_ROWS[s])
    base = d["in_window"].sum() / TEST_ROWS[s]
    prec[s] = {"company-quarters flagged (5% of test rows)": flagged, "of them followed by the event within 12 months": hits,
               "precision": hits / flagged, "base rate": base, "lift": hits / flagged / base,
               "flagged per hit": flagged / hits}
print(pd.DataFrame(prec).to_string())

# %% [markdown]
# Of the company-quarters in the riskiest 5%, about 1 in 19 is followed by an insolvency within a year
# in A, and about 1 in 14 by a first credit event in B: 6 to 8 times the base rate, but still mostly
# false alarms. A screen built on this would need a second look at every flagged company.

# %% [markdown]
# ## 3. The best of 15 combinations
#
# Notebook 08 scored 15 model and feature combinations in set-up A (3 models × 5 feature sets) and 12 in
# B, all on the same test years. The best one in A (hazard model, prices + NSE listing: 61% caught) is
# the maximum of 15 noisy estimates, so it is likely a little high. The figures below come from notebook
# 08's main table.

# %%
caught_a = {"hazard: prices + NSE listing": 0.609, "hazard: prices + financials": 0.596, "hazard: everything": 0.576,
            "hazard: prices + filings": 0.556, "hazard: prices": 0.543, "logistic: prices + NSE listing": 0.543,
            "logistic: prices + financials": 0.536, "logistic: prices + filings": 0.523, "logistic: everything": 0.523,
            "LightGBM: prices + NSE listing": 0.517, "LightGBM: everything": 0.497, "LightGBM: prices + financials": 0.490,
            "logistic: prices": 0.483, "LightGBM: prices": 0.477, "LightGBM: prices + filings": 0.457}
caught_a = pd.Series(caught_a)
print(f"set-up A, share caught across the 15 combinations: best {caught_a.max():.1%}, median {caught_a.median():.1%}, "
      f"worst {caught_a.min():.1%}")
print("by model:", caught_a.groupby(caught_a.index.str.split(":").str[0]).median().round(3).to_dict())

# %% [markdown]
# The median combination catches 52%, and the plainest one (logistic on prices) 48%. The hazard model is
# ahead on all five feature sets (54–61%), which suggests its lead is real, but it was not a comparison
# planned in advance. Quote 61% as "the best of 15", next to the median.
