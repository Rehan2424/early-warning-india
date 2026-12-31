# %% [markdown]
# # 08 · The benchmark: which public signals warn of a collapse, and how early
#
# At each quarter-end, rank all live listed companies by their risk of a first credit event in the next
# 12 months, and score that ranking on years the model never saw.
#
# **Protocol.** For test year *Y*, every model trains only on quarter-ends up to December *Y−2*. Their
# 12-month labels were all known by December *Y−1*, before the first test quarter. Test years are 2019
# to 2025 for set-up A (up to September 2025, the last quarter whose 12-month window has closed), and
# 2019 to 2024 for set-up B, whose financial figures stop at December 2024.
#
# **Two set-ups**, because labels and features aren't available for everyone:
#
# - **A, all listed companies.** Label: an insolvency admission (IBBI) in the next 12 months, dated
#   when it became public (notebook 07). Insolvency notices exist for every company, so the label means
#   the same thing on both exchanges.
# - **B, NSE companies.** Label: the first credit event (insolvency, payment default or D rating). Here
#   filing and financial features are available.
#
# **Cleaned labels** (notebook 07, section 5): only company-quarters where the company is alive, i.e.
# it traded on at least half the market days in the past year, with a median turnover of at least Rs 1
# lakh a day. The uncleaned results are in the appendix.
#
# **Metrics**, on the pooled test years, each with a 95% interval from 500 resamples of whole business
# groups (notebook 07's groups; other companies count on their own):
#
# - PR-AUC (average precision). Events are rare, so ROC-AUC on its own flatters every model.
# - Share of collapses caught: the company was among the riskiest 5% of its quarter at one or more
#   quarter-ends in the year before the event.
# - Median warning: months from the first such flag to the event, for the collapses that were caught.

# %%
import re
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from indiaew import features, models, style
from indiaew.evaluate import brier, calibration_table, evaluate, group_bootstrap, random_catch_rate

PROCESSED = Path("../data/processed")
FIGURES = Path("../reports/figures")
pd.set_option("display.width", 180)
pd.set_option("display.max_colwidth", 60)
style.setup()
# The earliest training years have no financial results at all (they start in 2018), which the imputer
# complains about on every fit, and some bootstrap resamples of small groups have no event. Both expected.
warnings.filterwarnings("ignore", message="Skipping features without any observed values")
warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")

panel = pd.read_parquet(PROCESSED / "panel.parquet")
signals = pd.read_parquet(PROCESSED / "nse_signals.parquet")
companies = pd.read_parquet(PROCESSED / "companies.parquet").set_index("issuer")
TEST_YEARS = {"A": range(2019, 2026), "B": range(2019, 2025)}
REPS = 500

PRICES = ["ret_3m", "ret_6m", "ret_12m", "vol_3m", "vol_12m", "drawdown_12m", "log_price", "trade_share_3m",
          "log_turnover_3m", "days_since_trade", "surveillance_3m", "non_compliant"]
# spelled out on purpose: symptoms of an event already under way are never features (notebook 07)
FILINGS = [f"{s}_12m" for s in features.feature_signals(signals)] + ["sebi_orders_24m", "sebi_fraud_24m"]
FINANCIAL = ["loss", "negative_net_worth", "interest_cover", "revenue_growth", "cfo_to_revenue", "months_since_results",
             "leverage", "current_ratio", "altman_z", "piotroski_share", "audit_qualified", "beneish_m", "merton_dd"]
# the hazard model's baseline hazard: years since the company first traded (from 2016, when the data starts)
first_trade = panel["issuer"].map(companies["first_trade"])
panel["log_age"] = np.log1p((panel["quarter_end"] - first_trade).dt.days / 365.25)
panel["listed_before_2016"] = first_trade.le("2016-01-31").astype(float)
AGE = ["log_age", "listed_before_2016"]
print(f"filing features ({len(FILINGS)}): {FILINGS}")

# %% [markdown]
# ## 1. The samples

# %%
def sample(setup: str, clean: bool = True) -> pd.DataFrame:
    label = "insolvency" if setup == "A" else "credit"
    d = panel[panel["label_complete"] & ~panel[f"after_{label}"]].copy()
    if setup == "B":  # leave out companies whose default started before it could be disclosed (notebook 07)
        d = d[d["nse_covered"] & ~d["credit_start_unknown"]]
    if clean:
        d = d[d["alive"]]
    when = d[f"{label}_date"]
    d["y"] = d[f"y_{label}"].astype(int)
    d["y_next_quarter"] = ((when > d["quarter_end"]) & (when <= d["quarter_end"] + pd.DateOffset(months=3))).astype(int)
    d["event_date"] = when
    return d


data = {s: sample(s) for s in "AB"}
for s, d in data.items():
    test = d[d["quarter_end"].dt.year.isin(TEST_YEARS[s])]
    print(f"set-up {s}: {len(d):,} live company-quarters ({len(test):,} in the test years), "
          f"{test.loc[test['y'] == 1, 'issuer'].nunique():,} collapses in the test years, base rate {test['y'].mean():.2%}")
    display(d.groupby(d["quarter_end"].dt.year)["y"].agg(rows="size", positives="sum").T)

# %% [markdown]
# ## 2. Baselines: one number each
#
# Each baseline ranks companies by a single measure, with no fitting. A company without a value (a
# financial measure before 2023, any filing measure for a BSE-only company) counts as lowest risk, so
# every baseline gets scored on the same company-quarters. The coverage column says how many have a
# value. The last columns score each baseline only where it exists, next to the price baseline (deepest
# drawdown) on exactly those rows. A measure that only exists from 2023 has to be compared with what
# prices did for the same companies and years, not over the whole sample.

# %%
BASELINES = {"lowest 12-month return": ("ret_12m", -1), "highest volatility": ("vol_12m", 1),
             "deepest drawdown": ("drawdown_12m", -1), "Merton distance to default": ("merton_dd", -1),
             "Altman Z''": ("altman_z", -1), "Beneish M": ("beneish_m", 1),
             "audit qualification filed (12 months)": ("audit_modified_12m", 1),
             "audit qualified (annual results, from 2023)": ("audit_qualified", 1),
             "going-concern doubt in filings": ("going_concern_12m", 1)}

baseline_rows, baseline_scores = {}, {}
for s, d in data.items():
    test = d[d["quarter_end"].dt.year.isin(TEST_YEARS[s])]
    scores, rows = pd.DataFrame(index=test.index), {}
    drawdown = -test["drawdown_12m"].astype(float)
    for name, (col, sign) in BASELINES.items():
        scores[name] = sign * test[col].astype(float)
        r = evaluate(test, scores[name])
        has = scores[name].notna()
        enough = test.loc[has, "y"].sum() >= 5
        own = evaluate(test[has], scores[name][has]) if enough else {}
        price = evaluate(test[has], drawdown[has]) if enough else {}
        rows[name] = {"coverage": has.mean(), "PR-AUC": r["PR-AUC"], "caught in top 5%": r["caught in top 5%"],
                      "median warning (months)": r["median warning (months)"],
                      "events where available": own.get("events"),
                      "base rate where available": test.loc[has, "y"].mean() if has.any() else None,
                      "PR-AUC where available": own.get("PR-AUC"), "drawdown's PR-AUC there": price.get("PR-AUC"),
                      "caught where available": own.get("caught in top 5%"), "drawdown caught there": price.get("caught in top 5%")}
    rows["random ranking"] = {"coverage": 1.0, "PR-AUC": test["y"].mean(), "caught in top 5%": random_catch_rate(test)}
    baseline_rows[s], baseline_scores[s] = pd.DataFrame(rows).T, scores
    print(f"\nSet-up {s}")
    display(baseline_rows[s].round(3))

# %% [markdown]
# Prices are the best single measures. The lowest 12-month return and the deepest drawdown each catch
# about 50% of collapses in set-up A and 46–48% in B (PR-AUC 0.040 to 0.060), against 14–15% for a
# random ranking. Volatility on its own is weak (13–17%).
#
# The accounting measures only exist for NSE companies, and the balance-sheet ones only from 2023, so
# over the whole sample they look poor. On the rows where they do exist, next to the drawdown on the
# same rows:
#
# - **Merton's distance to default beats the drawdown.** It catches 78% of the 27 collapses in A where
#   it can be computed (drawdown 56%) and 55% of 33 in B (drawdown 45%), with a higher PR-AUC in both.
#   It's the strongest single measure here, but on a small and recent sample.
# - **The audit-qualification flag** as filed with the exchange (every NSE company, from 2016) is 4.5
#   times as common in the year before an insolvency as at other times (notebook 09). As a ranking,
#   though, it catches only 21% of the collapses in A where it exists (the drawdown catches 55% of the
#   same ones), and 16% in B (drawdown 48%). A real signal, just present in too few cases to rank well.
#   The same flag from the annual results' XBRL (from 2023) catches 57% of 21 collapses in A (drawdown
#   52% on the same rows), with a lower PR-AUC, and does worse than the drawdown in B.
# - Altman's Z'' catches no more than the drawdown on the same rows (48% against 48% in A, 31% against
#   41% in B), though its PR-AUC there is a little higher; with 21 and 29 collapses that's not much to
#   go on. Beneish's M-score (at most 11 collapses with a value) and the going-concern doubts found in
#   filings (50 filings in all) catch almost nothing.

# %% [markdown]
# ## 3. Models
#
# - **Logistic regression** on standardised features (missing values filled with the median, plus a
#   flag for each feature that was missing), with the rare positives reweighted.
# - **LightGBM** (gradient-boosted trees) with fixed, fairly conservative settings, not tuned on the
#   test years.
# - **Discrete-time hazard model** (Shumway 2001): a logit for the event in the *next quarter*, fitted on
#   every company-quarter, with the years since the company first traded as the baseline hazard. The
#   12-month probability is 1 − (1 − h)⁴, which ranks companies the same way as the quarterly hazard.
#
# Each one on four sets of features: prices only; prices and filings; prices and financial figures;
# everything. In set-up A, filings and financial figures only exist for NSE companies. The imputer's
# missing-value flags tell the model which companies those are, which amounts to an NSE-listing flag,
# so that flag gets its own row too.

# %%
SETS = {"A": {"prices": PRICES, "prices + NSE listing": PRICES + ["nse_covered"],
              "prices + filings": PRICES + ["nse_covered"] + FILINGS,
              "prices + financials": PRICES + ["nse_covered"] + FINANCIAL,
              "everything": PRICES + ["nse_covered"] + FILINGS + FINANCIAL},
        "B": {"prices": PRICES, "prices + filings": PRICES + FILINGS, "prices + financials": PRICES + FINANCIAL,
              "everything": PRICES + FILINGS + FINANCIAL}}
MAKERS = {"logistic": (models.logistic, "y", []), "LightGBM": (models.gbm, "y", []),
          "hazard": (models.Hazard, "y_next_quarter", AGE)}

results = {}
for s, d in data.items():
    test_index = d.index[d["quarter_end"].dt.year.isin(TEST_YEARS[s])]
    out = pd.DataFrame(index=test_index)
    for set_name, feats in SETS[s].items():
        for model_name, (make, target, extra) in MAKERS.items():
            out[f"{model_name}: {set_name}"] = models.rolling_scores(d, feats + extra, make, TEST_YEARS[s], target).loc[test_index]
    results[s] = out
    print(f"set-up {s}: {out.shape[1]} models scored")

# %% [markdown]
# ## 4. Results, with 95% intervals
#
# The intervals come from resampling whole business groups (the Anil Ambani group's companies, the
# Future group, IL&FS... see notebook 07), so related collapses don't count as independent evidence.

# %%
groups = pd.read_csv(Path("../data/manual/business_groups.csv"))
names_of = companies["names"].map(lambda ns: [str(n).upper() for n in ns])


def cluster_of(issuer: str) -> str:
    for g in groups.itertuples():
        if any(re.search(g.name_pattern, n) for n in names_of.get(issuer, [])):
            return g.group
    return issuer


clusters = pd.Series({i: cluster_of(i) for i in panel["issuer"].unique()})
print(f"{(clusters != clusters.index).sum()} companies in {clusters[clusters != clusters.index].nunique()} business groups")

METRICS = ["PR-AUC", "caught in top 5%", "median warning (months)"]
tables, draws = {}, {}
for s, out in results.items():
    d = data[s].loc[out.index].reset_index(drop=True)
    scores = pd.concat([out, baseline_scores[s][list(BASELINES)]], axis=1).reset_index(drop=True)
    draws[s] = group_bootstrap(d, scores, clusters, reps=REPS)
    rows = {}
    for name in scores.columns:
        point = evaluate(d, scores[name])
        rows[name] = {"events": point["events"]}
        for m in METRICS:
            lo, hi = draws[s][name][m].quantile([0.025, 0.975])
            rows[name][m] = point[m]
            rows[name][f"{m} 95% interval"] = f"{lo:.3f} to {hi:.3f}" if m != METRICS[2] else f"{lo:.1f} to {hi:.1f}"
    tables[s] = pd.DataFrame(rows).T
    print(f"\nSet-up {s}: random ranking catches {random_catch_rate(d):.1%}")
    display(tables[s].sort_values("PR-AUC", ascending=False).round(3))

# %% [markdown]
# - **Set-up A** (151 collapses of live companies, 2019–2025): the best PR-AUC comes from the hazard
#   model on prices and NSE listing, 0.065 (0.045 to 0.097), about ten times the base rate of 0.66%. It
#   ranks 61% (51 to 68) of collapses among the riskiest 5% at least once in the year before, a median
#   of 9 months ahead. The best logistic model is the one on prices and filings, 0.060 (0.043 to 0.085)
#   and 52%. On prices alone: logistic 0.050 and 48%, hazard 0.061 and 54%.
# - **The hazard model does best in A, but only with few features.** On prices and NSE listing it beats
#   every logistic model on both PR-AUC and collapses caught, and on prices alone it's level with the
#   best of them. Adding filings or financial figures lowers its PR-AUC, clearly so with everything
#   (0.043; −0.018, −0.041 to −0.002), even though it then catches a few more collapses (56–60%).
# - **Set-up B** (141 collapses of live NSE companies, 2019–2024): every logistic model lands between
#   0.076 and 0.080 PR-AUC and catches 44–46%. Prices alone: 0.078 and 46%.
# - **LightGBM trails the logistic regression** in both set-ups (A: 0.037 to 0.044; B: 0.060 to 0.073).
#   With a few hundred events, the flexible model has more room to overfit than structure to find.
# - The median warning is about 9 months for every model in A (8.6 to 9.4) and 7 to 9 in B, with
#   overlapping intervals.
#
# ### The main comparison: what adds to prices?
#
# The difference from the prices-only model of the same kind, computed inside each resample. The models
# are scored on the same companies, so their errors move together and overlapping intervals alone would
# say little.

# %%
# In set-up A, filings and financials only exist for NSE companies, so they're also compared with
# "prices + NSE listing". Otherwise the NSE flag's own gain would get credited to them.
COMPARE = {"A": [("prices", x) for x in SETS["A"] if x != "prices"]
                + [("prices + NSE listing", x) for x in ["prices + filings", "prices + financials", "everything"]],
           "B": [("prices", x) for x in SETS["B"] if x != "prices"]}
rows = []
for s in "AB":
    for model_name in MAKERS:
        for base_set, other_set in COMPARE[s]:
            base, other = f"{model_name}: {base_set}", f"{model_name}: {other_set}"
            for m in METRICS:
                diff = draws[s][other][m] - draws[s][base][m]
                rows.append({"set-up": s, "model": model_name, "compared with": base_set, "features": other_set,
                             "metric": m, "difference": tables[s].at[other, m] - tables[s].at[base, m],
                             "95% interval": f"{diff.quantile(0.025):+.3f} to {diff.quantile(0.975):+.3f}",
                             "share of resamples higher": (diff > 0).mean()})
differences = pd.DataFrame(rows)
pd.set_option("display.max_rows", 200)
differences[differences["metric"] != "median warning (months)"].round(3)

# %% [markdown]
# And the warning time, the question this project started from: does anything warn *earlier* than
# prices? (In months; positive means earlier.)

# %%
differences[differences["metric"] == "median warning (months)"].round(2)

# %% [markdown]
# What adds to prices, in plain words:
#
# - **In set-up A, knowing whether the company is listed on NSE helps a little.** For the logistic model
#   it adds +0.007 PR-AUC (+0.003 to +0.014) and 6 more collapses caught in every 100 (−0.6 to +9.3).
#   Measured against prices *and* that flag, filings add +0.002 PR-AUC (−0.007 to +0.014) and catch 2
#   fewer in 100 (−8.6 to +6.5), so nothing. Financial figures add nothing either (−0.007). The hazard
#   model tells the same story: the NSE flag helps (+6.6 caught in 100, +0.0 to +10.5), and everything
#   else lowers its PR-AUC.
# - **In set-up B**, where every company is on NSE, filings (−0.002) and financial figures (−0.001) add
#   nothing to the logistic model. LightGBM does gain from them (+0.013 PR-AUC with everything, −0.000 to
#   +0.028), but from a weaker start: with everything it reaches 0.073, still below the logistic model
#   on prices alone (0.078).
# - **Nothing warns earlier than prices.** In A every difference in median warning is within about half a
#   month either way. In B they're within two months and none is clearly positive, and financial figures
#   actually make the logistic model's warnings about two months *later* (−1.9 months, −3.0 to 0.0).

# %% [markdown]
# ## 5. Calibration
#
# The metrics above score ranking. Whether the numbers themselves can be read as probabilities is a
# separate question. The reweighted logistic regression isn't meant to be calibrated, so this section
# uses the same model without reweighting, plus the hazard model. Collapses were more common in the
# early training years than later, so a third version shifts the logistic model's odds by how far the
# latest training year's event rate is from the whole training set's (that's known at the time, since
# the latest training year is Y−2).

# %%
def recalibrate(d: pd.DataFrame, p: pd.Series, years) -> pd.Series:
    out = p.copy()
    odds = lambda r: r / (1 - r)
    out = out.clip(1e-9, 1 - 1e-9)  # a few predictions underflow to exactly 0
    for year in years:
        train = d[d["quarter_end"] <= pd.Timestamp(year - 2, 12, 31)]
        latest = train[train["quarter_end"].dt.year == year - 2]
        shift = np.log(odds(latest["y"].mean()) / odds(train["y"].mean()))
        m = d.loc[p.index, "quarter_end"].dt.year.eq(year).to_numpy()
        out[m] = 1 / (1 + np.exp(-(np.log(odds(out[m])) + shift)))
    return out


calib = {}
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for ax, s in zip(axes, "AB"):
    d = data[s]
    test = d["quarter_end"].dt.year.isin(TEST_YEARS[s])
    feats = SETS[s]["everything"]
    p_logit = models.rolling_scores(d, feats, lambda: models.logistic(balanced=False), TEST_YEARS[s])[test]
    p_hazard = results[s]["hazard: everything"]
    p_shifted = recalibrate(d, p_logit, TEST_YEARS[s])
    y = d.loc[test, "y"]
    calib[s] = {"base rate": y.mean(), "mean predicted, logistic": p_logit.mean(), "mean predicted, shifted": p_shifted.mean(),
                "Brier, constant base rate": brier(y, pd.Series(y.mean(), index=y.index)),
                "Brier, logistic (unweighted)": brier(y, p_logit), "Brier, logistic shifted": brier(y, p_shifted),
                "Brier, hazard": brier(y, p_hazard)}
    for p, name, color in [(p_logit, "logistic, unweighted", style.SERIES[0]), (p_shifted, "logistic, shifted to the latest year", style.SERIES[2]),
                           (p_hazard, "hazard", style.SERIES[1])]:
        t = calibration_table(y, p, bins=10)
        ax.plot(t["predicted"], t["observed"], marker="o", color=color, label=name, lw=1.5)
    lim = max(ax.get_xlim()[1], ax.get_ylim()[1])
    ax.plot([0, lim], [0, lim], color=style.MUTED, ls="--", lw=1, label="perfect calibration")
    ax.set(title=f"{'A · insolvency' if s == 'A' else 'B · first credit event'}: tenths of predicted risk",
           xlabel="mean predicted probability", ylabel="observed share with an event")
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(FIGURES / "08_calibration.png")
pd.DataFrame(calib).T.round(5)

# %% [markdown]
# The probabilities come out too high. In set-up A the models predict an average risk of 1.4% where the
# test years saw 0.66%, and in B 2.3% against 1.15%. Their Brier scores are worse than just predicting
# the base rate for everyone. The cause is a change over time: in the early training years about 2% (A)
# and 3% (B) of live company-quarters were followed by an insolvency or default within a year, against
# well under 1% from 2022. Shifting the odds to the latest training year's rate helps (an average of
# 1.1% in A) but not enough to beat the constant. So the scores are good for **ranking** companies and
# shouldn't be read as probabilities.

# %% [markdown]
# ## 6. Where does it work? Size and period
#
# Size is the company's trading turnover over the past three months, split into thirds within each
# quarter (known at the time). For periods: the test years start in 2019 (the first year with two years
# of training data behind it), so the "crisis" years are 2019–2020 (IL&FS, DHFL, the NBFC squeeze,
# Covid) and the rest is 2021–2025. A collapse counts as caught if its company was in the riskiest 5% of
# *all* companies that quarter, so the parts add up to the whole.

# %%
def flagged(d: pd.DataFrame, score: pd.Series) -> pd.Series:
    s = score.fillna(score.min() - 1)
    return s.groupby(d["quarter_end"]).rank(pct=True, ascending=False) <= 0.05


def part_metrics(d: pd.DataFrame, score: pd.Series, part: pd.Series) -> pd.DataFrame:
    flag = flagged(d, score)
    rows = {}
    for name in part.dropna().unique():
        m = part.eq(name)
        pos = d[m & d["y"].eq(1)].assign(f=flag[m & d["y"].eq(1)])
        caught = pos.groupby("issuer")["f"].any()
        rows[name] = {"company-quarters": int(m.sum()), "collapses": len(caught), "base rate": d.loc[m, "y"].mean(),
                      "PR-AUC": average_precision_score(d.loc[m, "y"], score[m].fillna(score.min() - 1)) if d.loc[m, "y"].any() else np.nan,
                      "caught in top 5%": caught.mean()}
    return pd.DataFrame(rows).T


breakdowns = {}
for s in "AB":
    d = data[s].loc[results[s].index]
    within = d.groupby("quarter_end")["log_turnover_3m"].rank(pct=True)
    size = pd.cut(within, [0, 1 / 3, 2 / 3, 1], labels=["small", "middle", "large"]).astype(str)
    period = np.where(d["quarter_end"].dt.year <= 2020, "2019–2020", "2021–2025")
    for model in ["logistic: prices", "logistic: everything"]:
        breakdowns[(s, model, "size")] = part_metrics(d, results[s][model], size)
        breakdowns[(s, model, "period")] = part_metrics(d, results[s][model], pd.Series(period, index=d.index))
pd.concat(breakdowns).round(3)

# %% [markdown]
# - **Large companies are where the models fail.** Among the largest third by trading turnover, the
#   logistic models catch 21–32% of collapses in A (19 collapses) and only 4–15% in B (26), against
#   37–55% for the small and middle thirds. This is measured here, not explained.
# - **The crisis years carry the precision.** PR-AUC is 0.091 to 0.115 in 2019–2020 and 0.033 to 0.051
#   in 2021–2025, when collapses were rarer. The share caught drops less (in A, 56% against 44–51%).

# %% [markdown]
# ## 7. In one picture

# %%
show = {"A": ["logistic: prices", "logistic: prices + NSE listing", "logistic: prices + filings", "logistic: prices + financials",
              "logistic: everything", "hazard: everything", "LightGBM: everything"],
        "B": ["logistic: prices", "logistic: prices + filings", "logistic: prices + financials", "logistic: everything",
              "hazard: everything", "LightGBM: everything"]}
fig, axes = plt.subplots(1, 2, figsize=(11.5, 3.8))
for ax, s in zip(axes, "AB"):
    names = ["deepest drawdown", "Merton distance to default"] + show[s]
    caught = [tables[s].at[n, "caught in top 5%"] for n in names]
    lo = [draws[s][n]["caught in top 5%"].quantile(0.025) for n in names]
    hi = [draws[s][n]["caught in top 5%"].quantile(0.975) for n in names]
    colors = [style.OTHER if not n.startswith(tuple(MAKERS)) else style.SERIES[0] for n in names]
    yy = np.arange(len(names))
    ax.barh(yy, caught, height=0.6, color=colors, edgecolor=style.SURFACE, linewidth=1)
    ax.errorbar(caught, yy, xerr=[np.subtract(caught, lo), np.subtract(hi, caught)], fmt="none", ecolor=style.INK_2, elinewidth=1, capsize=2)
    for yi, c, h in zip(yy, caught, hi):
        ax.text(h + 0.01, yi, f"{c:.0%}", va="center", fontsize=8, color=style.INK_2)
    ax.set_yticks(yy, [n.replace(": ", " · ") for n in names], fontsize=8)
    ax.invert_yaxis()
    chance = random_catch_rate(data[s].loc[results[s].index])
    ax.axvline(chance, color=style.MUTED, ls="--", lw=1)
    ax.text(chance + 0.005, len(names) - 0.45, f"random {chance:.0%}", fontsize=7, color=style.MUTED)
    ax.set_xlim(0, 0.8)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.grid(axis="x"); ax.grid(axis="y", visible=False)
    ax.set_title("A · all live listed companies, insolvency" if s == "A" else "B · live NSE companies, first credit event", fontsize=9)
fig.suptitle("Share of collapses ranked in the riskiest 5% at least once in the year before (95% interval)", x=0.01, ha="left", fontsize=11)
fig.tight_layout()
fig.savefig(FIGURES / "08_caught_in_top5.png")

# %% [markdown]
# ## 8. What the benchmark says
#
# - **Prices carry most of the warning.** A logistic regression on market data alone ranks 48% (A) and
#   46% (B) of the collapses of live companies among the riskiest 5% at least once in the year before,
#   a median of about 9 months ahead. A random ranking catches 14–15%. A hazard model on the same data
#   does a bit better in A (54%).
# - **Filings and financial ratios add little that can be measured, and nothing that comes earlier.** No
#   set of features pushes the median warning beyond what prices give. The one clear gain in A, NSE
#   listing (+0.007 PR-AUC), is really about which companies have filings at all.
# - **Among the classic measures, Merton's distance to default is the strongest**, better than the price
#   drawdown where both exist. But it needs balance sheets, which NSE's data only has from 2023, so it
#   rests on a small, recent sample (27 collapses in A, 33 in B).
# - **Limits:** 151 and 141 collapses, so a real gain of about 0.01 PR-AUC could be missed. The models
#   are weakest for large companies and outside the 2019–2020 crisis, and their probabilities are too
#   high: fine for ranking, not as probabilities.

# %% [markdown]
# ## Appendix: the uncleaned labels
#
# The same models on every company-quarter, dead shells included (point estimates).

# %%
appendix = {}
for s in "AB":
    d = sample(s, clean=False)
    test = d["quarter_end"].dt.year.isin(TEST_YEARS[s])
    for set_name in ["prices", "everything"]:
        for model_name in ["logistic", "hazard"]:
            make, target, extra = MAKERS[model_name]
            sc = models.rolling_scores(d, SETS[s][set_name] + extra, make, TEST_YEARS[s], target)
            r = evaluate(d[test], sc[test])
            appendix[(s, f"{model_name}: {set_name}")] = {k: r[k] for k in ["events", "PR-AUC", "caught in top 5%", "median warning (months)"]}
    appendix[(s, "random ranking")] = {"events": None, "PR-AUC": d.loc[test, "y"].mean(), "caught in top 5%": random_catch_rate(d[test])}
pd.DataFrame(appendix).T.round(3)

# %% [markdown]
# Cleaning the labels didn't flatter the results. With the dead shells left in, set-up A scores about
# the same (prices alone 0.048 PR-AUC and 44% caught, against 0.050 and 48% cleaned; everything 0.054 and
# 49%, against 0.053 and 52%). Set-up B scores higher on PR-AUC (prices alone 0.092 against 0.078,
# everything 0.088 against 0.080) and about the same on collapses caught (47% and 44%), which is what
# you'd expect when easy cases are left in.

# %% [markdown]
# The rank given by the logistic model on everything is saved at each quarter-end for the case studies
# and the case explorer. It's a fixed choice, not necessarily the top scorer above. Ranks are only kept
# for companies that did enter insolvency or default, and only for the quarter-ends before it: this
# project publishes no risk score for any company that hasn't collapsed.

# %%
saved = []
for s, label in [("A", "insolvency"), ("B", "credit")]:
    d = data[s].loc[results[s].index, ["issuer", "quarter_end", "event_date"]]
    best = "logistic: everything"  # a fixed choice, so the app always shows the same model
    d["riskiest_pct"] = results[s][best].groupby(d["quarter_end"]).rank(pct=True, ascending=False)
    d = d[d["event_date"].notna() & (d["quarter_end"] < d["event_date"])]
    saved.append(d[["issuer", "quarter_end", "riskiest_pct"]].assign(setup=s, event=label))
ranks = pd.concat(saved, ignore_index=True)
ranks.to_parquet(PROCESSED / "collapse_ranks.parquet", index=False)
print(f"saved {len(ranks):,} quarter-end ranks of {ranks['issuer'].nunique():,} companies that later collapsed")
