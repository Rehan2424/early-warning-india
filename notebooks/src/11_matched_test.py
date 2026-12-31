# %% [markdown]
# # 11 · The matched test: do the auditor's-report red flags come before a credit event?
#
# Notebook 10 drew 200 matched sets. Each holds one **case** (a live NSE company whose first credit
# event, an insolvency admission, payment default or D rating, came 6 to 30 months after the year
# end of its annual report) and two **controls** (same year, same two-digit industry where known,
# nearest turnover, no credit event in the next three years). A free open model (Qwen3-14B on
# Kaggle) read each auditor's report and filled in the red flags. On 160 held-out reports
# labelled by hand it got 94.1% of the labels right (progress log, Stage 3).
#
# **The plan, fixed before any case was compared with its controls (26 Dec 2026):**
#
# - **Sample:** the 200 sets minus the 15 whose case is an insolvency admission that didn't stand
#   (withdrawn, set aside or stayed within a year; `data/manual/cirp_outcomes.csv`). A report counts
#   if its auditor's report was cut out and the model found the opinion. A set counts if its case
#   and at least one control count.
# - **Main score:** the number of red flags: a modified opinion (qualified, adverse or disclaimer)
#   plus each of the 11 flags answered "yes". "n/a" and "not found" count as no flag.
# - **Main measure:** matched concordance, i.e. how often a case has more red flags than its own
#   control (ties count half; 0.5 is a coin toss). Its 95% interval comes from 2,000 resamples of
#   whole sets. Conditional logistic regression gives the odds ratio per extra flag.
# - **Cheap baseline:** keyword search on the same text (`indiaew.matched.keyword_flags`). The LLM
#   layer is kept only if it beats this.
# - **Beyond prices and filings:** at the first quarter-end by which all of a set's reports were
#   public (and before the case's event), take the 12-month drawdown (notebook 08's best single
#   price measure) and the filed signals (an audit-qualification statement or a going-concern doubt
#   filed with NSE in the past 12 months). Conditional logit with and without the red-flag count, a
#   likelihood-ratio test, and concordance from leave-one-set-out fits.
# - **Checks:** the hand labels in place of the model's where a report is in the gold set; sets with
#   both controls only; the 15 dropped sets added back.

# %%
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from indiaew import matched, style

sys.path.insert(0, "../scripts")
import gold  # noqa: E402  (the same report text the model read)

PROCESSED, MANUAL = Path("../data/processed"), Path("../data/manual")
FIGURES = Path("../reports/figures")
REPS = 2000
pd.set_option("display.width", 160)
style.setup()

FLAGS = ["going_concern", "emphasis_of_matter", "kam_recoverability", "statutory_dues_unpaid", "default_on_loans",
         "wilful_defaulter", "short_term_for_long_term", "fraud_reported", "cash_losses", "auditor_resigned",
         "uncertainty_meeting_liabilities"]
RED = ["modified_opinion"] + FLAGS

sample = pd.read_parquet(PROCESSED / "llm_sample.parquet")
flags = pd.read_parquet(PROCESSED / "llm_flags.parquet")
panel = pd.read_parquet(PROCESSED / "panel.parquet")

# %% [markdown]
# ## 1. The sample

# %%
outcomes = pd.read_csv(MANUAL / "cirp_outcomes.csv", parse_dates=["notice_date"])
cases = sample[sample["role"].eq("case")]
hit = cases.merge(outcomes.loc[outcomes["counts"].eq("no"), ["issuer", "notice_date", "outcome"]], on="issuer")
hit = hit[(hit["event_date"] - hit["notice_date"]).abs().dt.days.le(45)].drop_duplicates("issuer")
dropped = set(hit["issuer"])
print(f"sets whose case is an admission that didn't stand: {len(dropped)}")
print(hit["outcome"].value_counts().to_string())

# %%
def build(sample: pd.DataFrame, drop: set) -> pd.DataFrame:
    """One row per usable report, with its set, its case flag and the red flags."""
    d = sample[~sample["case"].isin(drop)].merge(flags, on="report_id", how="left")
    d["usable"] = d["status"].eq("ok") & d["opinion"].notna() & d["opinion"].ne("not found")
    u = d[d["usable"]]
    sets = u.groupby("case")["role"].agg(has_case=lambda r: r.eq("case").any(), controls=lambda r: r.eq("control").sum())
    keep = sets.index[sets["has_case"] & sets["controls"].ge(1)]
    m = u[u["case"].isin(keep)].copy().reset_index(drop=True)
    m["set_id"], m["is_case"] = m["case"], m["role"].eq("case")
    m["modified_opinion"] = m["opinion"].isin(["qualified", "adverse", "disclaimer"])
    for f in FLAGS:
        m[f + "_yes"] = m[f].eq("yes")
    m["red_flags"] = m[["modified_opinion"] + [f + "_yes" for f in FLAGS]].sum(axis=1)
    return m, d


m, all_reports = build(sample, dropped)
lost = all_reports.loc[~all_reports["usable"]]
why = np.where(lost["status"].ne("ok"), "auditor's report not cut out (" + lost["status"] + ")", "model found no opinion (broken text)")
print("reports not usable:", pd.Series(why).value_counts().to_dict())
n_sets = m["set_id"].nunique()
two = m.groupby("set_id")["is_case"].size().eq(3).sum()
print(f"usable matched sets: {n_sets} ({two} with both controls); reports: {len(m)} "
      f"({m['is_case'].sum()} cases, {(~m['is_case']).sum()} controls)")

c = m[m["is_case"]]
lead_pub = (c["event_date"] - c["published"]).dt.days / 30.4
lead_fy = (c["event_date"] - c["fy_end"]).dt.days / 30.4
print(f"months from the case's report being published to its event: median {lead_pub.median():.1f} "
      f"(quartiles {lead_pub.quantile(.25):.1f}-{lead_pub.quantile(.75):.1f}); from its year end: median {lead_fy.median():.1f}")
m.groupby([m["fy_end"].dt.year, "role"]).size().unstack(fill_value=0).T

# %% [markdown]
# ## 2. Each red flag: cases against their controls
#
# Share of reports with the flag, and the conditional odds ratio (within sets). A flag that fewer
# than 3 cases or 3 controls have gets no odds ratio, since the estimate would be meaningless.

# %%
rows = {}
for f in RED:
    col = f if f == "modified_opinion" else f + "_yes"
    yes_c, yes_k = int(m.loc[m["is_case"], col].sum()), int(m.loc[~m["is_case"], col].sum())
    row = {"cases with it": yes_c, "share of cases": yes_c / m["is_case"].sum(),
           "controls with it": yes_k, "share of controls": yes_k / (~m["is_case"]).sum()}
    if yes_c >= 3 and yes_k >= 3:
        row |= matched.odds_ratios(matched.clogit(m.assign(x=m[col].astype(float)), ["x"]), ["x"]).iloc[0].to_dict()
    rows[f] = row
per_flag = pd.DataFrame(rows).T
per_flag.round(3)

# %% [markdown]
# ## 3. The main test: the number of red flags

# %%
print(pd.crosstab(m["role"], m["red_flags"].clip(upper=4).replace(4, "4+"), margins=True))
main_draws = matched.set_bootstrap(m, ["red_flags"], reps=REPS)
conc = matched.concordance(m["red_flags"], m["is_case"], m["set_id"])
lo, hi = matched.interval(main_draws["red_flags"])
per_extra = matched.odds_ratios(matched.clogit(m, ["red_flags"]), ["red_flags"]).iloc[0]
any_flag = matched.odds_ratios(matched.clogit(m.assign(any=m["red_flags"].gt(0).astype(float)), ["any"]), ["any"]).iloc[0]
print(f"\nmatched concordance of the red-flag count: {conc:.3f} (95% interval {lo:.3f}-{hi:.3f})")
print(f"odds ratio per extra red flag: {per_extra['odds ratio']:.2f} ({per_extra['low']:.2f}-{per_extra['high']:.2f}), p = {per_extra['p']:.1e}")
print(f"odds ratio for any red flag: {any_flag['odds ratio']:.2f} ({any_flag['low']:.2f}-{any_flag['high']:.2f})")
print(f"cases with at least one red flag: {m.loc[m['is_case'], 'red_flags'].gt(0).mean():.0%}; "
      f"controls: {m.loc[~m['is_case'], 'red_flags'].gt(0).mean():.0%}")

# %% [markdown]
# ## 4. Against the cheap baseline: keywords on the same text
#
# The keyword flags look for the same phrases a reader would ("material uncertainty ... going
# concern", "emphasis of matter", "defaulted", "arrears", "fraud", "cash losses", a qualified or
# adverse opinion), skipping a phrase with a "no / not / nil" before it in its sentence. First, how
# well they read the reports where the answer is known: the 160 held-out gold reports.
#
# The first run used a weaker version: it counted the standard "whether due to fraud or error"
# wording as a fraud flag (148 false alarms in 160 reports), and looked for a negation only 100
# characters back, so it missed "no ... dues ... were in arrears" across a long list of taxes. That
# version scored a concordance of 0.748 (0.697-0.796), with the model ahead by +0.048 (+0.008 to
# +0.092). Both faults were fixed after seeing that result. A fix like this can only make the
# baseline stronger and the model's lead smaller, so it is fair to make late, as long as it is
# reported.

# %%
text = {rid: gold.text_of(rid) for rid in set(m["report_id"]) | set(gold.selection())}
kw = pd.DataFrame({rid: matched.keyword_flags(t) for rid, t in text.items()}).T
final = gold.read_pass(3)
split = pd.read_csv(MANUAL / "gold" / "split.csv").set_index("report_id")["split"]
test_ids = [r for r in final.index if split.get(r) == "test"]
model = flags.set_index("report_id")
pairs = {"modified opinion": "opinion", "going concern": "going_concern", "emphasis of matter": "emphasis_of_matter",
         "default": "default_on_loans", "dues in arrears": "statutory_dues_unpaid", "fraud": "fraud_reported",
         "cash losses": "cash_losses"}
reading = {}
for k, f in pairs.items():
    g = final.loc[test_ids, f]
    known = g.ne("not found")
    truth = g.isin(["qualified", "adverse", "disclaimer"]) if f == "opinion" else g.eq("yes")
    said_llm = model.loc[test_ids, f].isin(["qualified", "adverse", "disclaimer"]) if f == "opinion" else model.loc[test_ids, f].eq("yes")
    said_kw = kw.loc[test_ids, k]
    reading[k] = {"gold yes": int(truth[known].sum()),
                  "keywords right": (said_kw == truth)[known].mean(), "keywords' false alarms": int((said_kw & ~truth)[known].sum()),
                  "keywords missed": int((~said_kw & truth)[known].sum()),
                  "model right": (said_llm == truth)[known].mean(), "model's false alarms": int((said_llm & ~truth)[known].sum()),
                  "model missed": int((~said_llm & truth)[known].sum())}
pd.DataFrame(reading).T.round(3)

# %%
m["keywords"] = m["report_id"].map(kw.sum(axis=1))
kw_conc = matched.concordance(m["keywords"], m["is_case"], m["set_id"])
both = matched.set_bootstrap(m, ["red_flags", "keywords"], reps=REPS)
gap = both["red_flags"] - both["keywords"]
print(f"keyword count: concordance {kw_conc:.3f} ({matched.interval(both['keywords'])[0]:.3f}-{matched.interval(both['keywords'])[1]:.3f})")
print(f"model's red flags minus keywords: {conc - kw_conc:+.3f} (95% interval {matched.interval(gap)[0]:+.3f} to "
      f"{matched.interval(gap)[1]:+.3f}); share of draws where the model is ahead: {(gap > 0).mean():.0%}")

# %% [markdown]
# ## 5. Beyond prices and filings
#
# For each set, the first quarter-end by which all its reports were public. Sets where that date
# isn't before the case's event are left out of this part (a warning can't come after the event).

# %%
qe = np.sort(panel["quarter_end"].unique())
public = m.groupby("set_id")["published"].max()
at = public.map(lambda t: pd.Timestamp(qe[qe >= np.datetime64(t)][0]) if (qe >= np.datetime64(t)).any() else pd.NaT)
m["at"] = m["set_id"].map(at)
event = m[m["is_case"]].set_index("set_id")["event_date"]
m["before_event"] = m["at"] < m["set_id"].map(event)
cols = ["drawdown_12m", "audit_modified_12m", "going_concern_12m"]
feat = panel.set_index(["issuer", "quarter_end"])[cols]
m[cols] = feat.reindex(pd.MultiIndex.from_arrays([m["issuer"], m["at"]])).to_numpy()
m["price_risk"] = -m["drawdown_12m"]  # a deeper fall is riskier
m["filed_flag"] = (m["audit_modified_12m"].gt(0) | m["going_concern_12m"].gt(0)).astype(float)

p = m[m["before_event"] & m["price_risk"].notna()]
ok = p.groupby("set_id")["is_case"].agg(lambda s: s.any() and (~s).any())
p = p[p["set_id"].isin(ok.index[ok])].reset_index(drop=True)
print(f"sets for this part: {p['set_id'].nunique()} of {n_sets} "
      f"(left out: {n_sets - p['set_id'].nunique()}, mostly because the reports were public only after the event "
      f"or the company had no price at that quarter-end)")
print(f"months from that quarter-end to the case's event: median {((p.loc[p['is_case'], 'event_date'] - p.loc[p['is_case'], 'at']).dt.days / 30.4).median():.1f}")
print(f"filed flag: cases {p.loc[p['is_case'], 'filed_flag'].mean():.0%}, controls {p.loc[~p['is_case'], 'filed_flag'].mean():.0%}")

base = matched.clogit(p, ["price_risk", "filed_flag"])
full = matched.clogit(p, ["price_risk", "filed_flag", "red_flags"])
lr = 2 * (full.llf - base.llf)
print(f"\nlikelihood-ratio test for adding the red flags to prices + filings: chi2 = {lr:.1f}, p = {stats.chi2.sf(lr, 1):.1e}")
print("\nprices + filings + red flags (odds ratios):")
print(matched.odds_ratios(full, ["price_risk (per unit of drawdown)", "filed_flag", "red_flags"]).round(3))

# %%
p["prices + filings"] = matched.held_out_scores(p, ["price_risk", "filed_flag"])
p["prices + filings + red flags"] = matched.held_out_scores(p, ["price_risk", "filed_flag", "red_flags"])
p["red flags (model)"], p["keywords (same text)"], p["12-month drawdown"] = p["red_flags"], p["keywords"], p["price_risk"]
p["filed flags"] = p["filed_flag"]
SCORES = ["keywords (same text)", "red flags (model)", "filed flags", "12-month drawdown", "prices + filings",
          "prices + filings + red flags"]
draws = matched.set_bootstrap(p, SCORES, reps=REPS)
summary = pd.DataFrame({s: {"concordance": matched.concordance(p[s], p["is_case"], p["set_id"]),
                            "low": matched.interval(draws[s])[0], "high": matched.interval(draws[s])[1]} for s in SCORES}).T
display(summary.round(3))
add = draws["prices + filings + red flags"] - draws["prices + filings"]
print(f"what the red flags add to prices + filings: {summary.at['prices + filings + red flags', 'concordance'] - summary.at['prices + filings', 'concordance']:+.3f} "
      f"(95% interval {matched.interval(add)[0]:+.3f} to {matched.interval(add)[1]:+.3f})")
print("The two fitted models are scored leave-one-set-out; the bootstrap resamples those fixed scores (it doesn't refit).")

# %%
fig, ax = plt.subplots(figsize=(7, 3.4))
y = np.arange(len(SCORES))[::-1]
fitted = [s.startswith("prices +") for s in SCORES]
colors = [style.SERIES[1] if f else style.SERIES[0] for f in fitted]
ax.hlines(y, summary["low"], summary["high"], color=colors, linewidth=2)
ax.scatter(summary["concordance"], y, color=colors, s=48, zorder=3, edgecolor=style.SURFACE, linewidth=2)
for yi, (s, r) in zip(y, summary.iterrows()):
    ax.annotate(f"{r['concordance']:.2f}", (r["high"], yi), xytext=(6, 0), textcoords="offset points", va="center",
                fontsize=8, color=style.INK_2)
ax.axvline(0.5, color=style.MUTED, linewidth=1, linestyle=(0, (3, 3)))
ax.annotate("coin toss", (0.5, -0.75), xytext=(4, 0), textcoords="offset points", fontsize=8, color=style.MUTED, va="center")
ax.set_ylim(-1.1, len(SCORES) - 0.4)
ax.legend(handles=[plt.Line2D([], [], color=style.SERIES[0], marker="o", label="one signal, no fitting"),
                   plt.Line2D([], [], color=style.SERIES[1], marker="o", label="fitted, scored leave-one-set-out")],
          loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
ax.set_yticks(y, SCORES)
ax.set_xlim(0.4, 1.0)
ax.grid(axis="y", visible=False)
ax.grid(axis="x", visible=True)
ax.set_xlabel("how often the case scores above its own control (matched concordance, 95% interval)")
ax.set_title(f"Red flags in the auditor's report, {p['set_id'].nunique()} matched sets")
fig.savefig(FIGURES / "11_matched_test.png")
plt.show()

# %% [markdown]
# ## 6. Checks

# %%
checks = {}
# a) the hand labels where a report is in the gold set (the model's elsewhere)
g = m.copy()
in_gold = g["report_id"].isin(final.index)
for f in FLAGS:
    g.loc[in_gold, f + "_yes"] = g.loc[in_gold, "report_id"].map(final[f]).eq("yes").to_numpy()
g.loc[in_gold, "modified_opinion"] = g.loc[in_gold, "report_id"].map(final["opinion"]).isin(["qualified", "adverse", "disclaimer"]).to_numpy()
g["red_flags"] = g[["modified_opinion"] + [f + "_yes" for f in FLAGS]].sum(axis=1)
checks["hand labels where known"] = (g, f"{in_gold.sum()} of {len(g)} reports")
# b) sets with both controls
full_sets = m.groupby("set_id")["is_case"].transform("size").eq(3)
checks["sets with both controls"] = (m[full_sets].reset_index(drop=True), f"{m.loc[full_sets, 'set_id'].nunique()} sets")
# c) the 15 dropped sets added back
back, _ = build(sample, set())
checks["the 15 dropped sets added back"] = (back, f"{back['set_id'].nunique()} sets")
# d) added after seeing the results: without the loan-default flag. A default the auditor reports
# has already happened, so it may be the first public sign of the event rather than a warning of it.
nd = m.assign(red_flags=m["red_flags"] - m["default_on_loans_yes"])
checks["without the loan-default flag (added after seeing the results)"] = (nd, f"{n_sets} sets")
rows = {"main result": {"concordance": conc, "low": lo, "high": hi, "what": f"{n_sets} sets"}}
for name, (frame, what) in checks.items():
    dr = matched.set_bootstrap(frame, ["red_flags"], reps=REPS)
    rows[name] = {"concordance": matched.concordance(frame["red_flags"], frame["is_case"], frame["set_id"]),
                  "low": matched.interval(dr["red_flags"])[0], "high": matched.interval(dr["red_flags"])[1], "what": what}
pd.DataFrame(rows).T

# %%
# by period: key audit matters exist only from the year to March 2019
for name, part in {"years before March 2019 (no key audit matters)": m[m["fy_end"] < "2019-03-31"],
                   "years to March 2019 or later": m[m["fy_end"] >= "2019-03-31"]}.items():
    dr = matched.set_bootstrap(part.reset_index(drop=True), ["red_flags"], reps=REPS)
    print(f"{name}: {part['set_id'].nunique()} sets, concordance {matched.concordance(part['red_flags'], part['is_case'], part['set_id']):.3f} "
          f"({matched.interval(dr['red_flags'])[0]:.3f}-{matched.interval(dr['red_flags'])[1]:.3f})")

# %%
# the same "without the loan-default flag" check against prices and filings
p["red_flags_nd"] = p["red_flags"] - p["default_on_loans_yes"]
nd_fit = matched.clogit(p, ["price_risk", "filed_flag", "red_flags_nd"])
lr_nd = 2 * (nd_fit.llf - base.llf)
p["prices + filings + red flags, no default flag"] = matched.held_out_scores(p, ["price_risk", "filed_flag", "red_flags_nd"])
dr = matched.set_bootstrap(p, ["prices + filings", "prices + filings + red flags, no default flag"], reps=REPS)
gain = dr["prices + filings + red flags, no default flag"] - dr["prices + filings"]
print(f"without the default flag: likelihood-ratio chi2 = {lr_nd:.1f}, p = {stats.chi2.sf(lr_nd, 1):.1e}; "
      f"concordance {matched.concordance(p['prices + filings + red flags, no default flag'], p['is_case'], p['set_id']):.3f}, "
      f"gain over prices + filings {gain.mean():+.3f} ({matched.interval(gain)[0]:+.3f} to {matched.interval(gain)[1]:+.3f})")

# %% [markdown]
# ## 7. What it means
#
# The verdict is written in the progress log, from the numbers above (Stage 3). In short: the
# red flags read by the model separate a case from its own matched controls well (most of a case's
# warning comes 8 months after the report is out), they add clearly to the price drawdown and the
# filed signals at the same date, and they beat keyword search on the same text, by a little.
# Two limits: concordance in a 1-to-2 matched sample says nothing about precision at the real base
# rate (about 1 company in 100 a year), and the sample covers only NSE companies with an annual
# report on NSE's site.
