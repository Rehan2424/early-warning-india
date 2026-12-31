"""How a risk ranking gets scored (notebook 08).

The input is one row per company per quarter-end, with a label y (1 if the company's event comes
within the next 12 months), the event_date and a risk score. At each quarter-end companies are
ranked by score. An event is "caught" if its company was in the riskiest 5% (by default) at any
quarter-end in the year before it.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score


def evaluate(d: pd.DataFrame, score: pd.Series, top: float = 0.05, roc: bool = True) -> dict:
    """PR-AUC, ROC-AUC, share of events caught in the riskiest `top`, and median warning time.

    `d` needs issuer, quarter_end, event_date and y. A missing score counts as the lowest risk, so
    every model gets judged on the same rows. Warning time is the months from the first quarter-end
    where the company was flagged to the event. roc=False skips ROC-AUC (the bootstrap doesn't need it).
    """
    score = score.fillna(score.min() - 1)
    y = d["y"]
    flagged = score.groupby(d["quarter_end"]).rank(pct=True, ascending=False) <= top
    pos = d.loc[y == 1, ["issuer", "quarter_end", "event_date"]].assign(flag=flagged[y == 1])
    events = pos.groupby("issuer").agg(event_date=("event_date", "first"), caught=("flag", "any"))
    first_flag = pos[pos["flag"]].groupby("issuer")["quarter_end"].min()
    lead = (events["event_date"] - first_flag.reindex(events.index)).dt.days / 30.4  # 30.4 days ~ a month
    return {"PR-AUC": average_precision_score(y, score),
            "ROC-AUC": roc_auc_score(y, score) if roc and y.nunique() > 1 else np.nan,
            f"caught in top {top:.0%}": events["caught"].mean(),
            "median warning (months)": lead.median(),
            "events": len(events)}


def group_bootstrap(d: pd.DataFrame, scores: pd.DataFrame, clusters: pd.Series, reps: int = 500,
                    seed: int = 2026, top: float = 0.05) -> dict[str, pd.DataFrame]:
    """Run `evaluate` on `reps` resamples of whole clusters (business groups, or single companies).

    Every model gets the same resamples, so the differences between models can be read off too.
    `d` and `scores` share a plain 0..n-1 index, and `clusters` maps each issuer to its cluster.
    """
    rng = np.random.default_rng(seed)
    rows_of = d.groupby(d["issuer"].map(clusters).fillna(d["issuer"])).indices
    keys = list(rows_of)
    draws = {name: [] for name in scores.columns}
    for _ in range(reps):
        pick = rng.choice(len(keys), size=len(keys), replace=True)
        idx = np.concatenate([rows_of[keys[k]] for k in pick])
        copy = np.repeat(np.arange(len(pick)), [len(rows_of[keys[k]]) for k in pick])
        dd = d.iloc[idx].copy()
        # tag issuers with their draw, so a cluster drawn twice counts as two separate sets of companies
        dd["issuer"] = dd["issuer"].astype(str).to_numpy() + "#" + copy.astype(str)
        dd = dd.reset_index(drop=True)
        for name in scores.columns:
            draws[name].append(evaluate(dd, scores[name].iloc[idx].reset_index(drop=True), top, roc=False))
    return {name: pd.DataFrame(rows) for name, rows in draws.items()}


def calibration_table(y: pd.Series, p: pd.Series, bins: int = 10) -> pd.DataFrame:
    """Mean predicted probability vs the observed rate, in equal-sized bins by prediction."""
    frame = pd.DataFrame({"y": y.to_numpy(), "p": p.to_numpy()}).dropna()
    frame["bin"] = pd.qcut(frame["p"].rank(method="first"), bins, labels=False)
    return frame.groupby("bin").agg(predicted=("p", "mean"), observed=("y", "mean"), rows=("y", "size"))


def brier(y: pd.Series, p: pd.Series) -> float:
    """Brier score: mean squared error of the probabilities. Lower is better."""
    ok = p.notna()
    return float(np.mean((p[ok] - y[ok]) ** 2))


def random_catch_rate(d: pd.DataFrame, top: float = 0.05) -> float:
    """Share of events a random ranking would catch, on average.

    Each quarter-end in the year before an event is a separate draw, so an event with four of them
    gets caught with probability 1 - 0.95**4, about 19%, not 5%.
    """
    chances = d[d["y"] == 1].groupby("issuer").size()
    return float(np.mean(1 - (1 - top) ** chances))
