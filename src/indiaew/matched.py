"""The matched case-control test of the auditor's-report red flags (notebook 11).

Each matched set is one case (a company whose first credit event came 6 to 30 months after the
report's year end) and up to two controls from the same year, industry and size (notebook 10).
Matching takes care of year, industry and size, so the questions are asked within each set:

- matched concordance: over every case-control pair, how often the case scores higher than its
  own control (a tie counts half). 0.5 is a coin toss and 1.0 is perfect. It is the matched version
  of ROC-AUC.
- conditional logistic regression: the odds ratio of a feature, comparing companies within a set.

Intervals come from resampling whole matched sets, so a set's case and controls stay together.
"""
import re

import numpy as np
import pandas as pd
from statsmodels.discrete.conditional_models import ConditionalLogit


def concordance(score: pd.Series, is_case: pd.Series, set_id: pd.Series) -> float:
    """Share of case-control pairs, within sets, where the case scores higher (ties count half).

    Rows with a missing score are left out; a set needs its case and at least one control.
    """
    d = pd.DataFrame({"s": score.to_numpy(dtype=float), "case": is_case.to_numpy(dtype=bool),
                      "set": set_id.to_numpy()}).dropna(subset=["s"])
    cases = d[d["case"]].drop_duplicates("set").set_index("set")["s"]
    controls = d[~d["case"]]
    case_score = controls["set"].map(cases)
    ok = case_score.notna()
    diff = case_score[ok].to_numpy() - controls.loc[ok, "s"].to_numpy()
    return float(np.mean((diff > 0) + 0.5 * (diff == 0))) if len(diff) else np.nan


def set_bootstrap(frame: pd.DataFrame, scores: list[str], reps: int = 2000, seed: int = 2026,
                  case_col: str = "is_case", set_col: str = "set_id") -> pd.DataFrame:
    """Concordance of each score on `reps` resamples of whole matched sets.

    Every score gets the same resamples, so the difference between two scores can be read off the
    draws (one column per score, one row per draw).
    """
    rng = np.random.default_rng(seed)
    rows_of = frame.groupby(set_col).indices
    keys = list(rows_of)
    draws = []
    for _ in range(reps):
        pick = rng.choice(len(keys), size=len(keys), replace=True)
        idx = np.concatenate([rows_of[keys[k]] for k in pick])
        # a set drawn twice counts as two sets
        sets = np.repeat(np.arange(len(pick)), [len(rows_of[keys[k]]) for k in pick])
        part = frame.iloc[idx]
        draws.append({s: concordance(part[s], part[case_col], pd.Series(sets)) for s in scores})
    return pd.DataFrame(draws)


def interval(draws: pd.Series, level: float = 0.95) -> tuple[float, float]:
    """Percentile interval of bootstrap draws."""
    lo = (1 - level) / 2
    return float(draws.quantile(lo)), float(draws.quantile(1 - lo))


def clogit(frame: pd.DataFrame, cols: list[str], case_col: str = "is_case", set_col: str = "set_id"):
    """Conditional logistic regression of case status on `cols`, within matched sets.

    Returns the fitted statsmodels result. Rows with a missing value in `cols` are left out.
    """
    d = frame.dropna(subset=cols)
    model = ConditionalLogit(d[case_col].astype(int).to_numpy(), d[cols].astype(float).to_numpy(),
                             groups=d[set_col].to_numpy())
    return model.fit(disp=False)


def odds_ratios(result, cols: list[str]) -> pd.DataFrame:
    """Odds ratio per feature with its 95% interval and p-value, from a clogit result."""
    ci = np.asarray(result.conf_int())
    return pd.DataFrame({"odds ratio": np.exp(result.params), "low": np.exp(ci[:, 0]),
                         "high": np.exp(ci[:, 1]), "p": result.pvalues}, index=cols)


def held_out_scores(frame: pd.DataFrame, cols: list[str], case_col: str = "is_case",
                    set_col: str = "set_id") -> pd.Series:
    """Each set's linear score from a clogit fitted on all the *other* sets (leave one set out).

    The concordance of these scores is out of sample: no set is scored by a model that saw it.
    """
    d = frame.dropna(subset=cols)
    out = pd.Series(np.nan, index=frame.index)
    for _, rows in d.groupby(set_col).groups.items():
        fit = clogit(d.drop(rows), cols, case_col, set_col)
        out.loc[rows] = d.loc[rows, cols].astype(float).to_numpy() @ np.asarray(fit.params)
    return out


# ---- the cheap baseline: keywords on the same auditor's-report text ----

# the auditor's standard duties (every report has them), removed first: the going-concern
# sentences are the same rule as the search of exchange filings in notebook 02; the fraud ones
# ("free from material misstatement, whether due to fraud or error") were added after the first
# run of notebook 11 counted them as a fraud flag in almost every report
BOILERPLATE = re.compile(r"[^.]*(?:whether a material uncertainty exists|if we conclude that a material uncertainty exists|"
                         r"use of the going concern basis of accounting|fraud or error|due to fraud|resulting from fraud|"
                         r"fraud may involve|from error, as fraud)[^.]*\.?", re.I)
KEYWORDS = {
    "modified opinion": re.compile(r"\b(?:qualified|adverse) opinion\b|disclaimer of opinion|\bexcept for the (?:possible )?effects?", re.I),
    "going concern": re.compile(r"(?:material uncertainty|significant doubt)[^.]{0,250}going\s+concern|"
                                r"going\s+concern[^.]{0,250}(?:material uncertainty|significant doubt)", re.I),
    "emphasis of matter": re.compile(r"emphasis of matters?", re.I),
    "default": re.compile(r"\bdefault(?:ed|s)?\b", re.I),
    "dues in arrears": re.compile(r"\barrears?\b", re.I),
    "fraud": re.compile(r"\bfrauds?\b", re.I),
    "cash losses": re.compile(r"\bcash loss(?:es)?\b", re.I),
}
NEGATION = re.compile(r"\b(?:no|not|nil|neither|nor|none|never|without)\b", re.I)


def keyword_flags(text: str, look_back: int = 400) -> dict[str, bool]:
    """Which red-flag phrases appear in the text without a negation just before them.

    A deliberately simple baseline: a phrase counts if no "no / not / nil / neither ..." sits
    before it in its sentence (up to `look_back` characters back; the first version looked only
    100 back and missed "no ... dues ... were in arrears" across a long list of taxes). Going concern and modified
    opinion skip the negation check (their patterns already need the doubt or the heading).
    """
    text = BOILERPLATE.sub(" ", text or "")
    found = {}
    for name, pattern in KEYWORDS.items():
        hit = False
        for m in pattern.finditer(text):
            if name in ("going concern", "modified opinion"):
                hit = True
                break
            before = text[max(0, m.start() - look_back):m.start()].rsplit(".", 1)[-1]
            if not NEGATION.search(before):
                hit = True
                break
        found[name] = hit
    return found
