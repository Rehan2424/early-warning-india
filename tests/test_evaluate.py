"""The benchmark's scoring: share of events caught in the riskiest 5%, warning time, random baseline."""
import numpy as np
import pandas as pd
import pytest

from indiaew.evaluate import evaluate, random_catch_rate

QUARTERS = pd.date_range("2019-03-31", periods=4, freq="QE")


def panel(n_companies=200, events=("C0", "C1")):
    """Every company at four quarter-ends; the event companies fail on 30 Apr 2020, so all four
    quarter-ends fall in the year before and are labelled 1."""
    rows = [{"issuer": f"C{i}", "quarter_end": q} for q in QUARTERS for i in range(n_companies)]
    d = pd.DataFrame(rows)
    d["y"] = d["issuer"].isin(events).astype(int)
    d["event_date"] = pd.Series(pd.Timestamp("2020-04-30"), index=d.index).where(d["y"] == 1)
    return d


def test_perfect_ranking():
    d = panel()
    r = evaluate(d, d["y"].astype(float))
    assert r["caught in top 5%"] == 1.0
    assert r["PR-AUC"] == pytest.approx(1.0)
    assert r["events"] == 2
    # flagged first at the first quarter-end, 31 Mar 2019, 13 months before the event
    assert r["median warning (months)"] == pytest.approx((pd.Timestamp("2020-04-30") - QUARTERS[0]).days / 30.4)


def test_reversed_ranking_catches_nothing():
    d = panel()
    assert evaluate(d, -d["y"].astype(float))["caught in top 5%"] == 0.0


def test_missing_scores_count_as_lowest_risk():
    d = panel()
    score = pd.Series(np.arange(len(d), dtype=float), index=d.index)
    score[d["y"] == 1] = np.nan
    assert evaluate(d, score)["caught in top 5%"] == 0.0


def test_caught_at_any_quarter_end():
    d = panel()
    score = pd.Series(0.0, index=d.index)
    # C0 is flagged only at the last quarter-end before its event, C1 never
    score[(d["issuer"] == "C0") & (d["quarter_end"] == QUARTERS[-1])] = 1.0
    r = evaluate(d, score)
    assert r["caught in top 5%"] == 0.5
    assert r["median warning (months)"] == pytest.approx((pd.Timestamp("2020-04-30") - QUARTERS[-1]).days / 30.4)


def test_random_catch_rate_formula():
    d = panel()
    assert random_catch_rate(d) == pytest.approx(1 - 0.95 ** 4)
    one_quarter = d[(d["y"] == 0) | (d["quarter_end"] == QUARTERS[0])]
    assert random_catch_rate(one_quarter) == pytest.approx(0.05)


@pytest.mark.filterwarnings("ignore")  # some tiny resamples draw no event at all, so AUCs are undefined
def test_group_bootstrap_resamples_groups_together():
    from indiaew.evaluate import group_bootstrap
    d = panel().reset_index(drop=True)
    scores = pd.DataFrame({"perfect": d["y"].astype(float), "reversed": -d["y"].astype(float)})
    # C0 and C1 form one group: every resample has both events or neither
    clusters = pd.Series({"C0": "G", "C1": "G"})
    draws = group_bootstrap(d, scores, clusters, reps=40, seed=1)
    assert set(draws) == {"perfect", "reversed"} and len(draws["perfect"]) == 40
    events = draws["perfect"]["events"]
    assert set(events.dropna().astype(int)) <= {0, 2, 4, 6}   # whole groups of two
    assert (draws["perfect"]["caught in top 5%"].dropna() == 1.0).all()
    # the same seed gives the same resamples
    again = group_bootstrap(d, scores, clusters, reps=40, seed=1)
    pd.testing.assert_frame_equal(draws["perfect"], again["perfect"])


def test_calibration_and_brier():
    from indiaew.evaluate import brier, calibration_table
    rng = np.random.default_rng(0)
    p = pd.Series(rng.uniform(0, 0.2, 20_000))
    y = pd.Series((rng.uniform(size=20_000) < p).astype(int))   # perfectly calibrated by construction
    table = calibration_table(y, p, bins=5)
    assert (table["predicted"] - table["observed"]).abs().max() < 0.02
    assert brier(y, p) < brier(y, p * 3)


def test_random_scores_match_the_formula():
    # the reason a random ranking "catches" about 19% here, not 5%: four draws per event
    d = panel(events=[f"C{i}" for i in range(40)])
    rng = np.random.default_rng(0)
    caught = [evaluate(d, pd.Series(rng.random(len(d)), index=d.index))["caught in top 5%"] for _ in range(150)]
    assert np.mean(caught) == pytest.approx(random_catch_rate(d), abs=0.02)
