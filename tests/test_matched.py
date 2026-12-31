import numpy as np
import pandas as pd
import pytest

from indiaew import matched


def toy(scores):
    """Matched sets of one case and two controls: scores given as (case, control, control) per set."""
    rows = []
    for k, (c, a, b) in enumerate(scores):
        rows += [{"set_id": k, "is_case": True, "s": c}, {"set_id": k, "is_case": False, "s": a},
                 {"set_id": k, "is_case": False, "s": b}]
    return pd.DataFrame(rows)


def test_concordance_perfect_reversed_and_ties():
    up = toy([(3, 1, 2), (5, 0, 4)])
    assert matched.concordance(up["s"], up["is_case"], up["set_id"]) == 1.0
    down = toy([(0, 1, 2), (0, 3, 4)])
    assert matched.concordance(down["s"], down["is_case"], down["set_id"]) == 0.0
    ties = toy([(1, 1, 1)])
    assert matched.concordance(ties["s"], ties["is_case"], ties["set_id"]) == 0.5


def test_concordance_compares_only_within_sets():
    # every case beats its own controls, though set 1's case is below set 0's controls
    d = toy([(10, 8, 9), (2, 0, 1)])
    assert matched.concordance(d["s"], d["is_case"], d["set_id"]) == 1.0


def test_concordance_skips_missing_scores_and_sets_without_a_case():
    d = toy([(3, 1, np.nan), (np.nan, 1, 2)])
    assert matched.concordance(d["s"], d["is_case"], d["set_id"]) == 1.0  # one usable pair


def test_set_bootstrap_shape_and_range():
    d = toy([(3, 1, 2), (0, 1, 2), (1, 1, 1), (2, 0, 3)])
    draws = matched.set_bootstrap(d, ["s"], reps=50, seed=1)
    assert draws.shape == (50, 1)
    assert draws["s"].between(0, 1).all()


def test_clogit_finds_a_real_effect():
    rng = np.random.default_rng(0)
    rows = []
    for k in range(300):
        x = rng.normal(size=3)
        p = np.exp(1.5 * x) / np.exp(1.5 * x).sum()  # the case is drawn with odds exp(1.5 x)
        case = rng.choice(3, p=p)
        rows += [{"set_id": k, "is_case": i == case, "x": x[i]} for i in range(3)]
    d = pd.DataFrame(rows)
    fit = matched.clogit(d, ["x"])
    assert fit.params[0] == pytest.approx(1.5, abs=0.4)
    held = matched.held_out_scores(d, ["x"])
    assert matched.concordance(held, d["is_case"], d["set_id"]) > 0.7


def test_keyword_flags_respect_negation_and_boilerplate():
    clean = ("If we conclude that a material uncertainty exists, we are required to draw attention. "
             "The Company has not defaulted in repayment of loans. No undisputed dues were in arrears.")
    assert not any(matched.keyword_flags(clean).values())
    bad = ("These conditions indicate a material uncertainty that may cast significant doubt on the ability to continue "
           "as a going concern. The Company has defaulted in repayment of dues to banks. Emphasis of Matter.")
    f = matched.keyword_flags(bad)
    assert f["going concern"] and f["default"] and f["emphasis of matter"]
    assert not f["fraud"]
