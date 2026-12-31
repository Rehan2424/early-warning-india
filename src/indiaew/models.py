"""The benchmark's models (notebook 08) and the rolling out-of-sample loop.

To score year Y, a model only sees quarter-ends up to December Y-2. Their 12-month labels are
all settled by December Y-1, so nothing about the test year leaks into training.
"""
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SEED = 0


def logistic(balanced: bool = True):
    """Logistic regression on standardised features. Missing values get the median plus a flag.

    balanced=True up-weights the rare positives. That helps the ranking but pushes the
    probabilities too high, so use balanced=False if you want to read them as probabilities.
    """
    return make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(),
                         LogisticRegression(C=0.1, class_weight="balanced" if balanced else None, max_iter=2000))


def gbm():
    """LightGBM with fixed, fairly conservative settings. Not tuned on the test years."""
    return lgb.LGBMClassifier(n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=100,
                              subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
                              verbose=-1, random_state=SEED)


class Hazard:
    """Discrete-time hazard model (Shumway 2001).

    A logit for the event happening in the *next quarter*, fitted on every company-quarter, with
    the time since the company first traded as the baseline hazard. For a 12-month probability we
    hold today's covariates fixed: p = 1 - (1 - h)^4. That ranks companies exactly as h does.
    """

    def __init__(self):
        self.model = logistic(balanced=False)

    def fit(self, x: pd.DataFrame, y_next_quarter: pd.Series):
        self.model.fit(x, y_next_quarter)
        return self

    def predict_proba(self, x: pd.DataFrame) -> np.ndarray:
        h = self.model.predict_proba(x)[:, 1]
        p = 1 - (1 - h) ** 4
        return np.column_stack([1 - p, p])


def rolling_scores(d: pd.DataFrame, features: list[str], make_model, years, target: str = "y") -> pd.Series:
    """Out-of-sample scores for every row in the test years.

    `target` is the label the model is fitted on (the hazard model fits on the next-quarter
    label). Scoring always uses the 12-month label.
    """
    scores = pd.Series(np.nan, index=d.index)
    for year in years:
        train = d[d["quarter_end"] <= pd.Timestamp(year - 2, 12, 31)]
        test = d[d["quarter_end"].dt.year == year]
        if train[target].sum() < 5 or test.empty:  # too few events to fit anything sensible
            continue
        model = make_model().fit(train[features].astype(float), train[target])
        scores.loc[test.index] = model.predict_proba(test[features].astype(float))[:, 1]
    return scores
