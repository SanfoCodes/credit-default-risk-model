"""Fit the two models and calibrate the stronger one."""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from . import config


def fit_logistic(X_train, y_train):
    """Baseline: simple, transparent, and what many scorecards still are."""
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, C=1.0))
    return model.fit(X_train, y_train)


def fit_xgboost(X_train, y_train, X_valid, y_valid):
    """Gradient boosted trees. Small, shallow trees with early stopping to avoid overfitting."""
    model = XGBClassifier(
        n_estimators=600,
        learning_rate=0.03,
        max_depth=3,
        min_child_weight=20,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        eval_metric="auc",
        early_stopping_rounds=50,
        random_state=config.SEED,
        n_jobs=1,
    )
    model.fit(X_train, y_train, eval_set=[(X_valid, y_valid)], verbose=False)
    return model


class PlattCalibrator:
    """Maps raw model scores to probabilities that match observed default rates.

    Fitted on the validation set: a one-variable logistic regression on the log-odds
    of the raw prediction. Simple, monotonic, and hard to overfit.
    """

    def __init__(self):
        self.model = LogisticRegression(C=1e6, max_iter=1000)

    @staticmethod
    def _logit(p):
        p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
        return np.log(p / (1 - p)).reshape(-1, 1)

    def fit(self, raw_p, y):
        self.model.fit(self._logit(raw_p), y)
        return self

    def predict(self, raw_p):
        return self.model.predict_proba(self._logit(raw_p))[:, 1]
