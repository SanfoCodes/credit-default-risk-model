"""Small checks on the pieces that are easy to get subtly wrong."""
import numpy as np
import pandas as pd

from src import metrics, scorecard
from src.data import clean
from src.features import FEATURES, build_features


def one_customer(**overrides):
    row = {"LIMIT_BAL": 100000, "SEX": 2, "EDUCATION": 2, "MARRIAGE": 1, "AGE": 30, "default": 0}
    for i in range(1, 7):
        row[f"PAY_{i}"] = 0
        row[f"BILL_AMT{i}"] = 50000
        row[f"PAY_AMT{i}"] = 5000
    row.update(overrides)
    return pd.DataFrame([row])


def test_features_have_expected_columns_and_no_missing_values():
    X = build_features(one_customer())
    assert list(X.columns) == FEATURES
    assert not X.isna().any().any()


def test_utilization_is_balance_over_limit():
    X = build_features(one_customer())
    assert X.loc[0, "utilization_last"] == 0.5


def test_payment_ratio_uses_previous_statement_and_handles_zero_bill():
    X = build_features(one_customer(BILL_AMT2=0, PAY_AMT1=0))
    assert X.loc[0, "pay_ratio_last"] == 1.0        # nothing was owed, so nothing was missed
    X = build_features(one_customer(BILL_AMT2=10000, PAY_AMT1=2500))
    assert X.loc[0, "pay_ratio_last"] == 0.25


def test_delay_counts_ignore_on_time_codes():
    X = build_features(one_customer(PAY_1=2, PAY_2=-1, PAY_3=-2, PAY_4=3))
    assert X.loc[0, "months_late_6m"] == 2
    assert X.loc[0, "max_delay_6m"] == 3


def test_clean_folds_undocumented_codes():
    df = clean(one_customer(EDUCATION=6, MARRIAGE=0))
    assert df.loc[0, "EDUCATION"] == 4 and df.loc[0, "MARRIAGE"] == 3


def test_gini_and_ks_on_a_perfect_and_a_random_model():
    y = np.array([0, 0, 0, 1, 1])
    perfect = np.array([0.1, 0.2, 0.3, 0.8, 0.9])
    assert metrics.gini(y, perfect) == 1.0
    assert metrics.ks_statistic(y, perfect) == 1.0
    assert abs(metrics.gini(y, np.full(5, 0.5))) < 1e-9


def test_psi_is_zero_for_identical_data_and_grows_with_shift():
    rng = np.random.default_rng(0)
    base = rng.normal(size=5000)
    assert metrics.psi(base, base) < 1e-6
    assert metrics.psi(base, base + 1.0) > 0.25


def test_score_scaling_matches_its_definition():
    pd_at_base_odds = 1 / (1 + 50)                      # odds of 50 good to 1 bad
    assert round(float(scorecard.pd_to_score(pd_at_base_odds)), 6) == 600
    pd_at_double_odds = 1 / (1 + 100)
    assert round(float(scorecard.pd_to_score(pd_at_double_odds)), 6) == 620


def test_lower_threshold_never_misses_more_defaulters():
    y = np.array([0, 1, 0, 1, 1, 0])
    p = np.array([0.1, 0.4, 0.35, 0.8, 0.2, 0.6])
    strict = metrics.expected_cost(y, p, 0.5, cost_fn=5, cost_fp=0)
    loose = metrics.expected_cost(y, p, 0.15, cost_fn=5, cost_fp=0)
    assert loose <= strict
