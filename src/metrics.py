"""Metrics a credit risk team reports, written out in a few lines each so they are easy to explain."""
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score, roc_curve


def gini(y_true, p) -> float:
    """Gini = 2 x AUC - 1. Same information as AUC, on the scale credit teams use."""
    return 2 * roc_auc_score(y_true, p) - 1


def ks_statistic(y_true, p) -> float:
    """Largest gap between the share of defaulters and non-defaulters caught as the cut-off moves."""
    fpr, tpr, _ = roc_curve(y_true, p)
    return float(np.max(tpr - fpr))


def summary(y_true, p) -> dict:
    return {
        "roc_auc": round(float(roc_auc_score(y_true, p)), 4),
        "gini": round(float(gini(y_true, p)), 4),
        "ks": round(ks_statistic(y_true, p), 4),
        "pr_auc": round(float(average_precision_score(y_true, p)), 4),
        "brier": round(float(brier_score_loss(y_true, p)), 4),
    }


def decile_table(y_true, p, bins: int = 10) -> pd.DataFrame:
    """Rank customers from riskiest to safest, cut into ten equal groups, and count defaults in each."""
    df = pd.DataFrame({"y": np.asarray(y_true), "p": np.asarray(p)})
    df["decile"] = pd.qcut(df["p"].rank(method="first", ascending=False), bins, labels=range(1, bins + 1))
    table = df.groupby("decile", observed=True).agg(
        customers=("y", "size"), defaults=("y", "sum"), avg_predicted_pd=("p", "mean")
    )
    table["default_rate"] = table["defaults"] / table["customers"]
    table["cum_share_of_defaults"] = table["defaults"].cumsum() / table["defaults"].sum()
    table["lift"] = table["default_rate"] / df["y"].mean()
    return table.reset_index()


def expected_cost(y_true, p, threshold: float, cost_fn: float, cost_fp: float) -> float:
    """Average cost per customer if everyone at or above the threshold is flagged."""
    y_true = np.asarray(y_true)
    flagged = np.asarray(p) >= threshold
    false_neg = np.sum((y_true == 1) & ~flagged)
    false_pos = np.sum((y_true == 0) & flagged)
    return float((false_neg * cost_fn + false_pos * cost_fp) / len(y_true))


def best_threshold(y_true, p, cost_fn: float, cost_fp: float) -> float:
    grid = np.round(np.arange(0.02, 0.91, 0.01), 2)
    costs = [expected_cost(y_true, p, t, cost_fn, cost_fp) for t in grid]
    return float(grid[int(np.argmin(costs))])


def psi(expected, actual, bins: int = 10) -> float:
    """Population Stability Index: how far a distribution has moved from the one the model was built on.

    Rule of thumb: under 0.10 stable, 0.10 to 0.25 worth a look, above 0.25 investigate.
    """
    expected = np.asarray(expected, dtype=float)
    actual = np.asarray(actual, dtype=float)
    edges = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    e = np.histogram(expected, edges)[0] / len(expected)
    a = np.histogram(actual, edges)[0] / len(actual)
    e, a = np.clip(e, 1e-6, None), np.clip(a, 1e-6, None)
    return float(np.sum((a - e) * np.log(a / e)))
