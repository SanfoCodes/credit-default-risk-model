"""Convert a probability of default into a credit score and a risk grade."""
import numpy as np
import pandas as pd

from . import config


def pd_to_score(p, base=config.SCORE_BASE, base_odds=config.SCORE_BASE_ODDS, pdo=config.SCORE_PDO):
    """Higher score = safer customer. Odds are good-to-bad, (1 - PD) / PD."""
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    factor = pdo / np.log(2)
    offset = base - factor * np.log(base_odds)
    return offset + factor * np.log((1 - p) / p)


def grade(p) -> pd.Series:
    """Risk grades by probability of default. The cut points are illustrative."""
    bands = [0, 0.05, 0.10, 0.20, 0.40, 1.0]
    labels = ["A (under 5%)", "B (5 to 10%)", "C (10 to 20%)", "D (20 to 40%)", "E (over 40%)"]
    return pd.cut(np.asarray(p), bins=bands, labels=labels, include_lowest=True)


def grade_table(y_true, p) -> pd.DataFrame:
    df = pd.DataFrame({"y": np.asarray(y_true), "p": np.asarray(p), "grade": grade(p)})
    table = df.groupby("grade", observed=False).agg(
        customers=("y", "size"), defaults=("y", "sum"), avg_predicted_pd=("p", "mean")
    )
    table["actual_default_rate"] = table["defaults"] / table["customers"]
    table["share_of_customers"] = table["customers"] / len(df)
    table["avg_score"] = df.groupby("grade", observed=False)["p"].apply(lambda s: pd_to_score(s).mean())
    return table.reset_index()
