"""Check how the model treats groups it was never allowed to see."""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def group_report(y_true, p, groups: pd.Series, threshold: float) -> pd.DataFrame:
    df = pd.DataFrame({"y": np.asarray(y_true), "p": np.asarray(p), "group": np.asarray(groups)})
    df["flagged"] = df["p"] >= threshold
    rows = []
    for name, part in df.groupby("group", observed=True):
        defaulters, good = part[part["y"] == 1], part[part["y"] == 0]
        rows.append(
            {
                "group": name,
                "customers": len(part),
                "actual_default_rate": part["y"].mean(),
                "avg_predicted_pd": part["p"].mean(),
                "flagged_rate": part["flagged"].mean(),
                "defaulters_caught": defaulters["flagged"].mean(),
                "good_customers_flagged": good["flagged"].mean(),
                "roc_auc": roc_auc_score(part["y"], part["p"]),
            }
        )
    return pd.DataFrame(rows)


def age_band(age: pd.Series) -> pd.Series:
    return pd.cut(age, bins=[0, 29, 39, 49, 120], labels=["21 to 29", "30 to 39", "40 to 49", "50 and over"])
