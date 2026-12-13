"""Explain the model: which features matter overall, and why one customer scored the way they did."""
import numpy as np
import pandas as pd
import shap

from .features import FEATURE_NOTES


def shap_values(model, X: pd.DataFrame) -> np.ndarray:
    """One SHAP value per customer per feature: how much that feature pushed the risk up or down."""
    return shap.TreeExplainer(model).shap_values(X)


def global_importance(values: np.ndarray, X: pd.DataFrame) -> pd.DataFrame:
    table = pd.DataFrame({"feature": X.columns, "mean_abs_shap": np.abs(values).mean(axis=0)})
    table["meaning"] = table["feature"].map(FEATURE_NOTES)
    return table.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)


def reason_codes(values: np.ndarray, X: pd.DataFrame, row: int, top: int = 3, min_impact: float = 0.05) -> list:
    """The features that pushed this customer's risk up the most, in plain words.

    Lenders give reasons like these when they decline or restrict credit.
    Features that barely moved the prediction (under min_impact in log-odds) are not reported.
    """
    contributions = pd.Series(values[row], index=X.columns).sort_values(ascending=False)
    reasons = []
    for feature, value in contributions.head(top).items():
        if value < min_impact:
            break
        reasons.append(f"{FEATURE_NOTES[feature]} ({feature} = {X.iloc[row][feature]:.2f})")
    return reasons
