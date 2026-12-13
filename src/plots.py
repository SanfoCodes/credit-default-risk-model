"""Charts for the report. One consistent look: thin marks, quiet axes, two series colours."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.metrics import roc_curve

from . import config

BLUE, ORANGE = "#257de0", "#f47230"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update(
    {
        "figure.dpi": 150,
        "savefig.bbox": "tight",
        "font.size": 10,
        "axes.edgecolor": GRID,
        "axes.labelcolor": MUTED,
        "axes.titlecolor": INK,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "legend.frameon": False,
    }
)


def _save(fig, name):
    config.FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(config.FIGURES / name)
    plt.close(fig)


def default_rate_by_status(df):
    rates = df.groupby("PAY_1")[config.TARGET].agg(["mean", "size"])
    labels = {-2: "No use", -1: "Paid in full", 0: "Paid minimum"}
    names = [labels.get(k, f"{k} mo late") for k in rates.index]
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    bars = ax.bar(names, rates["mean"] * 100, color=BLUE, width=0.72)
    for bar, n in zip(bars, rates["size"]):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.2, f"n={n:,}", ha="center", fontsize=7.5, color=MUTED)
    ax.set_title("Default rate by last month's repayment status")
    ax.set_ylabel("Customers who defaulted next month (%)")
    ax.grid(axis="x", visible=False)
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    _save(fig, "01_default_rate_by_status.png")


def roc(y, p_logit, p_xgb, auc_logit, auc_xgb):
    fig, ax = plt.subplots(figsize=(5.2, 4.8))
    for p, colour, label in [(p_xgb, ORANGE, f"XGBoost (AUC {auc_xgb:.3f})"), (p_logit, BLUE, f"Logistic regression (AUC {auc_logit:.3f})")]:
        fpr, tpr, _ = roc_curve(y, p)
        ax.plot(fpr, tpr, color=colour, linewidth=2, label=label)
    ax.plot([0, 1], [0, 1], color=MUTED, linewidth=1, linestyle="--", label="No skill")
    ax.set_title("ROC curve on the test set")
    ax.set_xlabel("Good customers wrongly flagged (false positive rate)")
    ax.set_ylabel("Defaulters caught (true positive rate)")
    ax.legend(loc="lower right")
    _save(fig, "02_roc_curve.png")


def calibration(y, p_raw, p_cal):
    fig, ax = plt.subplots(figsize=(5.2, 4.8))
    for p, colour, label in [(p_raw, BLUE, "Before calibration"), (p_cal, ORANGE, "After calibration")]:
        observed, predicted = calibration_curve(y, p, n_bins=10, strategy="quantile")
        ax.plot(predicted * 100, observed * 100, color=colour, linewidth=2, marker="o", markersize=5, label=label)
    ax.plot([0, 80], [0, 80], color=MUTED, linewidth=1, linestyle="--", label="Perfect")
    ax.set_title("Predicted vs actual default rate (test set)")
    ax.set_xlabel("Average predicted probability of default (%)")
    ax.set_ylabel("Actual default rate (%)")
    ax.legend(loc="upper left")
    _save(fig, "03_calibration.png")


def deciles(table, overall_rate):
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    ax.bar(table["decile"].astype(str), table["default_rate"] * 100, color=BLUE, width=0.72)
    ax.axhline(overall_rate * 100, color=MUTED, linewidth=1, linestyle="--")
    ax.text(9.45, overall_rate * 100 + 1.5, f"Portfolio average {overall_rate:.1%}", ha="right", color=MUTED, fontsize=8.5)
    ax.set_title("Default rate by risk decile (1 = riskiest tenth of customers)")
    ax.set_xlabel("Decile of predicted risk")
    ax.set_ylabel("Actual default rate (%)")
    ax.grid(axis="x", visible=False)
    _save(fig, "04_default_rate_by_decile.png")


def cost_curve(thresholds, costs, chosen):
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    ax.plot(thresholds, costs, color=BLUE, linewidth=2)
    best = costs[int(np.argmin(np.abs(np.asarray(thresholds) - chosen)))]
    ax.scatter([chosen], [best], color=ORANGE, s=60, zorder=3, edgecolor="white", linewidth=1.5)
    ax.annotate(f"Lowest cost at {chosen:.2f}", (chosen, best), xytext=(chosen + 0.12, best - 0.005), color=INK, fontsize=9, va="center",
                arrowprops={"arrowstyle": "-", "color": MUTED, "linewidth": 0.8})
    ax.set_title("Expected cost per customer by cut-off (validation set)")
    ax.set_xlabel("Flag customers with predicted probability of default at or above")
    ax.set_ylabel("Cost per customer (missed default = 5, false alarm = 1)")
    _save(fig, "05_cost_by_threshold.png")


def importance(table, top=12):
    part = table.head(top).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    ax.barh(part["meaning"], part["mean_abs_shap"], color=BLUE, height=0.68)
    ax.set_title("What drives the model's predictions")
    ax.set_xlabel("Average impact on the prediction (mean absolute SHAP value, log-odds)")
    ax.grid(axis="y", visible=False)
    _save(fig, "06_feature_importance.png")


def score_distribution(scores, y):
    y = np.asarray(y)
    bins = np.linspace(np.percentile(scores, 0.5), np.percentile(scores, 99.5), 36)
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    ax.hist(scores[y == 0], bins=bins, density=True, histtype="step", linewidth=2, color=BLUE, label="Did not default")
    ax.hist(scores[y == 1], bins=bins, density=True, histtype="step", linewidth=2, color=ORANGE, label="Defaulted")
    ax.set_title("Credit score distribution by outcome (test set)")
    ax.set_xlabel("Score (higher is safer)")
    ax.set_ylabel("Share of customers (density)")
    ax.legend(loc="upper left")
    _save(fig, "07_score_distribution.png")


def grades(table):
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    bars = ax.bar(table["grade"].astype(str), table["actual_default_rate"] * 100, color=BLUE, width=0.66)
    for bar, share in zip(bars, table["share_of_customers"]):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.2, f"{share:.0%} of customers", ha="center", fontsize=8, color=MUTED)
    ax.set_title("Actual default rate by risk grade (test set)")
    ax.set_ylabel("Actual default rate (%)")
    ax.grid(axis="x", visible=False)
    _save(fig, "08_default_rate_by_grade.png")
