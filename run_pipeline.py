"""Run the whole project: data -> features -> models -> evaluation -> explanations -> reports.

    python run_pipeline.py
"""
import json

import joblib
import numpy as np
import pandas as pd

from src import config, data, explain, fairness, metrics, plots, scorecard, train
from src.features import FEATURES, build_features


def main():
    config.REPORTS.mkdir(exist_ok=True)
    config.MODELS.mkdir(exist_ok=True)

    # 1. Data
    df = data.clean(data.load_raw())
    train_df, valid_df, test_df = data.split(df)
    X_train, X_valid, X_test = (build_features(part) for part in (train_df, valid_df, test_df))
    y_train, y_valid, y_test = (part[config.TARGET] for part in (train_df, valid_df, test_df))
    print(f"Rows: train {len(train_df):,} | validation {len(valid_df):,} | test {len(test_df):,}")
    print(f"Default rate: {df[config.TARGET].mean():.1%}")
    plots.default_rate_by_status(train_df)

    # 2. Models
    logit = train.fit_logistic(X_train, y_train)
    xgb = train.fit_xgboost(X_train, y_train, X_valid, y_valid)
    p_logit_test = logit.predict_proba(X_test)[:, 1]
    raw_valid = xgb.predict_proba(X_valid)[:, 1]
    raw_test = xgb.predict_proba(X_test)[:, 1]

    # 3. Calibration, fitted on validation and judged on test
    calibrator = train.PlattCalibrator().fit(raw_valid, y_valid)
    p_valid = calibrator.predict(raw_valid)
    p_test = calibrator.predict(raw_test)

    results = {
        "rows": {"train": len(train_df), "validation": len(valid_df), "test": len(test_df)},
        "default_rate": round(float(df[config.TARGET].mean()), 4),
        "xgboost_trees_used": int(xgb.best_iteration + 1),
        "test": {
            "logistic_regression": metrics.summary(y_test, p_logit_test),
            "xgboost_raw": metrics.summary(y_test, raw_test),
            "xgboost_calibrated": metrics.summary(y_test, p_test),
        },
        "train_xgboost_calibrated": metrics.summary(y_train, calibrator.predict(xgb.predict_proba(X_train)[:, 1])),
    }
    plots.roc(y_test, p_logit_test, p_test, results["test"]["logistic_regression"]["roc_auc"], results["test"]["xgboost_calibrated"]["roc_auc"])
    plots.calibration(y_test, raw_test, p_test)

    # 4. Ranking power: deciles
    deciles = metrics.decile_table(y_test, p_test)
    deciles.to_csv(config.REPORTS / "decile_table.csv", index=False)
    plots.deciles(deciles, float(y_test.mean()))
    results["top_decile_default_rate"] = round(float(deciles.loc[0, "default_rate"]), 4)
    results["share_of_defaults_in_top_2_deciles"] = round(float(deciles.loc[1, "cum_share_of_defaults"]), 4)

    # 5. Cut-off chosen on validation by expected cost, then applied to test
    grid = np.round(np.arange(0.02, 0.91, 0.01), 2)
    costs = [metrics.expected_cost(y_valid, p_valid, t, config.COST_FALSE_NEGATIVE, config.COST_FALSE_POSITIVE) for t in grid]
    threshold = metrics.best_threshold(y_valid, p_valid, config.COST_FALSE_NEGATIVE, config.COST_FALSE_POSITIVE)
    plots.cost_curve(grid, costs, threshold)
    flagged = p_test >= threshold
    tp = int(((y_test == 1) & flagged).sum()); fn = int(((y_test == 1) & ~flagged).sum())
    fp = int(((y_test == 0) & flagged).sum()); tn = int(((y_test == 0) & ~flagged).sum())
    results["threshold"] = {
        "value": threshold,
        "confusion_matrix_test": {"true_positive": tp, "false_negative": fn, "false_positive": fp, "true_negative": tn},
        "share_flagged": round(float(flagged.mean()), 4),
        "defaulters_caught": round(tp / (tp + fn), 4),
        "precision": round(tp / (tp + fp), 4),
        "cost_per_customer": round(metrics.expected_cost(y_test, p_test, threshold, config.COST_FALSE_NEGATIVE, config.COST_FALSE_POSITIVE), 4),
        "cost_per_customer_flag_nobody": round(float(y_test.mean()) * config.COST_FALSE_NEGATIVE, 4),
    }

    # 6. Explanations
    shap_values = explain.shap_values(xgb, X_test)
    importance = explain.global_importance(shap_values, X_test)
    importance.to_csv(config.REPORTS / "feature_importance.csv", index=False)
    plots.importance(importance)
    order = np.argsort(-p_test)
    examples = []
    for label, row in [("High risk", order[5]), ("Medium risk", order[len(order) // 4]), ("Low risk", order[-50])]:
        examples.append(
            {
                "case": label,
                "predicted_pd": round(float(p_test[row]), 3),
                "score": int(round(float(scorecard.pd_to_score(p_test[row])))),
                "actually_defaulted": int(y_test.iloc[row]),
                "main_reasons": "; ".join(explain.reason_codes(shap_values, X_test, int(row))) or "No feature raised the risk materially",
            }
        )
    pd.DataFrame(examples).to_csv(config.REPORTS / "reason_code_examples.csv", index=False)

    # 7. Score and grades
    scores = scorecard.pd_to_score(p_test)
    plots.score_distribution(scores, y_test)
    grade_table = scorecard.grade_table(y_test, p_test)
    grade_table.to_csv(config.REPORTS / "grade_table.csv", index=False)
    plots.grades(grade_table)

    # 8. Stability between the data the model was built on and new data
    p_train = calibrator.predict(xgb.predict_proba(X_train)[:, 1])
    results["psi_score_train_vs_test"] = round(metrics.psi(p_train, p_test), 4)
    results["psi_by_feature_train_vs_test"] = {f: round(metrics.psi(X_train[f], X_test[f]), 4) for f in FEATURES}

    # 9. How the model treats groups it never saw
    sex = test_df["SEX"].map({1: "Male", 2: "Female"})
    by_sex = fairness.group_report(y_test, p_test, sex, threshold)
    by_age = fairness.group_report(y_test, p_test, fairness.age_band(test_df["AGE"]), threshold)
    pd.concat([by_sex.assign(attribute="Sex"), by_age.assign(attribute="Age band")]).to_csv(config.REPORTS / "group_report.csv", index=False)

    with open(config.REPORTS / "metrics.json", "w") as fh:
        json.dump(results, fh, indent=2)
    joblib.dump({"model": xgb, "calibrator": calibrator, "features": FEATURES, "threshold": threshold}, config.MODELS / "pd_model.joblib")

    print(json.dumps(results["test"], indent=2))
    print(f"Cut-off {threshold:.2f}: flags {flagged.mean():.1%} of customers and catches {tp / (tp + fn):.1%} of defaulters")
    print("Reports written to", config.REPORTS)


if __name__ == "__main__":
    main()
