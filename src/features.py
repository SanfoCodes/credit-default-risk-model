"""Turn six months of raw card history into features a credit analyst would recognise.

Every feature uses only information available at the end of September 2005,
the month before the default we are predicting, so nothing leaks from the future.
"""
import numpy as np
import pandas as pd

from .data import BILLS, PAY_STATUS, PAYMENTS

# Plain-language description of each feature. Also used to word the reason codes.
FEATURE_NOTES = {
    "LIMIT_BAL": "Credit limit",
    "PAY_1": "Repayment status last month",
    "PAY_2": "Repayment status two months ago",
    "PAY_3": "Repayment status three months ago",
    "max_delay_6m": "Worst payment delay in the last six months",
    "months_late_6m": "Number of months paid late in the last six",
    "delay_trend": "Payment delay getting worse recently",
    "utilization_last": "Share of the credit limit in use last month",
    "utilization_avg_6m": "Average share of the credit limit in use over six months",
    "utilization_max_6m": "Highest share of the credit limit in use over six months",
    "bill_growth": "Growth in the balance over six months, relative to the limit",
    "pay_ratio_last": "Share of the previous statement that was paid last month",
    "pay_ratio_avg": "Average share of each statement that was paid",
    "months_no_payment": "Number of months with no payment at all",
    "inactive_months": "Number of months with no card use",
}

FEATURES = list(FEATURE_NOTES)


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    limit = df["LIMIT_BAL"].astype(float)
    status = df[PAY_STATUS]
    bills = df[BILLS].astype(float)
    paid = df[PAYMENTS].astype(float)

    out["LIMIT_BAL"] = limit
    for col in ["PAY_1", "PAY_2", "PAY_3"]:
        out[col] = df[col]

    # Repayment status: -2 no card use, -1 paid in full, 0 paid the minimum, 1+ months late.
    late = status.clip(lower=0)
    out["max_delay_6m"] = late.max(axis=1)
    out["months_late_6m"] = (status > 0).sum(axis=1)
    out["delay_trend"] = late["PAY_1"] - late[["PAY_4", "PAY_5", "PAY_6"]].mean(axis=1)

    # Utilization: how much of the limit is used. Negative balances (credits) count as zero.
    util = bills.clip(lower=0).div(limit, axis=0)
    out["utilization_last"] = util["BILL_AMT1"]
    out["utilization_avg_6m"] = util.mean(axis=1)
    out["utilization_max_6m"] = util.max(axis=1)
    out["bill_growth"] = (bills["BILL_AMT1"] - bills["BILL_AMT6"]) / limit

    # Payment ratio: the payment made in month i settles the statement from month i+1
    # (PAY_AMT1 is paid in September against the August bill, BILL_AMT2).
    ratios = []
    for i in range(1, 6):
        bill = bills[f"BILL_AMT{i + 1}"]
        ratio = np.where(bill > 0, paid[f"PAY_AMT{i}"] / bill.where(bill > 0, 1), 1.0)
        ratios.append(np.clip(ratio, 0, 1))
    ratios = np.column_stack(ratios)
    out["pay_ratio_last"] = ratios[:, 0]
    out["pay_ratio_avg"] = ratios.mean(axis=1)
    out["months_no_payment"] = (paid == 0).sum(axis=1)
    out["inactive_months"] = (status == -2).sum(axis=1)

    return out[FEATURES]
