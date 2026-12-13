"""Load the raw file, tidy the coded columns, and split into train / validation / test."""
import pandas as pd
from sklearn.model_selection import train_test_split

from . import config

PAY_STATUS = [f"PAY_{i}" for i in range(1, 7)]      # repayment status, most recent month first
BILLS = [f"BILL_AMT{i}" for i in range(1, 7)]       # statement balance, most recent month first
PAYMENTS = [f"PAY_AMT{i}" for i in range(1, 7)]     # amount paid, most recent month first


def load_raw(path=config.RAW_DATA) -> pd.DataFrame:
    return pd.read_csv(path)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Fold undocumented category codes into 'other'. No rows are dropped."""
    df = df.copy()
    # EDUCATION: 1 graduate school, 2 university, 3 high school, 4 other. Codes 0, 5, 6 are undocumented.
    df["EDUCATION"] = df["EDUCATION"].replace({0: 4, 5: 4, 6: 4})
    # MARRIAGE: 1 married, 2 single, 3 other. Code 0 is undocumented.
    df["MARRIAGE"] = df["MARRIAGE"].replace({0: 3})
    return df


def split(df: pd.DataFrame):
    """Stratified split so each part has the same default rate.

    The data is a single snapshot (April to September 2005) with no dates per customer,
    so an out-of-time split is not possible here. A bank would hold out the latest months.
    """
    train_valid, test = train_test_split(
        df, test_size=config.TEST_SIZE, stratify=df[config.TARGET], random_state=config.SEED
    )
    valid_share = config.VALID_SIZE / (1 - config.TEST_SIZE)
    train, valid = train_test_split(
        train_valid, test_size=valid_share, stratify=train_valid[config.TARGET], random_state=config.SEED
    )
    return train.reset_index(drop=True), valid.reset_index(drop=True), test.reset_index(drop=True)
