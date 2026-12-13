"""Settings shared by every step, kept in one place so they are easy to find and change."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DATA = ROOT / "data" / "raw" / "credit_card_default.csv"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"
MODELS = ROOT / "models"

SEED = 42
TARGET = "default"

# 60% train / 20% validation / 20% test.
VALID_SIZE = 0.20
TEST_SIZE = 0.20

# Customer attributes that a lender should not use to make a credit decision.
# They are kept out of the model and used only to check how it treats groups.
PROTECTED = ["SEX", "MARRIAGE", "AGE", "EDUCATION"]

# Business assumption for choosing a cut-off: missing a customer who goes on to
# default costs about five times as much as wrongly flagging a good customer.
# This is an assumption for the exercise, not a bank's real figure.
COST_FALSE_NEGATIVE = 5.0
COST_FALSE_POSITIVE = 1.0

# Score scaling, the way credit scorecards are usually presented:
# 600 points at odds of 50 good customers to 1 bad, and every 20 points doubles the odds.
SCORE_BASE = 600
SCORE_BASE_ODDS = 50
SCORE_PDO = 20
