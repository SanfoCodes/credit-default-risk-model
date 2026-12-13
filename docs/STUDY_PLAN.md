# Study plan

A path through the project, in the order the pipeline runs. Each step has something to read, something to run, and one change to make yourself. Making the changes is what turns this from a repo you have read into work you can defend.

## Before you start

```bash
pip install -r requirements.txt
python run_pipeline.py
python -m pytest -q
```

Confirm your numbers match `reports/metrics.json`.

## Step 1: The data (`src/data.py`, `data/README.md`)

- **Read:** the column guide, then `clean()` and `split()`.
- **Run:** open a Python shell, load the data with `data.load_raw()`, and look at `df.describe()` and `df["default"].mean()`.
- **Change:** make the split 70/15/15 in `src/config.py` and rerun. Do the results move much? Put it back afterwards.
- **Be able to say:** why the split is stratified, and why a random split is weaker than an out-of-time split.

## Step 2: Features (`src/features.py`)

- **Read:** every feature and its note in `FEATURE_NOTES`.
- **Run:** `build_features(df).describe()`.
- **Change:** add one feature of your own, for example the number of months the balance was over 90% of the limit. Add it to `FEATURE_NOTES`, rerun, and see whether AUC changes.
- **Be able to say:** why `PAY_AMT1` is compared with `BILL_AMT2`, and what leakage would look like in this dataset.

## Step 3: Models (`src/train.py`)

- **Read:** `fit_logistic` and `fit_xgboost`.
- **Change:** set `max_depth=6` and `min_child_weight=1`. Compare train AUC and test AUC in `metrics.json`. This is what overfitting looks like.
- **Be able to say:** what early stopping does, and why the baseline matters.

## Step 4: Metrics (`src/metrics.py`)

- **Read:** `gini`, `ks_statistic`, `decile_table`, `psi`. Each is a few lines.
- **Run:** compute KS by hand for the decile table in `reports/decile_table.csv`.
- **Be able to say:** the difference between ranking (AUC, Gini, KS) and calibration (Brier), and why a bank needs both.

## Step 5: The cut-off (`run_pipeline.py`, section 5)

- **Change:** set `COST_FALSE_NEGATIVE` to 10, then to 2, in `src/config.py`. Watch the cut-off, the share flagged and the catch rate move.
- **Be able to say:** why 0.5 is the wrong default cut-off for this problem.

## Step 6: Explanations (`src/explain.py`)

- **Read:** `reason_codes`.
- **Run:** produce reason codes for five customers of your choice.
- **Be able to say:** what a SHAP value is in one sentence, and what it does not tell you.

## Step 7: Score, stability, fairness (`src/scorecard.py`, `src/fairness.py`)

- **Run:** `pytest -q` and read the score-scaling test to see how the 600 / 50 to 1 / 20 points rule works.
- **Change:** split the test set in two by credit limit and compute PSI between the halves. It should be large. That is what drift looks like.
- **Be able to say:** why excluding a protected attribute does not guarantee equal outcomes, using the age result.

## When you finish

1. Write a short "What I learned" section in your own words and add it to the README.
2. Pick one item from "What I would do next" and build it. The age-gap investigation is the most interesting.
3. Practise the answers in `INTERVIEW_GUIDE.md` out loud, without the notes.
