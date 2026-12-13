# Model card: credit card probability-of-default model

| | |
|---|---|
| **Purpose** | Estimate the probability that an existing credit card customer defaults on next month's payment, to prioritise early action |
| **Model** | XGBoost classifier (315 trees, depth 3) with a Platt calibrator |
| **Baseline** | Logistic regression on the same features |
| **Inputs** | 15 features from six months of repayment status, statement balances, payments and the credit limit |
| **Excluded inputs** | Sex, marital status, age, education |
| **Output** | Probability of default, a credit score (higher is safer), and a risk grade A to E |
| **Training data** | 14,400 customers, public "Default of Credit Card Clients" data (Taiwan, 2005) |
| **Validation data** | 4,800 customers, used for early stopping, calibration and the cut-off |
| **Test data** | 4,800 customers, used once for the figures below |

## Performance on the test set

| Metric | Value |
|---|---|
| ROC-AUC | 0.7775 |
| Gini | 0.555 |
| KS | 0.431 |
| PR-AUC | 0.558 |
| Brier score | 0.133 |
| Default rate in the riskiest decile | 72.5% (portfolio 22.1%) |
| Share of defaults in the riskiest two deciles | 52.2% |

## Decision rule

Flag customers with a predicted PD of 0.17 or higher. Chosen on the validation set to minimise expected cost, assuming a missed default costs five times a false alarm. On the test set this flags 42.4% of customers and catches 72.2% of defaulters.

## Checks

| Check | Result |
|---|---|
| Overfitting | Train AUC 0.804 against test 0.778 |
| Calibration | Predicted and actual default rates are within about four percentage points in every risk grade |
| Stability | PSI of the score between train and test is 0.002 (stable is under 0.10) |
| Fairness by sex | Flag rate, catch rate and false-alarm rate within one percentage point |
| Fairness by age | Uneven: good customers aged 21 to 29 are flagged more often (38.6%) than those aged 30 to 39 (31.4%); risk is understated for customers aged 50 and over |

## Not suitable for

- Any real credit decision. The data is a 2005 snapshot from one bank in Taiwan.
- Scoring new applicants. The model was built on existing customers only.
- Use without an out-of-time validation and a review of the age findings.

## Monitoring plan if this were deployed

- PSI on the score and on each feature every month. Investigate above 0.10, act above 0.25.
- AUC, KS and calibration by grade once outcomes are known.
- The group report every quarter.
- Retrain when PSI or calibration breaches its limit, not on a fixed calendar alone.
