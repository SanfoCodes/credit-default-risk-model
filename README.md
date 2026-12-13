# Credit Default Risk Model

A probability-of-default model for a retail credit card portfolio: which customers are likely to miss next month's payment, how sure the model is, and why.

This is the kind of model a data scientist on a bank's credit risk team builds and maintains. The project covers the full path a bank would expect: data checks, features, a simple baseline, a stronger model, calibration, a business cut-off, explanations for individual decisions, a credit score, stability monitoring, and a fairness check.

## Contents

1. [The business problem](#the-business-problem)
2. [Results at a glance](#results-at-a-glance)
3. [Data](#data)
4. [Approach](#approach)
5. [Results in detail](#results-in-detail)
6. [Limitations](#limitations)
7. [How to run it](#how-to-run-it)
8. [Repository layout](#repository-layout)
9. [What I would do next](#what-i-would-do-next)

## The business problem

A bank that issues credit cards loses money when customers stop paying. It cannot wait until a customer is months behind, because by then most of the balance is hard to recover. So credit risk teams estimate, for every customer, the **probability of default (PD)** over the next period.

That one number is used in several places:

- **Early action:** contact customers who are likely to miss a payment, offer a payment plan, or pause a credit limit increase.
- **Credit decisions:** approve, decline or price a new product.
- **Provisions and capital:** banks set aside money for expected losses, calculated as PD x exposure x loss given default. A PD that is too low understates the loss.

Because the number feeds real decisions about people's credit, a bank's model has to do more than rank customers well. It has to be:

| Requirement | Why a bank cares | Where it is handled here |
|---|---|---|
| Good at ranking | Find the risky customers | ROC-AUC, Gini, KS, decile table |
| Calibrated | A predicted 20% should mean about 20 in 100 default | Calibration check, Brier score |
| Explainable | Customers and regulators can ask why | SHAP values and reason codes |
| Fair | Decisions must not depend on protected characteristics | Protected attributes excluded, group report |
| Stable | A model that drifts must be caught | Population Stability Index (PSI) |

**The question for this project:** using six months of card history, estimate each customer's probability of defaulting next month, and choose a cut-off for early action that keeps total cost low.

## Results at a glance

All figures are from the held-out test set of 4,800 customers the model never saw.

| | Logistic regression (baseline) | XGBoost (final) |
|---|---|---|
| ROC-AUC | 0.76 | **0.78** |
| Gini | 0.52 | **0.56** |
| KS | 0.41 | **0.43** |
| Brier score (lower is better) | 0.139 | **0.133** |

- **The riskiest 10% of customers default 72.5% of the time**, against a portfolio average of 22.1%. That is 3.3 times the average.
- **The riskiest 20% contain 52% of all defaults.**
- At the chosen cut-off, the model **catches 72% of defaulters while flagging 42% of customers**, and roughly halves the expected cost compared with taking no early action (0.57 against 1.11 cost units per customer, under the cost assumption below).
- **Recent repayment behaviour drives the predictions**: last month's repayment status and the worst delay in six months matter most.
- The model was **already well calibrated** before the calibration step, so that step changed almost nothing.
- **Outcomes for men and women are within one percentage point** of each other on every measure checked. The model is less even across age bands.

## Data

24,000 credit card customers of a bank in Taiwan, from the public "Default of Credit Card Clients" dataset (UCI Machine Learning Repository, CC BY 4.0). Each row has the credit limit, a few demographics, six months of repayment status, statement balances and payment amounts (April to September 2005), and whether the customer defaulted in October 2005.

- **22.1% of customers defaulted.** The classes are uneven but not extreme.
- **No missing values.** A few category codes are undocumented and were folded into "other". No rows were dropped.
- The raw file, its source and a column guide are in [`data/`](data/README.md).

The strongest single signal is visible before any modelling. Customers who paid on time last month default about 13 to 16% of the time. Customers two months late default about 69% of the time.

![Default rate by last month's repayment status](reports/figures/01_default_rate_by_status.png)

## Approach

### 1. Split first

The data is split 60% train, 20% validation and 20% test, keeping the default rate the same in each part. The validation set is used for early stopping, calibration and choosing the cut-off. The test set is used once, for the final numbers.

### 2. Features

Fifteen features, all built from information available at the end of September, so nothing leaks from the month being predicted. They fall into four groups a credit analyst would recognise:

| Group | Features | Idea |
|---|---|---|
| Delinquency | `PAY_1`, `PAY_2`, `PAY_3`, `max_delay_6m`, `months_late_6m`, `delay_trend` | Has the customer paid late, how badly, and is it getting worse? |
| Utilization | `utilization_last`, `utilization_avg_6m`, `utilization_max_6m`, `bill_growth` | How much of the limit is in use, and is the balance growing? |
| Payment behaviour | `pay_ratio_last`, `pay_ratio_avg`, `months_no_payment` | What share of each statement gets paid? |
| Account | `LIMIT_BAL`, `inactive_months` | Size of the line and how often the card is used |

One detail that is easy to get wrong: the payment made in a month settles the *previous* month's statement, so `PAY_AMT1` (paid in September) is compared with `BILL_AMT2` (the August bill).

### 3. Protected attributes are left out

Sex, marital status, age and education are **not** given to the model. A lender should not base a credit decision on them. They are kept aside and used only afterwards, to check how the model treats each group.

### 4. Two models

- **Logistic regression** on standardized features. Simple and transparent, and still the form of many production scorecards. It sets the bar.
- **XGBoost** with shallow trees (depth 3), a low learning rate and early stopping on the validation set. It stopped at 315 trees.

### 5. Calibration

A Platt calibrator (a one-variable logistic regression on the model's log-odds) is fitted on the validation set and checked on the test set.

### 6. A cut-off based on cost, not on 0.5

Missing a defaulter costs more than contacting a customer who would have paid anyway. This project assumes a **5 to 1** cost ratio. That ratio is an assumption for the exercise; a bank would use its own loss and contact-cost figures. The cut-off is the one with the lowest expected cost on the validation set.

### 7. Explanations, score and checks

- **SHAP values** show which features drive the model overall and for each customer. The top factors raising one customer's risk become plain-language **reason codes**.
- The PD is converted to a **credit score** (600 points at odds of 50 to 1, 20 points to double the odds) and a **risk grade** from A to E.
- **PSI** compares the score distribution between the training data and new data.
- A **group report** compares outcomes by sex and age band.

## Results in detail

### Ranking

XGBoost beats the baseline, but only by about two points of AUC. Most of the signal is in a handful of repayment features that a linear model can already use.

![ROC curve](reports/figures/02_roc_curve.png)

The training AUC is 0.80 against 0.78 on test, so the model is fitting a little noise but not much.

Sorting customers into ten equal groups by predicted risk shows the default rate falling steadily from the riskiest group to the safest:

![Default rate by decile](reports/figures/04_default_rate_by_decile.png)

| Decile | Default rate | Cumulative share of all defaults |
|---|---|---|
| 1 (riskiest) | 72.5% | 32.8% |
| 2 | 42.9% | 52.2% |
| 3 | 23.3% | 62.8% |
| 5 | 17.5% | 78.3% |
| 10 (safest) | 3.8% | 100% |

The full table is in [`reports/decile_table.csv`](reports/decile_table.csv).

### Calibration

Predicted and actual default rates sit close to the diagonal both before and after calibration. The Brier score is 0.133 either way. The calibration step is kept because it costs nothing and protects against drift after retraining, but for this model it was not needed.

![Calibration](reports/figures/03_calibration.png)

### The cut-off

The lowest expected cost on the validation set is at a predicted PD of **0.17**.

![Cost by threshold](reports/figures/05_cost_by_threshold.png)

Applied to the test set of 4,800 customers:

| | Flagged for early action | Not flagged |
|---|---|---|
| **Defaulted** | 766 | 295 |
| **Did not default** | 1,271 | 2,468 |

- 72.2% of defaulters are caught.
- 42.4% of all customers are flagged, and 37.6% of those flagged go on to default.
- Expected cost is 0.57 units per customer, against 1.11 if nobody is flagged.

The cut-off is low because a missed default is assumed to be five times as costly as a false alarm. A different cost ratio gives a different cut-off, and the cost curve is fairly flat between 0.12 and 0.25, so there is room to trade off workload against missed defaults.

### What drives the predictions

![Feature importance](reports/figures/06_feature_importance.png)

Last month's repayment status and the worst delay in six months dominate, followed by the credit limit and the number of months with no payment. Utilization matters, but less than delinquency.

Reason codes for three test customers ([`reports/reason_code_examples.csv`](reports/reason_code_examples.csv)):

| Case | Predicted PD | Score | Defaulted? | Main factors raising the risk |
|---|---|---|---|---|
| High risk | 87.6% | 431 | Yes | Two months late last month; worst delay of four months; no payment in five of six months |
| Medium risk | 27.0% | 516 | No | Worst delay of two months; low credit limit |
| Low risk | 4.3% | 577 | No | Nothing material |

### Score and risk grades

![Score distribution](reports/figures/07_score_distribution.png)

| Grade | Predicted PD | Share of customers | Actual default rate |
|---|---|---|---|
| A | under 5% | 3% | 4.9% |
| B | 5 to 10% | 29% | 7.8% |
| C | 10 to 20% | 33% | 15.3% |
| D | 20 to 40% | 19% | 23.5% |
| E | over 40% | 16% | 62.8% |

Actual default rates rise with every grade and land inside or close to each grade's range.

![Default rate by grade](reports/figures/08_default_rate_by_grade.png)

### Stability

The PSI between training and test scores is 0.002, and every feature is under 0.01. Anything under 0.10 counts as stable. This is expected here, because both sets come from the same snapshot. The value of the check is that the same function can be pointed at next month's data.

### Fairness check

The model never saw sex or age. At the 0.17 cut-off on the test set:

| Group | Customers | Actual default rate | Flagged | Defaulters caught | Good customers flagged |
|---|---|---|---|---|---|
| Female | 2,904 | 21.1% | 42.1% | 72.3% | 34.1% |
| Male | 1,896 | 23.6% | 42.9% | 72.0% | 33.9% |
| Age 21 to 29 | 1,552 | 22.4% | 47.2% | 76.9% | 38.6% |
| Age 30 to 39 | 1,799 | 19.8% | 38.4% | 66.9% | 31.4% |
| Age 40 to 49 | 1,026 | 23.6% | 41.8% | 73.6% | 32.0% |
| Age 50 and over | 423 | 27.4% | 43.7% | 71.6% | 33.2% |

- **By sex**, every measure is within one percentage point.
- **By age**, the model is less even. Good customers aged 21 to 29 are flagged more often (38.6%) than those aged 30 to 39 (31.4%). For customers aged 50 and over, the model predicts 24.4% on average while 27.4% actually default, so it understates their risk.

Leaving a protected attribute out of the model does not guarantee equal outcomes, because other features can carry the same information. The age gap is the finding in this project most worth investigating before any real use. The full table is in [`reports/group_report.csv`](reports/group_report.csv).

## Limitations

- **One snapshot, from Taiwan, in 2005.** The numbers show the method works on this data. They do not transfer to a Canadian portfolio today.
- **No out-of-time test.** The data has no dates per customer, so the split is random. A bank would train on earlier months and test on later ones, which usually gives lower scores.
- **The cost ratio is assumed.** The 5 to 1 figure drives the cut-off and the cost saving. Different costs give different answers.
- **Existing customers only.** Everyone in the data already has a card, so this is a behavioural model. Scoring new applicants raises a separate problem (no outcome is ever observed for the people who were declined).
- **Default is defined by the dataset.** The source does not spell out the definition beyond "default payment next month".
- **Only 15 features from one product.** A bank would add bureau data, income, other products and tenure.
- **Reason codes come from SHAP on the boosted model.** They explain the model, not the cause of a customer's difficulty.

## How to run it

Requires Python 3.10 or newer.

```bash
git clone https://github.com/SanfoCodes/credit-default-risk-model.git
cd credit-default-risk-model
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python run_pipeline.py           # about a minute; rewrites everything in reports/
python -m pytest -q              # 9 checks on the features, metrics and score scaling
```

The pipeline prints the test metrics and writes:

- `reports/metrics.json`: every headline number in this README
- `reports/*.csv`: decile table, grade table, feature importance, reason codes, group report
- `reports/figures/*.png`: the eight charts
- `models/pd_model.joblib`: the fitted model, calibrator and cut-off (not committed)

Results were produced with pandas 3.0, scikit-learn 1.9, XGBoost 3.4 and SHAP 0.54. Other versions can shift the numbers slightly.

## Repository layout

```
credit-default-risk-model/
├── run_pipeline.py        runs every step in order
├── src/
│   ├── config.py          paths, seed, cost assumption, score scaling
│   ├── data.py            load, clean, split
│   ├── features.py        the 15 features, with a plain-language note for each
│   ├── train.py           logistic regression, XGBoost, Platt calibrator
│   ├── metrics.py         Gini, KS, decile table, expected cost, PSI
│   ├── explain.py         SHAP values, feature importance, reason codes
│   ├── scorecard.py       PD to score, risk grades
│   ├── fairness.py        outcomes by group
│   └── plots.py           the charts
├── tests/test_project.py  checks on features, metrics and score scaling
├── data/                  raw file, source and column guide
├── reports/               metrics, tables, figures, model card
└── docs/                  interview guide and study plan
```

Further reading in this repo:

- [`reports/MODEL_CARD.md`](reports/MODEL_CARD.md): a one-page summary in the format model risk teams use
- [`docs/INTERVIEW_GUIDE.md`](docs/INTERVIEW_GUIDE.md): the questions this project invites, with answers
- [`docs/STUDY_PLAN.md`](docs/STUDY_PLAN.md): a path through the code, with exercises

## What I would do next

1. **Investigate the age gap**: check calibration within each age band and test whether a feature is standing in for age.
2. **Out-of-time validation** on a dataset with dates, and PSI tracked month by month.
3. **Monotonic constraints** in XGBoost, so that, for example, a longer delay can never lower the predicted risk. Banks often require this.
4. **A weight-of-evidence scorecard** from the logistic model, to compare a fully transparent scorecard against the boosted model.
5. **Real cost figures** for the cut-off: exposure at default, loss given default, and the cost of a contact.
