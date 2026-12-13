# Interview guide

Questions this project invites, with short answers grounded in what the code does and the numbers it produced. Use them as a starting point and put them in your own words.

## The two-minute walkthrough

> I built a probability-of-default model for a credit card portfolio, the kind of model a bank uses to spot customers likely to miss a payment. I used public data on 24,000 cardholders with six months of history. I engineered 15 features around delinquency, utilization and payment behaviour, left out protected attributes, and compared a logistic regression baseline with XGBoost. XGBoost reached an AUC of 0.78 on held-out data against 0.76 for the baseline. The riskiest tenth of customers defaulted 72% of the time, more than three times the average. I picked the cut-off by expected cost instead of 0.5, added SHAP reason codes for individual decisions, converted the output to a credit score, and checked stability and fairness. The fairness check found the model even by sex but uneven by age, which is what I would look into next.

## Business understanding

**Why does a bank need this model?**
To act before a loss happens, to make credit decisions, and to estimate expected losses for provisions. Expected loss is PD times exposure times loss given default, so the PD has to be an accurate probability, not only a ranking.

**Why not flag everyone above 50%?**
Because the two mistakes cost different amounts. A missed default costs far more than an unnecessary call. With a 5 to 1 cost assumption the best cut-off was 0.17. At 0.5 the model catches only 40% of defaulters, against 72% at 0.17.

**How would this be used day to day?**
The score runs monthly. Customers above the cut-off go to an early-action queue, ordered by risk. Collections capacity decides how far down the list the team can go, which is why the decile table matters: the top two deciles hold 52% of defaults.

## Data and features

**How did you avoid leakage?**
Every feature uses only data up to September, and the target is October. The split is done before anything is fitted, and calibration and the cut-off use the validation set, never the test set.

**What is the weakness of your validation?**
The data is one snapshot with no customer dates, so the split is random. A bank would test on later months than it trained on. Performance usually drops out of time, so 0.78 is likely optimistic.

**Which features mattered most?**
Last month's repayment status and the worst delay in six months, then the credit limit and months with no payment. Recent behaviour beats everything else.

**Why did you exclude age, sex, marital status and education?**
A lender should not base credit decisions on protected characteristics. I kept them aside to audit the model afterwards.

## Modelling

**Why a logistic regression baseline?**
It is transparent and is still what many scorecards are. It also tells you how much the complex model adds. Here it added about two points of AUC, which is an honest finding: most of the signal is simple.

**Would you deploy XGBoost or the logistic model?**
It depends on what the gain is worth against the extra explanation and validation work. Two points of AUC on a large portfolio can be worth a lot, but a bank might still choose the simpler model, or use XGBoost with monotonic constraints.

**How did you control overfitting?**
Shallow trees, a minimum child weight, row and column sampling, a low learning rate and early stopping. Train AUC was 0.80 against 0.78 on test.

**What do Gini and KS mean?**
Gini is 2 times AUC minus 1, the same information on the scale credit teams use. KS is the largest gap between the share of defaulters and the share of good customers captured as you move the cut-off. Here it is 0.43.

**What is calibration and did you need it?**
Calibration means a predicted 20% corresponds to about 20% actually defaulting. I fitted a Platt calibrator on validation data. The Brier score was 0.133 before and after, so the model was already calibrated. I kept the step because it is cheap and protects against drift after retraining.

## Explainability and fairness

**What is a SHAP value?**
For one customer, it is how much one feature pushed the prediction above or below the average. The values for all features add up to the prediction.

**What are reason codes?**
The top features raising a customer's risk, in plain language. Lenders have to be able to explain a decision to the customer.

**Is the model fair?**
By sex, every measure I checked was within one percentage point. By age it was less even: good customers aged 21 to 29 were flagged 38.6% of the time against 31.4% for ages 30 to 39, and risk was understated for customers over 50. Removing a protected attribute does not remove its influence, because other features can carry it.

**What would you do about the age gap?**
Check calibration within each age band, look for features acting as a stand-in for age, and discuss with risk and compliance whether the difference reflects real behaviour or a problem with the model.

## Monitoring

**How would you know the model has gone stale?**
Population Stability Index on the score and each feature every month. Under 0.10 is stable, 0.10 to 0.25 is a warning, above 0.25 needs action. Then AUC, KS and calibration once outcomes arrive.

**What would make you retrain?**
A PSI breach, calibration drifting within risk grades, or a change in the business such as a new product or policy.

## Honest limits

**What can this project not claim?**
It is 2005 data from Taiwan, a random split, an assumed cost ratio and only existing customers. It shows the method, not a production result.

**What did you find that surprised you?**
Two things: the boosted model beat logistic regression by less than expected, and calibration made no difference.
