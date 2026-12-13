# Data

`raw/credit_card_default.csv` holds 24,000 credit card customers of a bank in Taiwan, with six months of history (April to September 2005) and a flag for whether each customer defaulted on the October 2005 payment.

## Source and licence

- Original dataset: "Default of Credit Card Clients", UCI Machine Learning Repository, https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients (30,000 customers, licence CC BY 4.0).
- Paper: Yeh, I. C., & Lien, C. H. (2009). The comparisons of data mining techniques for the predictive accuracy of probability of default of credit card clients. *Expert Systems with Applications*, 36(2), 2473-2480.
- This file is the 24,000-row sample of that dataset distributed with the PyCaret library (https://github.com/pycaret/pycaret, `datasets/credit.csv`). It is used unchanged.

## Columns

| Column | Meaning |
|---|---|
| `LIMIT_BAL` | Credit limit in New Taiwan dollars |
| `SEX` | 1 = male, 2 = female |
| `EDUCATION` | 1 = graduate school, 2 = university, 3 = high school, 4 = other (0, 5, 6 are undocumented) |
| `MARRIAGE` | 1 = married, 2 = single, 3 = other (0 is undocumented) |
| `AGE` | Age in years |
| `PAY_1` to `PAY_6` | Repayment status, September back to April: -2 = no card use, -1 = paid in full, 0 = paid the minimum, 1 to 8 = months late |
| `BILL_AMT1` to `BILL_AMT6` | Statement balance, September back to April |
| `PAY_AMT1` to `PAY_AMT6` | Amount paid, September back to April |
| `default` | 1 = defaulted on the October 2005 payment |
