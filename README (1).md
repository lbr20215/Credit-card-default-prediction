# Credit Card Default Prediction

Predicting whether a credit card client will miss next month's payment, using the UCI "Default of Credit Card Clients" dataset (30,000 clients in Taiwan, April–September 2005).

The project compares an interpretable baseline (logistic regression) with stronger non-linear models (Random Forest, XGBoost, LightGBM and a small neural network). It looks beyond accuracy at **probability quality**: calibration, log-loss and the Brier score, because a bank cares about *how likely* a default is, not only a yes/no label.

## Key questions

1. Which information (payment history, credit limit, bills, demographics) best signals default?
2. How much better are non-linear models than logistic regression?
3. Can the model's probabilities be trusted and turned into risk tiers?
4. Does removing highly correlated features make logistic regression more stable and easier to interpret?

## Dataset

| Item | Detail |
|---|---|
| Source | [UCI Machine Learning Repository](https://archive.ics.uci.edu/ml/datasets/default+of+credit+card+clients) (also on [Kaggle](https://www.kaggle.com/datasets/uciml/default-of-credit-card-clients-dataset)) |
| Rows / columns | 30,000 / 25 |
| Target | `default.payment.next.month` (1 = default) |
| Class balance | 22.1 % default, 77.9 % no default |
| Missing values | none |

Main variables: credit limit (`LIMIT_BAL`), demographics (`SEX`, `EDUCATION`, `MARRIAGE`, `AGE`), six months of repayment status (`PAY_0`–`PAY_6`), bill amounts (`BILL_AMT1–6`) and payment amounts (`PAY_AMT1–6`).

> The data file is **not** included in this repository. Download `UCI_Credit_Card.csv` from one of the links above and place it in the same folder as the notebook.

## What the notebook does

1. **Data checks**: missing values, class imbalance, exploratory plots.
2. **Cleaning**: undocumented category codes in `EDUCATION` (0, 5, 6) and `MARRIAGE` (0) are merged into "others".
3. **Preprocessing**: stratified 80/20 train/test split, scaling for numeric features and one-hot encoding for nominal ones, all fitted on training data only (no leakage).
4. **Logistic regression**: a baseline, a one-hot version, and a **decorrelated version** that drops one feature from every pair with |r| ≥ 0.80 (the filter is part of the pipeline, so it is re-learned inside each cross-validation fold). Coefficients and variance inflation factors (VIF) are compared before and after.
5. **Other models**: Random Forest, XGBoost, LightGBM, and a multi-layer perceptron.
6. **Evaluation**: 5-fold stratified cross-validation, hold-out ROC-AUC, log-loss, Brier score, ROC and calibration curves, confusion matrices, and predicted-probability density plots.
7. **Risk tiers**: converting predicted probabilities into descriptive risk bands.

## Results (hold-out test set)

| Model | CV AUC (mean) | Test AUC | Log-loss | Brier |
|---|---|---|---|---|
| XGBoost | 0.782 | 0.786 | 0.427 | 0.134 |
| LightGBM | 0.781 | 0.785 | 0.427 | 0.134 |
| Random Forest | 0.779 | 0.780 | 0.431 | 0.135 |
| Neural network (MLP) | 0.768 | 0.773 | 0.433 | 0.136 |
| Logistic regression (one-hot) | 0.721 | 0.728 | 0.463 | 0.145 |
| Logistic regression (decorrelated) | *fill in after running* | *fill in* | *fill in* | *fill in* |

**Take-aways**

- Recent repayment status (`PAY_0`) is by far the strongest signal: clients two months late have a default rate near 69 %, versus roughly 13–17 % for clients paying on time.
- Tree-based models gain about 0.05 AUC over logistic regression, so there are useful non-linear effects.
- The six `BILL_AMT` columns are almost copies of each other (r ≈ 0.80–0.95), which makes logistic-regression coefficients unstable. Removing the redundant ones keeps accuracy about the same and makes the coefficients easier to read.
- At the default 0.50 threshold, recall for defaulters is low (about 0.22 for logistic regression). Threshold tuning or class weighting is a natural next step.

## Repository structure

```
.
├── Credit_cards_default_decorrelated.ipynb   # main notebook
├── requirements.txt                          # Python packages
├── README.md
└── UCI_Credit_Card.csv                       # download separately (not tracked)
```

## How to run

```bash
# 1. Clone the repository
git clone https://github.com/<your-username>/<repository-name>.git
cd <repository-name>

# 2. (Optional) create a virtual environment
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# 3. Install packages
pip install -r requirements.txt

# 4. Put UCI_Credit_Card.csv next to the notebook, then start Jupyter
jupyter notebook
```

Open the notebook and choose **Run All**. The notebook first looks for the path set in `DATA_PATH` and falls back to `UCI_Credit_Card.csv` in the current folder.

## Ideas for future work

- Replace the `BILL_AMT` / `PAY_AMT` blocks with engineered features: credit utilization, payment-to-bill ratio, mean and maximum delay.
- Tune the decision threshold or use cost-sensitive learning for better recall on defaulters.
- Use quantile-based risk tiers and calibrate probabilities (Platt or isotonic).
- Explain models with permutation importance or SHAP.

## References

1. UCI Machine Learning Repository: [Default of Credit Card Clients](https://archive.ics.uci.edu/ml/datasets/default+of+credit+card+clients) (open access, CC BY 4.0).
2. Yeh, I. C., & Lien, C. H. (2009). The comparisons of data mining techniques for the predictive accuracy of probability of default of credit card clients. *Expert Systems with Applications*, 36(2), 2473–2480.
3. [scikit-learn documentation](https://scikit-learn.org/stable/): pipelines, calibration, metrics.
4. [XGBoost](https://xgboost.readthedocs.io/) and [LightGBM](https://lightgbm.readthedocs.io/) documentation.

## License

Code: MIT License (see `LICENSE`). The dataset has its own license, see the UCI page.

## Author

[Your name], [your university / contact or GitHub profile]
