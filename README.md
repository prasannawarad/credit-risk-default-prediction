# Credit Risk Modeling & Default Prediction Pipeline

End-to-end supervised learning on loan records: the notebook frames default prediction as a classification problem, walks through EDA and preprocessing, trains several pipelines with **SMOTE inside cross-validation**, and compares models on the held-out test set. It also includes **Random Forest threshold tuning** on a validation slice, **PCA + K-Means** as exploratory clustering (not fed to classifiers), and interpretation plots (coefficients, importances, partial dependence).

---

## Project overview

- **Goal:** Predict binary `Default` from applicant and loan attributes while handling strong class imbalance (~88% non-default vs. ~12% default in the full table).
- **Workflow (as run in the notebook):** data load and EDA → feature engineering and encoding → stratified train / validation / test splits → `RandomizedSearchCV` (30 iterations, stratified 5-fold, `roc_auc` scoring, `random_state=123`) for each model with **SMOTE** in the pipeline → test-set evaluation → optional RF threshold calibration → consolidated metrics table and charts.

---

## Tech Stack

| Category | Tools |
|----------|-------|
| Language | Python 3 |
| ML & Modeling | scikit-learn, XGBoost, imbalanced-learn |
| Data Processing | Pandas, NumPy |
| Visualization | Matplotlib, Seaborn |
| Imbalance Handling | SMOTE (imblearn) |
| Clustering | PCA, K-Means (sklearn) |
| Environment | Jupyter Notebook |
| Version Control | Git, GitHub |

---

## Dataset

Executed load (see notebook):

| Item | Value |
|------|--------|
| Source file | `Loan_default.csv` (path in the notebook is configurable) |
| Shape | **255,347 rows × 18 columns** |
| Missing values | **None** (all columns complete in the run shown) |
| Target | `Default` (0 = no default, 1 = default) |

**Class counts (training split, from printed output):** class `0`: **180,555**; class `1`: **23,722** (~**11.6%** positives in train).  
**Test split:** **51,070** rows — class `0`: **45,139**, class `1`: **5,931**.

After preprocessing, the modeling matrix has **30** numeric features (`pd.get_dummies(..., drop_first=True)` on the encoded frame).

---

## Preprocessing & feature engineering

Steps aligned with the notebook code and markdown:

1. **Identifier:** `LoanID` dropped for modeling.
2. **Categoricals:** one-hot encoded with first category dropped (`drop_first=True`).
3. **Six engineered features** (computed before encoding the final modeling frame in the main EDA cell; the train pipeline uses the encoded design matrix):
   - `LoanToIncomeRatio` = `LoanAmount` / `Income`
   - `CreditPerLine` = `CreditScore` / (`NumCreditLines` + 1)
   - `EmploymentToTermRatio` = `MonthsEmployed` / (`LoanTerm` with 0 terms guarded)
   - `InterestBurden` = `InterestRate` × `LoanTerm`
   - `DebtBurdenIndex` = `DTIRatio` × `LoanAmount`
   - `ShortTermLoanFlag` = 1 if `LoanTerm` ≤ 24 else 0
4. **Splits:** stratified **80/20** train–test (`random_state=42`), then **15%** of the training rows held out as **validation** for Random Forest threshold search (stratified, same seed).
5. **Shapes executed:** training **(204,277 × 30)**, validation **(30,642 × 30)**, test **(51,070 × 30)**.
6. **Imbalance handling:** **SMOTE** (`random_state=42`) inside each model’s **`imblearn.pipeline.Pipeline`**, so synthetic samples are built only from the **training fold** during cross-validation (no SMOTE on the raw pre-split dataframe in the modeling section).
7. **Scaling:** **StandardScaler** is used in the **KNN** pipeline after SMOTE; tree/linear/XGB pipelines follow the notebook’s definitions.
8. **Hyperparameter search:** **RandomizedSearchCV**, **`n_iter=30`**, **`StratifiedKFold(n_splits=5, shuffle=True, random_state=123)`**, **`scoring="roc_auc"`**.

---

## Models trained

All of the following are fitted in the notebook with the shared search setup above:

| Model | Role |
|-------|------|
| **Logistic Regression** | Elastic-net style penalties (`solver="saga"`, search over `C`, `l1_ratio`, `penalty`) |
| **Random Forest** | Search over trees, depth, splits, leaves, `max_features` |
| **Gradient Boosting** | `sklearn.ensemble.GradientBoostingClassifier` |
| **XGBoost** | `xgboost.XGBClassifier` with searched depth, `learning_rate`, `gamma`, `reg_alpha`, etc. |
| **KNN** | `KNeighborsClassifier` with SMOTE → scaler → KNN; `n_neighbors` searched (best run: **K = 29**, mean CV ROC-AUC **0.6600**) |

---

## Test-set results (from executed cells)

Metrics below use the **held-out test set (51,070 rows)** at the **default 0.5 probability threshold** for each tuned estimator, except where noted for Random Forest threshold tuning.

### Per-model evaluation blocks (`evaluate_model` output)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|-------|----------|-----------|--------|-----|---------|
| Logistic Regression | 0.8191 | 0.2458 | 0.2696 | 0.2572 | 0.6505 |
| Random Forest | 0.8763 | 0.3933 | 0.1202 | 0.1841 | 0.7208 |
| Gradient Boosting | 0.8842 | 0.5080 | 0.0959 | 0.1614 | 0.7394 |
| **XGBoost** | **0.8857** | 0.5517 | 0.0855 | 0.1480 | **0.7414** |
| KNN | 0.8497 | 0.2537 | 0.1516 | 0.1898 | 0.6649 |

### Consolidated table (includes PR-AUC; printed DataFrame in the notebook)

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | PR-AUC |
|-------|----------|-----------|--------|----------|---------|--------|
| Logistic Regression | 0.8191 | 0.2458 | 0.2696 | 0.2572 | 0.6505 | 0.2141 |
| Random Forest | 0.8763 | 0.3933 | 0.1202 | 0.1841 | 0.7208 | 0.2641 |
| Gradient Boosting | 0.8842 | 0.5080 | 0.0959 | 0.1614 | 0.7394 | 0.3036 |
| **XGBoost** | **0.8857** | 0.5517 | 0.0855 | 0.1480 | **0.7414** | **0.3077** |
| KNN | 0.8497 | 0.2537 | 0.1516 | 0.1898 | 0.6649 | 0.1977 |

**Best models by metric (from printed summary):**

- Highest **ROC-AUC** & **PR-AUC** & **accuracy:** **XGBoost** (ROC-AUC **0.7414**, PR-AUC **0.3077**, accuracy **0.8857**).
- Highest **recall** at 0.5 threshold: **Logistic Regression** (recall **0.2696**).

### Random Forest — validation-based threshold (separate printed evaluation)

Using the F1-optimal probability threshold on validation (**≈0.273** on test; validation F1 **≈0.3246** at that search), test outputs include:

- **ROC-AUC (unchanged ranking):** **0.7207656580476016**
- **Accuracy:** **0.76** (classification report)
- **Precision / recall (class 1):** **0.24 / 0.51**

Confusion matrix at that threshold (as printed): `[[35829, 9310], [2934, 2997]]`.

---

## Setup

**Repository layout**

```
├── credit_risk_default_prediction.ipynb
├── requirements.txt
├── .gitignore          # includes *.docx
└── README.md
```

**Environment**

```bash
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

**Data:** place `Loan_default.csv` in the project directory (or update `DATA_PATH` in the notebook to match your machine).

**Run:** open `credit_risk_default_prediction.ipynb` in Jupyter and execute top-to-bottom to reproduce the numbers above.

---

## Authors

Prasanna Kailash Warad
