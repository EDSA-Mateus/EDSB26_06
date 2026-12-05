# ESDB26_06 - Telco Customer Churn Analysis

This project addresses customer churn prediction and retention management using the **Telco Customer Churn** dataset. The goal is to build a machine learning pipeline that classifies existing customers as *Churned* vs. *Stayed* and prioritizes retention interventions based on estimated churn risk.

---

## Table of Contents
 
- [1. Project Overview](#1-project-overview)
- [2. Quick Start](#2-quick-start)
- [3. Group Information](#3-group-information)
- [4. Repository Structure](#4-repository-structure)
- [5. Pipeline at a Glance](#5-pipeline-at-a-glance)
- [6. Feature Engineering](#6-feature-engineering)
- [7. Feature Selection](#7-feature-selection)
- [8. Modeling, testing and deployment](#8-modeling-testing-and-deployment)
- [9. Why the probabilities are calibrated](#9-why-the-probabilities-are-calibrated)
- [10. The decision-support app](#10-the-decision-support-app)
- [11. Results of the last recorded run](#11-results-of-the-last-recorded-run)
- [12. Limitations](#12-limitations)

---

## 1. Project Overview
 
The Head of Customer Retention has a limited budget for retention actions and needs to know which existing
customers should receive an intervention and how to prioritise them. A churn score on its own is not enough:
a customer with a high churn probability but a very low monthly charge may not be worth the cost of a call.
 
This project answers that question in two layers:
 
1. **A churn model** (XGBoost, 15 features) that estimates, for each customer, the probability of leaving.
2. **A decision layer** that turns that probability into money:
   `expected gain = P(churn) × P(action works) × value at risk − cost of the action`.
   Customers are ranked by expected gain, placed in a risk × value matrix, and given a recommended action.
   The team only contacts customers whose expected gain is positive, up to its contact budget.
Both layers are delivered through a **Gradio web app** where the retention team can score one customer or upload
a whole list.


 
| ROC AUC | PR AUC | Precision | Recall | F1 |
| :---: | :---: | :---: | :---: | :---: |
| 0.908 | 0.733 | 0.614 | 0.713 | 0.659 |
 
At the chosen threshold the model catches **71% of the customers who leave**; of every 10 customers it flags, about **6 actually leave** (the base churn rate is 21%).
 
---

## 2. Quick Start
 
### 2.1. Set up the environment
 
```bash
git clone <repository-url>
 
python -3.13 -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate
 
pip install -r requirements.txt
```

 
### 2.2. Run the app (uses the model already saved in `models/`)

From the project root (the folder that contains `run_app.py`, `app/` and `src/`):
 
```bash
python run_app.py
# or, equivalently
python -m run_app
```
 
Open the address printed in the terminal (by default <http://127.0.0.1:7860>).
 
- **Single customer** tab: fill in the 15 fields and click *Analyze customer*.
- **Customer list** tab: upload a CSV with the input columns (optional `Customer ID`) and the number of customers the team can contact. `teste_lista.csv` is a ready-made example.
- **How to read the results** tab: explanation of the scores, the matrix and the assumptions.

### 2.3. Re-train from scratch (optional)
 
Run the notebooks **in order**, each from top to bottom with a fresh kernel:
 
| Order | Notebook | Produces |
| :---: | :--- | :--- |
| 1 | `01_eda.ipynb` | Data understanding, quality checks, profiling report |
| 2 | `02_engineering.ipynb` | Train/test split (`data/train_test_split/`), engineered features, selected feature sets (`data/modeling/`) |
| 3 | `03_modeling.ipynb` | Model comparison with nested cross-validation (`notebooks/outputs/classification_models/`) |
| 4 | `04_testing.ipynb` | Final model, threshold, calibration, train/val/test comparison, saved model in `models/` |
 
Re-running notebook 04 overwrites the files in `models/` (the previous version is copied to
`models/backup/<timestamp>/` first). Restart the app afterwards so it loads the new model.
 
---

## 3. Group Information
**Group Name:** EDSB26_G6

| Student Name | Student ID |
| :--- | :--- |
| **Student 1** | 20251635 (Tiago Mateus) |
| **Student 2** | 20251108 (Nuno Filipe) | 
| **Student 3** | 20250977 (João Carvalho) |
| **Student 4** | 20250984 (Beatriz Farreca) |

---

## 4. Repository Structure
 
```text
EDSB26_G6/
│
├── run_app.py                         # Starts the app (python app.py); the app itself is in app/
├── teste_lista.csv                # Example customer list for the app (20 test customers)
├── requirements.txt
├── README.md
│
├── app/                           # Gradio decision-support app (loads models/, never retrains)
│   ├── __init__.py                # Short map of the modules below
│   ├── __main__.py                # Entry point (python -m app): loads the artifacts and launches the interface
│   ├── settings.py                # Paths and business assumptions (cost, success rate, horizon, currency, budget)
│   ├── artifacts.py               # Loads, once, everything notebook 04 saved in models/
│   ├── scoring.py                 # Reads and checks the inputs (form or CSV), then scores them with src/decision.py
│   ├── campaign.py                # Who to contact within the budget, and what the campaign is worth
│   ├── texts.py                   # Markdown texts shown to the user
│   ├── charts.py                  # Risk × value decision-matrix charts
│   ├── workflows.py               # What each tab does, from inputs to outputs
│   └── ui.py                      # Gradio layout and buttons (no calculations)
│
├── data/
│   ├── <raw Excel files>          # Demographics, Location, Population, Services, Status
│   ├── train_test_split/
│   │   ├── train.csv              # 80% stratified split, all raw columns + Churn Value
│   │   └── test.csv               # 20% held-out test set (used once, in notebook 04)
│   └── modeling/
│       ├── X_train_keep_data.csv  # 15 selected features + target (used in 03)
│       └── X_train_all_data.csv   # 37 features after filtering + target (benchmark in 03)
│
├── notebooks/
│   ├── 01_eda.ipynb               # Exploratory data analysis and data quality checks
│   ├── 02_engineering.ipynb       # Split, feature engineering, clustering, feature selection
│   ├── 03_modeling.ipynb          # Model comparison (LR, RF, XGBoost, Kumo Tabular)
│   ├── 04_testing.ipynb           # Final model, honest validation, test, calibration, saving
│   ├── telco_report.html          # ydata-profiling report (generated by 01)
│   └── outputs/
│       ├── plots/                 # Clustering plots (elbow, histograms, scatter by cluster)
│       └── classification_models/ # Per-model CV scores, per-fold scores, best params, HTML chart
│
├── src/
│   ├── data_loader.py             # Reads and merges the 5 source tables; CSV import helper
│   ├── helper_functions.py        # Split, CSV saving, EDA plots, evaluation metrics
│   ├── feature_engineer.py        # preprocessing() + feature_engineer(): THE pipeline used everywhere
│   ├── unsupervised.py            # KMeans / K-Prototypes: choose k, describe clusters, fit/predict
│   ├── feature_selection.py       # Chi-square, variance, correlation, RFE, Lasso, Decision Tree
│   ├── model_testing.py           # Nested CV comparison of 4 models + metric chart
│   └── decision.py                # Calibration, shared prediction function, expected gain, risk × value matrix
│
└── models/                        # Written by notebook 04, read by the app
    ├── final_model.joblib         # Trained XGBoost
    ├── feature_engineer_saved.joblib  # Everything feature_engineer learned on train (edges, clusters, encoder, scaler)
    ├── config.joblib              # Threshold, features, calibrator, input columns, defaults, metrics, params
    ├── metrics_train_val_test.csv # The train / validation / test comparison table
    └── backup/                    # Previous versions, one folder per re-training
```
 
---
 
## 5. Pipeline at a Glance
 
```text
 5 Excel tables ──merge──► 7,043 customers
        │
        ▼
 Stratified 80/20 split (random_state=42)  ──────────────────────────────┐
        │                                                                │
        ▼                                                                ▼
 TRAIN (4,795 after preprocessing)                          TEST (1,197 after preprocessing)
        │                                                          [locked until the end]
        ├─ preprocessing(): remove Joined + tenure ≤ 3, fill missing     │
        ├─ feature_engineer(): fit → 15 features + "saved" dict          │
        ├─ 5-fold CV, feature_engineer refitted INSIDE each fold         │
        │     └─► out-of-fold predictions = VALIDATION                   │
        │            ├─► threshold (max F1)                              │
        │            └─► calibrator (logistic on the logit)              │
        ├─ final XGBoost fitted on all of TRAIN                          │
        │                                                                │
        └──────────────────► predict TEST once ◄─────────────────────────┘
                                   │
                                   ▼
                 train vs validation vs test comparison
                                   │
                                   ▼
                 models/  ──►  app/  ──►  src/decision.py
                              (same prediction function as notebook 04)
```
 
---

## 6. Feature Engineering

### 6.1. Features dropped

| Drop | Keep | Why |
| :--- | :--- | :--- |
| Customer Status, Churn Label | Churn Value | Target Value |
| Churn Category, Churn Reason, CLTV, Satisfaction Score, Churn Score | --- | Post Churn/possible leakage | 
| Customer ID, ID | --- | Identifiers |
| Count, Quarter, Country, State | --- | Constants |
| Under 30, Senior Citizen | Age | Same Information |
| Dependents | Number of Dependents | Same Information |
| Referred a Friend | Number of Referrals | Same Information |
| Lat Long, Latitude, Longitude | --- | Too many distinct values |
| Zip Code, City | Population (then replaced by `population_density_tier`) | Same Information |
| Total Revenue | Total Charges, Total Extra Data Charges, Total Long Distance Charges | Same Information |

---

### 6.2. Engineered features

To boost the predictive performance of the models, several variables were created in `src/feature_engineer.py` and
grouped by business categories. Below is how each one is calculated and its analytical purpose:

1. **Financial Features**

`extra_charges_ratio` = (Total Extra Data Charges + Total Long Distance Charges) ÷ Total Charges. Captures "bill shocks" caused by extra fees. Customers who accumulate frequent extra charges tend to develop frustration, making them vulnerable to competitor offers.

`historical_charge` = Total Charges ÷ Tenure in Months. The average monthly bill over the whole relationship; compared with the current Monthly Charge, it signals price changes over time.

`tenure_charge_product` = Tenure in Months × Monthly Charge. Estimates cumulative customer value over time, distinguishing long-term high-revenue customers from very recent ones.

2. **Service Bundling**

`total_services` = number of optional services subscribed (security, backup, device protection, tech support, streaming, phone, multiple lines, internet). Measures "lock-in": the more services, the higher the barrier to cancel.

`data_usage_efficiency` = Avg Monthly GB Download ÷ Monthly Charge (GB per dollar). Identifies imbalances in perceived value (e.g., heavy users paying very little vs. users paying high fees with low consumption).

3. **Tenure & Contract**

`tenure_groups`: tenure in four bands (A: 0–12, B: 13–24, C: 25–48, D: 49+ months). Captures the "early churn" phenomenon, separating new clients from loyal, long-term customers.

`contract_risk_score`: Month-to-Month = 2, One Year = 1, Two Year = 0. Turns contract flexibility into an ordered risk score (the strongest predictor in every selection method).

4. **Location**

`population_density_tier`: the zip code's population split into quartiles learned on the training set (Low, Medium-Low, Medium-High, High). Contextualizes competitive pressure: clients in dense areas are more exposed to rival offers.

5. **Behavioral & Payment Features**

`automatic_payment` = 1 if paying by Bank Withdrawal or Credit Card. Manual payment methods are linked to more friction and higher churn.

`referral_velocity` = Number of Referrals ÷ Tenure in Months. Identifies brand advocates who refer new users quickly.

`offer_acceptance_flag` = 1 if the customer accepted a marketing offer. Evaluates whether promotional offers relate to retention or attract short-term volatility.

6. **Customer segments (clustering)**

`financial_cluster` and `services_cluster`: k-means segments (k = 3 each, see 6.3), added as features.
 
Binary Yes/No columns are mapped to 1/0; nominal columns (`Offer`, `Internet Type`, `Contract`,
`Payment Method`, groups, tiers, clusters) are one-hot encoded with the first level dropped.

### 6.3. Customer segments found by clustering

Both segmentations use k-means with k = 3 (chosen with the elbow method), fitted on the training set only.
 
| Financial cluster | Monthly Charge | Total Charges | Extra charges ratio | Reading |
| :---: | ---: | ---: | ---: | :--- |
| 0 | $96.8 | $5,795 | 0.27 | High-value, long-standing customers |
| 1 | $25.7 | $802 | 0.96 | Low plan, bill dominated by extras (phone-only / long distance) |
| 2 | $74.4 | $1,905 | 0.31 | Mid-value, newer customers |
 
| Services cluster | Services | GB / month | Tenure | Customers | Churn rate | Reading |
| :---: | ---: | ---: | ---: | ---: | ---: | :--- |
| 0 (Basic) | 1.9 | 4.1 | 50 | 897 (19%) | 6% | Loyal, minimal-service customers |
| 1 (Moderate) | 4.0 | 21.3 | 16 | 2,152 (45%) | 33% | Newer, moderately engaged: the churn hotspot |
| 2 (Intensive) | 7.3 | 28.9 | 58 | 1,746 (36%) | 14% | Loyal power users with full bundles |

The clusters are not among the 15 final features (most cluster columns were removed as redundant in feature
selection, see section 7); they are used as descriptive customer segments.
 
### 6.4. The 15 final features
 
| # | Feature | Type | What it captures |
| :---: | :--- | :--- | :--- |
| 1 | `contract_risk_score` | engineered | Contract commitment (strongest predictor in every method) |
| 2 | `Monthly Charge` | raw | Current price paid |
| 3 | `Age` | raw | Customer age |
| 4 | `Number of Referrals` | raw | Advocacy / engagement |
| 5 | `Tenure in Months` | raw | Length of relationship |
| 6 | `Avg Monthly Long Distance Charges` | raw | Phone usage intensity |
| 7 | `Number of Dependents` | raw | Household size / stability |
| 8 | `data_usage_efficiency` | engineered | GB per dollar (perceived value) |
| 9 | `Total Long Distance Charges` | raw | Cumulative phone usage |
| 10 | `Payment Method_Credit Card` | encoded | Paying by credit card |
| 11 | `Total Extra Data Charges` | raw | Cumulative charges for extra data |
| 12 | `Streaming Music` | binary | Uses the music service |
| 13 | `Paperless Billing` | binary | Digital billing |
| 14 | `Online Backup` | binary | Uses the backup service |
| 15 | `Internet Type_Fiber Optic` | encoded | Fiber customers (premium, competitive segment) |
 
The app asks for the 15 **raw** columns behind them (e.g. `Contract` instead of `contract_risk_score`,
`Avg Monthly GB Download` to compute `data_usage_efficiency`).

---

## 7. Feature Selection
 
Done in `02_engineering.ipynb` on the training set only. Every test is repeated over **5 stratified folds** so a feature is only removed when the decision is stable. 
 
| Step | Method (`src/feature_selection.py`) | Removed |
| :--- | :--- | :--- |
| 1. Categorical relevance (Filter Methods) | Chi-square test vs churn (α = 0.05) | `Gender`, `Phone Service`, `Device Protection Plan`, `automatic_payment` |
| 2. Low variance (Filter Methods) | Variance ≤ 0.01 after min-max scaling, in all folds | `referral_velocity` |
| 3. Redundancy (Filter Methods) | Spearman \|ρ\| > 0.8, keep the more important of each pair (Decision Tree importance) | `Total Charges`, `tenure_charge_product`, `historical_charge`, `total_services`, `Avg Monthly GB Download`, `Married`, `Streaming Movies`, `extra_charges_ratio`, `services_cluster_1`, `services_cluster_2`, `financial_cluster_1` |
| 4. Model-based voting (Wrapper and Embedded Methods) | RFE (Random Forest, 10 features), LassoCV, Decision Tree importance | Kept features selected by ≥ 2 methods in ≥ 3 of 5 folds → **15 features** |

**How the counts evolve.** 44 columns before selection (original columns, engineered features and cluster columns)
→ 40 after step 1 → 39 after step 2 → 51 after one-hot encoding the categorical columns → 40 after step 3 → **37**
after dropping 3 reference dummies (`Offer_Offer B`, `Offer_Offer E`, `Payment Method_Mailed Check`) → **15** after
step 4.
 
Two datasets were saved for model comparison: **Keep data** (the 15 features) and **All data** (all 37 filtered
features). The final 15 are part of the 37, which include 10 engineered features (`data_usage_efficiency`,
`contract_risk_score`, `offer_acceptance_flag`, `financial_cluster_2`, 3 `tenure_groups` columns and 3
`population_density_tier` columns); 2 of them are kept in the final 15.

With the same models, Keep data reaches the same validation F1-score as All data (at most 0.5 points apart) with an
equal or smaller train–validation gap (XGBoost: 4.1 → 2.2 points), so the simpler set was chosen.


## 8. Modeling, testing and deployment

This part of the project takes the engineered training data, trains the final model, chooses the decision
threshold, evaluates the model once on the held-out test set, and serves it in a Gradio app that helps a retention
manager decide **which customers to contact, in what order, and what to expect to gain**.

### 8.1. **What happens:**

1. **Load and split.** The processed data is loaded and split with `prepare_df_for_modeling` (stratified holdout,
   fixed seed, `Joined` customers excluded, as required by the project brief).
2. **Feature engineering without leakage.** `feature_engineer(X_train)` learns everything it needs from the
   training set only (population quartiles, clustering models, one-hot encoder columns and the scaler, if enabled) and returns
   `saved`. The test set goes through `feature_engineer(X_test, saved=saved)`, so nothing is re-fitted on it.
   The raw `X_train` and `X_test` are kept untouched for the deployment checks.
3. **Final model.** An `XGBClassifier` with the best hyperparameters from `03_modeling`. It uses
   `scale_pos_weight` (as in the model comparison) to compensate for the class imbalance.
4. **Threshold.** `cross_val_predict` (5 stratified folds) produces out-of-fold probabilities for the training set,
   i.e. each customer is scored by a model that never saw them. The threshold is the point that maximizes F1 on those
   predictions. **The test set is not used to choose it.**
5. **Fit and test.** The model is fitted on the whole training set and scores the test set once.
6. **Evaluation table.** Accuracy, balanced accuracy, precision, recall, F1, ROC AUC, PR AUC, log loss and Brier score
   for `train`, `validation (out-of-fold)`, `test` and `test (0.5)` (the last row is only a reference to show the
   effect of the threshold).
7. **Deployment cell** (the last cells of `04_testing.ipynb`). It:
   - fits a **probability calibrator** on the out-of-fold predictions (see below) and prints a calibration check on the test set;
   - saves the model, `saved` and `config.joblib`, after copying the previous files to `models/backup/<timestamp>/`;
   - runs two checks: the saved files reproduce the test predictions, and using **only the interface input columns**
     (the rest filled with typical values) gives the same predictions. If the second check fails, a column is missing from
     `INPUT_COLUMNS`.

### 8.2. Saved artifacts

| File | Content |
|---|---|
| `final_model.joblib` | the fitted XGBoost model |
| `feature_engineer_saved.joblib` | everything `feature_engineer` learned on the training set |
| `config.joblib` | decision threshold, final feature names, interface input columns, typical values of every raw column, category options, numeric ranges, probability calibrator, monthly-charge cut-off for "high value", a 800-customer reference sample for the chart, and test-set metrics for the "How to read the results" tab |

Saving **replaces** the files in `models/` (the old ones are kept in `models/backup/`). The three files must come from
the same notebook run. If the app is running when you save, restart it: it only loads the files at start-up.

## 9. Why the probabilities are calibrated

The model is trained with `scale_pos_weight`, so its raw score is shifted upwards and is **not** a real probability.
That does not matter for ranking customers, but it would inflate every financial estimate. A logistic calibrator
(Platt scaling) is fitted on out-of-fold predictions and maps the score to the real churn rate. The deployment cell
prints the real churn rate next to the mean calibrated probability on the test set; they should be close. Calibration
is monotonic, so it changes neither the ranking nor the metrics.

## 10. The decision-support app

```
python run_app.py      # opens a local address, usually http://127.0.0.1:7860
```

**Code organisation.** `app.py` only starts the app; the app itself lives in the `app/` folder, one file per job
(see section 4). Inputs flow as: `ui.py` → `workflows.py` → `scoring.py` (uses `src/decision.py`) →
`campaign.py` / `texts.py` / `charts.py` → back to `ui.py`. All the numbers come from `src/decision.py`, the same
prediction function used in notebook 04.

**Inputs.** The interface asks for the 15 raw columns the model needs (`INPUT_COLUMNS`). Every other raw column that
`feature_engineer` expects is filled with the median/mode of the training set; the final features do not depend on
them (this is what check 2 of the deployment cell proves).

**Tabs.**
- *Single customer*: recommendation, probability of leaving, value at risk, expected gain after
  costs, and a chart showing where the customer sits in the decision matrix.
- *Customer list*: upload a CSV with the input columns (optional `Customer ID`) and enter how many customers the team
  can contact. The app returns a campaign summary (cost, expected protected revenue, net gain, return per $1 spent,
  share of expected departures caught, gain versus contacting the same number at random), the matrix chart, the
  customers ranked by priority, and a CSV to download.
- *How to read the results*: a plain-language explanation for non-technical users.

**Decision logic.**

```
value at risk   = Monthly Charge × horizon (months)
expected return = P(leaving) × P(action works) × value at risk
expected gain   = expected return − cost of the action
```

A customer is recommended for contact only when the expected gain is positive; the list is ranked by expected gain,
not by risk alone. The matrix combines risk (score ≥ threshold) and value (monthly charge ≥ training median):

| | Low value | High value |
|---|---|---|
| **High risk** | Retain at low cost | Save |
| **Low risk** | Monitor | Protect |

**Business assumptions.** Cost per contact, action success rate and revenue horizon are example values defined in
`app/settings.py`:

```python
COST = 20             # cost of contacting one customer
SUCCESS_PCT = 30      # % of the time the action convinces the customer to stay
HORIZON_MONTHS = 12   # months of revenue that count when a customer is retained
CURRENCY = "$"
DEFAULT_BUDGET = 100  # default number of customers the team can contact
```

Replace them with the company's real numbers and restart the app; nothing else in the code needs to change.

## 11. Results of the last recorded run

| Dataset | Threshold | Precision | Recall | F1 | ROC AUC | PR AUC |
|---|---|---|---|---|---|---|
| Train | 0.659 | 0.624 | 0.732 | 0.674 | 0.912 | 0.742 |
| Validation (out-of-fold) | 0.659 | 0.619 | 0.723 | 0.667 | 0.901 | 0.721 |
| Test | 0.659 | 0.614 | 0.713 | 0.659 | 0.908 | 0.733 |

Final features: `contract_risk_score`, `Monthly Charge`, `Age`, `Number of Referrals`, `Tenure in Months`,
`Avg Monthly Long Distance Charges`, `Number of Dependents`, `data_usage_efficiency`, `Total Long Distance Charges`,
`Payment Method_Credit Card`, `Total Extra Data Charges`, `Streaming Music`, `Paperless Billing`, `Online Backup`,
`Internet Type_Fiber Optic`.


## 12. Limitations

- The financial figures depend on the business assumptions, which are not in the data. The dataset contains no retention campaign, so the success rate of an offer cannot be measured. The model finds who is likely to leave, not who
  would be persuaded to stay; run a pilot campaign before relying on the amounts.
- The value at risk uses the monthly charge, i.e. revenue and not profit.
