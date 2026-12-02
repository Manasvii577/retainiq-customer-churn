# RetainIQ — Churn Attribution & ROI-Gated Retention Decision Engine

**Repository:** [https://github.com/Manasvii577/retainiq-customer-churn](https://github.com/Manasvii577/retainiq-customer-churn)

End-to-end subscription retention analytics project on `7,043` customer records (`retainiq_cleaned.csv`) using **SQLite**, **Python (`scikit-learn`, `Pandas`, `NumPy`)**, and **Power BI**, combining leakage-free churn probability scoring, per-customer risk driver attribution, threshold trade-off evaluation, and cost-sensitive ROI offer selection.

## Business Problem & Objective
Subscription businesses face high churn among short-tenure and month-to-month subscribers, yet blanket discounts erode margins. This project addresses:
1. **Churn Risk Ranking:** Which subscribers have elevated churn risk without leaking target/score columns?
2. **Per-Customer Risk Attribution:** Which contract, tenure, service, or billing attributes drive an individual subscriber's risk?
3. **ROI-Gated Offer Selection:** Which retention action delivers a positive net gain (`expected 6-month retained revenue × lift − offer cost > 0`) under conservative, base, and optimistic lift assumptions?

## Methodology & Validation
- **Leakage-Free Feature Pipeline (`ai_retention_copilot.py`):** Excluded target (`Churn`), identifiers (`customerID`), and pre-computed/derived columns (`Risk_Segment`, `Retention_Action`, `ML_Churn_Prob`) before training a stratified `80/20` `RandomForestClassifier` pipeline with median/mode imputation, scaling, and one-hot encoding.
- **Threshold Trade-Off Analysis:** Evaluated precision, recall, and F1 across probability thresholds (`0.40`, `0.50`, `0.60`) on the held-out test set (`ROC-AUC: 0.8445`).
- **ROI Sensitivity Testing:** Evaluated 6-month net retention gain across **Conservative (`0.5x` lift)**, **Base Case (`1.0x` lift)**, and **Optimistic (`1.25x` lift)** scenarios across `3,369` positive-ROI actionable customers.

## Key Results & Sensitivity
- **Model Performance:** **`0.8445` ROC-AUC** on held-out test data; at threshold **`0.50`**, **Precision = `0.5246`**, **Recall = `0.7968`**, and **F1 = `0.6327`** (at **`0.60`**, **Precision = `0.5868`**, **Recall = `0.6872`**, **F1 = `0.6330`**).
- **Top Risk Drivers:** High-risk customers (`~0.960–0.962` churn probability) consistently show `Contract_Month-to-month`, `Early_MTM_Risk_True`, `OnlineSecurity_No`, and elevated `MonthlyCharges`.
- **6-Month ROI Sensitivity (`3,369` Actionable Customers):**

| Scenario | Lift Multiplier | Actionable Customers | Modeled 6M Net Gain |
| :--- | :---: | :---: | :---: |
| **Conservative** | `0.5x` | `3,369` | `$138,947.90` |
| **Base Case** | `1.0x` | `3,369` | `$317,420.40` |
| **Optimistic** | `1.25x` | `3,369` | `$406,656.60` |

## Project Structure
- `ai_retention_copilot.py` — Trains the leakage-free churn pipeline, validates thresholds, computes per-customer risk drivers, runs ROI sensitivity analysis, and writes `reports/ai_retention_recommendations.csv`.
- `notebooks/` — Exploratory analysis (`01_data_exploration.ipynb`) and baseline modeling (`02_churn_prediction.ipynb`).
- `sql/` — SQLite revenue and churn queries.
- `dashboards/` & `reports/` — Power BI dashboard files and generated `reports/ai_retention_recommendations.csv`.
- `data/` — Processed dataset (`data/processed/retainiq_cleaned.csv`) and raw inputs.

## Limitations
- Offer capture rates (`22%–35%` base lift), offer costs, and the `6`-month horizon represent modeled business rules rather than live A/B test uplift estimates.
- Driver scores (`standardized deviation × feature importance`) provide fast, transparent explanations rather than exact Shapley values (`shap.TreeExplainer`).
- Static snapshot data does not capture time-series usage decline or support-ticket trends prior to churn.

## How to Run
Run from the project root directory:

```bash
py ai_retention_copilot.py