# RetainIQ — Churn Attribution & ROI-Gated Retention Decision Engine

**Repository:** [https://github.com/Manasvii577/retainiq-customer-churn](https://github.com/Manasvii577/retainiq-customer-churn)

End-to-end subscription retention analytics project on `7,043` customer records (`retainiq_cleaned.csv`) using **SQLite**, **Python (`scikit-learn`, `SHAP`, `Pandas`, `NumPy`, `Matplotlib`)**, and **Power BI**, combining leakage-free churn probability scoring, `SHAP` per-customer risk attribution, confusion-matrix threshold trade-offs, and ROI-gated retention offer selection.

## Business Problem & Objective
Subscription businesses face elevated churn among month-to-month and early-tenure subscribers, yet blanket discounts erode margins. This project addresses:
1. **Leakage-Free Churn Scoring:** How accurately can we rank churn risk across `7,043` subscribers without target or pre-scored column leakage?
2. **Explainable Churn Drivers (`SHAP`):** Which contract, tenure, service, and billing factors drive risk at both global and individual customer levels?
3. **ROI-Gated Offer Selection:** Which retention action yields a positive net gain (`expected 6-month retained revenue × lift − offer cost > 0`) across conservative, base, and optimistic lift scenarios?

## Methodology & Validation
- **Leakage-Free Pipeline (`python/ai_retention_copilot.py`):** Explicitly drops target (`Churn`), identifiers (`customerID`), and derived/pre-scored columns (`Risk_Segment`, `Retention_Action`, `ML_Churn_Prob`) before training a stratified `80/20` `RandomForestClassifier` pipeline with median/mode imputation, scaling, and one-hot encoding.
- **Threshold & Confusion Matrix Evaluation:** Evaluated precision, recall, F1-score, and `TP / FP / TN / FN` counts across thresholds `0.40`, `0.50`, and `0.60` on the held-out test set (`n = 1,409`).
- **Local & Global Attribution (`shap.TreeExplainer`):** Computed Shapley feature contributions to rank top positive churn drivers per customer and exported global `mean |SHAP|` and ROI offer breakdowns to `reports/`.

## Key Results & Visuals
- **Leakage-Free ROC-AUC:** **`0.8445`** on the held-out test set (`n = 1,409`).
- **Threshold Trade-Off (`Test Set, n = 1,409`):**

| Threshold | Precision | Recall | F1-Score | TP | FP | TN | FN |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0.40` | `0.4746` | `0.8476` | `0.6084` | `317` | `351` | `684` | `57` |
| `0.50` | `0.5246` | `0.7968` | `0.6327` | `298` | `270` | `765` | `76` |
| `0.60` | `0.5868` | `0.6872` | `0.6330` | `257` | `181` | `854` | `117` |

- **6-Month ROI Sensitivity (`3,369` Actionable Customers):**
  - **Conservative (`0.5x` lift):** `$138,947.90`
  - **Base Case (`1.0x` lift):** `$317,420.40`
  - **Optimistic (`1.25x` lift):** `$406,656.60`

![Top 10 Global Churn Drivers (SHAP)](reports/shap_churn_drivers.png)
![Positive-ROI Retention Actions Breakdown](reports/roi_offer_breakdown.png)

## Project Structure
- `python/ai_retention_copilot.py` — Trains the leakage-free churn pipeline, evaluates thresholds/confusion matrices, computes `SHAP` drivers, runs ROI sensitivity analysis, exports charts, and writes `reports/ai_retention_recommendations.csv`.
- `notebooks/` — Exploratory data analysis (`01_data_exploration.ipynb`) and baseline modeling (`02_churn_prediction.ipynb`).
- `sql/` — SQLite analytical queries for churn and recurring revenue risk.
- `dashboards/` & `reports/` — Power BI dashboard files, exported PNG charts (`shap_churn_drivers.png`, `roi_offer_breakdown.png`), and `ai_retention_recommendations.csv`.
- `data/` — Processed dataset (`data/processed/retainiq_cleaned.csv`) and raw inputs.

## Limitations
- Offer capture lift (`22%–35%` base lift), offer costs, and the `6`-month horizon use modeled business assumptions rather than live A/B test uplift estimates.
- Static snapshot attributes do not capture time-series usage drop-offs or recent support-ticket spikes prior to cancellation.

## How to Run
Run from the project root directory:

```bash
py python/ai_retention_copilot.py
![RetainIQ Power BI Dashboard](reports/powerbi_dashboard.png)