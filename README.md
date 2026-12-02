# RetainIQ — AI Churn Explainability & ROI Retention Co-Pilot

**Repository:** [https://github.com/Manasvii577/retainiq-customer-churn](https://github.com/Manasvii577/retainiq-customer-churn)

End-to-end customer retention and revenue-protection project combining churn probability modeling, per-customer risk driver attribution, cost-sensitive ROI offer optimization, SQLite revenue queries, and Power BI reporting on a `7,043`-customer telecom subscription dataset (`retainiq_cleaned.csv`).

## Business Problem & Objective
Subscription businesses lose recurring revenue when high-risk customers churn without targeted intervention, yet offering blanket discounts to every customer erodes profit margins. This project addresses:
1. **Churn Risk Identification:** Which customers have the highest probability of churning?
2. **Per-Customer Risk Attribution:** What specific contract, billing, or service factors are driving an individual customer's churn risk?
3. **ROI-Gated Retention Actions:** Which retention offer yields a positive net gain (`expected retained revenue × capture lift > offer cost`) for each customer?

## Methodology & Architecture
- **Data Cleaning & Exploration (`01_data_exploration.ipynb`, `02_churn_prediction.ipynb`):** Prepared `data/processed/retainiq_cleaned.csv` (`7,043` customers) and benchmarked baseline classification models.
- **SQLite Revenue Analytics (`sql/`):** Modeled churned vs. at-risk recurring revenue and retention scenarios in a relational SQLite workflow.
- **AI Retention Co-Pilot (`ai_retention_copilot.py`):** Built a `scikit-learn` preprocessing + `RandomForestClassifier` pipeline (`ROC-AUC: 0.8462`, `Recall @0.50: 0.7941`), computed standardized feature risk contributions per customer, and evaluated net-ROI retention actions exported to `reports/ai_retention_recommendations.csv`.
- **BI Dashboarding (`dashboards/`, `reports/`):** Visualized churn segments, revenue risk, and retention priorities.

## Key Findings
- **Strong Churn Ranking & Recall:** The `RandomForestClassifier` pipeline achieved **`0.8462` ROC-AUC** and **`0.7941` recall** at the `0.50` threshold across `7,043` scored customers.
- **High-Risk Month-to-Month & Billing Drivers:** Top high-risk customers (`~0.964` churn probability) consistently exhibit `Month-to-month` contracts and elevated `MonthlyCharges`, making long-term contract conversion a primary lever.
- **Positive-ROI Retention Targeting:** Out of `7,043` customers, **`3,364` positive-ROI actionable customers** were identified with an **estimated net retention gain of `$316,691.12`** over a modeled 6-month horizon after accounting for offer costs.

## Project Structure
- `ai_retention_copilot.py` — Trains the churn pipeline, extracts per-customer churn drivers, applies ROI-gated retention offer rules, and writes `reports/ai_retention_recommendations.csv`.
- `notebooks/` — Exploratory analysis (`01_data_exploration.ipynb`) and churn modeling (`02_churn_prediction.ipynb`).
- `sql/` — SQLite analytical queries for revenue and retention metrics.
- `dashboards/` & `reports/` — Dashboard assets and generated recommendation outputs (`reports/ai_retention_recommendations.csv`).
- `data/` — Processed dataset (`data/processed/retainiq_cleaned.csv`) and source data.

## Limitations
- Offer capture lift (`22%–35%`), offer costs, and the `6`-month retention horizon in `ai_retention_copilot.py` use business rule assumptions rather than live randomized uplift experiments.
- Standardized deviation × feature-importance driver scores provide fast, transparent rule-aligned explanations rather than exact Shapley values (`shap.TreeExplainer`).
- If pre-computed model score columns (such as `ML_Churn_Prob`) exist in the input CSV, they should be excluded from feature attribution to keep driver explanations strictly tied to raw customer attributes.

## How to Run
Run the AI Retention Co-Pilot script from the project root directory:

```bash
py ai_retention_copilot.py