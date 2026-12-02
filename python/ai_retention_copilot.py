from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "processed" / "retainiq_cleaned.csv"
REPORTS_DIR = BASE_DIR / "reports"
OUT_CSV = REPORTS_DIR / "ai_retention_recommendations.csv"

REPORTS_DIR.mkdir(parents=True, exist_ok=True)
df = pd.read_csv(DATA_PATH)

target_col = "Churn"
y = (df[target_col].astype(str).str.strip().isin(["Yes", "1", "True"])).astype(int)

# Strictly drop target, IDs, and any pre-scored / derived columns to prevent leakage
leakage_or_id_cols = [
    c for c in df.columns
    if c in ["Churn", "customerID", "customer_id", "ML_Churn_Prob", "Risk_Segment", "Retention_Action"]
    or "prob" in c.lower()
    or "pred" in c.lower()
    or "segment" in c.lower()
    or "action" in c.lower()
]
X = df.drop(columns=leakage_or_id_cols).copy()

for col in X.columns:
    if X[col].dtype == "object":
        converted = pd.to_numeric(X[col], errors="coerce")
        if converted.notna().mean() > 0.85:
            X[col] = converted

num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
cat_cols = [c for c in X.columns if c not in num_cols]

preprocessor = ColumnTransformer(
    transformers=[
        (
            "num",
            Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]),
            num_cols,
        ),
        (
            "cat",
            Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]),
            cat_cols,
        ),
    ]
)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

model = RandomForestClassifier(
    n_estimators=250,
    max_depth=10,
    min_samples_leaf=10,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1,
)

pipe = Pipeline([("prep", preprocessor), ("clf", model)])
pipe.fit(X_train, y_train)

test_probs = pipe.predict_proba(X_test)[:, 1]
roc_auc = roc_auc_score(y_test, test_probs)
print(f"\nLeakage-Free Model ROC-AUC: {roc_auc:.4f}")
print(f"Dropped columns ({len(leakage_or_id_cols)}): {leakage_or_id_cols}")

print("\n--- Threshold Trade-Off & Confusion Matrix (Test Set, n=1,409) ---")
for thresh in [0.40, 0.50, 0.60]:
    preds = (test_probs >= thresh).astype(int)
    prec = precision_score(y_test, preds, zero_division=0)
    rec = recall_score(y_test, preds, zero_division=0)
    f1 = f1_score(y_test, preds, zero_division=0)
    tn, fp, fn, tp = confusion_matrix(y_test, preds).ravel()
    print(
        f"Thresh {thresh:.2f} -> Precision: {prec:.4f} | Recall: {rec:.4f} | F1: {f1:.4f} "
        f"| TP:{tp} FP:{fp} TN:{tn} FN:{fn}"
    )

# True Local Attribution via SHAP TreeExplainer
X_proc = pipe.named_steps["prep"].transform(X)
feat_names = [
    f.replace("num__", "").replace("cat__", "")
    for f in pipe.named_steps["prep"].get_feature_names_out()
]

explainer = shap.TreeExplainer(pipe.named_steps["clf"])
shap_raw = explainer.shap_values(X_proc)
if isinstance(shap_raw, list):
    shap_pos = np.asarray(shap_raw[1])
elif getattr(shap_raw, "ndim", 0) == 3:
    shap_pos = np.asarray(shap_raw[:, :, 1])
else:
    shap_pos = np.asarray(shap_raw)

top_reasons = []
for row_shap in shap_pos:
    top_idx = np.argsort(row_shap)[::-1][:3]
    reasons = [
        f"{feat_names[i]} (+{row_shap[i]:.3f})"
        for i in top_idx
        if row_shap[i] > 0
    ]
    top_reasons.append(" | ".join(reasons) if reasons else "Baseline risk profile")

full_probs = pipe.predict_proba(X)[:, 1]
monthly_rev = (
    pd.to_numeric(df["MonthlyCharges"], errors="coerce").fillna(65.0)
    if "MonthlyCharges" in df.columns
    else pd.Series(65.0, index=df.index)
)
tenure_val = (
    pd.to_numeric(df["tenure"], errors="coerce").fillna(12.0)
    if "tenure" in df.columns
    else pd.Series(12.0, index=df.index)
)

horizon_months = 6.0
expected_6m_risk = full_probs * monthly_rev * horizon_months


def evaluate_roi_policy(lift_multiplier: float = 1.0):
    offers = []
    net_rois = []
    for prob, m_rev, ten, risk_rev, reason_str in zip(
        full_probs, monthly_rev, tenure_val, expected_6m_risk, top_reasons
    ):
        if prob < 0.40:
            offers.append("No Offer (Low Risk)")
            net_rois.append(0.0)
            continue

        r_low = reason_str.lower()
        if "contract_month-to-month" in r_low or ten <= 12:
            action = "12-Mo Annual Plan + 1st Month 15% Credit"
            offer_cost = 0.15 * m_rev
            base_lift = 0.35
        elif "techsupport_no" in r_low or "onlinesecurity_no" in r_low:
            action = "Free 60-Day Tech & Security Support Bundle"
            offer_cost = 0.08 * m_rev
            base_lift = 0.30
        elif m_rev >= 75:
            action = "Priority Care + $10/mo Loyalty Rebate (3 mos)"
            offer_cost = 30.0
            base_lift = 0.32
        else:
            action = "Light Check-In + $5 Billing Credit"
            offer_cost = 5.0
            base_lift = 0.22

        eff_lift = min(base_lift * lift_multiplier, 0.80)
        net_gain = (risk_rev * eff_lift) - offer_cost
        if net_gain > 0:
            offers.append(action)
            net_rois.append(round(float(net_gain), 2))
        else:
            offers.append("Skip Discount (Negative Net ROI)")
            net_rois.append(round(float(net_gain), 2))
    return offers, net_rois


base_offers, base_rois = evaluate_roi_policy(1.0)

out_df = pd.DataFrame({
    "customer_id": df["customerID"] if "customerID" in df.columns else np.arange(1, len(df) + 1),
    "churn_prob": np.round(full_probs, 4),
    "risk_tier": np.where(full_probs >= 0.70, "High", np.where(full_probs >= 0.40, "Medium", "Low")),
    "top_shap_churn_drivers": top_reasons,
    "expected_6m_revenue_at_risk": np.round(expected_6m_risk, 2),
    "recommended_retention_action": base_offers,
    "est_net_retention_gain_usd": base_rois,
})
out_df.to_csv(OUT_CSV, index=False)

print("\n--- ROI Sensitivity Analysis (6-Month Horizon) ---")
for label, mult in [("Conservative (0.5x lift)", 0.5), ("Base Case (1.0x lift)", 1.0), ("Optimistic (1.25x lift)", 1.25)]:
    _, rois = evaluate_roi_policy(mult)
    pos_rois = [r for r in rois if r > 0]
    print(f"{label:26s} -> Actionable Customers: {len(pos_rois):4d} | Est. Net Gain: ${sum(pos_rois):,.2f}")

# Chart 1: Top 10 Global Mean |SHAP| Churn Drivers
mean_abs_shap = np.mean(np.abs(shap_pos), axis=0)
top10_idx = np.argsort(mean_abs_shap)[-10:]
plt.figure(figsize=(9, 4.8))
plt.barh([feat_names[i] for i in top10_idx], mean_abs_shap[top10_idx], color="#2e86de")
plt.xlabel("Mean |SHAP Value| (Impact on Churn Log-Odds)")
plt.title("Top 10 Global Churn Drivers (SHAP TreeExplainer)")
plt.tight_layout()
plt.savefig(REPORTS_DIR / "shap_churn_drivers.png", dpi=150)
plt.close()

# Chart 2: Retention Offer Cohort & Net Gain Breakdown
offer_summary = (
    out_df[out_df["est_net_retention_gain_usd"] > 0]
    .groupby("recommended_retention_action")["est_net_retention_gain_usd"]
    .agg(customers="count", net_gain_usd="sum")
    .sort_values("net_gain_usd", ascending=True)
)
plt.figure(figsize=(9.5, 4.5))
plt.barh(offer_summary.index, offer_summary["net_gain_usd"], color="#10ac84")
plt.xlabel("Modeled 6-Month Net Retention Gain ($ USD)")
plt.title("Positive-ROI Retention Actions Breakdown (Base Case)")
plt.tight_layout()
plt.savefig(REPORTS_DIR / "roi_offer_breakdown.png", dpi=150)
plt.close()

print("\nSaved charts: reports/shap_churn_drivers.png, reports/roi_offer_breakdown.png")
print("\nTop 5 High-Risk Prescriptive Recommendations (True SHAP):")
print(out_df.sort_values("churn_prob", ascending=False).head(5).to_string(index=False))