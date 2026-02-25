"""
=============================================================
  House Prices in Sri Lanka — Explainability Analysis
  Method: SHAP (SHapley Additive exPlanations)
=============================================================
  SHAP attributes the prediction of each instance to its
  features using game-theory principles, providing both
  global and local explanations of the XGBoost model.
=============================================================
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os
import pickle
import shap
import warnings
warnings.filterwarnings("ignore")

# ─── Paths ────────────────────────────────────────────────
BASE_DIR  = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR  = os.path.join(BASE_DIR, "data")
OUT_DIR   = os.path.join(BASE_DIR, "outputs")
PLOT_DIR  = os.path.join(OUT_DIR, "plots")
MODEL_DIR = os.path.join(BASE_DIR, "models")

print("=" * 60)
print("   STEP 3: EXPLAINABILITY (SHAP)")
print("=" * 60)

# ─── Load Model & Data ────────────────────────────────────
with open(os.path.join(MODEL_DIR, "xgb_model.pkl"), "rb") as f:
    model = pickle.load(f)

X_train = pd.read_csv(os.path.join(DATA_DIR, "X_train.csv"))
X_test  = pd.read_csv(os.path.join(DATA_DIR, "X_test.csv"))
y_test  = pd.read_csv(os.path.join(DATA_DIR, "y_test.csv")).squeeze()

print(f"\n[1] Model & data loaded")
print(f"    Test set shape: {X_test.shape}")
print(f"    Feature names : {X_test.columns.tolist()}")

# Use a subsample for SHAP computation speed
SHAP_SAMPLE = min(2000, len(X_test))
X_shap = X_test.sample(SHAP_SAMPLE, random_state=42).reset_index(drop=True)

# ─── 2. SHAP Explainer ────────────────────────────────────
print(f"\n[2] Computing SHAP values on {SHAP_SAMPLE} test samples …")
explainer   = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_shap)
expected_val = explainer.expected_value

print(f"    Expected value (base) : {expected_val:.4f}")
print(f"    SHAP values shape     : {shap_values.shape}")

# ─── 3. SHAP Feature Names (clean) ───────────────────────
feat_names = X_test.columns.tolist()

# ─── 4. Save SHAP values ─────────────────────────────────
shap_df = pd.DataFrame(shap_values, columns=feat_names)
shap_df.to_csv(os.path.join(DATA_DIR, "shap_values.csv"), index=False)
print(f"\n[3] SHAP values saved to data/shap_values.csv")

# ─── 5. Visualisations ────────────────────────────────────
print("\n[4] Generating SHAP plots …")
plt.style.use('seaborn-v0_8-whitegrid')

# (a) SHAP Summary Plot (Beeswarm)
fig, ax = plt.subplots(figsize=(10, 8))
shap.summary_plot(shap_values, X_shap, feature_names=feat_names,
                  show=False, max_display=15, plot_type='dot')
plt.title('SHAP Summary Plot — Feature Impact on Price', fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "12_shap_summary.png"), dpi=150, bbox_inches='tight')
plt.close()
print("    Saved: 12_shap_summary.png")

# (b) SHAP Bar Plot (Mean |SHAP|)
fig, ax = plt.subplots(figsize=(10, 7))
shap.summary_plot(shap_values, X_shap, feature_names=feat_names,
                  show=False, max_display=15, plot_type='bar')
plt.title('Mean |SHAP Value| — Global Feature Importance', fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "13_shap_bar.png"), dpi=150, bbox_inches='tight')
plt.close()
print("    Saved: 13_shap_bar.png")

# (c) SHAP Waterfall — Single Instance (expensive house)
y_pred_all = model.predict(X_shap)
richest_idx = int(y_pred_all.argmax())

fig, ax = plt.subplots(figsize=(10, 7))
exp_obj = shap.Explanation(
    values     = shap_values[richest_idx],
    base_values= expected_val,
    data       = X_shap.iloc[richest_idx].values,
    feature_names=feat_names
)
shap.waterfall_plot(exp_obj, show=False, max_display=12)
plt.title('SHAP Waterfall — Most Expensive Predicted House', fontsize=12, fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "14_shap_waterfall_expensive.png"), dpi=150, bbox_inches='tight')
plt.close()
print("    Saved: 14_shap_waterfall_expensive.png")

# (d) SHAP Waterfall — Cheapest house
cheapest_idx = int(y_pred_all.argmin())
fig, ax = plt.subplots(figsize=(10, 7))
exp_obj2 = shap.Explanation(
    values     = shap_values[cheapest_idx],
    base_values= expected_val,
    data       = X_shap.iloc[cheapest_idx].values,
    feature_names=feat_names
)
shap.waterfall_plot(exp_obj2, show=False, max_display=12)
plt.title('SHAP Waterfall — Cheapest Predicted House', fontsize=12, fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "15_shap_waterfall_cheap.png"), dpi=150, bbox_inches='tight')
plt.close()
print("    Saved: 15_shap_waterfall_cheap.png")

# (e) SHAP Dependence Plots — top 3 features
mean_abs_shap = np.abs(shap_values).mean(axis=0)
top3_idx = np.argsort(mean_abs_shap)[::-1][:3]
top3_feats = [feat_names[i] for i in top3_idx]

for i, feat in enumerate(top3_feats):
    fig, ax = plt.subplots(figsize=(8, 6))
    shap.dependence_plot(feat, shap_values, X_shap,
                         feature_names=feat_names, show=False, ax=ax)
    ax.set_title(f'SHAP Dependence Plot — {feat}', fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, f"16_shap_dep_{i+1}_{feat}.png"),
                dpi=150, bbox_inches='tight')
    plt.close()
    print(f"    Saved: 16_shap_dep_{i+1}_{feat}.png")

# (f) SHAP Force Plot — Multiple instances as image
fig, ax = plt.subplots(figsize=(12, 4))
shap_mean = shap_values.mean(axis=0)
feat_series = pd.Series(shap_mean, index=feat_names).sort_values()
colors_bar = ['#e76f51' if v > 0 else '#2a9d8f' for v in feat_series]
ax.barh(feat_series.index, feat_series.values, color=colors_bar, edgecolor='white')
ax.axvline(0, color='black', linewidth=0.8)
ax.set_title('Mean SHAP Values per Feature (Positive = Increases Price)', fontsize=12, fontweight='bold')
ax.set_xlabel('Mean SHAP Value')
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "17_shap_mean_values.png"), dpi=150, bbox_inches='tight')
plt.close()
print("    Saved: 17_shap_mean_values.png")

# ─── 6. SHAP Interpretation Report ───────────────────────
print("\n[5] SHAP Global Interpretation Summary")
shap_importance = pd.DataFrame({
    'Feature'      : feat_names,
    'Mean_SHAP'    : np.abs(shap_values).mean(axis=0),
    'Positive_SHAP': (shap_values > 0).mean(axis=0)
}).sort_values('Mean_SHAP', ascending=False)

print(shap_importance.to_string(index=False))
shap_importance.to_csv(os.path.join(DATA_DIR, "shap_importance.csv"), index=False)

print("\n" + "=" * 60)
print("   EXPLAINABILITY COMPLETE")
print("=" * 60)
print(f"\n   Top 5 most impactful features:")
for _, row in shap_importance.head(5).iterrows():
    direction = "↑ raises" if row['Positive_SHAP'] > 0.5 else "↓ lowers"
    print(f"    {row['Feature']:<25} SHAP={row['Mean_SHAP']:.4f}  ({direction} price)")
