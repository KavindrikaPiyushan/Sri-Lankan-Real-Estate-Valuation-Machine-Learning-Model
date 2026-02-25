"""
=============================================================
  House Prices in Sri Lanka — Model Training & Evaluation
  Algorithm: XGBoost Regressor (Gradient Boosted Trees)
=============================================================
  Justification:
  XGBoost is a scalable, high-performance gradient boosting
  framework that consistently outperforms classical models
  (e.g., Decision Trees, kNN, Linear Regression) by building
  an ensemble of weak learners sequentially, each correcting
  the errors of the previous — making it ideal for tabular
  regression with mixed feature types.
=============================================================
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import os
import pickle
import json
import warnings
warnings.filterwarnings("ignore")

from xgboost import XGBRegressor
from sklearn.model_selection import KFold, cross_val_score, GridSearchCV
from sklearn.metrics import (mean_squared_error, mean_absolute_error,
                             r2_score, mean_absolute_percentage_error)
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor

# ─── Paths ────────────────────────────────────────────────
BASE_DIR  = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR  = os.path.join(BASE_DIR, "data")
OUT_DIR   = os.path.join(BASE_DIR, "outputs")
PLOT_DIR  = os.path.join(OUT_DIR, "plots")
MODEL_DIR = os.path.join(BASE_DIR, "models")
REPORT_DIR= os.path.join(OUT_DIR, "reports")
os.makedirs(REPORT_DIR, exist_ok=True)

print("=" * 60)
print("   STEP 2: MODEL TRAINING & EVALUATION")
print("=" * 60)

# ─── Load Preprocessed Data ───────────────────────────────
X_train = pd.read_csv(os.path.join(DATA_DIR, "X_train.csv"))
X_val   = pd.read_csv(os.path.join(DATA_DIR, "X_val.csv"))
X_test  = pd.read_csv(os.path.join(DATA_DIR, "X_test.csv"))
y_train = pd.read_csv(os.path.join(DATA_DIR, "y_train.csv")).squeeze()
y_val   = pd.read_csv(os.path.join(DATA_DIR, "y_val.csv")).squeeze()
y_test  = pd.read_csv(os.path.join(DATA_DIR, "y_test.csv")).squeeze()

X_trainval = pd.concat([X_train, X_val])
y_trainval = pd.concat([y_train, y_val])

print(f"\n[1] Data loaded:")
print(f"    Train      : {X_train.shape}")
print(f"    Validation : {X_val.shape}")
print(f"    Test       : {X_test.shape}")
print(f"    Features   : {X_train.columns.tolist()}")

# ─── Helper: Evaluation ───────────────────────────────────
def evaluate(model, X, y, label=""):
    preds = model.predict(X)
    rmse  = np.sqrt(mean_squared_error(y, preds))
    mae   = mean_absolute_error(y, preds)
    r2    = r2_score(y, preds)
    mape  = mean_absolute_percentage_error(y, preds) * 100
    # Convert log-prices back to LKR for business metrics
    preds_lkr  = np.expm1(preds)
    actual_lkr = np.expm1(y)
    rmse_lkr   = np.sqrt(mean_squared_error(actual_lkr, preds_lkr))
    mae_lkr    = mean_absolute_error(actual_lkr, preds_lkr)
    print(f"\n  [{label}]")
    print(f"    RMSE (log) : {rmse:.5f}")
    print(f"    MAE  (log) : {mae:.5f}")
    print(f"    R²         : {r2:.5f}")
    print(f"    MAPE       : {mape:.2f}%")
    print(f"    RMSE (LKR) : {rmse_lkr:,.0f}")
    print(f"    MAE  (LKR) : {mae_lkr:,.0f}")
    return {"RMSE_log": rmse, "MAE_log": mae, "R2": r2,
            "MAPE": mape, "RMSE_LKR": rmse_lkr, "MAE_LKR": mae_lkr}

# ─── 2. Baseline Comparison ───────────────────────────────
print("\n[2] Baseline Model Comparison")
baselines = {
    "Linear Regression" : LinearRegression(),
    "Decision Tree"     : DecisionTreeRegressor(max_depth=8, random_state=42),
    "Random Forest"     : RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1),
    "GBR (sklearn)"     : GradientBoostingRegressor(n_estimators=200, learning_rate=0.1, random_state=42),
}
baseline_results = {}
for name, model in baselines.items():
    model.fit(X_train, y_train)
    preds = model.predict(X_val)
    rmse = np.sqrt(mean_squared_error(y_val, preds))
    r2   = r2_score(y_val, preds)
    print(f"    {name:<25} | Val RMSE: {rmse:.5f} | R²: {r2:.5f}")
    baseline_results[name] = {"RMSE": round(rmse, 5), "R2": round(r2, 5)}

# ─── 3. XGBoost Hyperparameter Tuning ────────────────────
print("\n[3] XGBoost Hyperparameter Tuning (GridSearchCV, 5-fold CV)")
param_grid = {
    'n_estimators'    : [300, 500],
    'max_depth'       : [4, 6],
    'learning_rate'   : [0.05, 0.10],
    'subsample'       : [0.8, 1.0],
    'colsample_bytree': [0.8, 1.0],
    'min_child_weight': [1, 3],
    'reg_alpha'       : [0.0, 0.1],
    'reg_lambda'      : [1.0],
}
# Quick focused grid (keeping search manageable)
quick_grid = {
    'n_estimators'    : [300, 500],
    'max_depth'       : [5, 7],
    'learning_rate'   : [0.05, 0.08],
    'subsample'       : [0.8],
    'colsample_bytree': [0.8],
    'min_child_weight': [1],
    'reg_alpha'       : [0.0, 0.05],
    'reg_lambda'      : [1.0],
}

# GridSearch model — NO early stopping (incompatible with CV)
xgb_base = XGBRegressor(
    objective='reg:squarederror',
    tree_method='hist',
    random_state=42,
    n_jobs=-1,
    verbosity=0
)

cv = KFold(n_splits=5, shuffle=True, random_state=42)
grid_search = GridSearchCV(
    estimator=xgb_base,
    param_grid=quick_grid,
    cv=cv,
    scoring='neg_root_mean_squared_error',
    n_jobs=-1,
    verbose=1,
    refit=True
)
grid_search.fit(X_trainval, y_trainval)

best_params = grid_search.best_params_
best_cv_score = -grid_search.best_score_
print(f"\n    Best Parameters : {best_params}")
print(f"    Best CV RMSE    : {best_cv_score:.5f}")

# ─── 4. Final XGBoost Model ───────────────────────────────
# Train with early stopping using train/val split
print("\n[4] Training Final XGBoost Model with Best Params")
xgb_model = XGBRegressor(
    **best_params,
    objective='reg:squarederror',
    tree_method='hist',
    random_state=42,
    n_jobs=-1,
    verbosity=0
)
xgb_model.fit(
    X_train, y_train,
    eval_set=[(X_val, y_val)],
    verbose=False
)

# A clean copy (no eval state) for cross_val_score
xgb_model_cv = XGBRegressor(
    **best_params,
    objective='reg:squarederror',
    tree_method='hist',
    random_state=42,
    n_jobs=-1,
    verbosity=0
)

# ─── 5. Evaluation ────────────────────────────────────────
print("\n[5] Model Evaluation")
train_metrics = evaluate(xgb_model, X_train,  y_train, "Training Set")
val_metrics   = evaluate(xgb_model, X_val,    y_val,   "Validation Set")
test_metrics  = evaluate(xgb_model, X_test,   y_test,  "Test Set")

# ─── 6. Cross-Validation on Full Training Data ───────────
print("\n[6] 5-Fold Cross Validation (train+val)")
cv_scores = cross_val_score(xgb_model_cv, X_trainval, y_trainval,
                             cv=5, scoring='neg_root_mean_squared_error', n_jobs=-1)
cv_rmse = -cv_scores
print(f"    CV RMSE scores : {cv_rmse.round(5)}")
print(f"    Mean RMSE      : {cv_rmse.mean():.5f}  ±  {cv_rmse.std():.5f}")

# ─── 7. Save Model & Metrics ──────────────────────────────
model_path = os.path.join(MODEL_DIR, "xgb_model.pkl")
with open(model_path, "wb") as f:
    pickle.dump(xgb_model, f)
print(f"\n[7] Model saved to {model_path}")

metrics_payload = {
    "best_params"      : best_params,
    "best_cv_rmse"     : round(best_cv_score, 5),
    "cv_mean_rmse"     : round(float(cv_rmse.mean()), 5),
    "cv_std_rmse"      : round(float(cv_rmse.std()), 5),
    "train_metrics"    : {k: round(v, 5) for k, v in train_metrics.items()},
    "val_metrics"      : {k: round(v, 5) for k, v in val_metrics.items()},
    "test_metrics"     : {k: round(v, 5) for k, v in test_metrics.items()},
    "baseline_results" : baseline_results,
    "feature_names"    : X_train.columns.tolist()
}
metrics_path = os.path.join(REPORT_DIR, "metrics.json")
with open(metrics_path, "w") as f:
    json.dump(metrics_payload, f, indent=4)
print(f"    Metrics saved to {metrics_path}")

# ─── 8. Visualisations ────────────────────────────────────
print("\n[8] Generating evaluation plots …")
plt.style.use('seaborn-v0_8-whitegrid')

# (a) Actual vs Predicted — Test Set
y_pred_test = xgb_model.predict(X_test)
fig, ax = plt.subplots(figsize=(8, 7))
ax.scatter(np.expm1(y_test), np.expm1(y_pred_test),
           alpha=0.3, color='#2a9d8f', edgecolors='none', s=15)
max_val = max(np.expm1(y_test).max(), np.expm1(y_pred_test).max())
ax.plot([0, max_val], [0, max_val], 'r--', linewidth=2, label='Perfect Prediction')
ax.set_xlabel('Actual Price (LKR)', fontsize=12)
ax.set_ylabel('Predicted Price (LKR)', fontsize=12)
ax.set_title('Actual vs Predicted Price — Test Set', fontsize=14, fontweight='bold')
ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f'{x/1e6:.0f}M'))
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f'{x/1e6:.0f}M'))
ax.legend()
ax.annotate(f"R² = {test_metrics['R2']:.4f}\nRMSE = {test_metrics['RMSE_log']:.4f}",
            xy=(0.05, 0.88), xycoords='axes fraction', fontsize=11,
            bbox=dict(boxstyle='round', fc='white', alpha=0.8))
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "06_actual_vs_predicted.png"), dpi=150, bbox_inches='tight')
plt.close()
print("    Saved: 06_actual_vs_predicted.png")

# (b) Residual Distribution
residuals = y_test.values - y_pred_test
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
axes[0].hist(residuals, bins=60, color='#457b9d', edgecolor='white')
axes[0].axvline(0, color='red', linestyle='--', linewidth=2)
axes[0].set_title('Residuals Distribution', fontsize=13, fontweight='bold')
axes[0].set_xlabel('Residual (log scale)')
axes[0].set_ylabel('Frequency')

axes[1].scatter(y_pred_test, residuals, alpha=0.3, color='#e76f51', s=10)
axes[1].axhline(0, color='red', linestyle='--', linewidth=2)
axes[1].set_title('Residuals vs Predicted', fontsize=13, fontweight='bold')
axes[1].set_xlabel('Predicted log(Price)')
axes[1].set_ylabel('Residual')
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "07_residuals.png"), dpi=150, bbox_inches='tight')
plt.close()
print("    Saved: 07_residuals.png")

# (c) Feature Importance (Gain)
feat_importance = pd.DataFrame({
    'Feature'   : X_train.columns,
    'Importance': xgb_model.feature_importances_
}).sort_values('Importance', ascending=False).head(15)

fig, ax = plt.subplots(figsize=(10, 7))
bars = ax.barh(feat_importance['Feature'][::-1],
               feat_importance['Importance'][::-1],
               color=plt.cm.viridis(np.linspace(0.3, 0.85, len(feat_importance))))
ax.set_title('Top-15 Feature Importances (XGBoost Gain)', fontsize=14, fontweight='bold')
ax.set_xlabel('Importance Score')
for bar, val in zip(bars, feat_importance['Importance'][::-1]):
    ax.text(bar.get_width() + 0.001, bar.get_y() + bar.get_height()/2,
            f'{val:.4f}', va='center', fontsize=8)
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "08_feature_importance.png"), dpi=150, bbox_inches='tight')
plt.close()
print("    Saved: 08_feature_importance.png")

# (d) Validation RMSE curve
evals_result = xgb_model.evals_result()
train_rmse_curve = evals_result['validation_0']['rmse']
fig, ax = plt.subplots(figsize=(10, 5))
ax.plot(train_rmse_curve, color='#2a9d8f', linewidth=2, label='Validation RMSE')
best_iter = int(np.argmin(train_rmse_curve))
ax.axvline(best_iter, color='red', linestyle='--',
           label=f'Best iteration ({best_iter})')
ax.set_xlabel('Boosting Rounds')
ax.set_ylabel('RMSE (log scale)')
ax.set_title('XGBoost Learning Curve (Validation RMSE)', fontsize=14, fontweight='bold')
ax.legend()
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "09_learning_curve.png"), dpi=150, bbox_inches='tight')
plt.close()
print("    Saved: 09_learning_curve.png")

# (e) Baseline comparison chart
baseline_names  = list(baseline_results.keys()) + ["XGBoost (Tuned)"]
baseline_rmse   = [v["RMSE"] for v in baseline_results.values()] + [round(test_metrics["RMSE_log"], 5)]
baseline_r2     = [v["R2"]   for v in baseline_results.values()] + [round(test_metrics["R2"], 5)]

fig, axes = plt.subplots(1, 2, figsize=(14, 6))
colors = ['#e9c46a', '#f4a261', '#e76f51', '#264653', '#2a9d8f']

bars0 = axes[0].bar(baseline_names, baseline_rmse, color=colors, edgecolor='white')
axes[0].set_title('RMSE Comparison (lower is better)', fontsize=12, fontweight='bold')
axes[0].set_ylabel('RMSE (log scale)')
axes[0].set_xticklabels(baseline_names, rotation=25, ha='right', fontsize=9)
for bar, val in zip(bars0, baseline_rmse):
    axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.001,
                 f'{val:.4f}', ha='center', va='bottom', fontsize=8, fontweight='bold')

bars1 = axes[1].bar(baseline_names, baseline_r2, color=colors, edgecolor='white')
axes[1].set_title('R² Comparison (higher is better)', fontsize=12, fontweight='bold')
axes[1].set_ylabel('R² Score')
axes[1].set_xticklabels(baseline_names, rotation=25, ha='right', fontsize=9)
for bar, val in zip(bars1, baseline_r2):
    axes[1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                 f'{val:.4f}', ha='center', va='bottom', fontsize=8, fontweight='bold')

plt.suptitle('Model Comparison: XGBoost vs Baselines', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "10_model_comparison.png"), dpi=150, bbox_inches='tight')
plt.close()
print("    Saved: 10_model_comparison.png")

# (f) CV Box Plot
cv_scores_list = []
for name, model in {**baselines, "XGBoost (Tuned)": xgb_model_cv}.items():
    scores = -cross_val_score(model, X_trainval, y_trainval,
                              cv=5, scoring='neg_root_mean_squared_error', n_jobs=-1)
    cv_scores_list.append(scores)

fig, ax = plt.subplots(figsize=(12, 6))
bp = ax.boxplot(cv_scores_list, patch_artist=True, notch=True,
                labels=list(baselines.keys()) + ["XGBoost (Tuned)"])
colors2 = ['#e9c46a', '#f4a261', '#e76f51', '#264653', '#2a9d8f']
for patch, color in zip(bp['boxes'], colors2):
    patch.set_facecolor(color)
ax.set_title('5-Fold CV RMSE Distribution per Model', fontsize=13, fontweight='bold')
ax.set_ylabel('CV RMSE (log scale)')
ax.set_xticklabels(list(baselines.keys()) + ["XGBoost (Tuned)"],
                   rotation=20, ha='right', fontsize=9)
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "11_cv_boxplot.png"), dpi=150, bbox_inches='tight')
plt.close()
print("    Saved: 11_cv_boxplot.png")

print("\n" + "=" * 60)
print("   TRAINING COMPLETE")
print("=" * 60)
print(f"\n   Best Params  : {best_params}")
print(f"   Test R²      : {test_metrics['R2']:.5f}")
print(f"   Test RMSE    : {test_metrics['RMSE_log']:.5f}")
print(f"   Test MAE(LKR): {test_metrics['MAE_LKR']:,.0f}")
