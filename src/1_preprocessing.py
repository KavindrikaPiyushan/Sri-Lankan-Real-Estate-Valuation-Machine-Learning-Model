"""
=============================================================
  House Prices in Sri Lanka — Data Preprocessing
  Step 1: Load, Explore, Clean & Preprocess the Dataset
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
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split

# ─── Paths ────────────────────────────────────────────────
BASE_DIR  = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR  = os.path.join(BASE_DIR, "data")
OUT_DIR   = os.path.join(BASE_DIR, "outputs")
PLOT_DIR  = os.path.join(OUT_DIR, "plots")
MODEL_DIR = os.path.join(BASE_DIR, "models")

os.makedirs(PLOT_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

print("=" * 60)
print("   STEP 1: DATA PREPROCESSING")
print("=" * 60)

# ─── 1. Load Dataset ──────────────────────────────────────
raw_path = os.path.join(DATA_DIR, "house_prices_srilanka.csv")
df = pd.read_csv(raw_path)
print(f"\n[1] Dataset loaded — Shape: {df.shape}")
print(f"    Columns: {df.columns.tolist()}")

# ─── 2. Basic Exploration ─────────────────────────────────
print("\n[2] Basic Exploration")
print(f"    Rows      : {df.shape[0]:,}")
print(f"    Columns   : {df.shape[1]}")
print(f"    Data types:\n{df.dtypes.to_string()}")
print(f"\n    Missing values:\n{df.isnull().sum().to_string()}")
print(f"\n    Duplicates: {df.duplicated().sum()}")
print(f"\n    Numeric Summary:\n{df.describe().round(2).to_string()}")

# ─── 3. Missing Value Handling ────────────────────────────
# Dataset has no missing values, but we document robustness
missing = df.isnull().sum()
print(f"\n[3] Missing Value Handling")
if missing.sum() == 0:
    print("    No missing values found — dataset is complete.")
else:
    # Numeric: fill with median; Categorical: fill with mode
    for col in df.columns:
        if df[col].isnull().any():
            if df[col].dtype in ['float64', 'int64']:
                df[col].fillna(df[col].median(), inplace=True)
                print(f"    Filled numeric '{col}' with median")
            else:
                df[col].fillna(df[col].mode()[0], inplace=True)
                print(f"    Filled categorical '{col}' with mode")

# ─── 4. Duplicate Removal ─────────────────────────────────
before = len(df)
df.drop_duplicates(inplace=True)
after = len(df)
print(f"\n[4] Duplicate Removal: removed {before - after} rows (kept {after:,})")

# ─── 5. Feature Engineering ───────────────────────────────
print("\n[5] Feature Engineering")

# House age
df['house_age'] = 2025 - df['year_built']
print("    + house_age = 2025 - year_built")

# Total rooms
df['total_rooms'] = df['bedrooms'] + df['bathrooms']
print("    + total_rooms = bedrooms + bathrooms")

# Kitchen area per room
df['kitchen_per_room'] = df['kitchen_area_sqft'] / (df['total_rooms'] + 1)
print("    + kitchen_per_room = kitchen_area_sqft / (total_rooms + 1)")

# Perch per bedroom
df['perch_per_bedroom'] = df['perch'] / (df['bedrooms'] + 1)
print("    + perch_per_bedroom = perch / (bedrooms + 1)")

# Luxury score: amenities indicator
df['luxury_score'] = (
    df['has_ac'].astype(int) +
    df['has_garden'].astype(int) +
    (df['parking_spots'] > 1).astype(int)
)
print("    + luxury_score = has_ac + has_garden + (parking_spots > 1)")

# ─── 6. Outlier Detection & Handling ─────────────────────
print("\n[6] Outlier Detection & Handling (IQR method on numeric cols)")
numeric_cols = ['perch', 'bedrooms', 'bathrooms', 'kitchen_area_sqft',
                'parking_spots', 'floors', 'house_age', 'price_lkr']
outlier_report = []
for col in numeric_cols:
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1
    lb  = Q1 - 1.5 * IQR
    ub  = Q3 + 1.5 * IQR
    n_out = ((df[col] < lb) | (df[col] > ub)).sum()
    outlier_report.append({'Feature': col, 'Lower_Bound': round(lb, 2),
                           'Upper_Bound': round(ub, 2), 'Outliers': n_out})
    # Cap outliers (winsorize)
    df[col] = df[col].clip(lower=lb, upper=ub)

outlier_df = pd.DataFrame(outlier_report)
print(outlier_df.to_string(index=False))
print("    Outliers capped (winsorized) to IQR bounds.")

# ─── 7. Encoding Categorical Variables ───────────────────
print("\n[7] Encoding Categorical Variables")

cat_cols = ['district', 'area', 'water_supply', 'electricity']
le_dict = {}
for col in cat_cols:
    le = LabelEncoder()
    df[col + '_enc'] = le.fit_transform(df[col])
    le_dict[col] = le
    print(f"    Label-encoded '{col}' → '{col}_enc' ({len(le.classes_)} categories)")

# Save label encoders
with open(os.path.join(MODEL_DIR, "label_encoders.pkl"), "wb") as f:
    pickle.dump(le_dict, f)
print("    Label encoders saved to models/label_encoders.pkl")

# Drop original string columns
df.drop(columns=cat_cols, inplace=True)

# Convert booleans to int
df['has_garden'] = df['has_garden'].astype(int)
df['has_ac']     = df['has_ac'].astype(int)

# ─── 8. Target Variable: Log Transformation ───────────────
print("\n[8] Target Variable Transformation")
df['price_log'] = np.log1p(df['price_lkr'])
print("    Applied log1p transform to price_lkr → price_log")

# ─── 9. Feature Selection ─────────────────────────────────
print("\n[9] Feature Selection")
TARGET   = 'price_log'
DROP_COLS = ['year_built', 'price_lkr']  # keep log price as target
FEATURES  = [c for c in df.columns if c not in [TARGET] + DROP_COLS]
print(f"    Features ({len(FEATURES)}): {FEATURES}")
print(f"    Target: {TARGET}")

X = df[FEATURES]
y = df[TARGET]

# ─── 10. Train / Validation / Test Split ──────────────────
print("\n[10] Train / Validation / Test Split  (70 / 15 / 15)")
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.30, random_state=42)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.50, random_state=42)

print(f"    Train : {X_train.shape[0]:,} rows")
print(f"    Val   : {X_val.shape[0]:,} rows")
print(f"    Test  : {X_test.shape[0]:,} rows")

# ─── 11. Feature Scaling ──────────────────────────────────
print("\n[11] Feature Scaling (StandardScaler on numeric features)")
scale_cols = ['perch', 'kitchen_area_sqft', 'parking_spots', 'floors',
              'house_age', 'kitchen_per_room', 'perch_per_bedroom']
scaler = StandardScaler()
X_train[scale_cols] = scaler.fit_transform(X_train[scale_cols])
X_val[scale_cols]   = scaler.transform(X_val[scale_cols])
X_test[scale_cols]  = scaler.transform(X_test[scale_cols])

with open(os.path.join(MODEL_DIR, "scaler.pkl"), "wb") as f:
    pickle.dump(scaler, f)
print("    Scaler fitted & saved to models/scaler.pkl")

# ─── 12. Save Processed Data ──────────────────────────────
X_train.to_csv(os.path.join(DATA_DIR, "X_train.csv"), index=False)
X_val.to_csv(os.path.join(DATA_DIR, "X_val.csv"),     index=False)
X_test.to_csv(os.path.join(DATA_DIR, "X_test.csv"),   index=False)
y_train.to_csv(os.path.join(DATA_DIR, "y_train.csv"), index=False, header=True)
y_val.to_csv(os.path.join(DATA_DIR, "y_val.csv"),     index=False, header=True)
y_test.to_csv(os.path.join(DATA_DIR, "y_test.csv"),   index=False, header=True)
print("\n[12] Processed splits saved to data/")

# ─── 13. Visualisations ───────────────────────────────────
print("\n[13] Generating preprocessing visualisations …")
plt.style.use('seaborn-v0_8-whitegrid')

# (a) Target distribution – raw vs log
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
axes[0].hist(np.expm1(y_train), bins=50, color='#e76f51', edgecolor='white')
axes[0].set_title('Price Distribution (Raw LKR)', fontsize=13, fontweight='bold')
axes[0].set_xlabel('Price (LKR)')
axes[0].set_ylabel('Frequency')
axes[0].xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f'{x/1e6:.0f}M'))

axes[1].hist(y_train, bins=50, color='#2a9d8f', edgecolor='white')
axes[1].set_title('Price Distribution (Log-Transformed)', fontsize=13, fontweight='bold')
axes[1].set_xlabel('log(Price+1)')
axes[1].set_ylabel('Frequency')

plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "01_price_distribution.png"), dpi=150, bbox_inches='tight')
plt.close()
print("    Saved: 01_price_distribution.png")

# (b) Correlation heatmap
num_df = df[FEATURES + ['price_log']].select_dtypes(include=[np.number])
fig, ax = plt.subplots(figsize=(14, 10))
corr_matrix = num_df.corr()
mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
sns.heatmap(corr_matrix, mask=mask, annot=True, fmt='.2f', cmap='coolwarm',
            linewidths=0.5, ax=ax, annot_kws={"size": 8})
ax.set_title('Feature Correlation Heatmap', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "02_correlation_heatmap.png"), dpi=150, bbox_inches='tight')
plt.close()
print("    Saved: 02_correlation_heatmap.png")

# (c) Boxplots for key numeric features
fig, axes = plt.subplots(2, 4, figsize=(16, 8))
axes = axes.flatten()
key_cols = ['perch', 'bedrooms', 'bathrooms', 'kitchen_area_sqft',
            'parking_spots', 'floors', 'house_age', 'luxury_score']
for i, col in enumerate(key_cols):
    axes[i].boxplot(df[col], patch_artist=True,
                    boxprops=dict(facecolor='#457b9d', color='#1d3557'),
                    medianprops=dict(color='#e63946', linewidth=2))
    axes[i].set_title(col, fontsize=10, fontweight='bold')
plt.suptitle('Boxplots of Key Features (After Outlier Capping)', fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "03_feature_boxplots.png"), dpi=150, bbox_inches='tight')
plt.close()
print("    Saved: 03_feature_boxplots.png")

# (d) Categorical: price by district (top 10)
cat_price = df.copy()
cat_price['price_lkr_raw'] = np.expm1(cat_price['price_log'])
orig_df = pd.read_csv(raw_path)
cat_price['district_name'] = orig_df['district'].values[:len(cat_price)]
top_districts = cat_price.groupby('district_name')['price_lkr_raw'].median().nlargest(10).index
subset = cat_price[cat_price['district_name'].isin(top_districts)]
fig, ax = plt.subplots(figsize=(12, 6))
subset.boxplot(column='price_lkr_raw', by='district_name', ax=ax,
               patch_artist=True)
ax.set_title('Price Distribution by Top 10 Districts', fontsize=13, fontweight='bold')
ax.set_xlabel('District')
ax.set_ylabel('Price (LKR)')
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f'{x/1e6:.0f}M'))
plt.suptitle('')
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "04_price_by_district.png"), dpi=150, bbox_inches='tight')
plt.close()
print("    Saved: 04_price_by_district.png")

# (e) Count of has_ac and has_garden
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
colors_ac = ['#e9c46a', '#2a9d8f']
axes[0].bar(['No AC', 'Has AC'], df['has_ac'].value_counts().sort_index(), color=colors_ac, edgecolor='white')
axes[0].set_title('Air Conditioning', fontweight='bold')
axes[0].set_ylabel('Count')
axes[1].bar(['No Garden', 'Has Garden'], df['has_garden'].value_counts().sort_index(), color=['#f4a261','#264653'], edgecolor='white')
axes[1].set_title('Garden Presence', fontweight='bold')
plt.suptitle('Amenity Distribution', fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "05_amenity_distribution.png"), dpi=150, bbox_inches='tight')
plt.close()
print("    Saved: 05_amenity_distribution.png")

print("\n" + "=" * 60)
print("   PREPROCESSING COMPLETE")
print("=" * 60)
print(f"\n   Final feature count : {len(FEATURES)}")
print(f"   Training samples    : {X_train.shape[0]:,}")
print(f"   Validation samples  : {X_val.shape[0]:,}")
print(f"   Test samples        : {X_test.shape[0]:,}")
print(f"\n   Artifacts saved to  : {MODEL_DIR}")
print(f"   Plots saved to      : {PLOT_DIR}")
