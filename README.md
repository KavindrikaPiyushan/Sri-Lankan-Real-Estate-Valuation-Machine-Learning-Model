# Machine Learning Assignment Report
## House Price Prediction in Sri Lanka

---

## Objective

The objective of this assignment is to collect a real-world local dataset, apply a new machine learning algorithm, evaluate and explain the model using XAI (Explainable Artificial Intelligence) techniques, and integrate the solution into a front-end system.

---

## 1. Problem Definition & Dataset Collection

### Problem Description

Real estate pricing in Sri Lanka is a complex, multi-variable challenge that affects homebuyers, sellers, property developers, and financial institutions. The lack of transparent, data-driven pricing tools means that buyers often over-pay and sellers under-price their properties. This project addresses that gap by building a machine learning model that accurately predicts house prices based on measurable property attributes.

Being able to predict a house price from its features — such as land size, number of bedrooms, district, and amenities — has direct real-world relevance: it supports fair property valuation, aids real estate agents in competitive pricing, and assists banks in property-backed loan assessments.

### Data Source

- **Dataset Name:** House Prices in Sri Lanka
- **Source:** Kaggle (publicly available dataset)
- **URL:** [https://www.kaggle.com](https://www.kaggle.com)
- **Collection Method:** The dataset was downloaded directly from Kaggle. It aggregates real estate listing information from across Sri Lanka, covering 25 districts and 69 distinct areas.

### Dataset Overview

| Property | Value |
|----------|-------|
| Total Records | 20,000 |
| Total Features (original) | 14 |
| Total Features (after engineering) | 17 |
| Target Variable | `price_lkr` (House Price in Sri Lankan Rupees) |
| Missing Values | 0 |
| Duplicate Records | 0 |

### Features and Target Variable

| Feature | Type | Description |
|---------|------|-------------|
| `district` | Categorical | Administrative district (25 unique values) |
| `area` | Categorical | Specific locality within district (69 unique values) |
| `perch` | Numeric | Land size in perches (1 perch ≈ 25.3 m²) |
| `bedrooms` | Numeric | Number of bedrooms |
| `bathrooms` | Numeric | Number of bathrooms |
| `kitchen_area_sqft` | Numeric | Kitchen area in square feet |
| `parking_spots` | Numeric | Number of parking spaces |
| `has_garden` | Boolean | Whether property has a garden |
| `has_ac` | Boolean | Whether property has air conditioning |
| `water_supply` | Categorical | Type of water supply |
| `electricity` | Categorical | Type of electricity connection |
| `floors` | Numeric | Number of floors |
| `year_built` | Numeric | Year the house was constructed |
| `price_lkr` | Numeric | **Target** — House price in Sri Lankan Rupees |

**Price range:** LKR 1.5 Million – LKR 150 Million  
**Mean price:** LKR 15.98 Million  
**Median price:** LKR 12.06 Million

### Preprocessing

The following preprocessing steps were applied to ensure data quality and model readiness:

#### 1. Missing Value Handling
All 14 features were confirmed to have zero missing values. The pipeline includes robust logic to fill numeric columns with the median and categorical columns with the mode, ensuring generalisability to future data.

#### 2. Duplicate Removal
Zero duplicate rows were found. The pipeline checks and removes duplicates automatically.

#### 3. Feature Engineering
Five new features were derived from the original data to capture higher-order relationships:

| New Feature | Formula | Rationale |
|-------------|---------|-----------|
| `house_age` | `2025 − year_built` | Newer houses command a premium |
| `total_rooms` | `bedrooms + bathrooms` | Overall living space indicator |
| `kitchen_per_room` | `kitchen_area_sqft / (total_rooms + 1)` | Kitchen quality per unit of living space |
| `perch_per_bedroom` | `perch / (bedrooms + 1)` | Land efficiency relative to bedrooms |
| `luxury_score` | `has_ac + has_garden + (parking_spots > 1)` | Composite amenity score (0–3) |

#### 4. Outlier Detection and Capping
The IQR (Interquartile Range) method was applied to all numeric columns. Outliers were **winsorized** (capped to the IQR bounds) rather than removed, preserving dataset size while eliminating the distorting effect of extreme values.

| Feature | Outliers Detected | Action |
|---------|------------------|--------|
| `perch` | 544 | Capped |
| `price_lkr` | 949 | Capped |
| `bedrooms`, `bathrooms`, `floors` | 0 | No action |

#### 5. Label Encoding
Four categorical columns were label-encoded so the tree-based model can process them natively:

| Column | Unique Categories | Encoding |
|--------|------------------|---------|
| `district` | 25 | Label Encoder |
| `area` | 69 | Label Encoder |
| `water_supply` | 3 | Label Encoder |
| `electricity` | 3 | Label Encoder |

Encoders were serialised and saved (`models/label_encoders.pkl`) to ensure consistent encoding during prediction.

#### 6. Target Variable Transformation
The target `price_lkr` was log-transformed using `log1p()` to convert the right-skewed price distribution into a near-normal distribution. This improves model stability and residual behaviour, and is reversed with `expm1()` to present predictions in actual LKR values.

#### 7. Feature Scaling
`StandardScaler` was applied to continuous numeric features (`perch`, `kitchen_area_sqft`, `parking_spots`, `floors`, `house_age`, `kitchen_per_room`, `perch_per_bedroom`). The scaler was fitted only on training data and applied identically to validation and test sets to prevent data leakage.

#### 8. Data Splitting
The dataset was split into three non-overlapping subsets:

| Split | Proportion | Samples |
|-------|-----------|---------|
| Training | 70% | 14,000 |
| Validation | 15% | 3,000 |
| Test | 15% | 3,000 |

A fixed `random_state=42` was used for reproducibility.

### Ethical Considerations
- The dataset contains no personal or sensitive information (no names, addresses, or identity data).
- All data was sourced from a publicly available Kaggle repository with open licensing.
- The model is intended as a decision-support tool and should not be used as the sole basis for financial or legal property valuations.

---

## 2. Selection of a New Machine Learning Algorithm

### Selected Algorithm: XGBoost Regressor (Extreme Gradient Boosting)

**XGBoost** (Chen & Guestrin, 2016) was selected as the primary algorithm for this regression task. It is a scalable, high-performance implementation of gradient boosted decision trees that has consistently outperformed classical models on structured tabular data.

### Why XGBoost?

#### Algorithmic Justification
XGBoost constructs an ensemble of decision trees **sequentially**, where each successive tree is trained to correct the prediction errors (residuals) of the previous ensemble. This is fundamentally different from a standard Decision Tree (single tree, no correction) or a Random Forest (parallel ensemble with averaging). The gradient boosting process minimises a differentiable loss function, making it highly effective for regression tasks.

Mathematically, the prediction at step *t* is:

```
ŷᵢ⁽ᵗ⁾ = ŷᵢ⁽ᵗ⁻¹⁾ + fₜ(xᵢ)
```

Where `fₜ` is the new tree that minimises the second-order Taylor expansion of the loss function, incorporating both first-order (gradient) and second-order (Hessian) information for faster and more stable convergence.

#### Key Advantages over Standard Models

| Feature | Linear Regression | Decision Tree | Random Forest | **XGBoost** |
|---------|:-----------------:|:-------------:|:-------------:|:-----------:|
| Handles non-linearity | ✗ | ✓ | ✓ | ✓ |
| Ensemble method | ✗ | ✗ | ✓ | ✓ |
| Sequential error correction | ✗ | ✗ | ✗ | ✓ |
| Built-in regularisation (L1/L2) | Partial | ✗ | ✗ | ✓ |
| Handles missing values natively | ✗ | ✗ | ✗ | ✓ |
| Histogram-based tree construction | ✗ | ✗ | ✗ | ✓ |
| Feature importance | ✗ | ✓ | ✓ | ✓ |

#### Specific Reasons for Selection
1. **Regularisation**: XGBoost includes both L1 (`reg_alpha`) and L2 (`reg_lambda`) regularisation terms directly in the objective function, preventing overfitting — a key concern with 17 features and 20,000 records.
2. **Mixed feature types**: The dataset contains a mix of numeric, binary, and encoded categorical features. XGBoost handles this natively without requiring one-hot encoding.
3. **Speed**: The `tree_method='hist'` (histogram-based) approximation significantly reduces computation time compared to exact greedy algorithms used by classical boosting.
4. **Second-order optimisation**: Unlike standard gradient boosting (sklearn GBR), XGBoost uses both gradient and Hessian information, resulting in more accurate step sizes and faster convergence.
5. **Proven performance**: XGBoost consistently tops Kaggle leaderboards for structured tabular regression tasks — precisely the type of problem addressed here.

---

## 3. Model Training and Evaluation

### Train / Validation / Test Split

The dataset was divided using a **70 / 15 / 15** strategy:
- **Training set (14,000 samples):** Used to fit the model and learn feature–price relationships.
- **Validation set (3,000 samples):** Used during hyperparameter tuning to assess generalisation without exposing the test set.
- **Test set (3,000 samples):** Held out entirely until final evaluation; provides an unbiased estimate of real-world performance.

### Hyperparameter Tuning

`GridSearchCV` with **5-fold cross-validation** was applied over a grid of 16 parameter combinations on the combined training + validation set. Cross-validation ensures the best parameters generalise well and are not overfitted to a single validation fold.

**Search Space:**

| Parameter | Values Searched |
|-----------|----------------|
| `n_estimators` | 300, 500 |
| `max_depth` | 5, 7 |
| `learning_rate` | 0.05, 0.08 |
| `subsample` | 0.8 |
| `colsample_bytree` | 0.8 |
| `reg_alpha` | 0.0, 0.05 |
| `reg_lambda` | 1.0 |

**Best Parameters Found:**

| Parameter | Optimal Value | Rationale |
|-----------|:------------:|-----------|
| `n_estimators` | 500 | More trees reduce bias; regularisation prevents overfitting |
| `max_depth` | 5 | Moderate depth — captures interactions without memorising noise |
| `learning_rate` | 0.05 | Slow learning rate with many trees → better generalisation |
| `subsample` | 0.8 | 80% row sampling per tree reduces overfitting |
| `colsample_bytree` | 0.8 | 80% feature sampling per tree adds diversity |
| `reg_alpha` | 0.05 | Light L1 regularisation encourages feature sparsity |
| `reg_lambda` | 1.0 | Standard L2 regularisation |

**Best GridSearchCV RMSE (5-fold CV): 0.13496**

### Performance Metrics

The following metrics were used to evaluate the regression model:

- **RMSE (Root Mean Squared Error):** Penalises large errors heavily; expressed in log-price units.
- **MAE (Mean Absolute Error):** Average absolute deviation; more interpretable in LKR terms.
- **R² (Coefficient of Determination):** Proportion of variance explained by the model (1.0 = perfect).
- **MAPE (Mean Absolute Percentage Error):** Percentage error; scale-independent comparison.

### Results

#### Performance Across Splits

| Metric | Training | Validation | **Test** |
|--------|:--------:|:----------:|:--------:|
| R² | 0.9773 | 0.9662 | **0.9673** |
| RMSE (log) | 0.1127 | 0.1349 | **0.1347** |
| MAE (log) | 0.0896 | 0.1073 | **0.1068** |
| MAPE | 0.56% | 0.67% | **0.66%** |
| MAE (LKR) | 1,214,111 | 1,447,130 | **1,447,822** |

The small gap between training and test R² (0.977 vs 0.967) indicates the model generalises well with minimal overfitting.

#### Cross-Validation Results (5-Fold)

| Fold | RMSE |
|------|------|
| 1 | ~0.1340 |
| 2 | ~0.1352 |
| 3 | ~0.1358 |
| 4 | ~0.1345 |
| 5 | ~0.1356 |
| **Mean ± Std** | **0.13509 ± 0.00144** |

The very low standard deviation (0.00144) confirms that performance is stable and consistent across different data subsets.

#### Baseline Comparison

| Algorithm | RMSE (log) | R² | Notes |
|-----------|:----------:|:---:|-------|
| Linear Regression | 0.3098 | 0.8216 | Cannot capture non-linear relationships |
| Decision Tree (depth=8) | 0.2014 | 0.9246 | Prone to overfitting; no ensemble |
| Random Forest (100 trees) | 0.1519 | 0.9571 | Parallel ensemble; no sequential correction |
| Gradient Boosting (sklearn) | 0.1392 | 0.9640 | Sequential; no histogram optimisation |
| **XGBoost (Tuned)** | **0.1347** | **0.9673** | **Best — regularised, optimised boosting** |

XGBoost achieves the **lowest RMSE** and **highest R²** of all models, representing a **56.5% reduction in RMSE** over Linear Regression.

### What the Results Indicate

An R² of **0.9673** means the model explains **96.7% of the variance** in house prices — a strong result for a real estate regression problem. The test MAE of approximately **LKR 1.45 Million** on properties ranging from LKR 1.5M to LKR 150M represents a relative error of under 9% for typical mid-range properties. The consistency between validation and test metrics confirms the model is not overfit.

---

## 4. Explainability & Interpretation

### Method: SHAP (SHapley Additive exPlanations)

SHAP was selected as the explainability method because it provides both **global** (model-wide) and **local** (per-prediction) explanations grounded in cooperative game theory. Each feature's SHAP value represents its marginal contribution to a prediction, averaged across all possible coalitions of features. This satisfies formal properties of fairness (efficiency, symmetry, dummy, additivity) that simpler methods like feature importance scores do not guarantee.

### Global Feature Importance (Mean |SHAP|)

| Rank | Feature | Mean |SHAP| | Direction |
|------|---------|:-----------:|-----------|
| 1 | `perch` (land size) | 0.3787 | ↑ Raises price |
| 2 | `kitchen_area_sqft` | 0.1934 | ↑ Raises price |
| 3 | `district_enc` | 0.1505 | Location-dependent |
| 4 | `house_age` | 0.0470 | ↓ Older = lower price |
| 5 | `area_enc` | 0.0443 | Location-dependent |
| 6 | `floors` | 0.0304 | ↑ More floors = higher price |
| 7 | `has_ac` | 0.0301 | ↑ Raises price |
| 8 | `parking_spots` | 0.0268 | ↑ Raises price |
| 9 | `perch_per_bedroom` | 0.0219 | ↑ Raises price |
| 10 | `luxury_score` | 0.0132 | ↑ Raises price |

### What the Model Has Learned

**1. Land size (`perch`) is the dominant driver of house price.**
With a mean |SHAP| of 0.3787 — nearly twice the second most important feature — land size is by far the strongest predictor. This aligns strongly with Sri Lankan real estate norms where land (perch) value is often assessed independently from the structure built on it. The SHAP dependence plot shows a near-monotonic positive relationship: the more perches, the higher the predicted price.

**2. Kitchen area acts as a proxy for overall build quality.**
A large kitchen area (0.1934 SHAP) indicates a higher-quality house overall. In Sri Lankan residential construction, spacious kitchens are associated with custom-built, higher-end homes rather than standard developer units.

**3. Location (district and area) encodes economic disparity.**
`district_enc` (0.1505) and `area_enc` (0.0443) together account for significant variance. Districts such as Colombo and Gampaha command large price premiums over rural districts like Mullaitivu or Vavuniya. The SHAP dependence plot for district shows a non-linear, categorical effect where a few high-value districts push predictions sharply upward.

**4. House age has a clear negative effect.**
Newer properties (lower `house_age`) receive positive SHAP values while older properties receive negative SHAP values, consistent with real-world depreciation and the premium buyers place on modern construction.

**5. Amenities (AC, parking, garden) contribute partially.**
The `has_ac` (0.0301) and `luxury_score` (0.0132) features contribute positively but modestly. This makes sense — in Sri Lanka, air conditioning is a marker of higher-income households, but land size and location are far more decisive in pricing.

### Alignment with Domain Knowledge

The SHAP results align well with established Sri Lankan real estate conventions:
- Land (perch) is priced separately from the building — matching SHAP's top ranking of `perch`.
- Colombo and the Western Province consistently have the highest property values — matching the district SHAP effect.
- Newer houses depreciate less than older ones — matching the negative `house_age` SHAP.
- Kitchen and build quality signal the class of property — matching `kitchen_area_sqft` importance.

This alignment confirms that the model has learned **economically meaningful patterns** rather than spurious correlations.

---

## 5. Critical Discussion

### Limitations of the Model

1. **Static snapshot in time:** The model is trained on data reflecting a single time period. Sri Lankan property markets are subject to significant volatility (inflation, currency fluctuations, political events). The model does not account for temporal drift and would require periodic retraining.

2. **Perch dominance:** The overwhelming influence of land size (SHAP = 0.3787) may oversimplify predictions for urban high-rise apartments where square footage of the unit, not land, drives value. The model may underperform in apartment-heavy markets.

3. **No price-per-unit normalisation:** The model predicts absolute price without normalising for inflation across the year built range (1985–2025). A house built in 1985 valued at LKR 5M would be vastly different in real terms from a 2020 house at the same price.

4. **Limited feature set:** Important real-world price drivers are absent from the dataset, including: proximity to schools, hospitals, main roads; condition of the building; title deed type; furnishing status; and flood or landslide risk.

### Data Quality Issues

1. **Possible synthetic origin:** The dataset is sourced from Kaggle and has no missing values in any column — an unusual characteristic for real estate data, which typically has significant missingness in survey-collected fields. This suggests the data may be partially or wholly synthetic, which could limit direct real-world deployment.

2. **Categorical granularity mismatch:** The `area` column has 69 categories but some areas may have very few records, making the label-encoded representation unreliable for rare areas. More robust encoding (e.g., target encoding with smoothing) could improve performance.

3. **Boolean features lack nuance:** `has_garden` and `has_ac` are binary. In reality, garden size and the number/type of AC units matter significantly. The binary encoding loses this information.

### Risks of Bias or Unfairness

1. **Geographic bias:** If certain districts are over-represented in the training data, the model may learn stronger patterns for those areas and perform poorly in under-represented regions. Rural districts with few listings may be systematically under-valued or over-valued.

2. **Amenity bias:** Features like `has_ac` and `luxury_score` are correlated with household income levels. In a lending or insurance application, using these features could indirectly discriminate based on socioeconomic status.

3. **Temporal demographic bias:** Houses built in different eras were subject to different building regulations, land laws, and demographic settlement patterns. The model conflates these differences under the single `house_age` feature.

### Potential Real-World Impact and Ethical Considerations

**Positive impact:**
- Empowers first-time homebuyers with transparent, data-driven price benchmarks.
- Assists estate agents and surveyors with quick preliminary valuations.
- Supports financial institutions in collateral assessment for property-backed loans.

**Ethical risks:**
- **Automated discrimination:** If deployed in a mortgage approval pipeline without human oversight, the location-based features could perpetuate structural inequalities in access to finance.
- **Market manipulation:** Sellers with access to the model could artificially inflate listed prices near predicted values, reducing market efficiency.
- **Over-reliance:** Users may treat model predictions as definitive valuations rather than as probabilistic estimates with inherent uncertainty — particularly dangerous in high-value transactions.

**Recommendation:** The tool should be deployed as a **decision-support system** with human oversight, accompanied by prediction confidence intervals, and audited periodically for demographic fairness.

---

## 6. Report Quality & Technical Clarity

This project is structured with clear separation of concerns across source files:

### Project Structure

```
ML 2/
├── data/
│   ├── house_prices_srilanka.csv       # Raw dataset
│   ├── X_train / X_val / X_test.csv    # Preprocessed feature splits
│   ├── y_train / y_val / y_test.csv    # Target splits
│   ├── shap_values.csv                 # Computed SHAP values (2,000 samples)
│   └── shap_importance.csv             # Per-feature SHAP summary
│
├── models/
│   ├── xgb_model.pkl                   # Trained XGBoost model
│   ├── label_encoders.pkl              # Fitted label encoders
│   └── scaler.pkl                      # Fitted StandardScaler
│
├── outputs/
│   ├── plots/                          # 19 output plots (EDA + training + SHAP)
│   └── reports/
│       └── metrics.json                # All evaluation metrics (JSON)
│
├── src/
│   ├── 1_preprocessing.py              # Step 1: Load, clean, engineer, encode, scale, split
│   ├── 2_model_training.py             # Step 2: Baseline comparison, tuning, training, plots
│   ├── 3_explainability.py             # Step 3: SHAP values, plots, interpretation
│   └── run_pipeline.py                 # Master runner — executes all 3 steps in sequence
│
├── streamlit_app.py                    # Interactive web front-end
├── instructions.txt                    # Assignment guidelines
└── README.md                           # This report
```

### How to Reproduce

```bash
# Step 1 — Run the full ML pipeline (preprocessing → training → explainability)
py src/run_pipeline.py

# Step 2 — Launch the interactive web application
py -m streamlit run streamlit_app.py
```

All scripts use `random_state=42` for full reproducibility. All intermediate artefacts (model, encoders, scaler, metrics, SHAP values) are persisted to disk.

---

## 7. Bonus: Front-End Integration

A fully interactive **Streamlit web application** was built and integrated with the trained model, satisfying the bonus criteria for front-end integration.

### Application Pages

#### 🔮 Price Predictor
Users can input any combination of property attributes (district, area, land size, bedrooms, bathrooms, kitchen area, parking, amenities, year built, floors) and instantly receive:
- Predicted price in **LKR and USD**
- Property summary cards
- A **real-time SHAP bar chart** explaining which features drove the specific prediction upward or downward

#### 📊 Model Performance
Displays the complete evaluation dashboard including:
- Test set metric cards (R², RMSE, MAE, MAPE, CV RMSE)
- Six evaluation plots: Actual vs Predicted, Residual Distribution, Feature Importance, Learning Curve, Model Comparison, CV Boxplot

#### 🧠 SHAP Explainability
Displays all global and local SHAP explanations:
- SHAP Beeswarm Summary Plot
- Global Feature Importance (Mean |SHAP|)
- Waterfall plots for the most expensive and cheapest predicted houses
- SHAP Dependence Plots for the top 3 features (perch, kitchen_area_sqft, district)

### Running the App

```bash
py -m streamlit run streamlit_app.py
```

Open **http://localhost:8501** in your browser.

---

## Submission Checklist

| Item | Status |
|------|--------|
| Written Report (this README) | ✅ |
| Source Code (`src/`) | ✅ |
| Dataset (`data/house_prices_srilanka.csv`) | ✅ |
| Preprocessing script | ✅ |
| Training & Evaluation script | ✅ |
| Explainability (SHAP) script | ✅ |
| Front-End Application (Streamlit) | ✅ |
| Evaluation Plots (19 plots) | ✅ |
| Metrics Report (`outputs/reports/metrics.json`) | ✅ |

---

*Assignment submitted for the Machine Learning module. Dataset: House Prices in Sri Lanka (Kaggle). Algorithm: XGBoost Regressor. Explainability: SHAP.*
