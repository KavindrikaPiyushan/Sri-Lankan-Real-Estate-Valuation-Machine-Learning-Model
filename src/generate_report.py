"""
Generate a formatted Word document report for the ML assignment.
"""

import os
from docx import Document
from docx.shared import Pt, RGBColor, Inches, Cm
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

BASE_DIR  = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PLOT_DIR  = os.path.join(BASE_DIR, "outputs", "plots")
OUT_PATH  = os.path.join(BASE_DIR, "ML_Assignment_Report.docx")

doc = Document()

# ── Page margins ──────────────────────────────────────────
for section in doc.sections:
    section.top_margin    = Cm(2.5)
    section.bottom_margin = Cm(2.5)
    section.left_margin   = Cm(2.8)
    section.right_margin  = Cm(2.8)

# ── Style helpers ─────────────────────────────────────────
def set_font(run, name="Calibri", size=11, bold=False, color=None):
    run.font.name  = name
    run.font.size  = Pt(size)
    run.font.bold  = bold
    if color:
        run.font.color.rgb = RGBColor(*color)

def heading1(text):
    p = doc.add_heading(text, level=1)
    p.runs[0].font.color.rgb = RGBColor(0x1A, 0x53, 0x76)   # dark blue
    p.runs[0].font.size = Pt(16)
    return p

def heading2(text):
    p = doc.add_heading(text, level=2)
    p.runs[0].font.color.rgb = RGBColor(0x2A, 0x9D, 0x8F)   # teal
    p.runs[0].font.size = Pt(13)
    return p

def heading3(text):
    p = doc.add_heading(text, level=3)
    p.runs[0].font.color.rgb = RGBColor(0x26, 0x46, 0x53)
    p.runs[0].font.size = Pt(11)
    return p

def body(text, bold_parts=None):
    """Add a body paragraph; bold_parts is a list of substrings to bold."""
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(4)
    if not bold_parts:
        run = p.add_run(text)
        set_font(run)
    else:
        remaining = text
        for bp in bold_parts:
            idx = remaining.find(bp)
            if idx == -1:
                continue
            before = remaining[:idx]
            if before:
                r = p.add_run(before); set_font(r)
            r = p.add_run(bp); set_font(r, bold=True)
            remaining = remaining[idx + len(bp):]
        if remaining:
            r = p.add_run(remaining); set_font(r)
    return p

def bullet(text, level=0):
    p = doc.add_paragraph(style="List Bullet")
    p.paragraph_format.left_indent = Cm(0.5 + level * 0.5)
    p.paragraph_format.space_after = Pt(2)
    run = p.add_run(text)
    set_font(run)
    return p

def add_table(headers, rows, col_widths=None):
    tbl = doc.add_table(rows=1+len(rows), cols=len(headers))
    tbl.style = "Table Grid"
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    # Header row
    hdr_cells = tbl.rows[0].cells
    for i, h in enumerate(headers):
        hdr_cells[i].text = h
        run = hdr_cells[i].paragraphs[0].runs[0]
        set_font(run, bold=True, size=10)
        hdr_cells[i].paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
        tc = hdr_cells[i]._tc
        tcPr = tc.get_or_add_tcPr()
        shd = OxmlElement('w:shd')
        shd.set(qn('w:val'), 'clear')
        shd.set(qn('w:color'), 'auto')
        shd.set(qn('w:fill'), '2A9D8F')
        tcPr.append(shd)
        # white text
        hdr_cells[i].paragraphs[0].runs[0].font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
    # Data rows
    for r_idx, row_data in enumerate(rows):
        row_cells = tbl.rows[r_idx+1].cells
        for c_idx, val in enumerate(row_data):
            row_cells[c_idx].text = str(val)
            row_cells[c_idx].paragraphs[0].runs[0].font.size = Pt(10)
            row_cells[c_idx].paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
        if r_idx % 2 == 0:
            for cell in row_cells:
                tc = cell._tc
                tcPr = tc.get_or_add_tcPr()
                shd = OxmlElement('w:shd')
                shd.set(qn('w:val'), 'clear')
                shd.set(qn('w:color'), 'auto')
                shd.set(qn('w:fill'), 'EAF4F4')
                tcPr.append(shd)
    if col_widths:
        for i, row in enumerate(tbl.rows):
            for j, cell in enumerate(row.cells):
                cell.width = Cm(col_widths[j])
    doc.add_paragraph()
    return tbl

def add_image(filename, caption="", width=Inches(5.5)):
    path = os.path.join(PLOT_DIR, filename)
    if os.path.exists(path):
        doc.add_picture(path, width=width)
        last = doc.paragraphs[-1]
        last.alignment = WD_ALIGN_PARAGRAPH.CENTER
        if caption:
            cap = doc.add_paragraph(caption)
            cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
            cap.runs[0].font.size = Pt(9)
            cap.runs[0].font.italic = True
            cap.runs[0].font.color.rgb = RGBColor(0x55, 0x55, 0x55)
        doc.add_paragraph()

def divider():
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(2)
    p.paragraph_format.space_after  = Pt(6)
    run = p.add_run("─" * 80)
    run.font.color.rgb = RGBColor(0xCC, 0xCC, 0xCC)
    run.font.size = Pt(7)

# ══════════════════════════════════════════════════════════
# TITLE PAGE
# ══════════════════════════════════════════════════════════
title = doc.add_paragraph()
title.alignment = WD_ALIGN_PARAGRAPH.CENTER
title.paragraph_format.space_before = Pt(60)
r = title.add_run("Machine Learning Assignment Report")
set_font(r, size=24, bold=True, color=(0x1A, 0x53, 0x76))

sub = doc.add_paragraph()
sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
r2 = sub.add_run("House Price Prediction in Sri Lanka")
set_font(r2, size=16, color=(0x2A, 0x9D, 0x8F))

doc.add_paragraph()
meta_lines = [
    "Algorithm: XGBoost Regressor",
    "Dataset:   House Prices in Sri Lanka (Kaggle) — 20,000 Records",
    "Test R²:   0.9673   |   Test MAE: LKR 1,447,822",
    "Explainability: SHAP (SHapley Additive exPlanations)",
    "Front-End: Streamlit Web Application",
]
for line in meta_lines:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run(line)
    set_font(r, size=11, color=(0x33, 0x33, 0x33))

doc.add_page_break()

# ══════════════════════════════════════════════════════════
# SECTION 1: PROBLEM DEFINITION & DATASET
# ══════════════════════════════════════════════════════════
heading1("1. Problem Definition & Dataset Collection")

heading2("1.1 Problem Description")
body("Real estate pricing in Sri Lanka is a complex, multi-variable challenge that affects homebuyers, sellers, property developers, and financial institutions. The lack of transparent, data-driven pricing tools means buyers often overpay and sellers underprice their properties. This project addresses that gap by building a machine learning model that accurately predicts house prices based on measurable property attributes.")
body("Predicting house prices from attributes such as land size, number of bedrooms, district, and amenities has direct real-world relevance: it supports fair property valuation, aids real estate agents in competitive pricing, and assists banks in property-backed loan assessments.")

heading2("1.2 Data Source")
bullet("Dataset Name: House Prices in Sri Lanka")
bullet("Source: Kaggle (publicly available dataset)")
bullet("Collection Method: Downloaded directly from Kaggle. The dataset aggregates real estate listing data across Sri Lanka, covering 25 districts and 69 distinct areas.")

heading2("1.3 Dataset Overview")
add_table(
    ["Property", "Value"],
    [
        ["Total Records", "20,000"],
        ["Original Features", "14"],
        ["Features (after engineering)", "17"],
        ["Target Variable", "price_lkr (House Price in LKR)"],
        ["Missing Values", "0"],
        ["Duplicate Records", "0"],
        ["Price Range", "LKR 1.5 Million – LKR 150 Million"],
        ["Mean Price", "LKR 15.98 Million"],
    ],
    col_widths=[6, 9]
)

heading2("1.4 Features and Target Variable")
add_table(
    ["Feature", "Type", "Description"],
    [
        ["district", "Categorical", "Administrative district (25 unique)"],
        ["area", "Categorical", "Specific locality (69 unique)"],
        ["perch", "Numeric", "Land size in perches (1 perch ≈ 25.3 m²)"],
        ["bedrooms", "Numeric", "Number of bedrooms"],
        ["bathrooms", "Numeric", "Number of bathrooms"],
        ["kitchen_area_sqft", "Numeric", "Kitchen area (sq ft)"],
        ["parking_spots", "Numeric", "Number of parking spaces"],
        ["has_garden", "Boolean", "Presence of a garden"],
        ["has_ac", "Boolean", "Presence of air conditioning"],
        ["water_supply", "Categorical", "Type of water supply"],
        ["electricity", "Categorical", "Type of electricity connection"],
        ["floors", "Numeric", "Number of floors"],
        ["year_built", "Numeric", "Year of construction"],
        ["price_lkr", "Numeric", "TARGET — House price in LKR"],
    ],
    col_widths=[4, 3, 8]
)

heading2("1.5 Preprocessing")

heading3("Missing Value Handling")
body("All 14 features were confirmed to have zero missing values. The pipeline includes robust logic to fill numeric columns with the median and categorical columns with the mode, ensuring generalisability to future data.")

heading3("Duplicate Removal")
body("Zero duplicate rows were identified. The pipeline checks and removes duplicates automatically before any further processing.")

heading3("Feature Engineering")
body("Five new features were derived from the original data to capture higher-order relationships:")
add_table(
    ["New Feature", "Formula", "Rationale"],
    [
        ["house_age", "2025 − year_built", "Newer houses command a premium"],
        ["total_rooms", "bedrooms + bathrooms", "Overall living space indicator"],
        ["kitchen_per_room", "kitchen_area_sqft / (total_rooms + 1)", "Kitchen quality per living space unit"],
        ["perch_per_bedroom", "perch / (bedrooms + 1)", "Land efficiency relative to bedrooms"],
        ["luxury_score", "has_ac + has_garden + (parking > 1)", "Composite amenity score (0–3)"],
    ],
    col_widths=[4, 6, 6]
)

heading3("Outlier Detection and Capping")
body("The IQR (Interquartile Range) method was applied to all numeric columns. Outliers were winsorized (capped to IQR bounds) rather than removed, preserving dataset size while eliminating the effect of extreme values. Notable: 544 outliers in perch and 949 in price_lkr were capped.")

heading3("Label Encoding")
body("Four categorical columns were label-encoded: district (25 categories), area (69 categories), water_supply (3 categories), electricity (3 categories). All encoders were saved to disk for consistent prediction-time encoding.")

heading3("Target Variable Transformation")
body("The target price_lkr was log-transformed using log1p() to convert the right-skewed price distribution into a near-normal distribution. Predictions are reversed with expm1() to present results in actual LKR values.")

heading3("Feature Scaling")
body("StandardScaler was applied to continuous numeric features. The scaler was fitted only on training data and applied identically to validation and test sets to prevent data leakage.")

heading3("Data Splitting (70 / 15 / 15)")
add_table(
    ["Split", "Proportion", "Samples"],
    [
        ["Training", "70%", "14,000"],
        ["Validation", "15%", "3,000"],
        ["Test", "15%", "3,000"],
    ],
    col_widths=[5, 5, 5]
)

heading3("EDA Visualisations")
add_image("01_price_distribution.png", "Figure 1: Price Distribution — Raw LKR vs Log-Transformed", width=Inches(5.5))
add_image("02_correlation_heatmap.png", "Figure 2: Feature Correlation Heatmap", width=Inches(5.5))
add_image("04_price_by_district.png", "Figure 3: House Price Distribution by Top 10 Districts", width=Inches(5.5))

doc.add_page_break()

# ══════════════════════════════════════════════════════════
# SECTION 2: ALGORITHM SELECTION
# ══════════════════════════════════════════════════════════
heading1("2. Selection of a New Machine Learning Algorithm")

heading2("2.1 Selected Algorithm: XGBoost Regressor")
body("XGBoost (Extreme Gradient Boosting) was selected as the primary algorithm for this regression task. It is a scalable, high-performance implementation of gradient boosted decision trees that consistently outperforms classical models on structured tabular data.")

heading2("2.2 Why XGBoost?")

heading3("Algorithmic Justification")
body("XGBoost constructs an ensemble of decision trees sequentially, where each successive tree is trained to correct the prediction errors (residuals) of the previous ensemble. This fundamentally differs from a standard Decision Tree (single tree, no correction) or Random Forest (parallel ensemble with averaging). The gradient boosting process minimises a differentiable loss function using both first-order (gradient) and second-order (Hessian) information, enabling faster and more stable convergence.")

heading3("Key Advantages over Standard Models")
add_table(
    ["Capability", "Linear Reg.", "Decision Tree", "Random Forest", "XGBoost"],
    [
        ["Handles non-linearity", "✗", "✓", "✓", "✓"],
        ["Ensemble method", "✗", "✗", "✓", "✓"],
        ["Sequential error correction", "✗", "✗", "✗", "✓"],
        ["Built-in L1/L2 regularisation", "Partial", "✗", "✗", "✓"],
        ["Handles missing values", "✗", "✗", "✗", "✓"],
        ["Histogram-based tree building", "✗", "✗", "✗", "✓"],
    ],
    col_widths=[5.5, 2.5, 2.5, 2.5, 2.5]
)

heading3("Specific Reasons for Selection")
bullet("Regularisation: Built-in L1 (reg_alpha) and L2 (reg_lambda) terms prevent overfitting.")
bullet("Mixed feature types: Handles numeric, binary and encoded categorical features natively.")
bullet("Speed: The hist tree method significantly reduces computation time.")
bullet("Second-order optimisation: Uses both gradient and Hessian; more accurate than sklearn GBR.")
bullet("Proven performance: Consistently tops Kaggle leaderboards for tabular regression tasks.")

doc.add_page_break()

# ══════════════════════════════════════════════════════════
# SECTION 3: TRAINING & EVALUATION
# ══════════════════════════════════════════════════════════
heading1("3. Model Training and Evaluation")

heading2("3.1 Hyperparameter Tuning")
body("GridSearchCV with 5-fold cross-validation was applied over a grid of 16 parameter combinations on the combined training + validation set.")

add_table(
    ["Parameter", "Values Searched", "Best Value"],
    [
        ["n_estimators", "300, 500", "500"],
        ["max_depth", "5, 7", "5"],
        ["learning_rate", "0.05, 0.08", "0.05"],
        ["subsample", "0.8", "0.8"],
        ["colsample_bytree", "0.8", "0.8"],
        ["reg_alpha", "0.0, 0.05", "0.05"],
        ["reg_lambda", "1.0", "1.0"],
    ],
    col_widths=[5, 5, 5]
)

body("Best GridSearchCV RMSE (5-fold CV): 0.13496")

heading2("3.2 Performance Metrics")
add_table(
    ["Metric", "Training", "Validation", "Test"],
    [
        ["R²", "0.9773", "0.9662", "0.9673"],
        ["RMSE (log)", "0.1127", "0.1349", "0.1347"],
        ["MAE (log)", "0.0896", "0.1073", "0.1068"],
        ["MAPE", "0.56%", "0.67%", "0.66%"],
        ["MAE (LKR)", "1,214,111", "1,447,130", "1,447,822"],
    ],
    col_widths=[4.5, 4, 4, 4]
)

body("The small gap between training and test R² (0.977 vs 0.967) confirms the model generalises well with minimal overfitting.")

heading2("3.3 5-Fold Cross-Validation")
body("Mean CV RMSE: 0.13509  ±  0.00144 — The very low standard deviation confirms stable and consistent performance across different data subsets.")

heading2("3.4 Baseline Comparison")
add_table(
    ["Algorithm", "RMSE (log)", "R²"],
    [
        ["Linear Regression", "0.3098", "0.8216"],
        ["Decision Tree (depth=8)", "0.2014", "0.9246"],
        ["Random Forest (100 trees)", "0.1519", "0.9571"],
        ["Gradient Boosting (sklearn)", "0.1392", "0.9640"],
        ["XGBoost (Tuned) ★", "0.1347", "0.9673"],
    ],
    col_widths=[7.5, 4, 4]
)

body("XGBoost achieves the lowest RMSE and highest R² — a 56.5% reduction in RMSE over Linear Regression.")

heading2("3.5 Evaluation Plots")
add_image("06_actual_vs_predicted.png", "Figure 4: Actual vs Predicted Price — Test Set", width=Inches(4.5))
add_image("07_residuals.png", "Figure 5: Residual Distribution and Residuals vs Predicted", width=Inches(5.5))
add_image("09_learning_curve.png", "Figure 6: XGBoost Learning Curve (Validation RMSE)", width=Inches(5))
add_image("10_model_comparison.png", "Figure 7: Model Comparison — RMSE and R² across Algorithms", width=Inches(5.5))
add_image("08_feature_importance.png", "Figure 8: Top-15 Feature Importances (XGBoost Gain)", width=Inches(5))

doc.add_page_break()

# ══════════════════════════════════════════════════════════
# SECTION 4: EXPLAINABILITY
# ══════════════════════════════════════════════════════════
heading1("4. Explainability & Interpretation")

heading2("4.1 Method: SHAP (SHapley Additive exPlanations)")
body("SHAP was selected as the explainability method because it provides both global (model-wide) and local (per-prediction) explanations grounded in cooperative game theory. Each feature's SHAP value represents its marginal contribution to a prediction, averaged across all possible coalitions of features — satisfying formal fairness properties that simpler feature importance scores do not guarantee.")

heading2("4.2 Global Feature Importance")
add_table(
    ["Rank", "Feature", "Mean |SHAP|", "Direction"],
    [
        ["1", "perch (land size)", "0.3787", "↑ Raises price"],
        ["2", "kitchen_area_sqft", "0.1934", "↑ Raises price"],
        ["3", "district_enc", "0.1505", "Location-dependent"],
        ["4", "house_age", "0.0470", "↓ Older = lower price"],
        ["5", "area_enc", "0.0443", "Location-dependent"],
        ["6", "floors", "0.0304", "↑ More floors = higher"],
        ["7", "has_ac", "0.0301", "↑ Raises price"],
        ["8", "parking_spots", "0.0268", "↑ Raises price"],
        ["9", "perch_per_bedroom", "0.0219", "↑ Raises price"],
        ["10", "luxury_score", "0.0132", "↑ Raises price"],
    ],
    col_widths=[2, 5, 3.5, 5]
)

heading2("4.3 What the Model Has Learned")

heading3("Land size (perch) is the dominant driver")
body("With a mean |SHAP| of 0.3787 — nearly double the second feature — land size is by far the strongest predictor. This aligns with Sri Lankan real estate norms where land (perch) value is assessed independently from the structure. The SHAP dependence plot shows a near-monotonic positive relationship: more perches, higher predicted price.")

heading3("Kitchen area acts as a proxy for overall build quality")
body("A large kitchen area (SHAP = 0.1934) signals a higher-quality house overall. In Sri Lankan residential construction, spacious kitchens are associated with custom-built, upper-tier homes rather than standard developer units.")

heading3("Location encodes economic disparity")
body("District (0.1505) and area (0.0443) together account for significant variance. Colombo and Gampaha command large price premiums over rural districts such as Mullaitivu or Vavuniya.")

heading3("House age has a clear negative effect")
body("Newer properties (lower house_age) receive positive SHAP values; older properties receive negative SHAP values — consistent with real-world depreciation and buyer preference for modern construction.")

heading3("Alignment with Domain Knowledge")
body("The SHAP results align strongly with established Sri Lankan real estate conventions: land is priced separately from the building; the Western Province has the highest property values; newer houses depreciate less; kitchen and build quality signal property class. This confirms the model has learned economically meaningful patterns rather than spurious correlations.")

heading2("4.4 SHAP Visualisations")
add_image("12_shap_summary.png", "Figure 9: SHAP Beeswarm Summary — Feature Impact Across All Samples", width=Inches(5.5))
add_image("13_shap_bar.png", "Figure 10: Global Feature Importance (Mean |SHAP Value|)", width=Inches(5))
add_image("14_shap_waterfall_expensive.png", "Figure 11: SHAP Waterfall — Most Expensive Predicted House", width=Inches(5))
add_image("15_shap_waterfall_cheap.png", "Figure 12: SHAP Waterfall — Cheapest Predicted House", width=Inches(5))

doc.add_page_break()

# ══════════════════════════════════════════════════════════
# SECTION 5: CRITICAL DISCUSSION
# ══════════════════════════════════════════════════════════
heading1("5. Critical Discussion")

heading2("5.1 Limitations of the Model")
bullet("Static snapshot in time: The model reflects a single time period. Sri Lankan property markets are subject to significant volatility. The model requires periodic retraining to remain accurate.", level=0)
bullet("Perch dominance: The overwhelming influence of land size may oversimplify predictions for urban apartments where unit square footage — not land — drives value.", level=0)
bullet("No price normalisation for inflation: A house built in 1985 valued at LKR 5M is vastly different in real terms from a 2020 house at the same price.", level=0)
bullet("Limited feature set: Important drivers absent from the dataset include proximity to schools and hospitals, building condition, title deed type, and flood risk.", level=0)

heading2("5.2 Data Quality Issues")
bullet("Possible synthetic origin: The dataset has no missing values in any column — unusual for real estate data — suggesting it may be partially synthetic, limiting direct real-world deployment.", level=0)
bullet("Categorical granularity mismatch: Some areas may have very few records, making label-encoded representations unreliable for rare locations.", level=0)
bullet("Binary features lack nuance: has_garden and has_ac are binary. In reality, garden size and AC type matter significantly but this detail is lost.", level=0)

heading2("5.3 Risks of Bias or Unfairness")
bullet("Geographic bias: Over-represented districts may lead to better model performance in urban areas and poorer performance in rural or under-represented regions.", level=0)
bullet("Socioeconomic bias: Features like has_ac and luxury_score correlate with household income. In lending applications, these could indirectly discriminate by socioeconomic status.", level=0)
bullet("Temporal demographic bias: Houses from different eras reflect different regulations and settlement patterns, all collapsed into the single house_age feature.", level=0)

heading2("5.4 Potential Real-World Impact and Ethical Considerations")
heading3("Positive Impact")
bullet("Empowers first-time homebuyers with transparent, data-driven price benchmarks.")
bullet("Assists estate agents and surveyors with quick preliminary valuations.")
bullet("Supports financial institutions in collateral assessment for property-backed loans.")

heading3("Ethical Risks")
bullet("Automated discrimination: Location-based features could perpetuate structural inequalities in access to finance if used without human oversight.")
bullet("Market manipulation: Sellers with model access could artificially inflate listed prices near predicted values.")
bullet("Over-reliance: Users may treat predictions as definitive valuations rather than probabilistic estimates — particularly dangerous in high-value transactions.")

body("Recommendation: The tool should be deployed as a decision-support system with human oversight, confidence intervals, and periodic demographic fairness audits.")

doc.add_page_break()

# ══════════════════════════════════════════════════════════
# SECTION 6: REPORT QUALITY & TECHNICAL CLARITY
# ══════════════════════════════════════════════════════════
heading1("6. Report Quality & Technical Clarity")

heading2("6.1 Project Structure")
code_lines = [
    "ML 2/",
    "├── data/                          # Raw + preprocessed CSV splits, SHAP values",
    "├── models/                        # xgb_model.pkl, label_encoders.pkl, scaler.pkl",
    "├── outputs/",
    "│   ├── plots/                     # 19 output plots (EDA + training + SHAP)",
    "│   └── reports/metrics.json       # All evaluation metrics",
    "├── src/",
    "│   ├── 1_preprocessing.py         # Load, clean, engineer, encode, scale, split",
    "│   ├── 2_model_training.py        # Baseline, tuning, training, evaluation, plots",
    "│   ├── 3_explainability.py        # SHAP values, plots, interpretation",
    "│   └── run_pipeline.py            # Master runner",
    "├── streamlit_app.py               # Interactive web front-end",
    "└── README.md                      # Full assignment report",
]
p = doc.add_paragraph()
for line in code_lines:
    r = p.add_run(line + "\n")
    r.font.name = "Courier New"
    r.font.size = Pt(9)

heading2("6.2 Reproducing Results")
body("All scripts use random_state=42 for full reproducibility. Run the pipeline with:")
p = doc.add_paragraph()
r = p.add_run("py src/run_pipeline.py")
r.font.name = "Courier New"
r.font.size = Pt(10)
r.font.bold = True

doc.add_page_break()

# ══════════════════════════════════════════════════════════
# SECTION 7: BONUS FRONT-END
# ══════════════════════════════════════════════════════════
heading1("7. Bonus: Front-End Integration")

body("A fully interactive Streamlit web application was built and integrated with the trained model, satisfying the bonus criteria for front-end integration.")

heading2("7.1 Application Pages")
heading3("🔮 Price Predictor")
body("Users can input any combination of property attributes and instantly receive:")
bullet("Predicted price in LKR and USD")
bullet("Property summary metric cards")
bullet("A real-time SHAP bar chart explaining which features drove the prediction up or down")

heading3("📊 Model Performance")
body("Displays the complete evaluation dashboard including test set metric cards (R², RMSE, MAE, MAPE, CV RMSE) and six evaluation plots.")

heading3("🧠 SHAP Explainability")
body("Displays global and local SHAP explanations including beeswarm summary, global importance bar chart, waterfall plots for extreme predictions, and dependence plots for the top 3 features.")

heading2("7.2 Running the App")
p = doc.add_paragraph()
r = p.add_run("py -m streamlit run streamlit_app.py")
r.font.name = "Courier New"
r.font.size = Pt(10)
r.font.bold = True
body("Then open http://localhost:8501 in your browser.")

doc.add_page_break()

# ══════════════════════════════════════════════════════════
# SUBMISSION CHECKLIST
# ══════════════════════════════════════════════════════════
heading1("Submission Checklist")
add_table(
    ["Item", "Status"],
    [
        ["Written Report (README.md / Word document)", "✅ Complete"],
        ["Source Code (src/ directory)", "✅ Complete"],
        ["Dataset (data/house_prices_srilanka.csv)", "✅ Included"],
        ["Preprocessing script (1_preprocessing.py)", "✅ Complete"],
        ["Training & Evaluation script (2_model_training.py)", "✅ Complete"],
        ["Explainability / SHAP script (3_explainability.py)", "✅ Complete"],
        ["Front-End Application (streamlit_app.py)", "✅ Complete"],
        ["Evaluation Plots (19 plots in outputs/plots/)", "✅ Generated"],
        ["Metrics Report (outputs/reports/metrics.json)", "✅ Generated"],
    ],
    col_widths=[11, 4]
)

# ── Save ──────────────────────────────────────────────────
doc.save(OUT_PATH)
print(f"✅ Report saved to: {OUT_PATH}")
