"""
=============================================================
  House Price Predictor — Sri Lanka
  Streamlit Frontend (Bonus: Front-End Integration)
=============================================================
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
import os
import pickle
import json
import shap

# ─── Page Config ──────────────────────────────────────────
st.set_page_config(
    page_title="Lanka House Price Predictor",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─── Custom CSS ───────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700;900&display=swap');

* { font-family: 'Inter', sans-serif; }

/* Dark gradient background */
.stApp {
    background: linear-gradient(135deg, #0f0c29, #302b63, #24243e);
    min-height: 100vh;
}

/* Hero header */
.hero-box {
    background: linear-gradient(135deg, rgba(42,157,143,0.25), rgba(231,111,81,0.2));
    border: 1px solid rgba(42,157,143,0.4);
    border-radius: 20px;
    padding: 2.5rem 2rem 2rem;
    margin-bottom: 2rem;
    text-align: center;
    backdrop-filter: blur(10px);
}
.hero-title {
    font-size: 2.6rem;
    font-weight: 900;
    background: linear-gradient(90deg, #2a9d8f, #e9c46a, #e76f51);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin: 0;
}
.hero-subtitle {
    font-size: 1.05rem;
    color: rgba(255,255,255,0.7);
    margin-top: 0.5rem;
}

/* Metric cards */
.metric-card {
    background: linear-gradient(135deg, rgba(255,255,255,0.07), rgba(255,255,255,0.03));
    border: 1px solid rgba(255,255,255,0.12);
    border-radius: 16px;
    padding: 1.2rem 1.5rem;
    text-align: center;
    backdrop-filter: blur(6px);
    transition: transform 0.2s, border-color 0.2s;
}
.metric-card:hover {
    transform: translateY(-3px);
    border-color: rgba(42,157,143,0.5);
}
.metric-val {
    font-size: 1.9rem;
    font-weight: 800;
    color: #2a9d8f;
}
.metric-lbl {
    font-size: 0.8rem;
    color: rgba(255,255,255,0.55);
    text-transform: uppercase;
    letter-spacing: 1px;
}

/* Predict button */
.stButton > button {
    background: linear-gradient(135deg, #2a9d8f, #e76f51) !important;
    color: white !important;
    font-weight: 700 !important;
    font-size: 1.1rem !important;
    border: none !important;
    border-radius: 12px !important;
    padding: 0.75rem 2rem !important;
    width: 100% !important;
    transition: opacity 0.2s, transform 0.2s !important;
}
.stButton > button:hover {
    opacity: 0.9 !important;
    transform: translateY(-2px) !important;
}

/* Price result */
.price-result {
    background: linear-gradient(135deg, rgba(42,157,143,0.3), rgba(231,111,81,0.2));
    border: 2px solid rgba(42,157,143,0.6);
    border-radius: 20px;
    padding: 2rem;
    text-align: center;
    margin: 1.5rem 0;
}
.price-amount {
    font-size: 2.4rem;
    font-weight: 900;
    color: #e9c46a;
}
.price-usd {
    font-size: 1.1rem;
    color: rgba(255,255,255,0.6);
    margin-top: 0.3rem;
}

/* Section headers */
.section-header {
    font-size: 1.4rem;
    font-weight: 700;
    color: #2a9d8f;
    border-bottom: 2px solid rgba(42,157,143,0.3);
    padding-bottom: 0.4rem;
    margin: 1.5rem 0 1rem;
}

/* Info pill */
.info-pill {
    background: rgba(233,196,106,0.15);
    border: 1px solid rgba(233,196,106,0.3);
    border-radius: 20px;
    padding: 0.3rem 0.9rem;
    font-size: 0.85rem;
    color: #e9c46a;
    display: inline-block;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, rgba(15,12,41,0.9), rgba(48,43,99,0.85)) !important;
    border-right: 1px solid rgba(255,255,255,0.08);
}

/* All text to white */
h1,h2,h3,h4,p,label,div { color: rgba(255,255,255,0.9) !important; }
.stMarkdown, .stText { color: rgba(255,255,255,0.85) !important; }
</style>
""", unsafe_allow_html=True)

# ─── Paths ────────────────────────────────────────────────
BASE_DIR  = os.path.dirname(os.path.abspath(__file__))
DATA_DIR  = os.path.join(BASE_DIR, "data")
MODEL_DIR = os.path.join(BASE_DIR, "models")
PLOT_DIR  = os.path.join(BASE_DIR, "outputs", "plots")
REPORT_DIR= os.path.join(BASE_DIR, "outputs", "reports")

# ─── Load Artifacts ───────────────────────────────────────
@st.cache_resource
def load_artifacts():
    with open(os.path.join(MODEL_DIR, "xgb_model.pkl"), "rb") as f:
        model = pickle.load(f)
    with open(os.path.join(MODEL_DIR, "label_encoders.pkl"), "rb") as f:
        le_dict = pickle.load(f)
    with open(os.path.join(MODEL_DIR, "scaler.pkl"), "rb") as f:
        scaler = pickle.load(f)
    metrics = {}
    metrics_path = os.path.join(REPORT_DIR, "metrics.json")
    if os.path.exists(metrics_path):
        with open(metrics_path) as f:
            metrics = json.load(f)
    return model, le_dict, scaler, metrics

try:
    model, le_dict, scaler, metrics = load_artifacts()
    model_loaded = True
except Exception as e:
    model_loaded = False
    st.error(f"⚠️ Model not found. Please run the training pipeline first.\n\nError: {e}")

# ─── Sidebar ──────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🏠 Navigation")
    page = st.radio("", ["🔮 Price Predictor", "📊 Model Performance",
                          "🧠 SHAP Explainability"],
                    label_visibility="collapsed")
    st.divider()
    st.caption("🇱🇰 House Prices ML Project\nAlgorithm: XGBoost Regressor")

# ─── Hero Header ──────────────────────────────────────────
st.markdown("""
<div class="hero-box">
    <p class="hero-title">🏠 Lanka House Price Predictor</p>
    <p class="hero-subtitle">Machine Learning–powered real estate valuation for Sri Lanka</p>
    <span class="info-pill">XGBoost Regressor &nbsp;|&nbsp; 20,000 Property Records &nbsp;|&nbsp; SHAP Explainability</span>
</div>
""", unsafe_allow_html=True)

# ======================================================
# PAGE 1: PRICE PREDICTOR
# ======================================================
if page == "🔮 Price Predictor":
    st.markdown('<div class="section-header">🔮 Predict House Price</div>', unsafe_allow_html=True)

    if not model_loaded:
        st.warning("Run `py src/run_pipeline.py` to train the model first.")
        st.stop()

    # District options from label encoder
    districts = sorted(le_dict['district'].classes_)
    areas      = sorted(le_dict['area'].classes_)
    water_opts = sorted(le_dict['water_supply'].classes_)
    elec_opts  = sorted(le_dict['electricity'].classes_)

    col1, col2, col3 = st.columns([1, 1, 1])

    with col1:
        st.markdown("**📍 Location**")
        district = st.selectbox("District", districts, key="district")
        area     = st.selectbox("Area", areas, key="area")

        st.markdown("**🏗️ Property Details**")
        perch     = st.slider("Land Size (Perch)", 2, 80, 10)
        floors    = st.slider("Number of Floors", 1, 5, 2)
        year_built= st.slider("Year Built", 1985, 2025, 2005)

    with col2:
        st.markdown("**🛏️ Interior**")
        bedrooms  = st.slider("Bedrooms", 1, 7, 3)
        bathrooms = st.slider("Bathrooms", 1, 5, 2)
        kitchen   = st.slider("Kitchen Area (sq ft)", 50, 500, 150)
        parking   = st.slider("Parking Spots", 0, 5, 1)

    with col3:
        st.markdown("**⚡ Utilities & Amenities**")
        water    = st.selectbox("Water Supply", water_opts)
        elec     = st.selectbox("Electricity", elec_opts)
        has_garden = st.checkbox("🌺 Has Garden", value=False)
        has_ac     = st.checkbox("❄️ Has Air Conditioning", value=False)

        st.markdown("---")
        predict_btn = st.button("🔮 Predict Price", use_container_width=True)

    if predict_btn:
        # Build feature row exactly like training
        house_age        = 2025 - year_built
        total_rooms      = bedrooms + bathrooms
        kitchen_per_room = kitchen / (total_rooms + 1)
        perch_per_bedroom= perch / (bedrooms + 1)
        luxury_score     = int(has_ac) + int(has_garden) + int(parking > 1)

        # Encode categoricals
        try:
            district_enc = le_dict['district'].transform([district])[0]
        except:
            district_enc = 0
        try:
            area_enc = le_dict['area'].transform([area])[0]
        except:
            area_enc = 0
        try:
            water_enc = le_dict['water_supply'].transform([water])[0]
        except:
            water_enc = 0
        try:
            elec_enc = le_dict['electricity'].transform([elec])[0]
        except:
            elec_enc = 0

        # Feature order must match training
        input_df = pd.DataFrame([{
            'perch'           : perch,
            'bedrooms'        : bedrooms,
            'bathrooms'       : bathrooms,
            'kitchen_area_sqft': kitchen,
            'parking_spots'   : parking,
            'has_garden'      : int(has_garden),
            'has_ac'          : int(has_ac),
            'floors'          : floors,
            'house_age'       : house_age,
            'total_rooms'     : total_rooms,
            'kitchen_per_room': kitchen_per_room,
            'perch_per_bedroom': perch_per_bedroom,
            'luxury_score'    : luxury_score,
            'district_enc'    : district_enc,
            'area_enc'        : area_enc,
            'water_supply_enc': water_enc,
            'electricity_enc' : elec_enc,
        }])

        # Apply scaling to the same columns used in training
        scale_cols = ['perch', 'kitchen_area_sqft', 'parking_spots', 'floors',
                      'house_age', 'kitchen_per_room', 'perch_per_bedroom']
        try:
            input_df[scale_cols] = scaler.transform(input_df[scale_cols])
        except Exception as e:
            st.warning(f"Scaler warning: {e}")

        # Predict
        log_pred = model.predict(input_df)[0]
        price_lkr = np.expm1(log_pred)
        price_usd = price_lkr / 300  # approx rate

        st.markdown(f"""
        <div class="price-result">
            <div style="font-size:1.1rem; color:rgba(255,255,255,0.7); margin-bottom:0.5rem;">
                🏷️ Estimated Market Price
            </div>
            <div class="price-amount">LKR {price_lkr:,.0f}</div>
            <div class="price-usd">≈ USD {price_usd:,.0f} &nbsp;|&nbsp; LKR {price_lkr/1e6:.2f} Million</div>
        </div>
        """, unsafe_allow_html=True)

        # Summary cards
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Property Size", f"{perch} perch")
        c2.metric("Bedrooms", f"{bedrooms} bed / {bathrooms} bath")
        c3.metric("Year Built", f"{year_built}")
        c4.metric("Luxury Score", f"{luxury_score}/3")

        # Quick SHAP for this prediction
        with st.expander("🧠 View SHAP Explanation for this Prediction"):
            try:
                explainer = shap.TreeExplainer(model)
                shap_vals = explainer.shap_values(input_df)
                fig, ax = plt.subplots(figsize=(10, 5))
                shap_series = pd.Series(shap_vals[0], index=input_df.columns).sort_values()
                colors_s = ['#e76f51' if v > 0 else '#2a9d8f' for v in shap_series]
                ax.barh(shap_series.index, shap_series.values, color=colors_s, edgecolor='none')
                ax.axvline(0, color='white', linewidth=0.8, alpha=0.5)
                ax.set_facecolor('#1a1a2e')
                fig.patch.set_facecolor('#1a1a2e')
                ax.tick_params(colors='white')
                ax.xaxis.label.set_color('white')
                ax.yaxis.label.set_color('white')
                ax.set_title('SHAP Attribution — This Prediction', color='white', fontsize=12, fontweight='bold')
                ax.set_xlabel('SHAP Value (Impact on log-Price)', color='white')
                plt.tight_layout()
                st.pyplot(fig, use_container_width=True)
                plt.close()
            except Exception as e:
                st.info(f"SHAP explanation: {e}")

# ======================================================
# PAGE 2: MODEL PERFORMANCE
# ======================================================
elif page == "📊 Model Performance":
    st.markdown('<div class="section-header">📊 Model Performance Dashboard</div>', unsafe_allow_html=True)

    if not model_loaded or not metrics:
        st.warning("Run the training pipeline first.")
        st.stop()

    # ── Top Metrics ──
    st.markdown("### 🎯 Test Set Metrics")
    tm = metrics.get("test_metrics", {})
    vm = metrics.get("val_metrics", {})
    cm = metrics.get("cv_mean_rmse", 0)

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.markdown(f'<div class="metric-card"><div class="metric-val">{tm.get("R2",0):.4f}</div><div class="metric-lbl">Test R²</div></div>', unsafe_allow_html=True)
    c2.markdown(f'<div class="metric-card"><div class="metric-val">{tm.get("RMSE_log",0):.4f}</div><div class="metric-lbl">Test RMSE</div></div>', unsafe_allow_html=True)
    c3.markdown(f'<div class="metric-card"><div class="metric-val">{tm.get("MAE_log",0):.4f}</div><div class="metric-lbl">Test MAE</div></div>', unsafe_allow_html=True)
    c4.markdown(f'<div class="metric-card"><div class="metric-val">{tm.get("MAPE",0):.2f}%</div><div class="metric-lbl">Test MAPE</div></div>', unsafe_allow_html=True)
    c5.markdown(f'<div class="metric-card"><div class="metric-val">{cm:.4f}</div><div class="metric-lbl">CV RMSE (5-fold)</div></div>', unsafe_allow_html=True)
    st.write("")

    # ── Plots ──
    st.markdown("### 📉 Evaluation Plots")
    plots = [
        ("06_actual_vs_predicted.png", "Actual vs Predicted"),
        ("07_residuals.png",           "Residual Analysis"),
        ("08_feature_importance.png",  "Feature Importance"),
        ("09_learning_curve.png",      "Learning Curve"),
        ("10_model_comparison.png",    "Model Comparison"),
        ("11_cv_boxplot.png",          "CV RMSE Boxplot"),
    ]
    for i in range(0, len(plots), 2):
        cols = st.columns(2)
        for j, (fname, title) in enumerate(plots[i:i+2]):
            path = os.path.join(PLOT_DIR, fname)
            if os.path.exists(path):
                with cols[j]:
                    st.image(path, caption=title, use_container_width=True)

# ======================================================
# PAGE 3: SHAP EXPLAINABILITY
# ======================================================
elif page == "🧠 SHAP Explainability":
    st.markdown('<div class="section-header">🧠 SHAP — Model Explainability</div>', unsafe_allow_html=True)

    st.info("""
    **SHAP (SHapley Additive exPlanations)** provides both **global** (overall) and 
    **local** (instance-level) explanations using game-theory-based attribution.
    Red = feature increases price prediction | Blue = feature decreases price prediction.
    """)

    shap_plots = [
        ("12_shap_summary.png",             "🐝 SHAP Beeswarm Summary"),
        ("13_shap_bar.png",                 "📊 Global Feature Importance (Mean |SHAP|)"),
        ("14_shap_waterfall_expensive.png", "💰 Waterfall — Most Expensive House"),
        ("15_shap_waterfall_cheap.png",     "🏚️ Waterfall — Cheapest House"),
        ("17_shap_mean_values.png",         "📈 Mean SHAP Values per Feature"),
    ]

    for fname, title in shap_plots:
        path = os.path.join(PLOT_DIR, fname)
        if os.path.exists(path):
            st.markdown(f"**{title}**")
            st.image(path, use_container_width=True)
            st.write("")

    # Dependence plots
    st.markdown("### 🔍 SHAP Dependence Plots (Top 3 Features)")
    dep_files = sorted([f for f in os.listdir(PLOT_DIR) if "16_shap_dep" in f]) if os.path.exists(PLOT_DIR) else []
    if dep_files:
        cols = st.columns(min(len(dep_files), 3))
        for i, fname in enumerate(dep_files[:3]):
            with cols[i]:
                st.image(os.path.join(PLOT_DIR, fname), use_container_width=True)



