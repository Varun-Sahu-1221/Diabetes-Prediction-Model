import streamlit as st
import numpy as np
import joblib
import os

# ─── Page Config ────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="DiabetesScan · AI Predictor",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ─── Load Model ─────────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    model_path = os.path.join(os.path.dirname(__file__), "Diabetes_Naive_Bayes")
    return joblib.load(model_path)

try:
    model = load_model()
    model_loaded = True
except Exception as e:
    model_loaded = False
    model_error = str(e)

# ─── Global CSS ─────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Sora:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

/* ── Reset & Base ── */
*, *::before, *::after { box-sizing: border-box; }

html, body, [data-testid="stAppViewContainer"] {
    background: #0a0d14 !important;
    color: #e8eaf0 !important;
    font-family: 'Sora', sans-serif !important;
}

[data-testid="stAppViewContainer"] {
    background: radial-gradient(ellipse 80% 60% at 50% -10%, #0f2027 0%, #0a0d14 60%) !important;
}

/* Hide Streamlit chrome */
#MainMenu, footer, header { visibility: hidden; }
[data-testid="stToolbar"] { display: none; }
.block-container { padding: 2rem 1.5rem 4rem !important; max-width: 1000px !important; }

/* ── Hero Header ── */
.hero {
    text-align: center;
    padding: 3rem 1rem 1.5rem;
    position: relative;
}
.hero-badge {
    display: inline-block;
    background: linear-gradient(135deg, #00ffc6 0%, #00b4d8 100%);
    color: #0a0d14;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.65rem;
    font-weight: 500;
    letter-spacing: 0.18em;
    text-transform: uppercase;
    padding: 0.35rem 1rem;
    border-radius: 99px;
    margin-bottom: 1.5rem;
}
.hero h1 {
    font-size: clamp(2.2rem, 5vw, 3.5rem);
    font-weight: 700;
    line-height: 1.1;
    margin: 0 0 1rem;
    background: linear-gradient(135deg, #ffffff 30%, #00ffc6 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
}

/* ── Divider ── */
.divider {
    height: 1px;
    background: linear-gradient(90deg, transparent, #1e2d3d 30%, #00ffc630 60%, #1e2d3d 80%, transparent);
    margin: 2rem 0;
}

/* ── Centered Section Label ── */
.section-label {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.65rem;
    letter-spacing: 0.2em;
    text-transform: uppercase;
    color: #00ffc6;
    margin-bottom: 1.5rem;
    display: flex;
    align-items: center;
    justify-content: center;
    text-align: center;
    gap: 1rem;
}
.section-label::before,
.section-label::after {
    content: '';
    flex: 1;
    height: 1px;
    background: linear-gradient(90deg, transparent, #1e2d3d, transparent);
}

/* ── Sleek Input Label Cards ── */
.card {
    background: linear-gradient(135deg, #101622 0%, #0d1420 100%);
    border: 1px solid #1e2d3d;
    border-radius: 12px;
    padding: 0.65rem 1rem;
    margin-bottom: 0.5rem;
    display: flex;
    align-items: center;
    gap: 0.75rem;
    transition: border-color 0.3s;
}
.card:hover { border-color: #00ffc640; }
.card-icon { font-size: 1.3rem; }
.card-title {
    font-size: 0.8rem;
    font-weight: 600;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: #a0a8b8;
}

/* ── Number Input Overrides ── */
[data-testid="stNumberInput"] {
    margin-bottom: 1.5rem !important;
}
[data-testid="stNumberInput"] > div > div > input {
    background-color: #0a0d14 !important;
    color: #00ffc6 !important;
    border: 1px solid #1e2d3d !important;
    border-radius: 8px !important;
    font-family: 'JetBrains Mono', monospace !important;
    font-weight: 600 !important;
    font-size: 1rem !important;
    text-align: center !important;
}
[data-testid="stNumberInput"] > div > div > input:focus {
    border-color: #00ffc650 !important;
    box-shadow: 0 0 8px #00ffc620 !important;
}
/* Style the +/- buttons of number input */
[data-testid="stNumberInputStepUp"], [data-testid="stNumberInputStepDown"] {
    background-color: transparent !important;
    color: #5d6b82 !important;
}
[data-testid="stNumberInputStepUp"]:hover, [data-testid="stNumberInputStepDown"]:hover {
    color: #00ffc6 !important;
}

/* Button */
[data-testid="stButton"] button {
    width: 100%;
    background: linear-gradient(135deg, #00ffc6 0%, #00b4d8 100%) !important;
    color: #0a0d14 !important;
    font-family: 'Sora', sans-serif !important;
    font-weight: 700 !important;
    font-size: 0.95rem !important;
    letter-spacing: 0.04em !important;
    border: none !important;
    border-radius: 12px !important;
    padding: 0.85rem 2rem !important;
    cursor: pointer !important;
    transition: all 0.3s !important;
    box-shadow: 0 4px 24px #00ffc640 !important;
}
[data-testid="stButton"] button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 8px 32px #00ffc660 !important;
}

/* ── Result Box ── */
.result-positive {
    background: linear-gradient(135deg, #1a0a0a, #200d0d);
    border: 1px solid #ff4d4d50;
    border-radius: 20px;
    padding: 2.5rem;
    text-align: center;
    margin: 1.5rem 0;
    position: relative;
    overflow: hidden;
}
.result-positive::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 3px;
    background: linear-gradient(90deg, #ff4d4d, #ff8c42);
}

.result-negative {
    background: linear-gradient(135deg, #0a1a12, #0d2018);
    border: 1px solid #00ffc650;
    border-radius: 20px;
    padding: 2.5rem;
    text-align: center;
    margin: 1.5rem 0;
    position: relative;
    overflow: hidden;
}
.result-negative::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 3px;
    background: linear-gradient(90deg, #00ffc6, #00b4d8);
}

.result-emoji { font-size: 3.5rem; margin-bottom: 1rem; display: block; }
.result-status {
    font-size: 1.7rem;
    font-weight: 700;
    margin-bottom: 0.5rem;
}
.result-positive .result-status { color: #ff6b6b; }
.result-negative .result-status { color: #00ffc6; }

.result-subtext {
    font-size: 0.9rem;
    color: #5d6b82;
    line-height: 1.6;
}

/* ── Probability Bar ── */
.prob-container {
    margin: 1.5rem 0 0.5rem;
}
.prob-label {
    display: flex;
    justify-content: space-between;
    font-size: 0.75rem;
    color: #5d6b82;
    margin-bottom: 0.4rem;
    font-family: 'JetBrains Mono', monospace;
}
.prob-bar-bg {
    background: #1e2d3d;
    border-radius: 99px;
    height: 8px;
    overflow: hidden;
}
.prob-bar-fill-high {
    height: 100%;
    border-radius: 99px;
    background: linear-gradient(90deg, #ff4d4d, #ff8c42);
    transition: width 1s ease;
}
.prob-bar-fill-low {
    height: 100%;
    border-radius: 99px;
    background: linear-gradient(90deg, #00b4d8, #00ffc6);
    transition: width 1s ease;
}

/* ── Metric Grid & Static Box ── */
.summary-box {
    background: rgba(13, 20, 32, 0.4);
    border: 1px solid #1e2d3d;
    border-radius: 12px;
    padding: 1rem;
}

.metric-grid {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 0.75rem;
}
.metric-item {
    background: #0d1420;
    border: 1px solid #1e2d3d;
    border-radius: 8px;
    padding: 0.65rem;
    text-align: center;
}
.metric-name {
    font-size: 0.6rem;
    color: #5d6b82;
    letter-spacing: 0.05em;
    text-transform: uppercase;
    margin-bottom: 0.25rem;
    font-family: 'JetBrains Mono', monospace;
}
.metric-value {
    font-size: 0.95rem;
    font-weight: 600;
    color: #00ffc6;
    font-family: 'JetBrains Mono', monospace;
}

/* ── Responsive tweaks ── */
@media (max-width: 768px) {
    .block-container { padding: 1rem 0.75rem 3rem !important; }
    .hero { padding: 2rem 0.5rem 1.5rem; }
    .metric-grid { grid-template-columns: repeat(2, 1fr); }
}
</style>
""", unsafe_allow_html=True)

# ─── Hero ───────────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero">
    <div class="hero-badge">Clinical AI</div>
    <h1>Diabetes Risk Predictor</h1>
</div>
""", unsafe_allow_html=True)

# ─── Model Status Chips ──────────────────────────────────────────────────────
if model_loaded:
    st.markdown("""
    <div style="text-align:center; margin-bottom: 2rem; margin-top: -1rem;">
        <span style="font-size: 0.75rem; color: #5d6b82; font-family: 'JetBrains Mono', monospace;">
            STATUS: <span style="color:#00ffc6;">ONLINE</span> &nbsp;|&nbsp; MODEL: <span style="color:#00ffc6;">GAUSSIAN NB</span>
        </span>
    </div>
    """, unsafe_allow_html=True)
else:
    st.error(f"⚠️ Model could not be loaded: {model_error}")

st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

# ─── Input Form ─────────────────────────────────────────────────────────────
st.markdown('<div class="section-label">Patient Biomarkers</div>', unsafe_allow_html=True)

col1, col2 = st.columns([1, 1], gap="large")

with col1:
    st.markdown('<div class="card"><span class="card-icon">🤰</span><div class="card-title">Pregnancies</div></div>', unsafe_allow_html=True)
    pregnancies = st.number_input("Pregnancies", min_value=0, max_value=20, value=3, step=1, label_visibility="collapsed")

    st.markdown('<div class="card"><span class="card-icon">🩸</span><div class="card-title">Glucose (mg/dL)</div></div>', unsafe_allow_html=True)
    glucose = st.number_input("Glucose", min_value=0, max_value=250, value=120, step=1, label_visibility="collapsed")

    st.markdown('<div class="card"><span class="card-icon">💓</span><div class="card-title">Blood Pressure (mmHg)</div></div>', unsafe_allow_html=True)
    blood_pressure = st.number_input("Blood Pressure", min_value=0, max_value=150, value=72, step=1, label_visibility="collapsed")

    st.markdown('<div class="card"><span class="card-icon">📏</span><div class="card-title">Skin Thickness (mm)</div></div>', unsafe_allow_html=True)
    skin_thickness = st.number_input("Skin Thickness", min_value=0, max_value=100, value=23, step=1, label_visibility="collapsed")

with col2:
    st.markdown('<div class="card"><span class="card-icon">💉</span><div class="card-title">Insulin (µU/ml)</div></div>', unsafe_allow_html=True)
    insulin = st.number_input("Insulin", min_value=0, max_value=900, value=79, step=1, label_visibility="collapsed")

    st.markdown('<div class="card"><span class="card-icon">⚖️</span><div class="card-title">BMI (kg/m²)</div></div>', unsafe_allow_html=True)
    bmi = st.number_input("BMI", min_value=0.0, max_value=70.0, value=32.0, step=0.1, label_visibility="collapsed")

    st.markdown('<div class="card"><span class="card-icon">🧬</span><div class="card-title">Pedigree Function</div></div>', unsafe_allow_html=True)
    dpf = st.number_input("Diabetes Pedigree", min_value=0.000, max_value=3.000, value=0.470, step=0.001, format="%.3f", label_visibility="collapsed")

    st.markdown('<div class="card"><span class="card-icon">🎂</span><div class="card-title">Age (Years)</div></div>', unsafe_allow_html=True)
    age = st.number_input("Age", min_value=21, max_value=120, value=33, step=1, label_visibility="collapsed")

# ─── Live Input Summary ──────────────────────────────────────────────────────
st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
st.markdown('<div class="section-label">Input Summary</div>', unsafe_allow_html=True)

st.markdown(f"""
<div class="summary-box">
    <div class="metric-grid">
        <div class="metric-item"><div class="metric-name">Pregnancies</div><div class="metric-value">{pregnancies}</div></div>
        <div class="metric-item"><div class="metric-name">Glucose</div><div class="metric-value">{glucose}</div></div>
        <div class="metric-item"><div class="metric-name">BP (mmHg)</div><div class="metric-value">{blood_pressure}</div></div>
        <div class="metric-item"><div class="metric-name">Thickness</div><div class="metric-value">{skin_thickness}</div></div>
        <div class="metric-item"><div class="metric-name">Insulin</div><div class="metric-value">{insulin}</div></div>
        <div class="metric-item"><div class="metric-name">BMI</div><div class="metric-value">{bmi:.1f}</div></div>
        <div class="metric-item"><div class="metric-name">Pedigree</div><div class="metric-value">{dpf:.3f}</div></div>
        <div class="metric-item"><div class="metric-name">Age</div><div class="metric-value">{age}</div></div>
    </div>
</div>
""", unsafe_allow_html=True)

# ─── Predict Button ──────────────────────────────────────────────────────────
st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
st.markdown('<div class="section-label">Prediction Phase</div>', unsafe_allow_html=True)

_, btn_col, _ = st.columns([1, 2, 1])
with btn_col:
    predict_clicked = st.button("🔬  INITIATE SCAN", use_container_width=True)

# ─── Result ──────────────────────────────────────────────────────────────────
if predict_clicked:
    if not model_loaded:
        st.error("Model is not available. Please check the model file.")
    else:
        features = np.array([[pregnancies, glucose, blood_pressure, skin_thickness,
                               insulin, bmi, dpf, age]])
        prediction = model.predict(features)[0]
        proba = model.predict_proba(features)[0]

        prob_positive = proba[1]
        prob_negative = proba[0]

        if prediction == 1:
            st.markdown(f"""
            <div class="result-positive">
                <span class="result-emoji">⚠️</span>
                <div class="result-status">Diabetes Detected</div>
                <p class="result-subtext">
                    The model predicts a <strong style="color:#ff6b6b">{prob_positive*100:.1f}%</strong> probability of diabetes based on the entered biomarkers.
                    Please consult a licensed healthcare professional.
                </p>
                <div class="prob-container">
                    <div class="prob-label">
                        <span>Risk Probability</span>
                        <span>{prob_positive*100:.1f}%</span>
                    </div>
                    <div class="prob-bar-bg">
                        <div class="prob-bar-fill-high" style="width:{prob_positive*100:.1f}%"></div>
                    </div>
                </div>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class="result-negative">
                <span class="result-emoji">✅</span>
                <div class="result-status">No Diabetes Detected</div>
                <p class="result-subtext">
                    The model predicts a <strong style="color:#00ffc6">{prob_negative*100:.1f}%</strong> probability of being diabetes-free.
                    Maintain a healthy lifestyle and schedule regular check-ups.
                </p>
                <div class="prob-container">
                    <div class="prob-label">
                        <span>Healthy Probability</span>
                        <span>{prob_negative*100:.1f}%</span>
                    </div>
                    <div class="prob-bar-bg">
                        <div class="prob-bar-fill-low" style="width:{prob_negative*100:.1f}%"></div>
                    </div>
                </div>
            </div>
            """, unsafe_allow_html=True)

# ─── Disclaimer ──────────────────────────────────────────────────────────────
st.markdown('<div class="divider" style="margin-top: 3rem;"></div>', unsafe_allow_html=True)
st.markdown("""
<div style="text-align: center; font-size: 0.7rem; color: #4a566a; font-family: 'JetBrains Mono', monospace;">
    ⚕️ <strong>MEDICAL DISCLAIMER</strong><br>
    This tool is for educational purposes only and is not a substitute for professional medical advice.
</div>
""", unsafe_allow_html=True)