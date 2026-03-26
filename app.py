"""
app.py — Streamlit Web Application
====================================
DeepVision — Brain Tumor Detection
Upload an MRI scan → get a tumor / no-tumor prediction with a
Grad-CAM heatmap highlighting the region that influenced the model.
"""

import os
import json
import numpy as np
from PIL import Image
import streamlit as st
import tensorflow as tf

from predict import load_model, predict_single

# ── Page config ────────────────────────────────────────────────────────
st.set_page_config(
    page_title="DeepVision — Brain Tumor Detection",
    page_icon="🧠",
    layout="wide",
)

# ── Custom CSS for a premium dark-themed UI ────────────────────────────
st.markdown("""
<style>
    /* Import Google Font */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    html, body, [class*="st-"] {
        font-family: 'Inter', sans-serif;
    }

    /* Main background */
    .stApp {
        background: linear-gradient(135deg, #0f0c29 0%, #1a1a2e 50%, #16213e 100%);
    }

    /* Header styling */
    .main-header {
        text-align: center;
        padding: 2rem 0 1rem;
    }
    .main-header h1 {
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 3rem;
        font-weight: 700;
        margin-bottom: 0.3rem;
    }
    .main-header p {
        color: #a0aec0;
        font-size: 1.1rem;
    }

    /* Card style */
    .result-card {
        background: rgba(255,255,255,0.05);
        border: 1px solid rgba(255,255,255,0.1);
        border-radius: 16px;
        padding: 2rem;
        backdrop-filter: blur(10px);
        margin-bottom: 1rem;
    }
    .metric-value {
        font-size: 2.5rem;
        font-weight: 700;
        margin: 0;
    }
    .metric-label {
        color: #a0aec0;
        font-size: 0.9rem;
        text-transform: uppercase;
        letter-spacing: 1px;
    }
    .tumor-detected { color: #fc8181; }
    .no-tumor { color: #68d391; }

    /* Sidebar */
    section[data-testid="stSidebar"] {
        background: rgba(15, 12, 41, 0.95);
    }

    /* Upload section */
    .upload-section {
        border: 2px dashed rgba(102, 126, 234, 0.4);
        border-radius: 16px;
        padding: 2rem;
        text-align: center;
        transition: border-color 0.3s;
    }
    .upload-section:hover {
        border-color: rgba(102, 126, 234, 0.8);
    }

    /* Hide default Streamlit branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
</style>
""", unsafe_allow_html=True)

# ── Paths ──────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")
METRICS_PATH = os.path.join(MODEL_DIR, "metrics.json")

# ── Helper ─────────────────────────────────────────────────────────────

@st.cache_resource(show_spinner=False)
def get_model():
    """Load the model once and cache it across sessions."""
    return load_model()


def load_metrics():
    """Load saved evaluation metrics from disk."""
    if os.path.exists(METRICS_PATH):
        with open(METRICS_PATH) as f:
            return json.load(f)
    return None


# ══════════════════════════════════════════════════════════════════════
#  Sidebar — Model Metrics
# ══════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("## 📊 Model Performance")
    metrics = load_metrics()
    if metrics:
        st.metric("Accuracy", f"{metrics['accuracy']:.2%}")
        st.metric("Precision", f"{metrics['precision']:.2%}")
        st.metric("Recall", f"{metrics['recall']:.2%}")
        st.metric("F1 Score", f"{metrics['f1_score']:.2%}")
        st.metric("ROC-AUC", f"{metrics['roc_auc']:.2%}")
    else:
        st.info("Train the model first to see metrics here.")

    st.markdown("---")
    st.markdown("### ℹ️ About")
    st.markdown(
        "**DeepVision** uses an **EfficientNetB0** model with "
        "transfer learning to classify brain MRI images and "
        "**Grad-CAM** for explainability."
    )

    # Show saved plots if they exist
    for plot_name, label in [
        ("training_curves.png", "Training Curves"),
        ("confusion_matrix.png", "Confusion Matrix"),
        ("roc_curve.png", "ROC Curve"),
    ]:
        plot_path = os.path.join(MODEL_DIR, plot_name)
        if os.path.exists(plot_path):
            st.markdown(f"#### {label}")
            st.image(plot_path, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════
#  Main content
# ══════════════════════════════════════════════════════════════════════
st.markdown(
    '<div class="main-header">'
    "<h1>🧠 DeepVision</h1>"
    "<p>AI-Based Brain Tumor Detection from MRI Images</p>"
    "</div>",
    unsafe_allow_html=True,
)

st.markdown("---")

# ── Upload section ─────────────────────────────────────────────────────
st.markdown("### 📤 Upload an MRI Scan")

uploaded_file = st.file_uploader(
    "Choose a brain MRI image …",
    type=["jpg", "jpeg", "png", "bmp"],
    label_visibility="collapsed",
)

if uploaded_file is not None:
    # Read the uploaded image
    image = Image.open(uploaded_file).convert("RGB")
    image_array = np.array(image)

    # ── Load model & predict ───────────────────────────────────────────
    with st.spinner("🔬 Analysing MRI scan …"):
        model = get_model()
        result = predict_single(model, image_array=image_array)

    # ── Display results ────────────────────────────────────────────────
    st.markdown("---")

    label = result["label"]
    confidence = result["confidence"]
    css_class = "tumor-detected" if "Tumor" in label and "No" not in label else "no-tumor"
    emoji = "⚠️" if css_class == "tumor-detected" else "✅"

    # Result card
    st.markdown(
        f'<div class="result-card">'
        f'<p class="metric-label">Prediction</p>'
        f'<p class="metric-value {css_class}">{emoji} {label}</p>'
        f'<p class="metric-label" style="margin-top:1rem;">Confidence</p>'
        f'<p class="metric-value" style="color:#667eea;">{confidence:.0%}</p>'
        f"</div>",
        unsafe_allow_html=True,
    )

    # Images side-by-side
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("#### 🖼️ Original MRI")
        st.image(result["original_image"], use_container_width=True)
    with col2:
        st.markdown("#### 🔥 Grad-CAM Heatmap")
        st.image(result["gradcam_overlay"], use_container_width=True)

else:
    # Placeholder when no image is uploaded
    st.markdown(
        '<div class="upload-section">'
        "<p style='color:#a0aec0; font-size:1.2rem;'>"
        "🧠  Drag and drop or click to upload a brain MRI scan"
        "</p>"
        "</div>",
        unsafe_allow_html=True,
    )
