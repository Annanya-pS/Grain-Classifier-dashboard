import streamlit as st
import pandas as pd
import joblib
import numpy as np

# --- Page Configuration ---
st.set_page_config(
    page_title="GrainClassifier Dashboard", 
    layout="wide",
    page_icon="🌾"
)

# --- Custom CSS for better styling ---
st.markdown("""
    <style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        padding: 1rem 0;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
    </style>
""", unsafe_allow_html=True)

st.markdown('<p class="main-header">🌾 GrainClassifier: Live Analysis Dashboard</p>', unsafe_allow_html=True)

# --- Model Loading ---
@st.cache_resource
def load_model():
    """Loads model and label encoder from disk, caching the result."""
    try:
        model = joblib.load('grain_model.pkl')
        le = joblib.load('label_encoder.pkl')
        return model, le
    except FileNotFoundError:
        return None, None

model, le = load_model()

if model is None or le is None:
    st.error("⚠️ Model artifacts ('grain_model.pkl', 'label_encoder.pkl') not found.")
    st.info("Please run 'train_model.py' first to generate the model files.")
    st.stop()

# --- Sidebar for Sensor Inputs ---
st.sidebar.header("🎛️ Sensor Input Controls")
st.sidebar.write("Adjust sliders to simulate sensor readings")

# Define sensor configurations
sensor_configs = {
    'nir_900nm': {'label': 'NIR 900nm', 'min': 0.0, 'max': 1.0, 'default': 0.7, 'step': 0.01, 'help': 'Near-Infrared at 900nm wavelength'},
    'nir_1100nm': {'label': 'NIR 1100nm', 'min': 0.0, 'max': 1.0, 'default': 0.75, 'step': 0.01, 'help': 'Near-Infrared at 1100nm wavelength'},
    'nir_1300nm': {'label': 'NIR 1300nm', 'min': 0.0, 'max': 1.0, 'default': 0.65, 'step': 0.01, 'help': 'Near-Infrared at 1300nm wavelength'},
    'capacitance': {'label': 'Capacitance', 'min': 0, 'max': 1024, 'default': 500, 'step': 1, 'help': 'Capacitive moisture sensor reading'},
    'optical_red': {'label': 'Optical Red', 'min': 0, 'max': 255, 'default': 200, 'step': 1, 'help': 'Red channel intensity'},
    'optical_green': {'label': 'Optical Green', 'min': 0, 'max': 255, 'default': 170, 'step': 1, 'help': 'Green channel intensity'},
    'optical_blue': {'label': 'Optical Blue', 'min': 0, 'max': 255, 'default': 120, 'step': 1, 'help': 'Blue channel intensity'},
    'moisture_level': {'label': 'Moisture Level', 'min': 0.0, 'max': 0.25, 'default': 0.13, 'step': 0.01, 'help': 'Moisture content ratio'},
    'weight_mg': {'label': 'Weight (mg)', 'min': 0.0, 'max': 100.0, 'default': 40.0, 'step': 0.1, 'help': 'Weight in milligrams'},
    'density': {'label': 'Density', 'min': 0.0, 'max': 3.0, 'default': 1.4, 'step': 0.01, 'help': 'Density measurement'},
}

# Get feature names from the trained model
try:
    feature_names = list(model.feature_names_in_)
except AttributeError:
    feature_names = list(sensor_configs.keys())

# Create dynamic sliders
input_data = {}

st.sidebar.subheader("📊 Sensor Readings")
for feature in feature_names:
    if feature in sensor_configs:
        config = sensor_configs[feature]
        input_data[feature] = st.sidebar.slider(
            config['label'],
            min_value=config['min'],
            max_value=config['max'],
            value=config['default'],
            step=config.get('step', 0.01),
            key=f'slider_{feature}',
            help=config.get('help', '')
        )
    else:
        # Fallback for any unexpected features
        input_data[feature] = st.sidebar.slider(
            feature.replace('_', ' ').title(),
            min_value=0.0,
            max_value=1.0,
            value=0.5,
            key=f'slider_{feature}'
        )

# Quick presets
st.sidebar.subheader("⚡ Quick Presets")
col1, col2 = st.sidebar.columns(2)

if col1.button("🌾 Prime Wheat"):
    st.rerun()
    
if col2.button("⚠️ Contaminant"):
    st.rerun()

# Create input DataFrame
input_df = pd.DataFrame([input_data])

# --- Main Content Area ---
col_left, col_right = st.columns([2, 1])

with col_left:
    st.subheader("🎯 Classification Results")
    
    # Get probabilities
    prediction_proba = model.predict_proba(input_df)
    
    # Combine labels and probabilities
    results_df = pd.DataFrame(prediction_proba, columns=le.classes_)
    results_df_t = results_df.T.reset_index()
    results_df_t.columns = ['Material Type', 'Confidence']
    
    # Sort by confidence
    results_df_t = results_df_t.sort_values(
        by='Confidence', ascending=False
    ).reset_index(drop=True)
    
    # Display DataFrame with styling
    st.dataframe(
        results_df_t.style.format({'Confidence': '{:.2%}'})
        .bar(subset=['Confidence'], align='left', color='#0068c9'),
        width='stretch',
        height=250
    )
    
    # Create a bar chart
    st.bar_chart(results_df_t.set_index('Material Type')['Confidence'])

with col_right:
    st.subheader("📋 Summary")
    
    top_class = results_df_t.loc[0, 'Material Type']
    top_score = results_df_t.loc[0, 'Confidence']
    
    # Define good vs bad classes
    GOOD_CLASSES = ['Prime Wheat']
    
    # Display status with appropriate styling
    if top_class in GOOD_CLASSES:
        st.success(
            f"**Status:** ✅ Normal\n\n"
            f"**Detected:** {top_class}\n\n"
            f"**Confidence:** {top_score:.2%}",
            icon="✅"
        )
    else:
        st.error(
            f"**Status:** ⚠️ ALERT\n\n"
            f"**Detected:** {top_class}\n\n"
            f"**Confidence:** {top_score:.2%}",
            icon="⚠️"
        )
    
    # Additional metrics
    st.metric(
        label="Top Prediction",
        value=top_class,
        delta=f"{top_score:.1%} confidence"
    )
    
    # Second best prediction
    if len(results_df_t) > 1:
        second_class = results_df_t.loc[1, 'Material Type']
        second_score = results_df_t.loc[1, 'Confidence']
        st.metric(
            label="Second Best",
            value=second_class,
            delta=f"{second_score:.1%}"
        )

# --- Footer Section ---
st.divider()
st.subheader("📊 Current Input Summary")

col1, col2, col3 = st.columns(3)

with col1:
    st.write("**NIR Sensors**")
    st.write(f"• 900nm: {input_data['nir_900nm']:.2f}")
    st.write(f"• 1100nm: {input_data['nir_1100nm']:.2f}")
    st.write(f"• 1300nm: {input_data['nir_1300nm']:.2f}")

with col2:
    st.write("**Optical Sensors**")
    st.write(f"• Red: {input_data['optical_red']}")
    st.write(f"• Green: {input_data['optical_green']}")
    st.write(f"• Blue: {input_data['optical_blue']}")

with col3:
    st.write("**Physical Properties**")
    st.write(f"• Moisture: {input_data['moisture_level']:.2%}")
    st.write(f"• Weight: {input_data['weight_mg']:.1f}mg")
    st.write(f"• Density: {input_data['density']:.2f}")

# Info section
with st.expander("ℹ️ About This Dashboard"):
    st.write("""
    This dashboard demonstrates a machine learning model for grain classification.
    
    **Features:**
    - Real-time classification based on sensor inputs
    - Confidence scores for all material types
    - Visual feedback for contamination detection
    
    **Model Details:**
    - Algorithm: Random Forest Classifier
    - Training: SMOTE-balanced dataset
    - Features: 10 sensor readings
    """)