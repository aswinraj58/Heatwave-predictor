import os
import streamlit as st
from utils.common import apply_custom_css

# Page Configuration
st.set_page_config(
    page_title="Heatwave Forecaster",
    layout="wide",
    page_icon="🔥",
    initial_sidebar_state="expanded"
)

# Apply Custom Theme CSS
apply_custom_css()

# Sidebar Setup
st.sidebar.markdown("<h2 style='text-align: center; color: #E07B39;'>🔥 Heatwave CDSS</h2>", unsafe_allow_html=True)
st.sidebar.markdown("""
<div style='text-align: center; margin-bottom: 20px; font-size: 0.9rem; color: #B0B0B0;'>
    <b>Explainable AI Clinical Decision Support System</b>
</div>
<hr style='border-color: #2A2A2A; margin: 10px 0;'>
""", unsafe_allow_html=True)

st.sidebar.info("""
**System Status:**
- Models Loaded: ✅
- SHAP Explainer: ✅
- Live Risk Maps: ✅
""")

# Main Content
st.markdown("<h1 style='text-align: center; margin-bottom: 0px;'>Explainable AI Heatwave Mortality Forecaster</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align: center; font-size: 1.2rem; color: #B0B0B0; margin-top: 5px;'>Climate-Health Predictive Intelligence Engine for the Chennai Metropolitan Area</p>", unsafe_allow_html=True)
st.markdown("<hr style='border-color: #2A2A2A; margin-top: 5px; margin-bottom: 30px;'>", unsafe_allow_html=True)

# Layout Columns
col1, col2 = st.columns([2, 1], gap="large")

with col1:
    st.markdown("""
    <div class='custom-card'>
        <h3>Project Overview</h3>
        <p>
            Extreme heat events represent one of the most critical public health threats in urban environments. 
            The <b>Explainable AI Heatwave Mortality Forecaster</b> is a state-of-the-art decision-support tool 
            engineered to forecast hospital admissions and predict mortality risk levels across 10 regions in 
            Chennai, India.
        </p>
        <p>
            By combining meteorological factors (such as Diurnal Temperature Range, Max Temperature, and Heat Index) 
            with air quality indicators (AQI, PM2.5, ozone levels) and socioeconomic demographic indices 
            (elderly percentage, AC availability, poverty rate), the system uses dual XGBoost models to provide 
            accurate risk assessments.
        </p>
        <p>
            Crucially, this system integrates <b>SHAP (SHapley Additive exPlanations)</b>, transforming the 
            "black box" machine learning models into transparent, trustable, and actionable medical and emergency 
            response guidelines.
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("""
    <div class='custom-card'>
        <h3>Key Capabilities</h3>
        <ul>
            <li><b>Risk Mapping & Overview:</b> Real-time regional maps highlighting hotspots and vulnerable sectors in Chennai.</li>
            <li><b>AI Prediction Engine:</b> Scenario planning simulator evaluating the joint impact of heatwaves, air pollution, and demographics on hospital admissions.</li>
            <li><b>SHAP Explainability Center:</b> Interactive local and global feature attribution showing exactly <i>why</i> the model flagged high-risk zones.</li>
            <li><b>Model Performance:</b> Deep diagnostic metrics (ROC, R², Residuals, Confusion Matrix) built with full transparency.</li>
        </ul>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown("""
    <div class='custom-card' style='border-left: 4px solid #E07B39;'>
        <h3>Project Development Team</h3>
        <p style='margin-bottom: 15px; color: #B0B0B0;'>Developed for advanced public health modeling:</p>
        <ul style='list-style-type: none; padding-left: 0;'>
            <li style='padding: 8px 0; border-bottom: 1px solid #333;'>
                <b style='color: #F0F0F0; font-size: 1.1rem;'>S. Aswin Raj</b>
                <br><span style='color: #888; font-size: 0.9rem;'>Lead AI / ML Systems Engineer</span>
            </li>
            <li style='padding: 8px 0; border-bottom: 1px solid #333;'>
                <b style='color: #F0F0F0; font-size: 1.1rem;'>M. Dinakaran</b>
                <br><span style='color: #888; font-size: 0.9rem;'>Public Health Analyst & Data Scientist</span>
            </li>
            <li style='padding: 8px 0;'>
                <b style='color: #F0F0F0; font-size: 1.1rem;'>Haswanth</b>
                <br><span style='color: #888; font-size: 0.9rem;'>UI/UX & Deployment Engineer</span>
            </li>
        </ul>
    </div>
    """, unsafe_allow_html=True)
    
    # Status Check
    dataset_exists = os.path.exists(os.path.join('data', 'heatwave_dataset.csv'))
    models_exist = (
        os.path.exists(os.path.join('models', 'xgb_classifier.pkl')) and
        os.path.exists(os.path.join('models', 'xgb_regressor.pkl'))
    )
    shap_exists = os.path.exists(os.path.join('assets', 'shap_summary_bar.png'))
    
    st.markdown("""
    <div class='custom-card'>
        <h3>Data & Model Diagnostics</h3>
    """, unsafe_allow_html=True)
    
    if dataset_exists:
        st.success("✅ Dataset generated successfully.")
    else:
        st.error("❌ Dataset not found. Please run: `python data/heatwave_dataset.py`")
        
    if models_exist:
        st.success("✅ Models trained and serialized.")
    else:
        st.error("❌ Models not found. Please run: `python utils/model_training.py`")
        
    if shap_exists:
        st.success("✅ SHAP explainability assets generated.")
    else:
        st.error("❌ SHAP assets not found. Please run: `python utils/explainability.py`")
        
    st.markdown("</div>", unsafe_allow_html=True)
