import os
import joblib
import pandas as pd
import numpy as np
import plotly.express as px
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import shap
import streamlit as st
from utils.common import apply_custom_css, calculate_heat_index

# Config
st.set_page_config(page_title="Prediction Engine", layout="wide", page_icon="🔮")
apply_custom_css()

# Sidebar title
st.sidebar.markdown("<h2 style='text-align: center; color: #E07B39;'>🔮 Scenario Setup</h2>", unsafe_allow_html=True)
st.sidebar.markdown("Use the sliders to adjust meteorological, air quality, and demographic conditions.")

# Ensure models and configuration exist
scaler_path = os.path.join('models', 'scaler.pkl')
regressor_path = os.path.join('models', 'xgb_regressor.pkl')
classifier_path = os.path.join('models', 'xgb_classifier.pkl')
features_path = os.path.join('models', 'feature_columns.pkl')

if not (os.path.exists(scaler_path) and os.path.exists(regressor_path) and 
        os.path.exists(classifier_path) and os.path.exists(features_path)):
    st.warning("⚠️ Model artifacts are missing. Please train the models first by running: `python utils/model_training.py`")
    st.stop()

# Load models
@st.cache_resource
def load_all_models():
    scaler = joblib.load(scaler_path)
    regressor = joblib.load(regressor_path)
    classifier = joblib.load(classifier_path)
    features = joblib.load(features_path)
    return scaler, regressor, classifier, features

scaler, regressor_model, classifier_model, feature_columns = load_all_models()

# Two-column layout
col_left, col_right = st.columns([1, 1.2], gap="large")

with col_left:
    st.markdown("<h2>Input Parameters</h2>", unsafe_allow_html=True)
    
    # Sliders divided into sections
    st.markdown("<h4 style='color: #E07B39;'>Meteorological Indicators</h4>", unsafe_allow_html=True)
    temp_max = st.slider("Max Temperature (°C)", 25.0, 50.0, 38.0, step=0.1)
    temp_min = st.slider("Min Temperature (°C)", 15.0, 35.0, 26.0, step=0.1)
    humidity = st.slider("Relative Humidity (%)", 10, 100, 60)
    wind_speed = st.slider("Wind Speed (km/h)", 0, 30, 10)
    heatwave_flag = st.checkbox("Heatwave Active? (temp_max > 40°C for 3+ consecutive days)", value=False)
    
    # Auto-computations
    dtr = temp_max - temp_min
    heat_index = calculate_heat_index((temp_max + temp_min) / 2.0, humidity)
    
    # Display calculated values
    st.markdown(f"""
    <div style='background-color: #2A2A2A; padding: 10px; border-radius: 5px; border-left: 3px solid #E07B39; margin-bottom: 20px;'>
        <b>Calculated Metrics:</b><br>
        • Diurnal Temperature Range (DTR): <b>{dtr:.1f}°C</b><br>
        • Mean Temperature: <b>{(temp_max + temp_min)/2.0:.1f}°C</b><br>
        • NOAA Heat Index: <b>{heat_index:.1f}°C</b>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("<h4 style='color: #E07B39;'>Air Quality Indices</h4>", unsafe_allow_html=True)
    aqi = st.slider("Air Quality Index (AQI)", 0, 500, 120)
    pm_25 = st.slider("PM2.5 Level (µg/m³)", 0, 300, 80)
    pm_10 = st.slider("PM10 Level (µg/m³)", 0, 350, 100)
    ozone_ppb = st.slider("Ozone Concentration (ppb)", 10, 120, 45)
    no2_ppb = st.slider("NO2 Concentration (ppb)", 5, 80, 30)
    
    st.markdown("<h4 style='color: #E07B39;'>Demographics & Socioeconomics</h4>", unsafe_allow_html=True)
    elderly_pct = st.slider("Elderly Population (%)", 0.0, 50.0, 18.0, step=0.5)
    poverty_rate = st.slider("Poverty Rate (%)", 0.0, 60.0, 25.0, step=0.5)
    minority_pct = st.slider("Minority Population (%)", 0.0, 60.0, 30.0, step=0.5)
    no_ac_pct = st.slider("AC Deprivation Rate (%)", 0.0, 80.0, 45.0, step=0.5)
    social_isolation_score = st.slider("Social Isolation Score", 0.0, 1.0, 0.4, step=0.01)
    
    predict_btn = st.button("🔮 Predict Heatwave Impact", use_container_width=True)

# Process Predict Button
if predict_btn or "last_prediction" in st.session_state:
    # If not clicked but in session state, load from session state (except if we just updated sliders, in which case we want new prediction on click)
    # To handle reactivity, we always compile the current inputs if the button was clicked
    if predict_btn:
        # 1. Assemble feature vector in exact order of feature_columns
        input_data = {
            'temp_max': temp_max,
            'temp_min': temp_min,
            'temp_mean': (temp_max + temp_min) / 2.0,
            'DTR': dtr,
            'humidity': humidity,
            'heat_index': heat_index,
            'wind_speed': wind_speed,
            'heatwave_flag': 1 if heatwave_flag else 0,
            'AQI': aqi,
            'PM2_5': pm_25,
            'PM10': pm_10,
            'ozone_ppb': ozone_ppb,
            'NO2_ppb': no2_ppb,
            'elderly_pct': elderly_pct,
            'poverty_rate': poverty_rate,
            'minority_pct': minority_pct,
            'no_ac_pct': no_ac_pct,
            'social_isolation_score': social_isolation_score
        }
        
        # Build dataframe in exact order
        instance_df = pd.DataFrame([input_data])[feature_columns]
        
        # Scale
        instance_scaled = scaler.transform(instance_df)
        
        # Predict
        pred_admissions = float(regressor_model.predict(instance_scaled)[0])
        pred_admissions = max(0.0, pred_admissions) # clamp min 0
        
        pred_class_idx = int(classifier_model.predict(instance_scaled)[0])
        class_mapping = {0: 'Low', 1: 'Medium', 2: 'High'}
        risk_level = class_mapping[pred_class_idx]
        
        # Probabilities
        probabilities = classifier_model.predict_proba(instance_scaled)[0]
        
        # Save to session state
        st.session_state["last_prediction"] = {
            "inputs": input_data,
            "instance_df": instance_df,
            "instance_scaled": instance_scaled,
            "predicted_admissions": pred_admissions,
            "predicted_class_idx": pred_class_idx,
            "risk_level": risk_level,
            "probabilities": probabilities.tolist()
        }
        
    # Read from session state for rendering
    pred_res = st.session_state["last_prediction"]
    
    with col_right:
        st.markdown("<h2>Forecasting & Explainability Results</h2>", unsafe_allow_html=True)
        
        # Set badge styling based on risk
        colors = {
            'Low': ('#4CAF50', '#2E7D32'),
            'Medium': ('#FF9800', '#E65100'),
            'High': ('#F44336', '#C62828')
        }
        bg_color, border_color = colors[pred_res['risk_level']]
        
        # Render risk badge
        st.markdown(f"""
        <div style="background-color: {bg_color}; padding: 18px; border-radius: 8px; text-align: center; border: 2px solid {border_color}; margin-bottom: 25px;">
            <h2 style="color: white !important; margin: 0; font-size: 2.2rem; font-weight: 800; letter-spacing: 1px;">{pred_res['risk_level'].upper()} MORTALITY RISK</h2>
        </div>
        """, unsafe_allow_html=True)
        
        # Metric and Probabilities Chart
        m_col, c_col = st.columns([1, 1.5])
        with m_col:
            st.metric(
                label="Predicted Hospital Admissions", 
                value=f"{pred_res['predicted_admissions']:.1f}", 
                delta=f"{pred_res['predicted_admissions'] - 40:.1f} vs Low threshold" if pred_res['predicted_admissions'] > 40 else None
            )
            
            # Contextual Message
            if pred_res['risk_level'] == 'High':
                st.error("🚨 **High Risk Alert:** High probability of healthcare capacity surge. Coordinate immediate emergency resource response.")
            elif pred_res['risk_level'] == 'Medium':
                st.warning("⚠️ **Medium Risk Advisory:** Notable health impact anticipated. Active monitoring of vulnerable demographics required.")
            else:
                st.success("✅ **Low Risk Status:** Operations within standard municipal baseline. Continue normal operations.")
                
        with c_col:
            # Probability chart
            prob_df = pd.DataFrame({
                'Risk Level': ['Low', 'Medium', 'High'],
                'Probability (%)': [p * 100 for p in pred_res['probabilities']]
            })
            fig_prob = px.bar(
                prob_df,
                x='Risk Level',
                y='Probability (%)',
                color='Risk Level',
                color_discrete_map={'Low': '#4CAF50', 'Medium': '#FF9800', 'High': '#F44336'},
                text='Probability (%)',
                category_orders={"Risk Level": ["Low", "Medium", "High"]}
            )
            fig_prob.update_traces(texttemplate='%{text:.1f}%', textposition='outside', textfont=dict(color='#F0F0F0'))
            fig_prob.update_layout(
                paper_bgcolor='#1C1C1C',
                plot_bgcolor='#1C1C1C',
                yaxis=dict(range=[0, 110], gridcolor='#333333', tickfont=dict(color='#B0B0B0'), title_font=dict(color='#F0F0F0')),
                xaxis=dict(showgrid=False, tickfont=dict(color='#B0B0B0'), title_font=dict(color='#F0F0F0')),
                showlegend=False,
                margin=dict(t=10, b=10, l=10, r=10),
                height=180
            )
            st.plotly_chart(fig_prob, use_container_width=True)
            
        st.markdown("<hr style='border-color: #2A2A2A;'>", unsafe_allow_html=True)
        
        # Local SHAP Waterfall Plot
        st.markdown("<h3>Local Attribution (SHAP Waterfall)</h3>", unsafe_allow_html=True)
        st.markdown("<p style='font-size: 0.9rem; color: #888;'>Visualizing feature contribution to the model's confidence in the predicted class.</p>", unsafe_allow_html=True)
        
        with st.spinner("Generating SHAP waterfall plot..."):
            # Compute SHAP
            explainer = shap.TreeExplainer(classifier_model)
            instance_shap = explainer.shap_values(pred_res['instance_scaled'])
            
            # Extract shap for the predicted class
            p_class = pred_res['predicted_class_idx']
            
            if isinstance(instance_shap, list):
                shap_class_values = instance_shap[p_class][0]
            elif isinstance(instance_shap, np.ndarray) and len(instance_shap.shape) == 3:
                shap_class_values = instance_shap[0, :, p_class]
            else:
                shap_class_values = instance_shap[0]
                
            base_value = explainer.expected_value[p_class]
            
            # Construct SHAP Explanation
            exp = shap.Explanation(
                values=shap_class_values,
                base_values=base_value,
                data=pred_res['instance_df'].iloc[0].values,
                feature_names=feature_columns
            )
            
            # Generate waterfall plot
            try:
                os.makedirs('assets', exist_ok=True)
                plt.figure(figsize=(10, 6), facecolor='#1C1C1C')
                plt.style.use('dark_background')
                
                # Plot
                shap.plots.waterfall(exp, show=False, max_display=10)
                
                # Format to dark bg
                fig = plt.gcf()
                fig.patch.set_facecolor('#1C1C1C')
                for ax in fig.axes:
                    ax.set_facecolor('#1C1C1C')
                    ax.tick_params(colors='#B0B0B0', labelsize=10)
                    ax.xaxis.label.set_color('#F0F0F0')
                    ax.yaxis.label.set_color('#F0F0F0')
                    
                plt.title(f"SHAP local features attribution for predicted {pred_res['risk_level']} class", color='#E07B39', fontsize=12, pad=10)
                plt.tight_layout()
                
                waterfall_path = os.path.join('assets', 'waterfall_temp.png')
                plt.savefig(waterfall_path, dpi=150, facecolor='#1C1C1C')
                plt.close()
                
                # Display image
                st.image(waterfall_path, use_container_width=True)
            except Exception as e:
                st.warning(f"Could not generate waterfall plot: {e}")
                st.info("SHAP waterfall plotting requires complete matplotlib & shap package integration. Feature scores are still mapped in session state.")
else:
    with col_right:
        st.markdown("""
        <div style='text-align: center; margin-top: 100px; padding: 40px; background-color: #2A2A2A; border-radius: 8px; border: 1px dashed #444;'>
            <h3 style='color: #888 !important;'>Awaiting Forecast Invocation</h3>
            <p style='color: #666;'>Configure input scenario sliders on the left and click "Predict Heatwave Impact" to compute admissions and local explainability.</p>
        </div>
        """, unsafe_allow_html=True)
