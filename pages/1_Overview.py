import os
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
from utils.common import apply_custom_css, load_dataframe

# Models configuration paths for local prediction visualization
scaler_path = os.path.join('models', 'scaler.pkl')
regressor_path = os.path.join('models', 'xgb_regressor.pkl')
classifier_path = os.path.join('models', 'xgb_classifier.pkl')
features_path = os.path.join('models', 'feature_columns.pkl')

has_models = (
    os.path.exists(scaler_path) and 
    os.path.exists(regressor_path) and 
    os.path.exists(classifier_path) and 
    os.path.exists(features_path)
)

@st.cache_resource
def load_prediction_models():
    import joblib
    scaler = joblib.load(scaler_path)
    regressor = joblib.load(regressor_path)
    classifier = joblib.load(classifier_path)
    features = joblib.load(features_path)
    return scaler, regressor, classifier, features

# Page Config
st.set_page_config(page_title="Overview & Risk Map", layout="wide", page_icon="🔥")
apply_custom_css()

# Sidebar title
st.sidebar.markdown("<h2 style='text-align: center; color: #E07B39;'>🔥 Controls</h2>", unsafe_allow_html=True)

# Load data gracefully
data_path = os.path.join('data', 'heatwave_dataset.csv')
if not os.path.exists(data_path):
    st.warning("⚠️ Dataset not found. Please run the dataset generator first: `python data/heatwave_dataset.py`")
    st.stop()

df = load_dataframe(data_path)
df['date'] = pd.to_datetime(df['date'])

# Hardcoded coordinates for Chennai regions
COORDS = {
    'Chennai-North': (13.12, 80.29),
    'Chennai-South': (12.90, 80.20),
    'Chennai-Central': (13.08, 80.27),
    'Tambaram': (12.92, 80.11),
    'Avadi': (13.11, 80.10),
    'Porur': (13.03, 80.15),
    'Sholinganallur': (12.90, 80.23),
    'Ambattur': (13.11, 80.16),
    'Velachery': (12.97, 80.22),
    'Adyar': (13.00, 80.25)
}

# Add Lat/Lon to DataFrame
df['lat'] = df['region'].map(lambda x: COORDS[x][0])
df['lon'] = df['region'].map(lambda x: COORDS[x][1])

# Sidebar inputs
regions_list = sorted(list(df['region'].unique()))
selected_regions = st.sidebar.multiselect("Select Regions", regions_list, default=regions_list)

min_date = df['date'].min().to_pydatetime()
max_date = df['date'].max().to_pydatetime()

# Date picker
date_range = st.sidebar.date_input(
    "Select Date Range",
    value=(min_date, max_date),
    min_value=min_date,
    max_value=max_date
)

# Handle single date or range
if isinstance(date_range, tuple) and len(date_range) == 2:
    start_date, end_date = pd.to_datetime(date_range[0]), pd.to_datetime(date_range[1])
elif isinstance(date_range, tuple) and len(date_range) == 1:
    start_date = end_date = pd.to_datetime(date_range[0])
else:
    start_date, end_date = pd.to_datetime(date_range), pd.to_datetime(date_range)

# Filter Data
filtered_df = df[
    (df['region'].isin(selected_regions)) &
    (df['date'] >= start_date) &
    (df['date'] <= end_date)
]

if filtered_df.empty:
    st.warning("⚠️ No data available for the selected filters. Please expand your region or date range.")
    st.stop()

# Get latest date in the filtered dataset for latest metrics
latest_date = filtered_df['date'].max()
latest_df = filtered_df[filtered_df['date'] == latest_date]

# KPI Card values
latest_temp = latest_df['temp_max'].mean() if not latest_df.empty else 0.0
latest_aqi = latest_df['AQI'].mean() if not latest_df.empty else 0.0
hw_active = "Yes" if (latest_df['heatwave_flag'].sum() > 0) else "No"

# Dominant Risk Level (Mode in filtered dataframe)
risk_counts = filtered_df['mortality_risk'].value_counts()
dominant_risk = risk_counts.index[0] if not risk_counts.empty else "N/A"

# Render KPIs
st.markdown("<h2>Regional Climate-Health Key Indicators</h2>", unsafe_allow_html=True)
kpi1, kpi2, kpi3, kpi4 = st.columns(4)

with kpi1:
    st.metric(label="Latest Avg Max Temp", value=f"{latest_temp:.1f}°C")
with kpi2:
    st.metric(label="Latest Avg AQI", value=f"{latest_aqi:.1f}")
with kpi3:
    st.metric(label="Heatwave Active?", value=hw_active)
with kpi4:
    st.metric(label="Dominant Risk Level", value=dominant_risk)

st.markdown("<hr style='border-color: #2A2A2A;'>", unsafe_allow_html=True)

# Layout: Map on left, Bar Chart on right
map_col, bar_col = st.columns([1, 1], gap="medium")

with map_col:
    st.markdown("<h3>Vulnerability & Mortality Risk Map</h3>", unsafe_allow_html=True)
    st.markdown("<p style='font-size: 0.9rem; color: #888;'>Showing data for the latest selected date: " + latest_date.strftime('%Y-%m-%d') + "</p>", unsafe_allow_html=True)
    
    # Map uses latest date slice
    map_data = latest_df.copy()
    if map_data.empty:
        # fallback to average values per region if latest date slice is somehow empty
        map_data = filtered_df.groupby('region').agg({
            'lat': 'first', 'lon': 'first', 
            'hospital_admissions': 'mean', 
            'mortality_risk': lambda x: x.mode()[0] if not x.empty else 'Low'
        }).reset_index()
        
    fig_map = px.scatter_mapbox(
        map_data,
        lat="lat",
        lon="lon",
        color="mortality_risk",
        size="hospital_admissions",
        hover_name="region",
        hover_data={"hospital_admissions": True, "temp_max": ":.1f", "AQI": ":.1f", "lat": False, "lon": False},
        color_discrete_map={'Low': '#4CAF50', 'Medium': '#FF9800', 'High': '#F44336'},
        category_orders={"mortality_risk": ["Low", "Medium", "High"]},
        size_max=30,
        zoom=10,
        mapbox_style="carto-darkmatter"
    )
    fig_map.update_layout(
        margin=dict(l=0, r=0, t=0, b=0),
        paper_bgcolor='#1C1C1C',
        plot_bgcolor='#1C1C1C',
        legend=dict(
            title="Mortality Risk",
            bgcolor="#2A2A2A",
            bordercolor="#444444",
            borderwidth=1,
            x=0.02,
            y=0.98,
            font=dict(color="#F0F0F0")
        )
    )
    st.plotly_chart(fig_map, use_container_width=True)

with bar_col:
    st.markdown("<h3>Average Hospital Admissions per Region</h3>", unsafe_allow_html=True)
    st.markdown("<p style='font-size: 0.9rem; color: #888;'>Calculated over the selected date range</p>", unsafe_allow_html=True)
    
    avg_admissions = filtered_df.groupby('region')['hospital_admissions'].mean().reset_index()
    avg_admissions = avg_admissions.sort_values(by='hospital_admissions', ascending=False)
    
    fig_bar = px.bar(
        avg_admissions,
        x='region',
        y='hospital_admissions',
        labels={'hospital_admissions': 'Avg Admissions', 'region': 'Region'},
        color_discrete_sequence=['#E07B39']
    )
    fig_bar.update_layout(
        paper_bgcolor='#1C1C1C',
        plot_bgcolor='#1C1C1C',
        xaxis=dict(showgrid=False, title_font=dict(color='#F0F0F0'), tickfont=dict(color='#B0B0B0')),
        yaxis=dict(showgrid=True, gridcolor='#333333', title_font=dict(color='#F0F0F0'), tickfont=dict(color='#B0B0B0')),
        margin=dict(t=10, b=10, l=10, r=10)
    )
    st.plotly_chart(fig_bar, use_container_width=True)

st.markdown("<hr style='border-color: #2A2A2A;'>", unsafe_allow_html=True)

# Dual-axis line chart over time for a selected region
st.markdown("<h3>Regional Climate-Health Admission Timeline</h3>", unsafe_allow_html=True)

col_reg, col_date = st.columns(2)

with col_reg:
    if len(selected_regions) > 0:
        line_region = st.selectbox("Select Region for Timeline Analysis", selected_regions)
    else:
        line_region = regions_list[0]
    
region_df = filtered_df[filtered_df['region'] == line_region].sort_values(by='date')

with col_date:
    if not region_df.empty:
        available_dates = region_df['date'].dt.strftime('%Y-%m-%d').tolist()
        selected_date_str = st.selectbox(
            "Select Particular Date to Visualize Prediction",
            available_dates,
            index=len(available_dates) - 1
        )
    else:
        selected_date_str = None
        st.info("No dates available for this region.")

# Subplots with secondary y-axis
fig_line = make_subplots(specs=[[{"secondary_y": True}]])

# Add Temp Max line
fig_line.add_trace(
    go.Scatter(
        x=region_df['date'],
        y=region_df['temp_max'],
        name="Max Temperature (°C)",
        line=dict(color="#FF9800", width=2)
    ),
    secondary_y=False
)

# Add Hospital Admissions line
fig_line.add_trace(
    go.Scatter(
        x=region_df['date'],
        y=region_df['hospital_admissions'],
        name="Hospital Admissions",
        line=dict(color="#E07B39", width=2, dash='dot')
    ),
    secondary_y=True
)

fig_line.update_layout(
    title_text=f"Temperature vs Hospital Admissions in {line_region}",
    title_font=dict(color='#E07B39', size=16),
    paper_bgcolor='#1C1C1C',
    plot_bgcolor='#1C1C1C',
    margin=dict(t=50, b=20, l=20, r=20),
    legend=dict(
        bgcolor="#2A2A2A",
        bordercolor="#444444",
        borderwidth=1,
        font=dict(color="#F0F0F0"),
        x=0.02,
        y=1.15,
        orientation="h"
    ),
    xaxis=dict(showgrid=False, tickfont=dict(color='#B0B0B0')),
    yaxis=dict(title="Max Temperature (°C)", title_font=dict(color='#FF9800'), tickfont=dict(color='#B0B0B0'), showgrid=False),
    yaxis2=dict(title="Hospital Admissions", title_font=dict(color='#E07B39'), tickfont=dict(color='#B0B0B0'), showgrid=True, gridcolor='#333333')
)

# Add vertical dashed indicator line on selected date
if selected_date_str:
    fig_line.add_vline(x=selected_date_str, line_width=2, line_dash="dash", line_color="#E07B39")
    # Add text annotation
    fig_line.add_annotation(
        x=selected_date_str,
        y=region_df['temp_max'].max() if not region_df.empty else 40,
        text="Selected Date",
        showarrow=True,
        arrowhead=1,
        arrowcolor="#E07B39",
        ax=40,
        ay=-20,
        font=dict(color="#E07B39")
    )

st.plotly_chart(fig_line, use_container_width=True)

# Add prediction details below timeline
if selected_date_str and not region_df.empty:
    selected_date_dt = pd.to_datetime(selected_date_str)
    row = region_df[region_df['date'] == selected_date_dt].iloc[0]
    
    # Run prediction if models are available
    if has_models:
        scaler, regressor, classifier, feature_columns = load_prediction_models()
        
        # Build dataframe in exact order
        instance_df = pd.DataFrame([row[feature_columns]])
        instance_scaled = scaler.transform(instance_df)
        
        # Predict admissions
        pred_admissions = float(regressor.predict(instance_scaled)[0])
        pred_admissions = max(0.0, pred_admissions)
        
        # Predict risk level
        pred_class_idx = int(classifier.predict(instance_scaled)[0])
        class_mapping = {0: 'Low', 1: 'Medium', 2: 'High'}
        pred_risk = class_mapping[pred_class_idx]
    else:
        pred_admissions = None
        pred_risk = None
        
    actual_admissions = int(row['hospital_admissions'])
    actual_risk = row['mortality_risk']
    
    st.markdown(f"<h4>🔮 Model Prediction vs. Ground Truth on {selected_date_str} ({line_region})</h4>", unsafe_allow_html=True)
    
    # 2 columns for comparison
    comp_col1, comp_col2 = st.columns(2)
    
    with comp_col1:
        st.markdown("<div style='background-color: #2A2A2A; padding: 15px; border-radius: 8px; border-left: 5px solid #E07B39;'>", unsafe_allow_html=True)
        st.markdown("<h5 style='margin-top: 0; color: #E07B39;'>🤖 AI Model Prediction</h5>", unsafe_allow_html=True)
        if pred_admissions is not None:
            st.write(f"• **Predicted Admissions:** {pred_admissions:.1f}")
            risk_colors = {'Low': '#4CAF50', 'Medium': '#FF9800', 'High': '#F44336'}
            color = risk_colors.get(pred_risk, '#E07B39')
            st.markdown(f"• **Predicted Risk Level:** <span style='color: {color}; font-weight: bold;'>{pred_risk}</span>", unsafe_allow_html=True)
        else:
            st.info("AI models not found. Please train models to see predictions.")
        st.markdown("</div>", unsafe_allow_html=True)
        
    with comp_col2:
        st.markdown("<div style='background-color: #2A2A2A; padding: 15px; border-radius: 8px; border-left: 5px solid #2B4C7E;'>", unsafe_allow_html=True)
        st.markdown("<h5 style='margin-top: 0; color: #4A90E2;'>📋 Recorded Ground Truth</h5>", unsafe_allow_html=True)
        st.write(f"• **Actual Admissions:** {actual_admissions}")
        risk_colors = {'Low': '#4CAF50', 'Medium': '#FF9800', 'High': '#F44336'}
        color = risk_colors.get(actual_risk, '#FF5722')
        st.markdown(f"• **Actual Risk Level:** <span style='color: {color}; font-weight: bold;'>{actual_risk}</span>", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)
        
    # Detailed parameter grid cards
    st.markdown("<p style='font-size: 1.1rem; font-weight: bold; margin-top: 15px; color: #E07B39;'>Environmental & Demographic Indicators on this Date</p>", unsafe_allow_html=True)
    param_col1, param_col2, param_col3 = st.columns(3)
    with param_col1:
        st.markdown(f"""
        <div style='background-color: #2A2A2A; padding: 12px; border-radius: 6px; border: 1px solid #3A3A3A;'>
            <b style='color: #FF9800;'>☀️ Meteorology</b><br>
            • Max Temp: {row['temp_max']:.1f}°C<br>
            • Min Temp: {row['temp_min']:.1f}°C<br>
            • Humidity: {row['humidity']:.1f}%<br>
            • Wind Speed: {row['wind_speed']:.1f} km/h<br>
            • Heatwave: {'Yes' if row['heatwave_flag'] else 'No'}
        </div>
        """, unsafe_allow_html=True)
    with param_col2:
        st.markdown(f"""
        <div style='background-color: #2A2A2A; padding: 12px; border-radius: 6px; border: 1px solid #3A3A3A;'>
            <b style='color: #FF9800;'>💨 Air Quality</b><br>
            • AQI: {row['AQI']:.1f}<br>
            • PM2.5: {row['PM2_5']:.1f} µg/m³<br>
            • PM10: {row['PM10']:.1f} µg/m³<br>
            • Ozone: {row['ozone_ppb']:.1f} ppb<br>
            • NO2: {row['NO2_ppb']:.1f} ppb
        </div>
        """, unsafe_allow_html=True)
    with param_col3:
        st.markdown(f"""
        <div style='background-color: #2A2A2A; padding: 12px; border-radius: 6px; border: 1px solid #3A3A3A;'>
            <b style='color: #FF9800;'>👥 Socio-demographics</b><br>
            • Elderly Pop: {row['elderly_pct']:.1f}%<br>
            • Poverty Rate: {row['poverty_rate']:.1f}%<br>
            • Minority Pop: {row['minority_pct']:.1f}%<br>
            • AC Deprivation: {row['no_ac_pct']:.1f}%<br>
            • Social Isolation: {row['social_isolation_score']:.2f}
        </div>
        """, unsafe_allow_html=True)
