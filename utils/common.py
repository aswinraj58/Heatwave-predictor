import os
import joblib
import pandas as pd
import streamlit as st
import numpy as np

def calculate_heat_index(t_c, rh):
    """
    Calculates the Heat Index using the standard NOAA/NWS formula (Rothfusz regression).
    t_c: Temperature in Celsius
    rh: Relative Humidity in percentage (0-100)
    Returns: Heat Index in Celsius
    """
    # Convert Celsius to Fahrenheit
    T = t_c * 1.8 + 32
    
    # Simple formula first
    HI = 0.5 * (T + 61.0 + ((T - 68.0) * 1.2) + (rh * 0.094))
    
    if HI >= 80:
        # Full Rothfusz regression
        c1 = -42.379
        c2 = 2.04901523
        c3 = 10.14333127
        c4 = -0.22475541
        c5 = -0.00683783
        c6 = -0.05481717
        c7 = 0.00122874
        c8 = 0.00085282
        c9 = -0.00000199
        
        HI_reg = (c1 + c2*T + c3*rh + c4*T*rh + c5*T**2 + c6*rh**2 + 
                  c7*T**2*rh + c8*T*rh**2 + c9*T**2*rh**2)
        
        # Adjustments
        if rh < 13 and (80 <= T <= 112):
            adjustment = ((13 - rh) / 4) * np.sqrt((17 - np.abs(T - 95.0)) / 17)
            HI_reg -= adjustment
        elif rh > 85 and (80 <= T <= 87):
            adjustment = ((rh - 85) / 10) * ((87 - T) / 5)
            HI_reg += adjustment
            
        HI = HI_reg
            
    # Convert back to Celsius
    return (HI - 32) / 1.8

def apply_custom_css():
    """
    Injects custom CSS to style Streamlit elements with a dark theme,
    orange/accent colors, card backgrounds, and Inter-like typography.
    """
    st.markdown("""
        <style>
        /* Base page styling */
        .stApp {
            background-color: #1C1C1C;
            color: #F0F0F0;
            font-family: 'Inter', system-ui, sans-serif;
        }
        
        /* Sidebar styling */
        [data-testid="stSidebar"] {
            background-color: #151515;
            border-right: 1px solid #2A2A2A;
        }
        
        /* Text styling */
        h1, h2, h3, h4, h5, h6 {
            color: #E07B39 !important;
            font-family: 'Inter', system-ui, sans-serif;
            font-weight: 700;
        }
        
        /* Card background styling */
        div[data-testid="metric-container"] {
            background-color: #2A2A2A;
            border: 1px solid #3A3A3A;
            padding: 15px;
            border-radius: 8px;
            box-shadow: 0 4px 6px rgba(0, 0, 0, 0.3);
        }
        
        /* Streamlit metrics text colors */
        div[data-testid="stMetricValue"] {
            color: #E07B39 !important;
        }
        div[data-testid="stMetricLabel"] {
            color: #B0B0B0 !important;
        }
        
        /* Input widget labels */
        label {
            color: #F0F0F0 !important;
        }
        
        /* Buttons */
        .stButton>button {
            background-color: #E07B39;
            color: #F0F0F0;
            border: none;
            border-radius: 4px;
            padding: 0.5rem 1rem;
            font-weight: bold;
            transition: background-color 0.3s, transform 0.1s;
        }
        .stButton>button:hover {
            background-color: #C06020;
            color: #FFFFFF;
            border: none;
        }
        
        /* Tabs styling */
        .stTabs [data-baseweb="tab-list"] {
            background-color: #151515;
            border-bottom: 1px solid #2A2A2A;
        }
        .stTabs [data-baseweb="tab"] {
            color: #B0B0B0;
            font-weight: 600;
        }
        .stTabs [aria-selected="true"] {
            color: #E07B39 !important;
            border-bottom-color: #E07B39 !important;
        }
        
        /* Tables and Dataframes background */
        div[data-testid="stDataFrame"] {
            background-color: #2A2A2A;
        }
        
        /* Custom card helper class */
        .custom-card {
            background-color: #2A2A2A;
            border: 1px solid #3A3A3A;
            padding: 20px;
            border-radius: 8px;
            margin-bottom: 15px;
        }
        </style>
    """, unsafe_allow_html=True)

@st.cache_resource
def load_model(file_path):
    """
    Cached model loader for joblib files.
    """
    if os.path.exists(file_path):
        return joblib.load(file_path)
    return None

@st.cache_data
def load_dataframe(file_path):
    """
    Cached data loader for CSV files.
    """
    if os.path.exists(file_path):
        return pd.read_csv(file_path)
    return None
