import os
import json
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from sklearn.metrics import roc_curve, auc
import streamlit as st
from utils.common import apply_custom_css

# Config
st.set_page_config(page_title="Model Diagnostics & Performance", layout="wide", page_icon="📈")
apply_custom_css()

# Sidebar
st.sidebar.markdown("<h2 style='text-align: center; color: #E07B39;'>📈 Metrics</h2>", unsafe_allow_html=True)
st.sidebar.markdown("""
This page displays validation diagnostics for the dual XGBoost models trained on the synthetic dataset.
""")

# Load metrics.json
metrics_path = os.path.join('data', 'metrics.json')
if not os.path.exists(metrics_path):
    st.warning("⚠️ Metrics file not found. Please run the model training and explainability scripts first:")
    st.code("python utils/model_training.py\npython utils/explainability.py")
    st.stop()

with open(metrics_path, 'r') as f:
    metrics = json.load(f)

# Convert lists back to numpy arrays for calculation
y_test_reg = np.array(metrics['y_test_reg'])
y_pred_reg = np.array(metrics['y_pred_reg'])
y_test_clf = np.array(metrics['y_test_clf'])
y_pred_clf = np.array(metrics['y_pred_clf'])
y_prob_clf = np.array(metrics['y_prob_clf'])
conf_mat = np.array(metrics['confusion_matrix'])

# Title
st.markdown("<h2>📈 Model Diagnostics & Performance</h2>", unsafe_allow_html=True)
st.markdown("<p style='color: #B0B0B0;'>Evaluating predictive power and validation fit for admissions regression and mortality classification</p>", unsafe_allow_html=True)
st.markdown("<hr style='border-color: #2A2A2A;'>", unsafe_allow_html=True)

# Row 1: KPI Metrics
m1, m2, m3, m4, m5 = st.columns(5)
with m1:
    st.metric(label="Admissions RMSE", value=f"{metrics['RMSE']:.3f}")
with m2:
    st.metric(label="Admissions MAE", value=f"{metrics['MAE']:.3f}")
with m3:
    st.metric(label="Admissions R²", value=f"{metrics['R2']:.3f}")
with m4:
    st.metric(label="Classifier Accuracy", value=f"{metrics['Accuracy']*100:.1f}%")
with m5:
    st.metric(label="Classifier F1-Macro", value=f"{metrics['F1_macro']:.3f}")

st.markdown("<hr style='border-color: #2A2A2A;'>", unsafe_allow_html=True)

# Row 2: Confusion Matrix & ROC Curves
col_clf1, col_clf2 = st.columns(2, gap="medium")

with col_clf1:
    st.markdown("<h3>Normalized Confusion Matrix</h3>", unsafe_allow_html=True)
    st.markdown("<p style='font-size: 0.9rem; color: #888;'>Proportion of actual classes predicted correctly (diagonal).</p>", unsafe_allow_html=True)
    
    # Normalize confusion matrix
    conf_mat_norm = conf_mat.astype('float') / conf_mat.sum(axis=1)[:, np.newaxis]
    class_names = ['Low', 'Medium', 'High']
    
    fig_cm = px.imshow(
        conf_mat_norm,
        x=class_names,
        y=class_names,
        labels=dict(x="Predicted Risk Class", y="Actual Risk Class", color="Proportion"),
        color_continuous_scale="Oranges",
        text_auto=".2f",
        aspect="auto"
    )
    fig_cm.update_layout(
        paper_bgcolor='#1C1C1C',
        plot_bgcolor='#1C1C1C',
        xaxis=dict(tickfont=dict(color='#B0B0B0'), title_font=dict(color='#F0F0F0')),
        yaxis=dict(tickfont=dict(color='#B0B0B0'), title_font=dict(color='#F0F0F0')),
        coloraxis_showscale=False,
        margin=dict(t=20, b=20, l=20, r=20),
        height=320
    )
    st.plotly_chart(fig_cm, use_container_width=True)

with col_clf2:
    st.markdown("<h3>One-vs-Rest ROC Curve</h3>", unsafe_allow_html=True)
    st.markdown("<p style='font-size: 0.9rem; color: #888;'>True Positive Rate vs False Positive Rate for each risk level.</p>", unsafe_allow_html=True)
    
    fig_roc = go.Figure()
    
    # Draw diagonal reference line
    fig_roc.add_trace(go.Scatter(
        x=[0, 1], y=[0, 1],
        line=dict(color="#555555", dash="dash"),
        showlegend=False
    ))
    
    colors_roc = ['#4CAF50', '#FF9800', '#F44336']
    
    for c in [0, 1, 2]:
        y_test_bin = (y_test_clf == c).astype(int)
        y_prob_c = y_prob_clf[:, c]
        
        # Calculate curve
        fpr, tpr, _ = roc_curve(y_test_bin, y_prob_c)
        auc_score = auc(fpr, tpr)
        
        fig_roc.add_trace(go.Scatter(
            x=fpr,
            y=tpr,
            name=f"{class_names[c]} (AUC={auc_score:.3f})",
            line=dict(color=colors_roc[c], width=2)
        ))
        
    fig_roc.update_layout(
        paper_bgcolor='#1C1C1C',
        plot_bgcolor='#1C1C1C',
        xaxis=dict(title="False Positive Rate", tickfont=dict(color='#B0B0B0'), title_font=dict(color='#F0F0F0'), gridcolor='#333'),
        yaxis=dict(title="True Positive Rate", tickfont=dict(color='#B0B0B0'), title_font=dict(color='#F0F0F0'), gridcolor='#333'),
        margin=dict(t=20, b=20, l=20, r=20),
        legend=dict(bgcolor="#2A2A2A", bordercolor="#444", borderwidth=1, font=dict(color="#F0F0F0")),
        height=320
    )
    st.plotly_chart(fig_roc, use_container_width=True)

st.markdown("<hr style='border-color: #2A2A2A;'>", unsafe_allow_html=True)

# Row 3: Actual vs Predicted Scatter & Residuals Histogram
col_reg1, col_reg2 = st.columns(2, gap="medium")

with col_reg1:
    st.markdown("<h3>Actual vs. Predicted Admissions</h3>", unsafe_allow_html=True)
    st.markdown(f"<p style='font-size: 0.9rem; color: #888;'>Scatter plot comparing predicted hospital admissions against validation actuals. R² = {metrics['R2']:.3f}.</p>", unsafe_allow_html=True)
    
    fig_scatter = go.Figure()
    
    # Scatter plot
    fig_scatter.add_trace(go.Scatter(
        x=y_test_reg,
        y=y_pred_reg,
        mode='markers',
        marker=dict(color='#E07B39', opacity=0.4, size=6),
        name="Predictions"
    ))
    
    # Diagonal reference line
    min_val = min(y_test_reg.min(), y_pred_reg.min())
    max_val = max(y_test_reg.max(), y_pred_reg.max())
    fig_scatter.add_trace(go.Scatter(
        x=[min_val, max_val],
        y=[min_val, max_val],
        line=dict(color="#888888", dash="dash"),
        name="Perfect Fit"
    ))
    
    fig_scatter.update_layout(
        paper_bgcolor='#1C1C1C',
        plot_bgcolor='#1C1C1C',
        xaxis=dict(title="Actual Admissions", tickfont=dict(color='#B0B0B0'), title_font=dict(color='#F0F0F0'), gridcolor='#333'),
        yaxis=dict(title="Predicted Admissions", tickfont=dict(color='#B0B0B0'), title_font=dict(color='#F0F0F0'), gridcolor='#333'),
        margin=dict(t=20, b=20, l=20, r=20),
        legend=dict(bgcolor="#2A2A2A", bordercolor="#444", borderwidth=1, font=dict(color="#F0F0F0")),
        height=320
    )
    st.plotly_chart(fig_scatter, use_container_width=True)

with col_reg2:
    st.markdown("<h3>Residuals Distribution</h3>", unsafe_allow_html=True)
    st.markdown("<p style='font-size: 0.9rem; color: #888;'>Histogram of prediction errors (Predicted - Actual) with mean and standard deviation markers.</p>", unsafe_allow_html=True)
    
    residuals = y_pred_reg - y_test_reg
    res_mean = float(np.mean(residuals))
    res_std = float(np.std(residuals))
    
    fig_hist = px.histogram(
        x=residuals,
        labels={'x': 'Prediction Error (Residual)'},
        color_discrete_sequence=['#FF9800'],
        nbins=40
    )
    
    # Add vertical lines for mean and std deviations
    fig_hist.add_vline(x=res_mean, line_width=2, line_dash="solid", line_color="#FF5722")
    fig_hist.add_vline(x=res_mean - res_std, line_width=1.5, line_dash="dash", line_color="#9E9E9E")
    fig_hist.add_vline(x=res_mean + res_std, line_width=1.5, line_dash="dash", line_color="#9E9E9E")
    
    # Add annotation text for mean/std
    fig_hist.add_annotation(x=res_mean, y=0.9, yref="paper", text=f"Mean: {res_mean:.2f}", showarrow=True, arrowhead=1, arrowcolor="#FF5722", font=dict(color="#FF5722"), bgcolor="#1C1C1C")
    fig_hist.add_annotation(x=res_mean + res_std, y=0.7, yref="paper", text=f"+1 Std ({res_mean+res_std:.2f})", showarrow=False, font=dict(color="#9E9E9E"), bgcolor="#1C1C1C")
    
    fig_hist.update_layout(
        paper_bgcolor='#1C1C1C',
        plot_bgcolor='#1C1C1C',
        xaxis=dict(tickfont=dict(color='#B0B0B0'), title_font=dict(color='#F0F0F0'), gridcolor='#333'),
        yaxis=dict(title="Count", tickfont=dict(color='#B0B0B0'), title_font=dict(color='#F0F0F0'), gridcolor='#333'),
        margin=dict(t=20, b=20, l=20, r=20),
        showlegend=False,
        height=320
    )
    st.plotly_chart(fig_hist, use_container_width=True)
