import os
import json
import joblib
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import shap
from sklearn.metrics import (
    mean_squared_error, 
    mean_absolute_error, 
    r2_score, 
    accuracy_score, 
    f1_score, 
    confusion_matrix, 
    roc_auc_score
)

def setup_dark_plot():
    """
    Format Matplotlib plot backgrounds and labels to fit a dark theme.
    """
    plt.style.use('dark_background')
    fig = plt.gcf()
    fig.patch.set_facecolor('#1C1C1C')
    for ax in fig.axes:
        ax.set_facecolor('#1C1C1C')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['bottom'].set_color('#444444')
        ax.spines['left'].set_color('#444444')
        ax.tick_params(colors='#B0B0B0', labelsize=9)
        ax.xaxis.label.set_color('#F0F0F0')
        ax.yaxis.label.set_color('#F0F0F0')
        
def generate_explanations():
    print("Generating SHAP explanations and computing metrics...")
    
    # 1. Load models, scaler, feature columns, test data
    classifier = joblib.load(os.path.join('models', 'xgb_classifier.pkl'))
    regressor = joblib.load(os.path.join('models', 'xgb_regressor.pkl'))
    scaler = joblib.load(os.path.join('models', 'scaler.pkl'))
    feature_cols = joblib.load(os.path.join('models', 'feature_columns.pkl'))
    test_data = pd.read_csv(os.path.join('data', 'test_data.csv'))
    
    # Separate features and targets
    X_test = test_data[feature_cols]
    y_test_reg = test_data['hospital_admissions']
    
    risk_mapping = {'Low': 0, 'Medium': 1, 'High': 2}
    y_test_clf = test_data['mortality_risk'].map(risk_mapping)
    
    # Scale test set
    X_test_scaled = scaler.transform(X_test)
    X_test_scaled_df = pd.DataFrame(X_test_scaled, columns=feature_cols)
    
    # 2. Run SHAP TreeExplainer
    print("Running SHAP TreeExplainer on classifier...")
    explainer = shap.TreeExplainer(classifier)
    shap_values = explainer.shap_values(X_test_scaled_df)
    
    # For multi-class (3 classes), shap_values is a list of length 3: [Low, Medium, High]
    # We explain drivers of High risk class (class 2)
    if isinstance(shap_values, list):
        shap_high = shap_values[2]
    elif isinstance(shap_values, np.ndarray) and len(shap_values.shape) == 3:
        shap_high = shap_values[:, :, 2]
    else:
        shap_high = shap_values
        
    # Ensure assets directory exists
    os.makedirs('assets', exist_ok=True)
    
    # Save SHAP plots
    print("Generating and saving SHAP plots...")
    
    # 2a. shap_summary_bar.png
    plt.figure(figsize=(10, 6), facecolor='#1C1C1C')
    shap.summary_plot(shap_high, X_test_scaled_df, plot_type="bar", show=False)
    setup_dark_plot()
    plt.title("Global Feature Importance (High Risk Class)", color='#E07B39', fontsize=14, pad=15)
    plt.tight_layout()
    plt.savefig(os.path.join('assets', 'shap_summary_bar.png'), dpi=150, facecolor='#1C1C1C')
    plt.close()
    
    # 2b. shap_beeswarm.png
    plt.figure(figsize=(10, 6), facecolor='#1C1C1C')
    shap.summary_plot(shap_high, X_test_scaled_df, show=False)
    setup_dark_plot()
    plt.title("SHAP Beeswarm Plot (High Risk Class)", color='#E07B39', fontsize=14, pad=15)
    plt.tight_layout()
    plt.savefig(os.path.join('assets', 'shap_beeswarm.png'), dpi=150, facecolor='#1C1C1C')
    plt.close()
    
    # 2c. shap_dependence_DTR.png
    plt.figure(figsize=(8, 5), facecolor='#1C1C1C')
    shap.dependence_plot("DTR", shap_high, X_test_scaled_df, show=False)
    setup_dark_plot()
    plt.title("SHAP Dependence Plot: DTR", color='#E07B39', fontsize=12, pad=10)
    plt.tight_layout()
    plt.savefig(os.path.join('assets', 'shap_dependence_DTR.png'), dpi=150, facecolor='#1C1C1C')
    plt.close()
    
    # 2d. shap_dependence_temp_max.png
    plt.figure(figsize=(8, 5), facecolor='#1C1C1C')
    shap.dependence_plot("temp_max", shap_high, X_test_scaled_df, show=False)
    setup_dark_plot()
    plt.title("SHAP Dependence Plot: temp_max", color='#E07B39', fontsize=12, pad=10)
    plt.tight_layout()
    plt.savefig(os.path.join('assets', 'shap_dependence_temp_max.png'), dpi=150, facecolor='#1C1C1C')
    plt.close()
    
    # 2e. shap_dependence_elderly_pct.png
    plt.figure(figsize=(8, 5), facecolor='#1C1C1C')
    shap.dependence_plot("elderly_pct", shap_high, X_test_scaled_df, show=False)
    setup_dark_plot()
    plt.title("SHAP Dependence Plot: elderly_pct", color='#E07B39', fontsize=12, pad=10)
    plt.tight_layout()
    plt.savefig(os.path.join('assets', 'shap_dependence_elderly_pct.png'), dpi=150, facecolor='#1C1C1C')
    plt.close()
    
    # 3. Save shap_values_df.csv
    # Calculate mean absolute SHAP values
    mean_shap = np.abs(shap_high).mean(axis=0)
    
    # Determine direction based on correlation
    directions = []
    for idx in range(X_test_scaled.shape[1]):
        feat_vals = X_test_scaled[:, idx]
        sh_vals = shap_high[:, idx]
        if np.std(feat_vals) == 0 or np.std(sh_vals) == 0:
            corr = 0.0
        else:
            corr = np.corrcoef(feat_vals, sh_vals)[0, 1]
        directions.append("Increases Risk" if corr > 0 else "Decreases Risk")
        
    shap_df = pd.DataFrame({
        'Feature': feature_cols,
        'Mean_SHAP': mean_shap,
        'Direction': directions
    }).sort_values(by='Mean_SHAP', ascending=False)
    
    shap_df.to_csv(os.path.join('assets', 'shap_values_df.csv'), index=False)
    print("SHAP values dataframe saved to 'assets/shap_values_df.csv'.")
    
    # 4. Compute and save validation metrics
    print("Computing validation metrics...")
    y_pred_reg = regressor.predict(X_test_scaled)
    y_pred_clf = classifier.predict(X_test_scaled)
    y_prob_clf = classifier.predict_proba(X_test_scaled)
    
    rmse = float(np.sqrt(mean_squared_error(y_test_reg, y_pred_reg)))
    mae = float(mean_absolute_error(y_test_reg, y_pred_reg))
    r2 = float(r2_score(y_test_reg, y_pred_reg))
    
    accuracy = float(accuracy_score(y_test_clf, y_pred_clf))
    f1_macro = float(f1_score(y_test_clf, y_pred_clf, average='macro'))
    
    conf_mat = confusion_matrix(y_test_clf, y_pred_clf).tolist()
    
    roc_auc_per_class = {}
    for c in [0, 1, 2]:
        binary_y_test = (y_test_clf == c).astype(int)
        prob_class = y_prob_clf[:, c]
        if len(np.unique(binary_y_test)) > 1:
            score = float(roc_auc_score(binary_y_test, prob_class))
        else:
            score = 1.0
        roc_auc_per_class[f"class_{c}"] = score
        
    metrics_data = {
        'RMSE': rmse,
        'MAE': mae,
        'R2': r2,
        'Accuracy': accuracy,
        'F1_macro': f1_macro,
        'confusion_matrix': conf_mat,
        'roc_auc_per_class': roc_auc_per_class,
        'y_test_reg': y_test_reg.tolist(),
        'y_pred_reg': y_pred_reg.tolist(),
        'y_test_clf': y_test_clf.tolist(),
        'y_pred_clf': y_pred_clf.tolist(),
        'y_prob_clf': y_prob_clf.tolist() # Saved for ROC curve generation in streamlit page
    }
    
    os.makedirs('data', exist_ok=True)
    with open(os.path.join('data', 'metrics.json'), 'w') as f:
        json.dump(metrics_data, f, indent=4)
        
    print("Metrics successfully saved to 'data/metrics.json'.")

if __name__ == '__main__':
    generate_explanations()
