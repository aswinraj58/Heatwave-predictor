import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor, XGBClassifier
import joblib
from sklearn.metrics import (
    mean_squared_error, 
    mean_absolute_error, 
    r2_score, 
    accuracy_score, 
    f1_score, 
    classification_report
)

def train_models():
    print("Loading dataset...")
    # Load dataset
    df = pd.read_csv(os.path.join('data', 'heatwave_dataset.csv'))
    
    # Define features and targets
    target_reg = 'hospital_admissions'
    target_clf = 'mortality_risk'
    
    exclude_cols = ['date', 'region', target_reg, target_clf]
    feature_cols = [c for c in df.columns if c not in exclude_cols]
    
    X = df[feature_cols]
    y_reg = df[target_reg]
    
    # Map classifier target
    # Low=0, Medium=1, High=2
    risk_mapping = {'Low': 0, 'Medium': 1, 'High': 2}
    y_clf = df[target_clf].map(risk_mapping)
    
    # 80/20 split stratified on mortality_risk
    # We keep the index or original date/region columns for the test dataset
    train_idx, test_idx = train_test_split(
        df.index, 
        test_size=0.2, 
        stratify=df[target_clf], 
        random_state=42
    )
    
    X_train = X.loc[train_idx]
    X_test = X.loc[test_idx]
    y_train_reg = y_reg.loc[train_idx]
    y_test_reg = y_reg.loc[test_idx]
    y_train_clf = y_clf.loc[train_idx]
    y_test_clf = y_clf.loc[test_idx]
    
    # Setup preprocessing pipeline
    preprocessor = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])
    
    print("Preprocessing features...")
    # Fit and transform training set
    X_train_scaled = preprocessor.fit_transform(X_train)
    # Transform test set
    X_test_scaled = preprocessor.transform(X_test)
    
    # Train Target 1: Regressor
    print("Training XGBoost Regressor...")
    regressor = XGBRegressor(
        n_estimators=150,
        learning_rate=0.05,
        max_depth=6,
        random_state=42,
        n_jobs=-1
    )
    regressor.fit(X_train_scaled, y_train_reg)
    
    # Train Target 2: Classifier
    print("Training XGBoost Classifier...")
    classifier = XGBClassifier(
        n_estimators=150,
        learning_rate=0.05,
        max_depth=6,
        random_state=42,
        objective='multi:softprob',
        num_class=3,
        n_jobs=-1
    )
    classifier.fit(X_train_scaled, y_train_clf)
    
    # Evaluate Regressor
    y_pred_reg = regressor.predict(X_test_scaled)
    rmse = np.sqrt(mean_squared_error(y_test_reg, y_pred_reg))
    mae = mean_absolute_error(y_test_reg, y_pred_reg)
    r2 = r2_score(y_test_reg, y_pred_reg)
    
    print("\n=== REGRESSOR PERFORMANCE ===")
    print(f"Root Mean Squared Error (RMSE): {rmse:.4f}")
    print(f"Mean Absolute Error (MAE): {mae:.4f}")
    print(f"R² Score: {r2:.4f}")
    
    # Evaluate Classifier
    y_pred_clf = classifier.predict(X_test_scaled)
    accuracy = accuracy_score(y_test_clf, y_pred_clf)
    f1_macro = f1_score(y_test_clf, y_pred_clf, average='macro')
    
    print("\n=== CLASSIFIER PERFORMANCE ===")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"F1-Macro Score: {f1_macro:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test_clf, y_pred_clf, target_names=['Low', 'Medium', 'High']))
    
    # Ensure models directory exists
    os.makedirs('models', exist_ok=True)
    
    # Save artifacts using joblib
    joblib.dump(regressor, os.path.join('models', 'xgb_regressor.pkl'))
    joblib.dump(classifier, os.path.join('models', 'xgb_classifier.pkl'))
    joblib.dump(preprocessor, os.path.join('models', 'scaler.pkl'))
    joblib.dump(feature_cols, os.path.join('models', 'feature_columns.pkl'))
    print("Models, preprocessor scaler, and feature columns list saved in 'models/' directory.")
    
    # Save test set with original features + targets, and date/region metadata
    test_df = df.loc[test_idx].copy()
    test_df.to_csv(os.path.join('data', 'test_data.csv'), index=False)
    print("Test set saved to 'data/test_data.csv' for performance evaluation pages.")

if __name__ == '__main__':
    train_models()
