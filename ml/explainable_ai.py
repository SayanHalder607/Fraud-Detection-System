# ml/explainable_ai.py
import pandas as pd
import numpy as np
import os
import shap
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for Windows compatibility
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

class ExplainableFraudDetector:
    def __init__(self):
        self.model = RandomForestClassifier(n_estimators=100, random_state=42)
        self.explainer = None
        self.X_train = None
    
    def _extract_shap_values(self, shap_output, for_class=1):
        """Handle different SHAP output formats across versions."""
        # shap_values() returns list[ndarray] for multi-class, or ndarray for single-output
        if isinstance(shap_output, list):
            return shap_output[for_class]
        # Newer SHAP may return a 3D array (samples x features x classes)
        if isinstance(shap_output, np.ndarray) and shap_output.ndim == 3:
            return shap_output[:, :, for_class]
        # Single 2D array — already the positive-class values
        return shap_output
    
    def train_with_explanations(self, features_df):
        """Train model and create SHAP explainer"""
        feature_cols = [col for col in features_df.columns if col not in ['transaction_id', 'is_fraud']]
        X = features_df[feature_cols]
        y = features_df['is_fraud']
        
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        self.X_train = X_train
        
        # Train model
        self.model.fit(X_train, y_train)
        
        # Create SHAP explainer
        self.explainer = shap.TreeExplainer(self.model)
        
        # Get SHAP values for test set
        raw_shap = self.explainer.shap_values(X_test)
        shap_values = self._extract_shap_values(raw_shap)
        
        return X_test, shap_values
    
    def explain_transaction(self, transaction_features):
        """Generate explanation for a single transaction"""
        raw_shap = self.explainer.shap_values(transaction_features)
        shap_values = self._extract_shap_values(raw_shap)
        
        # Create explanation dictionary
        explanation = {}
        for i, feature in enumerate(transaction_features.columns):
            sv = shap_values[0][i] if shap_values.ndim > 1 else shap_values[i]
            if abs(sv) > 0.01:
                explanation[feature] = {
                    'value': transaction_features.iloc[0][feature],
                    'shap_value': float(sv),
                    'impact': 'increases fraud risk' if sv > 0 else 'decreases fraud risk'
                }
        
        return explanation
    
    def plot_global_importance(self):
        """Create global feature importance plot"""
        raw_shap = self.explainer.shap_values(self.X_train)
        shap_values = self._extract_shap_values(raw_shap)
        shap.summary_plot(shap_values, self.X_train, show=False)
        plt.tight_layout()
        return plt.gcf()

# Example usage
if __name__ == "__main__":
    data_dir = os.path.join(os.path.dirname(__file__), '..', 'data')
    features_df = pd.read_csv(os.path.join(data_dir, 'features.csv'))
    
    explainable_model = ExplainableFraudDetector()
    X_test, shap_values = explainable_model.train_with_explanations(features_df)
    
    # Explain a single transaction
    sample_transaction = X_test.iloc[[0]]
    explanation = explainable_model.explain_transaction(sample_transaction)
    
    print("Transaction Explanation:")
    for feature, details in explanation.items():
        print(f"  {feature}: {details['value']} -> {details['impact']} (SHAP: {details['shap_value']:.3f})")
