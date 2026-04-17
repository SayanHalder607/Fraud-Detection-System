# ml/fraud_detector.py
import pandas as pd
import numpy as np
import os
from sklearn.ensemble import IsolationForest
from sklearn.metrics import classification_report, roc_auc_score
import joblib

class FraudDetector:
    def __init__(self):
        self.model = IsolationForest(
            n_estimators=100,
            contamination=0.05,  # Expect 5% fraud
            random_state=42
        )
    
    def train(self, features_df):
        """Train the Isolation Forest model"""
        feature_cols = [col for col in features_df.columns if col not in ['transaction_id', 'is_fraud']]
        X = features_df[feature_cols]
        
        # Isolation Forest is unsupervised, but we use y for evaluation
        self.model.fit(X)
        
        # Get anomaly scores (-1 for anomaly, 1 for normal)
        predictions = self.model.predict(X)
        # Convert to binary (1 for fraud, 0 for normal)
        pred_binary = [1 if p == -1 else 0 for p in predictions]
        
        # Calculate risk scores
        risk_scores = self.model.score_samples(X)
        risk_scores_normalized = 1 - (risk_scores - risk_scores.min()) / (risk_scores.max() - risk_scores.min())
        
        return pred_binary, risk_scores_normalized
    
    def predict_risk(self, features_df):
        """Predict fraud risk for new transactions"""
        feature_cols = [col for col in features_df.columns if col not in ['transaction_id', 'is_fraud']]
        X = features_df[feature_cols]
        
        predictions = self.model.predict(X)
        risk_scores = self.model.score_samples(X)
        risk_scores_normalized = 1 - (risk_scores - risk_scores.min()) / (risk_scores.max() - risk_scores.min())
        
        return [1 if p == -1 else 0 for p in predictions], risk_scores_normalized
    
    def save_model(self, path=None):
        if path is None:
            path = os.path.join(os.path.dirname(__file__), '..', 'models', 'fraud_detector.pkl')
        os.makedirs(os.path.dirname(path), exist_ok=True)
        joblib.dump(self.model, path)
    
    def load_model(self, path=None):
        if path is None:
            path = os.path.join(os.path.dirname(__file__), '..', 'models', 'fraud_detector.pkl')
        self.model = joblib.load(path)

# Train and evaluate
if __name__ == "__main__":
    data_dir = os.path.join(os.path.dirname(__file__), '..', 'data')
    features_df = pd.read_csv(os.path.join(data_dir, 'features.csv'))
    
    detector = FraudDetector()
    predictions, risk_scores = detector.train(features_df)
    
    # Evaluation
    y_true = features_df['is_fraud']
    print("Classification Report:")
    print(classification_report(y_true, predictions))
    print(f"AUC-ROC Score: {roc_auc_score(y_true, risk_scores):.4f}")
    
    # Save model
    detector.save_model()
    print("Model saved to models/fraud_detector.pkl")
