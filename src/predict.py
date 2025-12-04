# src/predict.py
import pandas as pd
import numpy as np
import joblib
from feature_engineering import FeatureEngineer

class CreditScoringPredictor:
    def __init__(self, model_path='models/random_forest.pkl'):
        """Initialize predictor with trained model"""
        
        # Load model
        self.model = joblib.load(model_path)
        
        # Initialize feature engineer
        self.feature_engineer = FeatureEngineer()
        self.feature_engineer.load_transformers()
        
        print(f"Model loaded from {model_path}")
    
    def predict_single(self, input_data):
        """Predict for a single applicant"""
        
        # Convert input to DataFrame
        input_df = pd.DataFrame([input_data])
        
        # Prepare features
        X_processed, _ = self.feature_engineer.prepare_features(
            input_df, 
            target_col=None, 
            is_training=False
        )
        
        # Make prediction
        prediction = self.model.predict(X_processed)[0]
        probability = self.model.predict_proba(X_processed)[0]
        
        # Create result dictionary
        result = {
            'prediction': int(prediction),
            'probability_default': float(probability[1]),
            'probability_no_default': float(probability[0]),
            'risk_level': self._get_risk_level(probability[1]),
            'recommendation': self._get_recommendation(prediction, probability[1])
        }
        
        return result
    
    def predict_batch(self, input_df):
        """Predict for multiple applicants"""
        
        # Prepare features
        X_processed, _ = self.feature_engineer.prepare_features(
            input_df, 
            target_col=None, 
            is_training=False
        )
        
        # Make predictions
        predictions = self.model.predict(X_processed)
        probabilities = self.model.predict_proba(X_processed)
        
        # Create results DataFrame
        results_df = input_df.copy()
        results_df['prediction'] = predictions
        results_df['probability_default'] = probabilities[:, 1]
        results_df['probability_no_default'] = probabilities[:, 0]
        results_df['risk_level'] = results_df['probability_default'].apply(self._get_risk_level)
        results_df['recommendation'] = results_df.apply(
            lambda row: self._get_recommendation(row['prediction'], row['probability_default']), 
            axis=1
        )
        
        return results_df
    
    def _get_risk_level(self, default_prob):
        """Convert probability to risk level"""
        if default_prob < 0.2:
            return 'Low Risk'
        elif default_prob < 0.4:
            return 'Medium-Low Risk'
        elif default_prob < 0.6:
            return 'Medium Risk'
        elif default_prob < 0.8:
            return 'Medium-High Risk'
        else:
            return 'High Risk'
    
    def _get_recommendation(self, prediction, default_prob):
        """Get recommendation based on prediction"""
        if prediction == 0:
            if default_prob < 0.3:
                return 'Approve - Excellent Candidate'
            else:
                return 'Approve with Conditions - Monitor'
        else:
            if default_prob < 0.7:
                return 'Review Required - Manual Assessment'
            else:
                return 'Reject - High Default Risk'

def main():
    """Example usage of the predictor"""
    
    # Initialize predictor
    predictor = CreditScoringPredictor('models/random_forest.pkl')
    
    # Example single prediction
    print("Example Single Prediction:")
    print("-" * 50)
    
    sample_applicant = {
        'age': 35,
        'income': 65000,
        'employment_length': 5,
        'debt_to_income': 0.35,
        'credit_utilization': 0.45,
        'num_open_accounts': 8,
        'num_delinquent': 1,
        'credit_history_length': 10,
        'recent_inquiries': 2,
        'loan_amount': 25000
    }
    
    result = predictor.predict_single(sample_applicant)
    
    for key, value in result.items():
        print(f"{key.replace('_', ' ').title()}: {value}")
    
    print("\n" + "-" * 50)
    
    # Example batch prediction
    print("\nExample Batch Prediction:")
    print("-" * 50)
    
    # Create sample batch
    batch_data = pd.DataFrame({
        'age': [25, 45, 35, 50],
        'income': [40000, 80000, 60000, 90000],
        'employment_length': [2, 15, 8, 20],
        'debt_to_income': [0.6, 0.2, 0.4, 0.3],
        'credit_utilization': [0.8, 0.3, 0.5, 0.4],
        'num_open_accounts': [3, 12, 8, 10],
        'num_delinquent': [3, 0, 1, 2],
        'credit_history_length': [3, 20, 10, 25],
        'recent_inquiries': [4, 1, 2, 1],
        'loan_amount': [20000, 50000, 30000, 40000]
    })
    
    batch_results = predictor.predict_batch(batch_data)
    
    # Display important columns
    display_cols = ['age', 'income', 'debt_to_income', 'prediction', 
                   'probability_default', 'risk_level', 'recommendation']
    
    print(batch_results[display_cols].to_string(index=False))
    
    # Save batch results
    batch_results.to_csv('data/predictions.csv', index=False)
    print("\nBatch predictions saved to 'data/predictions.csv'")

if __name__ == "__main__":
    main()