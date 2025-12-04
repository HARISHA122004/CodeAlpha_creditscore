# src/feature_engineering.py
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
import joblib

class FeatureEngineer:
    def __init__(self):
        self.scaler = StandardScaler()
        self.label_encoders = {}
        
    def create_features(self, df):
        """Create new features from existing ones"""
        
        # Create copy to avoid modifying original
        df_processed = df.copy()
        
        # 1. Create interaction features
        df_processed['income_debt_ratio'] = df_processed['income'] / (df_processed['debt_to_income'] + 1)
        df_processed['utilization_per_account'] = df_processed['credit_utilization'] / (df_processed['num_open_accounts'] + 1)
        
        # 2. Create risk score features
        df_processed['delinquency_rate'] = df_processed['num_delinquent'] / (df_processed['credit_history_length'] + 1)
        df_processed['inquiry_rate'] = df_processed['recent_inquiries'] / 12  # Per month
        
        # 3. Create bins for categorical features
        df_processed['age_group'] = pd.cut(df_processed['age'], 
                                           bins=[0, 30, 50, 70], 
                                           labels=['young', 'middle', 'senior'])
        
        df_processed['income_group'] = pd.cut(df_processed['income'],
                                              bins=[0, 30000, 60000, 100000, np.inf],
                                              labels=['low', 'medium', 'high', 'very_high'])
        
        # 4. Payment behavior score
        df_processed['payment_score'] = 1 - (df_processed['num_delinquent'] / 20)  # Max 20 delinquencies
        
        # 5. Credit capacity
        df_processed['credit_capacity'] = (df_processed['income'] * 0.36) - (df_processed['loan_amount'] * df_processed['debt_to_income'])
        
        return df_processed
    
    def prepare_features(self, df, target_col='default', is_training=True):
        """Prepare features for modeling"""
        
        # Create new features
        df_features = self.create_features(df)
        
        # Separate features and target
        X = df_features.drop(columns=[target_col], errors='ignore')
        y = df[target_col] if target_col in df.columns else None
        
        # Handle categorical variables
        categorical_cols = X.select_dtypes(include=['object', 'category']).columns
        
        for col in categorical_cols:
            if is_training:
                le = LabelEncoder()
                X[col] = le.fit_transform(X[col])
                self.label_encoders[col] = le
            else:
                # For test data, use existing encoders
                le = self.label_encoders.get(col)
                if le:
                    # Handle unseen labels
                    X[col] = X[col].apply(lambda x: x if x in le.classes_ else 'unknown')
                    if 'unknown' not in le.classes_:
                        le.classes_ = np.append(le.classes_, 'unknown')
                    X[col] = le.transform(X[col])
        
        # Scale numerical features if training
        if is_training:
            self.scaler.fit(X.select_dtypes(include=[np.number]))
        
        # Scale features
        num_cols = X.select_dtypes(include=[np.number]).columns
        X[num_cols] = self.scaler.transform(X[num_cols])
        
        return X, y
    
    def save_transformers(self, path='models/'):
        """Save scaler and encoders"""
        joblib.dump(self.scaler, f'{path}/scaler.pkl')
        joblib.dump(self.label_encoders, f'{path}/label_encoders.pkl')
        print("Transformers saved successfully!")
    
    def load_transformers(self, path='models/'):
        """Load scaler and encoders"""
        self.scaler = joblib.load(f'{path}/scaler.pkl')
        self.label_encoders = joblib.load(f'{path}/label_encoders.pkl')
        print("Transformers loaded successfully!")

if __name__ == "__main__":
    # Test the feature engineering
    df = pd.read_csv('data/credit_data.csv')
    engineer = FeatureEngineer()
    X, y = engineer.prepare_features(df)
    
    print(f"Original shape: {df.shape}")
    print(f"Processed features shape: {X.shape}")
    print(f"Number of new features: {X.shape[1] - df.shape[1] + 1}")
    
    # Save the transformers
    engineer.save_transformers()