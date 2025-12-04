# src/create_sample_data.py
import pandas as pd
import numpy as np

def create_sample_data(n_samples=1000):
    np.random.seed(42)
    
    data = {
        'age': np.random.randint(20, 70, n_samples),
        'income': np.random.normal(50000, 20000, n_samples).astype(int),
        'employment_length': np.random.randint(0, 40, n_samples),
        'debt_to_income': np.random.uniform(0.1, 0.8, n_samples),
        'credit_utilization': np.random.uniform(0.1, 0.9, n_samples),
        'num_open_accounts': np.random.randint(1, 20, n_samples),
        'num_delinquent': np.random.randint(0, 10, n_samples),
        'credit_history_length': np.random.randint(1, 30, n_samples),
        'recent_inquiries': np.random.randint(0, 10, n_samples),
        'loan_amount': np.random.normal(20000, 10000, n_samples).astype(int),
    }
    
    # Create target variable (1 = default, 0 = no default)
    # Higher debt_to_income, more delinquent accounts -> higher chance of default
    default_prob = (
        0.1 + 
        0.3 * (data['debt_to_income'] > 0.5) +
        0.2 * (data['num_delinquent'] > 5) +
        0.1 * (data['credit_utilization'] > 0.7)
    )
    
    data['default'] = np.random.binomial(1, np.clip(default_prob, 0, 1))
    
    df = pd.DataFrame(data)
    df.to_csv('data/credit_data.csv', index=False)
    print(f"Sample data created with {n_samples} records")
    return df

if __name__ == "__main__":
    create_sample_data()