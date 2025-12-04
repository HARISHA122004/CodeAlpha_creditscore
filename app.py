# app.py
import streamlit as st
import pandas as pd
import numpy as np
import joblib
from src.feature_engineering import FeatureEngineer

# Page config
st.set_page_config(
    page_title="Credit Scoring System",
    page_icon="💰",
    layout="wide"
)

# Title
st.title("🏦 Credit Scoring & Risk Assessment System")
st.markdown("---")

# Initialize session state
if 'predictor' not in st.session_state:
    try:
        # Load model
        model = joblib.load('models/random_forest.pkl')
        feature_engineer = FeatureEngineer()
        feature_engineer.load_transformers()
        
        st.session_state.predictor = {
            'model': model,
            'feature_engineer': feature_engineer
        }
        st.success("Model loaded successfully!")
    except:
        st.error("Could not load model. Please run training first.")

# Sidebar
with st.sidebar:
    st.header("⚙️ Configuration")
    
    # Model selection
    model_options = ['Random Forest', 'Logistic Regression', 'Gradient Boosting']
    selected_model = st.selectbox("Select Model", model_options)
    
    # Risk threshold
    threshold = st.slider("Risk Threshold", 0.0, 1.0, 0.5, 0.05)
    
    st.markdown("---")
    st.markdown("### 📊 Model Info")
    st.info(f"Selected: {selected_model}\nThreshold: {threshold}")

# Main content tabs
tab1, tab2, tab3 = st.tabs(["📝 Single Applicant", "📊 Batch Processing", "📈 Model Analysis"])

with tab1:
    st.header("Single Applicant Assessment")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Applicant Information")
        
        # Create form for applicant details
        with st.form("applicant_form"):
            age = st.number_input("Age", min_value=18, max_value=100, value=35)
            income = st.number_input("Annual Income ($)", min_value=10000, max_value=500000, value=65000)
            employment_length = st.number_input("Employment Length (years)", min_value=0, max_value=50, value=5)
            debt_to_income = st.slider("Debt-to-Income Ratio", 0.0, 1.0, 0.35, 0.01)
            credit_utilization = st.slider("Credit Utilization", 0.0, 1.0, 0.45, 0.01)
            
            submitted = st.form_submit_button("Assess Credit Risk")
    
    with col2:
        st.subheader("Credit History")
        
        with st.form("credit_form"):
            num_open_accounts = st.number_input("Number of Open Accounts", min_value=0, max_value=50, value=8)
            num_delinquent = st.number_input("Number of Delinquent Payments", min_value=0, max_value=20, value=1)
            credit_history_length = st.number_input("Credit History Length (years)", min_value=0, max_value=50, value=10)
            recent_inquiries = st.number_input("Recent Credit Inquiries", min_value=0, max_value=20, value=2)
            loan_amount = st.number_input("Loan Amount Requested ($)", min_value=1000, max_value=1000000, value=25000)
            
            submitted2 = st.form_submit_button("Calculate Score")
    
    if submitted or submitted2:
        # Prepare input data
        applicant_data = {
            'age': age,
            'income': income,
            'employment_length': employment_length,
            'debt_to_income': debt_to_income,
            'credit_utilization': credit_utilization,
            'num_open_accounts': num_open_accounts,
            'num_delinquent': num_delinquent,
            'credit_history_length': credit_history_length,
            'recent_inquiries': recent_inquiries,
            'loan_amount': loan_amount
        }
        
        try:
            # Prepare features
            input_df = pd.DataFrame([applicant_data])
            X_processed, _ = st.session_state.predictor['feature_engineer'].prepare_features(
                input_df, 
                target_col=None, 
                is_training=False
            )
            
            # Make prediction
            model = st.session_state.predictor['model']
            prediction = model.predict(X_processed)[0]
            probability = model.predict_proba(X_processed)[0]
            
            # Display results
            st.markdown("---")
            st.header("🎯 Assessment Results")
            
            # Create metrics
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric("Prediction", 
                         "Default" if prediction == 1 else "No Default",
                         delta=None)
            
            with col2:
                st.metric("Default Probability", 
                         f"{probability[1]:.1%}",
                         delta=None)
            
            with col3:
                risk_level = "High Risk" if probability[1] > threshold else "Low Risk"
                st.metric("Risk Level", risk_level)
            
            with col4:
                decision = "Reject" if probability[1] > threshold else "Approve"
                st.metric("Recommendation", decision)
            
            # Progress bar for risk
            st.subheader("Risk Score")
            st.progress(float(probability[1]))
            
            # Detailed analysis
            st.subheader("Detailed Analysis")
            
            # Create two columns for detailed info
            col1, col2 = st.columns(2)
            
            with col1:
                st.info("Key Factors:")
                factors = {
                    "Debt-to-Income": "⚠️ Moderate" if debt_to_income > 0.4 else "✅ Good",
                    "Credit Utilization": "⚠️ High" if credit_utilization > 0.7 else "✅ Good",
                    "Payment History": "⚠️ Concerns" if num_delinquent > 2 else "✅ Good",
                    "Income Stability": "✅ Stable" if employment_length > 2 else "⚠️ Short"
                }
                
                for factor, status in factors.items():
                    st.write(f"• {factor}: {status}")
            
            with col2:
                st.info("Improvement Suggestions:")
                suggestions = []
                
                if debt_to_income > 0.4:
                    suggestions.append("Reduce existing debts")
                if credit_utilization > 0.7:
                    suggestions.append("Lower credit card balances")
                if num_delinquent > 0:
                    suggestions.append("Improve payment timeliness")
                if recent_inquiries > 3:
                    suggestions.append("Limit new credit applications")
                
                if suggestions:
                    for suggestion in suggestions:
                        st.write(f"• {suggestion}")
                else:
                    st.write("• No major issues identified")
            
        except Exception as e:
            st.error(f"Error making prediction: {str(e)}")

with tab2:
    st.header("Batch Processing")
    
    st.write("Upload a CSV file with applicant data for batch processing")
    
    # File uploader
    uploaded_file = st.file_uploader("Choose CSV file", type=['csv'])
    
    if uploaded_file is not None:
        try:
            # Load data
            batch_data = pd.read_csv(uploaded_file)
            
            st.subheader("Uploaded Data Preview")
            st.dataframe(batch_data.head())
            
            if st.button("Process Batch"):
                with st.spinner("Processing..."):
                    # Prepare features
                    X_processed, _ = st.session_state.predictor['feature_engineer'].prepare_features(
                        batch_data, 
                        target_col=None, 
                        is_training=False
                    )
                    
                    # Make predictions
                    model = st.session_state.predictor['model']
                    predictions = model.predict(X_processed)
                    probabilities = model.predict_proba(X_processed)
                    
                    # Create results
                    results = batch_data.copy()
                    results['prediction'] = predictions
                    results['probability_default'] = probabilities[:, 1]
                    results['decision'] = results['probability_default'].apply(
                        lambda x: 'Reject' if x > threshold else 'Approve'
                    )
                    
                    # Display summary
                    st.subheader("Batch Results Summary")
                    
                    col1, col2, col3 = st.columns(3)
                    
                    with col1:
                        st.metric("Total Applications", len(results))
                    
                    with col2:
                        approved = (results['decision'] == 'Approve').sum()
                        st.metric("Approved", approved)
                    
                    with col3:
                        rejection_rate = (results['decision'] == 'Reject').sum() / len(results)
                        st.metric("Rejection Rate", f"{rejection_rate:.1%}")
                    
                    # Show detailed results
                    st.subheader("Detailed Results")
                    st.dataframe(results)
                    
                    # Download button
                    csv = results.to_csv(index=False)
                    st.download_button(
                        label="Download Results",
                        data=csv,
                        file_name="credit_assessments.csv",
                        mime="text/csv"
                    )
                    
        except Exception as e:
            st.error(f"Error processing batch: {str(e)}")

with tab3:
    st.header("Model Analysis")
    
    st.subheader("Model Performance Metrics")
    
    # Load saved results
    try:
        import json
        with open('reports/model_results.json', 'r') as f:
            model_results = json.load(f)
        
        # Create comparison table
        metrics_data = []
        for model_name, metrics in model_results.items():
            metrics_data.append({
                'Model': model_name,
                'Accuracy': metrics.get('accuracy', 0),
                'Precision': metrics.get('precision', 0),
                'Recall': metrics.get('recall', 0),
                'F1-Score': metrics.get('f1', 0),
                'ROC-AUC': metrics.get('roc_auc', 0)
            })
        
        metrics_df = pd.DataFrame(metrics_data)
        st.dataframe(metrics_df.style.highlight_max(axis=0))
        
        # Feature importance visualization
        st.subheader("Feature Importance")
        
        # Try to load feature importance if available
        try:
            rf_model = joblib.load('models/random_forest.pkl')
            if hasattr(rf_model, 'feature_importances_'):
                # Get feature names (you might need to save these during training)
                feature_names = [f"Feature {i}" for i in range(len(rf_model.feature_importances_))]
                importance_df = pd.DataFrame({
                    'Feature': feature_names,
                    'Importance': rf_model.feature_importances_
                }).sort_values('Importance', ascending=False).head(10)
                
                st.bar_chart(importance_df.set_index('Feature'))
        except:
            st.info("Feature importance data not available")
    
    except FileNotFoundError:
        st.warning("Model results not found. Please run training first.")

# Footer
st.markdown("---")
st.markdown(
    """
    <div style='text-align: center'>
        <p>Credit Scoring System v1.0 | Built with Streamlit</p>
    </div>
    """,
    unsafe_allow_html=True
)