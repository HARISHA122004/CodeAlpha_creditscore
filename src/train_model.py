# src/train_model.py
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                           f1_score, roc_auc_score, confusion_matrix, 
                           classification_report, roc_curve, auc)
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import json
import warnings
warnings.filterwarnings('ignore')

from feature_engineering import FeatureEngineer

class ModelTrainer:
    def __init__(self, random_state=42):
        self.random_state = random_state
        self.models = {}
        self.results = {}
        self.feature_engineer = FeatureEngineer()
        
    def load_and_prepare_data(self, data_path='data/credit_data.csv'):
        """Load and prepare data for training"""
        
        # Load data
        df = pd.read_csv(data_path)
        
        # Split data
        train_df, test_df = train_test_split(
            df, test_size=0.2, random_state=self.random_state, stratify=df['default']
        )
        
        # Prepare features
        X_train, y_train = self.feature_engineer.prepare_features(train_df, is_training=True)
        X_test, y_test = self.feature_engineer.prepare_features(test_df, is_training=False)
        
        # Save feature names
        self.feature_names = X_train.columns.tolist()
        
        print(f"Training set: {X_train.shape}")
        print(f"Testing set: {X_test.shape}")
        print(f"Default rate in train: {y_train.mean():.2%}")
        print(f"Default rate in test: {y_test.mean():.2%}")
        
        return X_train, X_test, y_train, y_test
    
    def initialize_models(self):
        """Initialize models with baseline parameters"""
        
        self.models = {
            'Logistic Regression': LogisticRegression(
                random_state=self.random_state,
                max_iter=1000,
                class_weight='balanced'
            ),
            'Decision Tree': DecisionTreeClassifier(
                random_state=self.random_state,
                max_depth=5,
                class_weight='balanced'
            ),
            'Random Forest': RandomForestClassifier(
                random_state=self.random_state,
                n_estimators=100,
                class_weight='balanced'
            ),
            'Gradient Boosting': GradientBoostingClassifier(
                random_state=self.random_state,
                n_estimators=100
            )
        }
    
    def train_baseline_models(self, X_train, y_train):
        """Train all baseline models"""
        
        print("Training baseline models...")
        print("-" * 50)
        
        for name, model in self.models.items():
            print(f"Training {name}...")
            model.fit(X_train, y_train)
            
            # Cross-validation score
            cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='roc_auc')
            
            self.results[name] = {
                'model': model,
                'cv_mean_auc': cv_scores.mean(),
                'cv_std_auc': cv_scores.std()
            }
            
            print(f"  CV AUC Score: {cv_scores.mean():.4f} (+/- {cv_scores.std()*2:.4f})")
        
        print("-" * 50)
    
    def evaluate_models(self, X_test, y_test):
        """Evaluate all trained models"""
        
        evaluation_results = {}
        
        print("\nModel Evaluation on Test Set:")
        print("=" * 80)
        
        for name, result in self.results.items():
            model = result['model']
            
            # Predictions
            y_pred = model.predict(X_test)
            y_pred_proba = model.predict_proba(X_test)[:, 1]
            
            # Calculate metrics
            metrics = {
                'accuracy': accuracy_score(y_test, y_pred),
                'precision': precision_score(y_test, y_pred),
                'recall': recall_score(y_test, y_pred),
                'f1': f1_score(y_test, y_pred),
                'roc_auc': roc_auc_score(y_test, y_pred_proba)
            }
            
            # Add to results
            self.results[name].update(metrics)
            evaluation_results[name] = metrics
            
            # Print results
            print(f"\n{name}:")
            print(f"  Accuracy:  {metrics['accuracy']:.4f}")
            print(f"  Precision: {metrics['precision']:.4f}")
            print(f"  Recall:    {metrics['recall']:.4f}")
            print(f"  F1-Score:  {metrics['f1']:.4f}")
            print(f"  ROC-AUC:   {metrics['roc_auc']:.4f}")
            
            # Classification report
            print("\n  Classification Report:")
            report = classification_report(y_test, y_pred, output_dict=True)
            print(f"    Default Precision: {report['1']['precision']:.4f}")
            print(f"    Default Recall:    {report['1']['recall']:.4f}")
        
        print("=" * 80)
        return evaluation_results
    
    def hyperparameter_tuning(self, X_train, y_train):
        """Perform hyperparameter tuning for Random Forest"""
        
        print("\nPerforming Hyperparameter Tuning for Random Forest...")
        
        # Define parameter grid
        param_grid = {
            'n_estimators': [100, 200, 300],
            'max_depth': [10, 20, 30, None],
            'min_samples_split': [2, 5, 10],
            'min_samples_leaf': [1, 2, 4],
            'class_weight': ['balanced', 'balanced_subsample']
        }
        
        # Initialize GridSearchCV
        rf = RandomForestClassifier(random_state=self.random_state)
        grid_search = GridSearchCV(
            rf, param_grid, 
            cv=5, 
            scoring='roc_auc',
            n_jobs=-1,
            verbose=1
        )
        
        # Fit grid search
        grid_search.fit(X_train, y_train)
        
        print(f"\nBest Parameters: {grid_search.best_params_}")
        print(f"Best CV Score: {grid_search.best_score_:.4f}")
        
        # Update the Random Forest model with best parameters
        self.models['Random Forest (Tuned)'] = grid_search.best_estimator_
        self.results['Random Forest (Tuned)'] = {
            'model': grid_search.best_estimator_,
            'cv_mean_auc': grid_search.best_score_,
            'cv_std_auc': 0  # We don't have std for best estimator
        }
        
        return grid_search.best_estimator_
    
    def plot_results(self, X_test, y_test):
        """Create visualization of model results"""
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # 1. ROC Curves
        ax = axes[0, 0]
        for name, result in self.results.items():
            if 'model' in result:
                y_pred_proba = result['model'].predict_proba(X_test)[:, 1]
                fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
                roc_auc = auc(fpr, tpr)
                ax.plot(fpr, tpr, label=f'{name} (AUC = {roc_auc:.3f})')
        
        ax.plot([0, 1], [0, 1], 'k--', alpha=0.3)
        ax.set_xlabel('False Positive Rate')
        ax.set_ylabel('True Positive Rate')
        ax.set_title('ROC Curves')
        ax.legend(loc='lower right')
        ax.grid(True, alpha=0.3)
        
        # 2. Model Comparison Bar Plot
        ax = axes[0, 1]
        metrics_df = pd.DataFrame({
            name: {k: v for k, v in result.items() if k in ['accuracy', 'precision', 'recall', 'f1', 'roc_auc']}
            for name, result in self.results.items()
        }).T
        
        metrics_df[['accuracy', 'precision', 'recall', 'f1']].plot(kind='bar', ax=ax)
        ax.set_title('Model Performance Comparison')
        ax.set_xlabel('Model')
        ax.set_ylabel('Score')
        ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        ax.tick_params(axis='x', rotation=45)
        
        # 3. Feature Importance for Random Forest
        ax = axes[1, 0]
        if 'Random Forest' in self.models:
            rf_model = self.models['Random Forest']
            feature_importance = pd.DataFrame({
                'feature': self.feature_names,
                'importance': rf_model.feature_importances_
            }).sort_values('importance', ascending=False).head(10)
            
            ax.barh(feature_importance['feature'], feature_importance['importance'])
            ax.set_title('Top 10 Feature Importances (Random Forest)')
            ax.set_xlabel('Importance')
            ax.invert_yaxis()
        
        # 4. Confusion Matrix for Best Model
        ax = axes[1, 1]
        best_model_name = max(self.results.items(), key=lambda x: x[1].get('roc_auc', 0))[0]
        best_model = self.results[best_model_name]['model']
        y_pred = best_model.predict(X_test)
        cm = confusion_matrix(y_test, y_pred)
        
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax)
        ax.set_title(f'Confusion Matrix - {best_model_name}')
        ax.set_xlabel('Predicted')
        ax.set_ylabel('Actual')
        ax.set_xticklabels(['No Default', 'Default'])
        ax.set_yticklabels(['No Default', 'Default'])
        
        plt.tight_layout()
        plt.savefig('reports/model_results.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def save_models(self):
        """Save trained models and results"""
        
        # Save models
        for name, result in self.results.items():
            if 'model' in result:
                joblib.dump(result['model'], f'models/{name.replace(" ", "_").lower()}.pkl')
        
        # Save results
        results_summary = {}
        for name, result in self.results.items():
            results_summary[name] = {k: v for k, v in result.items() if k != 'model'}
            
            # Convert numpy types to Python types for JSON serialization
            for key, value in results_summary[name].items():
                if hasattr(value, 'item'):  # Check if it's a numpy type
                    results_summary[name][key] = value.item()
        
        with open('reports/model_results.json', 'w') as f:
            json.dump(results_summary, f, indent=4)
        
        print("\nModels and results saved successfully!")
        print(f"Models saved in: models/")
        print(f"Results saved in: reports/model_results.json")

def main():
    """Main training pipeline"""
    
    # Initialize trainer
    trainer = ModelTrainer(random_state=42)
    
    # Load and prepare data
    print("Step 1: Loading and preparing data...")
    X_train, X_test, y_train, y_test = trainer.load_and_prepare_data()
    
    # Initialize models
    print("\nStep 2: Initializing models...")
    trainer.initialize_models()
    
    # Train baseline models
    print("\nStep 3: Training baseline models...")
    trainer.train_baseline_models(X_train, y_train)
    
    # Evaluate models
    print("\nStep 4: Evaluating models...")
    trainer.evaluate_models(X_test, y_test)
    
    # Hyperparameter tuning
    print("\nStep 5: Hyperparameter tuning...")
    trainer.hyperparameter_tuning(X_train, y_train)
    
    # Re-evaluate with tuned model
    print("\nStep 6: Final evaluation...")
    trainer.evaluate_models(X_test, y_test)
    
    # Visualize results
    print("\nStep 7: Creating visualizations...")
    trainer.plot_results(X_test, y_test)
    
    # Save models and results
    print("\nStep 8: Saving models and results...")
    trainer.save_models()
    
    # Save feature engineer transformers
    trainer.feature_engineer.save_transformers()
    
    print("\nTraining completed successfully!")

if __name__ == "__main__":
    main()