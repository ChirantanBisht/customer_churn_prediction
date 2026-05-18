"""
Customer Churn Prediction - Complete ML Pipeline
Classification model to predict customer churn risk
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score, 
    roc_curve, precision_recall_curve, f1_score
)
from imblearn.over_sampling import SMOTE
import pickle
import os
import warnings
warnings.filterwarnings('ignore')

def create_sample_telecom_data():
    """Create synthetic telecom churn dataset"""
    np.random.seed(42)
    n_samples = 7043
    
    data = {
        'CustomerID': range(1, n_samples + 1),
        'Tenure': np.random.randint(0, 73, n_samples),
        'MonthlyCharges': np.random.uniform(20, 120, n_samples),
        'TotalCharges': np.random.uniform(100, 8000, n_samples),
        'InternetService': np.random.choice(['Fiber optic', 'DSL', 'No'], n_samples, p=[0.4, 0.4, 0.2]),
        'OnlineSecurity': np.random.choice(['Yes', 'No'], n_samples, p=[0.3, 0.7]),
        'TechSupport': np.random.choice(['Yes', 'No'], n_samples, p=[0.25, 0.75]),
        'Contract': np.random.choice(['Month-to-month', '1 year', '2 year'], n_samples, p=[0.5, 0.25, 0.25]),
        'PaymentMethod': np.random.choice(['Electronic check', 'Mailed check', 'Bank transfer', 'Credit card'], n_samples),
        'SupportCalls': np.random.randint(0, 10, n_samples),
    }
    
    df = pd.DataFrame(data)
    
    # Create target variable with realistic relationships
    churn_prob = np.zeros(n_samples)
    churn_prob += (df['Tenure'] < 12) * 0.3
    churn_prob += (df['MonthlyCharges'] > 80) * 0.2
    churn_prob += (df['InternetService'] == 'Fiber optic') * 0.15
    churn_prob += (df['Contract'] == 'Month-to-month') * 0.25
    churn_prob += (df['SupportCalls'] > 4) * 0.15
    churn_prob += (df['TechSupport'] == 'No') * 0.1
    churn_prob = np.clip(churn_prob, 0, 1)
    
    df['Churn'] = (np.random.random(n_samples) < churn_prob).astype(int)
    
    return df

class ChurnPredictionPipeline:
    """Complete churn prediction pipeline"""
    
    def __init__(self, df):
        self.df = df
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.scaler = StandardScaler()
        self.models = {}
        self.results = {}
    
    def preprocess_data(self):
        """Data cleaning and preprocessing"""
        print("="*60)
        print("DATA PREPROCESSING")
        print("="*60)
        
        print(f"\nOriginal shape: {self.df.shape}")
        print(f"Churn distribution:\n{self.df['Churn'].value_counts()}")
        print(f"Churn rate: {self.df['Churn'].mean():.2%}")
        
        # Encode categorical variables
        self.le_dict = {}
        categorical_cols = self.df.select_dtypes(include='object').columns
        
        df_processed = self.df.copy()
        for col in categorical_cols:
            le = LabelEncoder()
            df_processed[col] = le.fit_transform(df_processed[col])
            self.le_dict[col] = le
        
        X = df_processed.drop(['CustomerID', 'Churn'], axis=1)
        y = df_processed['Churn']
        
        print(f"\nFeatures: {X.shape[1]}")
        print(f"Classes: {y.unique()}")
    
    def handle_imbalance_and_split(self):
        """Handle class imbalance with SMOTE"""
        print("\n" + "="*60)
        print("HANDLING CLASS IMBALANCE")
        print("="*60)
        
        X = self.df.drop(['CustomerID', 'Churn'], axis=1)
        y = self.df['Churn']
        
        # Encode categoricals
        for col in X.select_dtypes(include='object').columns:
            le = LabelEncoder()
            X[col] = le.fit_transform(X[col])
        
        # Train-test split
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # Apply SMOTE
        smote = SMOTE(random_state=42)
        self.X_train_smote, self.y_train_smote = smote.fit_resample(self.X_train, self.y_train)
        
        print(f"Original train set: {self.y_train.sum()} churned, {(~self.y_train.astype(bool)).sum()} retained")
        print(f"SMOTE train set: {self.y_train_smote.sum()} churned, {(~self.y_train_smote.astype(bool)).sum()} retained")
        
        # Scale features
        self.X_train_scaled = self.scaler.fit_transform(self.X_train_smote)
        self.X_test_scaled = self.scaler.transform(self.X_test)
    
    def train_models(self):
        """Train multiple classification models"""
        print("\n" + "="*60)
        print("MODEL TRAINING")
        print("="*60)
        
        # Logistic Regression
        print("\nTraining Logistic Regression...")
        lr = LogisticRegression(max_iter=1000, random_state=42)
        lr.fit(self.X_train_scaled, self.y_train_smote)
        self.models['Logistic Regression'] = lr
        print("✓ Done")
        
        # Random Forest
        print("Training Random Forest...")
        rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
        rf.fit(self.X_train_scaled, self.y_train_smote)
        self.models['Random Forest'] = rf
        print("✓ Done")
        
        # XGBoost
        print("Training XGBoost...")
        xgb = XGBClassifier(n_estimators=100, random_state=42, verbosity=0, scale_pos_weight=3)
        xgb.fit(self.X_train_scaled, self.y_train_smote)
        self.models['XGBoost'] = xgb
        print("✓ Done")
    
    def evaluate_models(self):
        """Comprehensive model evaluation"""
        print("\n" + "="*60)
        print("MODEL EVALUATION")
        print("="*60)
        
        for name, model in self.models.items():
            print(f"\n{name}:")
            print("-" * 40)
            
            y_pred = model.predict(self.X_test_scaled)
            y_pred_proba = model.predict_proba(self.X_test_scaled)[:, 1]
            
            # Metrics
            from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score
            precision = precision_score(self.y_test, y_pred)
            recall = recall_score(self.y_test, y_pred)
            f1 = f1_score(self.y_test, y_pred)
            auc = roc_auc_score(self.y_test, y_pred_proba)
            
            self.results[name] = {
                'precision': precision,
                'recall': recall,
                'f1': f1,
                'auc': auc,
                'predictions': y_pred
            }
            
            print(f"Precision: {precision:.4f}")
            print(f"Recall: {recall:.4f}")
            print(f"F1-Score: {f1:.4f}")
            print(f"AUC-ROC: {auc:.4f}")
    
    def save_models(self):
        """Save trained models"""
        print("\n" + "="*60)
        print("SAVING MODELS")
        print("="*60)
        
        src_dir = os.path.join(os.path.dirname(__file__), '..')
        os.makedirs(os.path.join(src_dir, 'src'), exist_ok=True)
        
        for name, model in self.models.items():
            path = os.path.join(src_dir, 'src', f'{name.lower().replace(" ", "_")}.pkl')
            with open(path, 'wb') as f:
                pickle.dump(model, f)
            print(f"✓ {path}")
    
    def run_pipeline(self):
        """Execute complete pipeline"""
        print("\n" + "🎯 "*20)
        print("CUSTOMER CHURN PREDICTION PIPELINE")
        print("🎯 "*20)
        
        self.preprocess_data()
        self.handle_imbalance_and_split()
        self.train_models()
        self.evaluate_models()
        self.save_models()
        
        print("\n✓ PIPELINE COMPLETE!\n")

if __name__ == "__main__":
    data_path = os.path.join(os.path.dirname(__file__), '..', 'data', 'telecom_churn.csv')
    
    if not os.path.exists(data_path):
        print("Creating synthetic telecom churn dataset...")
        df = create_sample_telecom_data()
        os.makedirs(os.path.dirname(data_path), exist_ok=True)
        df.to_csv(data_path, index=False)
    else:
        df = pd.read_csv(data_path)
    
    pipeline = ChurnPredictionPipeline(df)
    pipeline.run_pipeline()
