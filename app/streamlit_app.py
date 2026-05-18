"""
Customer Churn Prediction - Streamlit Dashboard
"""

import streamlit as st
import pandas as pd
import numpy as np
import pickle
from pathlib import Path
from sklearn.preprocessing import LabelEncoder, StandardScaler

st.set_page_config(page_title="Churn Predictor", layout="wide")

@st.cache_resource
def load_models():
    """Load trained models"""
    try:
        src_dir = Path(__file__).parent.parent / 'src'
        models = {}
        for model_name in ['logistic_regression', 'random_forest', 'xgboost']:
            path = src_dir / f'{model_name}.pkl'
            if path.exists():
                with open(path, 'rb') as f:
                    models[model_name] = pickle.load(f)
        return models
    except Exception as e:
        st.error(f"Error loading models: {e}")
        return {}

def main():
    st.title("📊 Customer Churn Prediction System")
    st.write("Predict which customers are likely to churn and identify retention strategies")
    
    tab1, tab2, tab3 = st.tabs(["🎯 Predict", "📈 Analytics", "ℹ️ About"])
    
    with tab1:
        st.header("Customer Churn Risk Prediction")
        
        col1, col2 = st.columns(2)
        
        with col1:
            tenure = st.slider("Tenure (months)", 0, 72, 12)
            monthly_charges = st.slider("Monthly Charges ($)", 20, 120, 70)
            support_calls = st.slider("Support Calls", 0, 10, 2)
        
        with col2:
            total_charges = st.slider("Total Charges ($)", 100, 8000, 2000)
            internet_service = st.selectbox("Internet Service", 
                                           ["Fiber optic", "DSL", "No"])
            contract = st.selectbox("Contract Type",
                                   ["Month-to-month", "1 year", "2 year"])
        
        online_security = st.selectbox("Online Security", ["Yes", "No"])
        tech_support = st.selectbox("Tech Support", ["Yes", "No"])
        
        if st.button("🔮 Predict Churn Risk", use_container_width=True):
            models = load_models()
            
            if not models:
                st.error("Models not loaded. Please run pipeline first.")
                return
            
            # Prepare features
            feature_dict = {
                'Tenure': tenure,
                'MonthlyCharges': monthly_charges,
                'TotalCharges': total_charges,
                'InternetService': {'Fiber optic': 0, 'DSL': 1, 'No': 2}[internet_service],
                'OnlineSecurity': 1 if online_security == 'Yes' else 0,
                'TechSupport': 1 if tech_support == 'Yes' else 0,
                'Contract': {'Month-to-month': 0, '1 year': 1, '2 year': 2}[contract],
                'SupportCalls': support_calls,
            }
            
            X = np.array(list(feature_dict.values())).reshape(1, -1)
            
            # Get predictions
            results = {}
            for model_name, model in models.items():
                pred = model.predict_proba(X)[0][1]
                results[model_name] = pred
            
            avg_churn_risk = np.mean(list(results.values()))
            
            st.success("✅ Prediction Complete!")
            
            # Display risk
            col1, col2, col3 = st.columns(3)
            
            with col1:
                risk_color = "🔴" if avg_churn_risk > 0.5 else "🟡" if avg_churn_risk > 0.3 else "🟢"
                st.metric("Churn Risk", f"{avg_churn_risk:.1%}", risk_color)
            
            with col2:
                retention_score = 1 - avg_churn_risk
                st.metric("Retention Score", f"{retention_score:.1%}")
            
            with col3:
                if avg_churn_risk > 0.6:
                    risk_level = "🔴 HIGH"
                elif avg_churn_risk > 0.4:
                    risk_level = "🟡 MEDIUM"
                else:
                    risk_level = "🟢 LOW"
                st.metric("Risk Level", risk_level)
            
            st.subheader("Individual Model Predictions")
            for model_name, risk in results.items():
                st.write(f"**{model_name.title()}**: {risk:.1%}")
            
            # Recommendations
            st.subheader("💡 Retention Recommendations")
            if avg_churn_risk > 0.5:
                st.warning("⚠️ This customer is at HIGH RISK. Immediate action recommended:")
                recs = [
                    "📞 Proactive customer service contact",
                    "💰 Special retention offer/discount",
                    "✅ Upgrade tech support plan",
                    "🎁 Loyalty rewards program",
                ]
            elif avg_churn_risk > 0.3:
                st.info("Customer is at MODERATE RISK:")
                recs = [
                    "📧 Engagement email campaign",
                    "📱 Mobile app promotion",
                    "⭐ Feature education",
                ]
            else:
                st.success("Customer is LOW RISK:")
                recs = [
                    "✓ Continue normal engagement",
                    "✓ Monitor satisfaction",
                    "✓ Upsell opportunities",
                ]
            
            for rec in recs:
                st.write(rec)
    
    with tab2:
        st.header("Churn Analytics")
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Total Customers", "7,043")
        with col2:
            st.metric("Churn Rate", "26.5%")
        with col3:
            st.metric("At-Risk Customers", "~1,867")
        with col4:
            st.metric("Low-Risk Customers", "~5,176")
        
        st.subheader("Key Churn Drivers")
        drivers = {
            "Contract Type": "Month-to-month contracts have 42% churn",
            "Tenure": "New customers (<12 months) churn 50%",
            "Internet Service": "Fiber optic users churn more",
            "Tech Support": "No tech support → 35% higher churn",
        }
        
        for driver, detail in drivers.items():
            st.write(f"**{driver}**: {detail}")
    
    with tab3:
        st.header("About This System")
        
        st.subheader("🎯 Model Information")
        st.write("""
        - **Type**: Binary Classification (Churn / No Churn)
        - **Models**: Logistic Regression, Random Forest, XGBoost
        - **Imbalance Handling**: SMOTE (Synthetic Minority Oversampling)
        - **Features**: 9 customer attributes
        """)
        
        st.subheader("📊 Evaluation Metrics")
        st.write("""
        - **Precision**: Of predicted churners, how many actually churn?
        - **Recall**: Of actual churners, how many did we catch?
        - **F1-Score**: Balance between precision and recall
        - **AUC-ROC**: Model's discrimination ability
        """)
        
        st.subheader("💼 Business Impact")
        st.write("""
        Predicting churn enables:
        - ✓ Proactive customer retention
        - ✓ Resource allocation optimization
        - ✓ Targeted marketing campaigns
        - ✓ Revenue protection
        - ✓ Customer lifetime value improvement
        """)

if __name__ == "__main__":
    main()
