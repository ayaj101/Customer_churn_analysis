import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
import warnings

# Suppress warnings
warnings.filterwarnings('ignore')

# 1. Page Configuration (Must be the first Streamlit command)
st.set_page_config(
    page_title="Bank Churn AI",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for a more polished look
st.markdown("""
    <style>
    .main {
        background-color: #f5f7f9;
    }
    .stButton>button {
        width: 100%;
        border-radius: 5px;
        height: 3em;
        background-color: #004b91;
        color: white;
        font-weight: bold;
    }
    .prediction-card {
        padding: 20px;
        border-radius: 10px;
        margin-bottom: 10px;
    }
    </style>
    """, unsafe_allow_html=True)

# 2. Load the saved model and preprocessor
@st.cache_resource # Use caching so it doesn't reload every time you click
def load_assets():
    preprocessor = joblib.load('preprocessor.pkl')
    model = joblib.load('model.pkl')
    return preprocessor, model

try:
    preprocessor, model = load_assets()
except Exception as e:
    st.error("⚠️ Error: Model files not found. Please run your training script first.")
    st.stop()

# --- SIDEBAR ---
st.sidebar.header("Navigation")
st.sidebar.info("This AI model predicts the likelihood of a customer leaving the bank based on historical patterns.")

# --- MAIN UI ---
st.title("🏦 Bank Customer Churn Predictor")
st.markdown("---")

# Organized Input Form
with st.container():
    st.subheader("📋 Customer Profile")
    col1, col2, col3 = st.columns(3)

    with col1:
        credit_score = st.number_input("Credit Score", 300, 850, 600)
        geography = st.selectbox("Geography", ["France", "Spain", "Germany"])
        gender = st.selectbox("Gender", ["Male", "Female"])

    with col2:
        age = st.slider("Age", 18, 100, 35)
        tenure = st.slider("Tenure (Years)", 0, 10, 5)
        num_products = st.number_input("Number of Products", 1, 4, 1)

    with col3:
        balance = st.number_input("Account Balance ($)", 0.0, 250000.0, 50000.0)
        estimated_salary = st.number_input("Estimated Salary ($)", 0.0, 200000.0, 60000.0)
        
    st.markdown("#### Member Status")
    c_a, c_b = st.columns(2)
    has_crcard = c_a.toggle("Has Credit Card?", value=True)
    is_active_member = c_b.toggle("Is Active Member?", value=True)

# --- PREDICTION LOGIC ---
st.markdown("<br>", unsafe_allow_html=True)
if st.button("🚀 ANALYZE CUSTOMER RISK"):
    
    # Data Preparation
    input_data = pd.DataFrame({
        'CreditScore': [credit_score],
        'Geography': [geography],
        'Gender': [gender],
        'Age': [age],
        'Tenure': [tenure],
        'Balance': [balance],
        'NumOfProducts': [num_products],
        'HasCrCard': [1 if has_crcard else 0],
        'IsActiveMember': [1 if is_active_member else 0],
        'EstimatedSalary': [estimated_salary]
    })
    
    processed_data = preprocessor.transform(input_data)
    prediction = model.predict(processed_data)
    probabilities = model.predict_proba(processed_data)[0]
    
    # --- RESULTS DASHBOARD ---
    st.markdown("### 📊 Prediction Analysis")
    res_col1, res_col2 = st.columns([1, 1.5])

    with res_col1:
        if prediction[0] == 1:
            st.error("### High Risk")
            st.metric(label="Churn Probability", value=f"{probabilities[1]*100:.1f}%")
            st.warning("Strategy: Immediate engagement required.")
        else:
            st.success("### Low Risk")
            st.metric(label="Retention Probability", value=f"{probabilities[0]*100:.1f}%")
            st.info("Strategy: Standard marketing.")

    with res_col2:
        # Better visualization with Seaborn
        fig, ax = plt.subplots(figsize=(7, 3))
        sns.set_style("whitegrid")
        palette = ['#2ecc71', '#e74c3c']
        
        bars = sns.barplot(
            x=['Stay', 'Churn'], 
            y=probabilities, 
            palette=palette,
            ax=ax
        )
        ax.set_ylim(0, 1)
        ax.set_ylabel("Confidence")
        st.pyplot(fig)

    # Optional: Detailed Data View
    with st.expander("See Raw Input Data"):
        st.dataframe(input_data)