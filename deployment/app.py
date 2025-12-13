import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
from huggingface_hub import hf_hub_download
import os

st.set_page_config(page_title="Wellness Tourism Prediction", page_icon="✈️", layout="wide")

st.markdown('<h1 style="text-align: center; color: #1E88E5;">✈️ Wellness Tourism Package Prediction</h1>', unsafe_allow_html=True)

@st.cache_resource
def load_model():
    try:
        hf_token = os.environ.get('HF_TOKEN', None)
        
        try:
            model = joblib.load('best_model.pkl')
            scaler = joblib.load('scaler.pkl')
            with open('feature_metadata.json') as f:
                metadata = json.load(f)
            return model, scaler, metadata
        except FileNotFoundError:
            model_path = hf_hub_download(repo_id="deepakdm411/wellness-tourism-prediction-model", filename="best_model.pkl", token=hf_token)
            scaler_path = hf_hub_download(repo_id="deepakdm411/wellness-tourism-prediction-model", filename="scaler.pkl", token=hf_token)
            metadata_path = hf_hub_download(repo_id="deepakdm411/wellness-tourism-prediction-model", filename="feature_metadata.json", token=hf_token)
            
            model = joblib.load(model_path)
            scaler = joblib.load(scaler_path)
            with open(metadata_path) as f:
                metadata = json.load(f)
            
            return model, scaler, metadata
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None, None, None

model, scaler, metadata = load_model()

if model is None:
    st.error("Failed to load model")
    st.stop()

st.sidebar.success(f"✅ Model loaded: Bagging")
st.sidebar.info(f"ROC-AUC: 0.9823")

st.header("📋 Customer Information")

col1, col2, col3 = st.columns(3)

with col1:
    st.subheader("Demographics")
    age = st.number_input("Age", min_value=18, max_value=100, value=35)
    gender = st.selectbox("Gender", ["Male", "Female"])
    occupation = st.selectbox("Occupation", ["Salaried", "Small Business", "Large Business", "Free Lancer"])
    marital_status = st.selectbox("Marital Status", ["Single", "Married", "Divorced", "Unmarried"])

with col2:
    st.subheader("Travel Details")
    city_tier = st.selectbox("City Tier", [1, 2, 3])
    number_of_persons = st.number_input("Persons Visiting", min_value=1, max_value=10, value=2)
    number_of_children = st.number_input("Children (< 5 years)", min_value=0, max_value=5, value=0)
    preferred_star = st.selectbox("Preferred Star", [3.0, 4.0, 5.0])
    number_of_trips = st.number_input("Annual Trips", min_value=0, max_value=20, value=2)

with col3:
    st.subheader("Interaction & Financial")
    type_of_contact = st.selectbox("Contact Type", ["Company Invited", "Self Enquiry"])
    passport = st.selectbox("Has Passport", ["Yes", "No"])
    own_car = st.selectbox("Owns Car", ["Yes", "No"])
    monthly_income = st.number_input("Monthly Income", min_value=0, max_value=200000, value=30000, step=1000)
    designation = st.selectbox("Designation", ["Executive", "Manager", "Senior Manager", "AVP", "VP"])

st.subheader("Sales Interaction")
col4, col5 = st.columns(2)

with col4:
    pitch_satisfaction = st.slider("Pitch Satisfaction Score", min_value=1, max_value=5, value=3)
    product_pitched = st.selectbox("Product Pitched", ["Basic", "Standard", "Deluxe", "Super Deluxe", "King"])

with col5:
    number_of_followups = st.number_input("Number of Follow-ups", min_value=0, max_value=10, value=2)
    duration_of_pitch = st.number_input("Pitch Duration (min)", min_value=0, max_value=120, value=15)

if st.button("🔮 Predict Purchase Likelihood", type="primary", use_container_width=True):
    
    # Create input dataframe in EXACT same order as training
    input_data = {
        'Age': age,
        'TypeofContact': 0 if type_of_contact == "Company Invited" else 1,
        'CityTier': city_tier,
        'Occupation': {"Salaried": 0, "Small Business": 1, "Large Business": 2, "Free Lancer": 3}[occupation],
        'Gender': 1 if gender == "Male" else 0,
        'NumberOfPersonVisiting': number_of_persons,
        'PreferredPropertyStar': preferred_star,
        'MaritalStatus': {"Single": 0, "Married": 1, "Divorced": 2, "Unmarried": 3}[marital_status],
        'NumberOfTrips': number_of_trips,
        'Passport': 1 if passport == "Yes" else 0,
        'OwnCar': 1 if own_car == "Yes" else 0,
        'NumberOfChildrenVisiting': number_of_children,
        'Designation': {"Executive": 0, "Manager": 1, "Senior Manager": 2, "AVP": 3, "VP": 4}[designation],
        'MonthlyIncome': monthly_income,
        'PitchSatisfactionScore': pitch_satisfaction,
        'ProductPitched': {"Basic": 0, "Standard": 1, "Deluxe": 2, "Super Deluxe": 3, "King": 4}[product_pitched],
        'NumberOfFollowups': number_of_followups,
        'DurationOfPitch': duration_of_pitch,
        'AgeGroup': 0 if age <= 25 else (1 if age <= 35 else (2 if age <= 45 else (3 if age <= 55 else 4))),
        'IncomeGroup': 0 if monthly_income <= 20000 else (1 if monthly_income <= 40000 else (2 if monthly_income <= 60000 else 3))
    }
    
    # Create dataframe with exact feature order from metadata
    features = pd.DataFrame([input_data])
    features = features[metadata['feature_names']]  # CRITICAL: Use saved feature order
    
    try:
        # Scale and predict
        features_scaled = scaler.transform(features)
        prediction = model.predict(features_scaled)[0]
        probability = model.predict_proba(features_scaled)[0]
        
        st.markdown("---")
        st.header("📊 Prediction Results")
        
        if prediction == 1:
            st.markdown(f'''
            <div style="background-color: #C8E6C9; padding: 2rem; border-radius: 10px; border-left: 5px solid #4CAF50;">
                <h2 style="color: #2E7D32;">✅ High Purchase Likelihood</h2>
                <p style="font-size: 1.2rem;">This customer is <strong>likely to purchase</strong>.</p>
                <p style="font-size: 1.5rem;">Confidence: <strong>{probability[1]:.1%}</strong></p>
            </div>
            ''', unsafe_allow_html=True)
        else:
            st.markdown(f'''
            <div style="background-color: #FFCDD2; padding: 2rem; border-radius: 10px; border-left: 5px solid #F44336;">
                <h2 style="color: #C62828;">❌ Low Purchase Likelihood</h2>
                <p style="font-size: 1.2rem;">This customer is <strong>unlikely to purchase</strong>.</p>
                <p style="font-size: 1.5rem;">Confidence: <strong>{probability[0]:.1%}</strong></p>
            </div>
            ''', unsafe_allow_html=True)
        
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Purchase Probability", f"{probability[1]:.1%}")
        with col2:
            st.metric("No Purchase Probability", f"{probability[0]:.1%}")
        
        st.subheader("💡 Recommendations")
        if prediction == 1:
            st.success("✓ Prioritize for follow-up\n✓ Offer personalized packages\n✓ Schedule consultation\n✓ Provide exclusive deals")
        else:
            st.warning("⚠ Consider alternatives\n⚠ Understand customer needs\n⚠ Provide more information\n⚠ Schedule follow-up")
            
    except Exception as e:
        st.error(f"Error: {e}")
        st.info(f"Feature shape: {features.shape}, Expected: 20 features")

st.markdown("---")
st.markdown('<p style="text-align: center; color: #757575;">Built with ❤️ using Streamlit | Powered by ML</p>', unsafe_allow_html=True)
