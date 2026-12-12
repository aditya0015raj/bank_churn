import pickle
from pathlib import Path

import pandas as pd
import streamlit as st
from tensorflow.keras.models import load_model

PROJECT_DIR = Path(__file__).resolve().parent

# Load the trained ANN model
model = load_model(PROJECT_DIR / 'model.h5', compile=False)

# Load the encoders and scaler
with open(PROJECT_DIR / 'onehot_encoder_geo.pkl', 'rb') as file:
    label_encoder_geo = pickle.load(file)

with open(PROJECT_DIR / 'label_encoder_gender.pkl', 'rb') as file:
    label_encoder_gender = pickle.load(file)

with open(PROJECT_DIR / 'scaler.pkl', 'rb') as file:
    scaler = pickle.load(file)

# Streamlit page configuration
st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="🏦"
)

st.title("🏦 Bank Customer Churn Prediction")

st.write("Enter customer details to predict whether the customer will leave the bank.")

# User inputs
geography = st.selectbox(
    'Geography',
    label_encoder_geo.categories_[0]
)

gender = st.selectbox(
    'Gender',
    label_encoder_gender.classes_
)

age = st.slider('Age', 18, 100, 40)

credit_score = st.number_input(
    'Credit Score',
    min_value=300,
    max_value=850,
    value=650
)

balance = st.number_input(
    'Balance',
    min_value=0.0,
    value=60000.0
)

estimated_salary = st.number_input(
    'Estimated Salary',
    min_value=0.0,
    value=50000.0
)

tenure = st.slider('Tenure', 0, 10, 5)

num_of_products = st.slider('Number of Products', 1, 4, 2)

has_cr_card = st.selectbox('Has Credit Card', [0, 1])

is_active_member = st.selectbox('Is Active Member', [0, 1])

# Prediction button
if st.button("Predict Churn"):

    # Prepare input data
    input_data = pd.DataFrame({
        'CreditScore': [credit_score],
        'Gender': [label_encoder_gender.transform([gender])[0]],
        'Age': [age],
        'Tenure': [tenure],
        'Balance': [balance],
        'NumOfProducts': [num_of_products],
        'HasCrCard': [has_cr_card],
        'IsActiveMember': [is_active_member],
        'EstimatedSalary': [estimated_salary]
    })

    # One-hot encode Geography
    geo_encoded = label_encoder_geo.transform(
        pd.DataFrame({"Geography": [geography]})
    ).toarray()

    geo_encoded_df = pd.DataFrame(
        geo_encoded,
        columns=label_encoder_geo.get_feature_names_out(
            ['Geography']
        )
    )

    # Combine both DataFrames
    input_data = pd.concat(
        [input_data, geo_encoded_df], axis=1
    )

    # Maintain the original training column order
    if hasattr(scaler, 'feature_names_in_'):
        input_data = input_data[scaler.feature_names_in_]

    # Scale the input data
    input_data_scaled = scaler.transform(input_data)

    # Predict churn probability
    prediction = model.predict(input_data_scaled, verbose=0)

    prediction_proba = float(prediction[0][0])

    # Display prediction
    st.subheader("Prediction Result")

    st.metric(
        "Churn Probability",
        f"{prediction_proba * 100:.2f}%"
    )

    st.progress(prediction_proba)

    if prediction_proba > 0.5:
        st.error("The customer is likely to churn.")
    else:
        st.success("The customer is unlikely to churn.")
