
# This app.py code is to be pasted in GitHub
# Not to run in Google Colab

import streamlit as st
import pandas as pd
import joblib

# Load the saved ML model
model = joblib.load('Placement_Eligibility_Prediction.pkl')

# Application title
st.title("Placement Eligibility Prediction")

st.write("Enter candidate details below:")

# Get inputs from the user
aptitude_score = st.number_input(
    "Aptitude Score",
    min_value=0,
    max_value=100,
    value=50
)

communication_score = st.number_input(
    "Communication Score",
    min_value=0,
    max_value=100,
    value=50
)

# Prediction button
if st.button("Predict Eligibility"):

    input_data = pd.DataFrame({
        'Aptitude_Score': [aptitude_score],
        'Communication_Score': [communication_score]
    })

    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0]

    if prediction == 1:
        st.success("Prediction: SHORTLISTED")
    else:
        st.error("Prediction: NOT SHORTLISTED")

    st.write(
        "Estimated probability of being shortlisted:",
        f"{probability[1] * 100:.2f}%"
    )
