
import streamlit as st
import pandas as pd
import pickle
import os

# Page Configuration
st.set_page_config(
    page_title="Placement Predictor AI",
    page_icon="🎓",
    layout="wide"
)

# Load Dataset
@st.cache_data
def load_data():
    return pd.read_csv("placement.csv")

df = load_data()

# Load Trained ML Model
@st.cache_resource
def load_model():
    with open("model.pkl", "rb") as file:
        model = pickle.load(file)
    return model

model = load_model()

# Website UI
st.title("🎓 Placement Predictor")


# Dashboard
col1, col2 = st.columns(2)

with col1:
    cgpa = st.number_input(
        "📚 Enter CGPA",
        min_value=0.0,
        max_value=10.0,
        value=7.0,
        step=0.1
    )

with col2:
    iq = st.number_input(
        "🧠 Enter IQ Score",
        min_value=0,
        max_value=200,
        value=100
    )

st.divider()

# Prediction
if st.button("🚀 Predict Placement", use_container_width=True):

    input_data = pd.DataFrame({
        "cgpa": [cgpa],
        "iq": [iq]
    })

    if cgpa < 7.0:

        prediction = 0
        probability = 0.0

    else:

        prediction = model.predict(input_data)[0]
        probability = model.predict_proba(input_data)[0][1]

    st.subheader("Prediction Result")

    if prediction == 1:
        st.success("🎉 Placement ho jaayega!")
    else:
        st.error("❌ Placement nahi hoga.")

    st.metric(
        "Placement Probability",
        f"{probability * 100:.2f}%"
    )

    st.progress(float(probability))