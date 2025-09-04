import streamlit as st
import pandas as pd
import numpy as np
from dotenv import load_dotenv
import os
import requests
from sklearn.linear_model import LogisticRegression
import matplotlib.pyplot as plt

# =========================
# Load environment variables
# =========================
load_dotenv()
HUGGINGFACE_TOKEN = os.getenv("HUGGINGFACE_TOKEN")

# =========================
# Streamlit Page Config
# =========================
st.set_page_config(page_title="🚑 Health AI Dashboard", layout="wide")

# =========================
# Sidebar Navigation
# =========================
st.sidebar.title("Navigation")
page = st.sidebar.radio(
    "Go to",
    ["🏠 Home", "🧑‍⚕️ AI Health Chat", "🦠 Disease Prediction", "💊 Treatment Plans", "📊 Analytics"]
)

# =========================
# Home Page
# =========================
if page == "🏠 Home":
    st.title("🚑 Health AI Dashboard")
    st.write("Welcome! Your environment is ready and Streamlit is running smoothly.")

    if HUGGINGFACE_TOKEN:
        st.success(f"✅ HuggingFace Token Loaded: {HUGGINGFACE_TOKEN[:6]}...")
    else:
        st.error("❌ HuggingFace Token not found. Please check your .env file.")

# =========================
# AI Health Chat
# =========================
elif page == "🧑‍⚕️ AI Health Chat":
    st.title("🧑‍⚕️ AI Health Chat")
    user_input = st.text_input("Enter your health question:")

    if st.button("Ask AI") and user_input:
        if HUGGINGFACE_TOKEN:
            headers = {"Authorization": f"Bearer {HUGGINGFACE_TOKEN}"}
            API_URL = "https://api-inference.huggingface.co/models/google/flan-t5-small"
            payload = {"inputs": user_input}
            response = requests.post(API_URL, headers=headers, json=payload)

            if response.status_code == 200:
                result = response.json()
                st.success(f"🤖 AI Response: {result[0]['generated_text']}")
            else:
                st.error("⚠️ Error connecting to HuggingFace API")
        else:
            st.error("❌ HuggingFace Token missing!")

# =========================
# Disease Prediction
# =========================
elif page == "🦠 Disease Prediction":
    st.title("🦠 Disease Prediction (Demo ML Model)")

    age = st.number_input("Enter your age", min_value=0, max_value=120, step=1)
    symptoms = st.text_area("Enter symptoms (comma separated)")

    if st.button("Predict"):
        # Training data (age, symptom_count)
        X_train = np.array([
            [25, 1],
            [40, 3],
            [60, 5],
            [30, 0],
            [50, 2]
        ])
        y_train = np.array([0, 1, 1, 0, 1])  # 0 = No disease, 1 = Disease

        model = LogisticRegression()
        model.fit(X_train, y_train)

        # User input
        symptom_count = len(symptoms.split(",")) if symptoms else 0
        X_test = np.array([[age, symptom_count]])
        prediction = model.predict(X_test)[0]

        if prediction == 1:
            st.error("⚠️ Prediction: High chance of disease")
        else:
            st.success("✅ Prediction: No disease detected")

# =========================
# Treatment Plans
# =========================
elif page == "💊 Treatment Plans":
    st.title("💊 Treatment Plans")

    condition = st.selectbox("Select a condition", ["Diabetes", "Hypertension", "Heart Disease"])

    if st.button("Show Plan"):
        if condition == "Diabetes":
            st.info("""
            📋 **Treatment Plan for Diabetes:**
            - Maintain a healthy diet (low sugar, high fiber)
            - Regular exercise (30 mins/day)
            - Monitor blood glucose regularly
            - Medications: Metformin (as prescribed by doctor)
            - Regular check-ups with healthcare provider
            """)

        elif condition == "Hypertension":
            st.info("""
            📋 **Treatment Plan for Hypertension:**
            - Reduce salt intake
            - Maintain healthy weight
            - Regular physical activity
            - Avoid smoking & alcohol
            - Medications: ACE inhibitors / Beta-blockers (doctor prescribed)
            """)

        elif condition == "Heart Disease":
            st.info("""
            📋 **Treatment Plan for Heart Disease:**
            - Heart-healthy diet (low fat, low cholesterol)
            - Regular exercise (consult doctor first)
            - Manage stress & sleep well
            - Medications: Statins, Aspirin, Beta-blockers (doctor prescribed)
            - In severe cases: Surgery or angioplasty may be needed
            """)

# =========================
# Analytics
# =========================
elif page == "📊 Analytics":
    st.title("📊 Health Data Analytics")

    data = pd.DataFrame(
        np.random.randn(30, 2),
        columns=["Heart Rate", "Blood Pressure"]
    )

    st.line_chart(data)

    fig, ax = plt.subplots()
    ax.hist(data["Heart Rate"], bins=10, color="skyblue", edgecolor="black")
    ax.set_title("Heart Rate Distribution")
    st.pyplot(fig)
