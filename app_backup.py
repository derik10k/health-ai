import streamlit as st
import pandas as pd
import numpy as np
from dotenv import load_dotenv
import os

# Load .env file
load_dotenv()

# Get HuggingFace token
HUGGINGFACE_TOKEN = os.getenv("HUGGINGFACE_TOKEN")

# Page config
st.set_page_config(page_title="🚑 Health AI Dashboard", layout="wide")

# Sidebar for navigation
st.sidebar.title("Navigation")
page = st.sidebar.radio("Go to", ["🏠 Home", "📊 Analytics"])

# Home Page
if page == "🏠 Home":
    st.title("🚑 Health AI Dashboard")
    st.write("Welcome! Your environment is ready and Streamlit is running smoothly.")
    
    # Show HuggingFace token status
    if HUGGINGFACE_TOKEN:
        st.success(f"✅ HuggingFace Token Loaded: {HUGGINGFACE_TOKEN[:6]}...")
    else:
        st.error("❌ HuggingFace Token not found. Please check your .env file.")

# Analytics Page
elif page == "📊 Analytics":
    st.title("📊 Health Data Analytics")
    data = pd.DataFrame(
        np.random.randn(10, 2),
        columns=["Heart Rate", "Blood Pressure"]
    )
    st.line_chart(data)