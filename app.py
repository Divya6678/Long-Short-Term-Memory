# ==========================
# Import Libraries
# ==========================

import streamlit as st

from modules.dashboard import show_dashboard
from modules.prediction import show_prediction
from modules.performance import show_performance


# ==========================
# Page Configuration
# ==========================

st.set_page_config(
    page_title="LSTM Sentiment Analyzer",
    page_icon="🎬",
    layout="wide"
)


# ==========================
# Custom Styling
# ==========================

st.markdown("""
<style>

.main-title {
    text-align: center;
    font-size: 40px;
    color: #FF4B4B;
    font-weight: bold;
}

.subtitle {
    text-align: center;
    font-size: 18px;
    color: gray;
}

.stSidebar {
    background-color: #f5f5f5;
}

</style>
""", unsafe_allow_html=True)


# ==========================
# Header
# ==========================

st.markdown(
    """
    <p class="main-title">
        🎬 LSTM Movie Sentiment Analyzer
    </p>

    <p class="subtitle">
        Deep Learning Based Natural Language Processing System
    </p>
    """,
    unsafe_allow_html=True
)

st.divider()


# ==========================
# Sidebar Navigation
# ==========================

st.sidebar.title(
    "🧠 Navigation Panel"
)


page = st.sidebar.radio(
    "Choose a Page",
    [
        "🏠 Dashboard",
        "🔍 Sentiment Prediction",
        "📊 Model Performance"
    ]
)


# ==========================
# Page Routing
# ==========================

if page == "🏠 Dashboard":

    show_dashboard()


elif page == "🔍 Sentiment Prediction":

    show_prediction()


elif page == "📊 Model Performance":

    show_performance()


# ==========================
# Footer
# ==========================

st.sidebar.markdown("---")

st.sidebar.info(
    """
    🚀 LSTM Sentiment Analyzer
    
    Built using:
    - TensorFlow / Keras
    - Streamlit
    - IMDB Dataset
    - Deep Learning
    """
)