# ==========================
# Import Libraries
# ==========================

import streamlit as st
import pandas as pd
import plotly.express as px


# ==========================
# Dashboard Function
# ==========================

def show_dashboard():

    # Title
    st.title(
        "🎬 LSTM Movie Sentiment Analysis System"
    )

    st.markdown(
        """
        An intelligent Deep Learning application that 
        uses Long Short-Term Memory (LSTM) networks 
        to understand movie reviews and classify them 
        as Positive or Negative.
        """
    )


    # ======================
    # Metrics
    # ======================

    st.subheader(
        "📊 Dataset Overview"
    )


    col1, col2, col3 = st.columns(3)


    col1.metric(
        "Total Reviews",
        "50,000"
    )


    col2.metric(
        "Positive Reviews",
        "25,000"
    )


    col3.metric(
        "Negative Reviews",
        "25,000"
    )


    st.divider()


    # ======================
    # Sentiment Distribution
    # ======================

    st.subheader(
        "📈 Sentiment Distribution"
    )


    data = pd.DataFrame({
        "Sentiment": [
            "Positive",
            "Negative"
        ],

        "Reviews": [
            25000,
            25000
        ]
    })


    fig = px.pie(
        data,
        names="Sentiment",
        values="Reviews",
        hole=0.5,
        title="IMDB Review Sentiment Ratio"
    )


    st.plotly_chart(
        fig,
        use_container_width=True
    )


    st.divider()


    # ======================
    # LSTM Architecture
    # ======================

    st.subheader(
        "🧠 LSTM Neural Network Architecture"
    )


    st.code(
        """
Input Review Text
        |
        ↓
Text Tokenization
        |
        ↓
Embedding Layer
        |
        ↓
LSTM Layer (64 Units)
        |
        ↓
Dropout Layer
        |
        ↓
Dense Layer
        |
        ↓
Sigmoid Output
        |
        ↓
Positive / Negative
        """
    )


    st.divider()


    # ======================
    # Example Reviews
    # ======================

    st.subheader(
        "📝 Sample IMDB Reviews"
    )


    col1, col2 = st.columns(2)


    with col1:

        st.success(
            """
            ⭐ Positive Review

            "This movie was amazing.
            The acting was brilliant and the
            story was emotional and engaging."
            """
        )


    with col2:

        st.error(
            """
            ❌ Negative Review

            "The movie was boring.
            The plot was weak and the
            characters were disappointing."
            """
        )


    st.divider()


    # ======================
    # Workflow
    # ======================

    st.subheader(
        "⚙️ Prediction Workflow"
    )


    st.info(
        """
        User Review
              ↓
        Text Preprocessing
              ↓
        Word Encoding
              ↓
        Sequence Padding
              ↓
        LSTM Deep Learning Model
              ↓
        Sentiment Prediction
        """
    )


    st.success(
        """
        🚀 This system demonstrates how 
        Recurrent Neural Networks with LSTM 
        cells can understand long-term 
        dependencies in natural language.
        """
    )