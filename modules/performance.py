# ==========================
# Import Libraries
# ==========================

import streamlit as st
import pandas as pd
import plotly.express as px

from utils import (
    load_history,
    load_metrics
)


# ==========================
# Performance Page Function
# ==========================

def show_performance():

    st.title(
        "📊 LSTM Model Performance"
    )


    st.markdown(
        """
        Analyze the training results and 
        evaluation performance of the LSTM 
        sentiment analysis model.
        """
    )


    # ======================
    # Load Saved Data
    # ======================

    history = load_history()
    metrics = load_metrics()


    # ======================
    # Final Metrics
    # ======================

    st.subheader(
        "🎯 Final Evaluation Metrics"
    )


    col1, col2 = st.columns(2)


    with col1:

        st.metric(
            "Test Accuracy",
            f"{metrics['accuracy']*100:.2f}%"
        )


    with col2:

        st.metric(
            "Test Loss",
            f"{metrics['loss']:.4f}"
        )


    st.divider()


    # ======================
    # Accuracy Graph
    # ======================

    st.subheader(
        "📈 Training Accuracy"
    )


    accuracy_df = pd.DataFrame({
        "Epoch":
        range(
            1,
            len(history["accuracy"]) + 1
        ),

        "Training Accuracy":
        history["accuracy"]
    })


    fig1 = px.line(
        accuracy_df,
        x="Epoch",
        y="Training Accuracy",
        markers=True,
        title="Accuracy Improvement Over Epochs"
    )


    st.plotly_chart(
        fig1,
        use_container_width=True
    )


    # ======================
    # Loss Graph
    # ======================

    st.subheader(
        "📉 Training Loss"
    )


    loss_df = pd.DataFrame({
        "Epoch":
        range(
            1,
            len(history["loss"]) + 1
        ),

        "Training Loss":
        history["loss"]
    })


    fig2 = px.line(
        loss_df,
        x="Epoch",
        y="Training Loss",
        markers=True,
        title="Loss Reduction Over Epochs"
    )


    st.plotly_chart(
        fig2,
        use_container_width=True
    )


    st.divider()


    # ======================
    # Model Architecture
    # ======================

    st.subheader(
        "🧠 LSTM Architecture Summary"
    )


    st.info(
        """
        Input Text Sequence
                ↓
        Embedding Layer
                ↓
        LSTM Layer (64 Units)
                ↓
        Dropout Layer (0.5)
                ↓
        Dense Layer (32 Neurons)
                ↓
        Sigmoid Output Layer
                ↓
        Positive / Negative Prediction
        """
    )


    # ======================
    # Performance Analysis
    # ======================

    st.subheader(
        "🚀 Model Analysis"
    )


    accuracy = metrics["accuracy"] * 100


    if accuracy >= 90:

        st.success(
            "Excellent performance. The model has learned strong sentiment patterns."
        )

    elif accuracy >= 80:

        st.success(
            "Good performance. The model provides reliable sentiment predictions."
        )

    else:

        st.warning(
            "The model performance can be improved with additional tuning."
        )


    st.caption(
        """
        This LSTM network understands word sequences 
        and long-term dependencies in text, making it 
        suitable for Natural Language Processing tasks.
        """
    )