# ==========================
# Import Libraries
# ==========================

import tensorflow as tf
import numpy as np
import pickle
import re

from tensorflow.keras.preprocessing.sequence import (
    pad_sequences
)


# ==========================
# Constants
# ==========================

VOCAB_SIZE = 10000
MAX_LENGTH = 200


# ==========================
# Load LSTM Model
# ==========================

MODEL = tf.keras.models.load_model(
    "lstm_model.keras"
)


# ==========================
# Load IMDB Word Dictionary
# ==========================

with open(
    "word_index.pkl",
    "rb"
) as file:

    WORD_INDEX = pickle.load(
        file
    )


# ==========================
# Text Preprocessing
# ==========================

def preprocess_text(text):

    # Lowercase
    text = text.lower()


    # Remove symbols
    text = re.sub(
        r"[^a-zA-Z\s]",
        "",
        text
    )


    # Split into words
    words = text.split()


    sequence = []


    for word in words:

        # Unknown words get index 2
        index = WORD_INDEX.get(
            word,
            2
        )


        # IMDB reserves first indices
        if index < VOCAB_SIZE:

            sequence.append(
                index + 3
            )


    # Pad review
    padded_sequence = pad_sequences(
        [sequence],
        maxlen=MAX_LENGTH
    )


    return padded_sequence


# ==========================
# Sentiment Prediction
# ==========================

def predict_sentiment(text):

    processed_text = preprocess_text(
        text
    )


    prediction = MODEL.predict(
        processed_text,
        verbose=0
    )


    probability = float(
        prediction[0][0]
    )


    if probability >= 0.5:

        sentiment = "😊 Positive Review"

        confidence = probability * 100


    else:

        sentiment = "😞 Negative Review"

        confidence = (
            1 - probability
        ) * 100


    return (
        sentiment,
        confidence,
        probability
    )


# ==========================
# Load Training History
# ==========================

def load_history():

    with open(
        "history.pkl",
        "rb"
    ) as file:

        history = pickle.load(
            file
        )


    return history


# ==========================
# Load Final Metrics
# ==========================

def load_metrics():

    with open(
        "metrics.pkl",
        "rb"
    ) as file:

        metrics = pickle.load(
            file
        )


    return metrics