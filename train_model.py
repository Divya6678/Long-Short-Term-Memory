# ==========================
# Import Libraries
# ==========================

import tensorflow as tf
import pickle

from tensorflow.keras.datasets import imdb
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Embedding,
    LSTM,
    Dense,
    Dropout
)
from tensorflow.keras.preprocessing.sequence import pad_sequences


# ==========================
# Constants
# ==========================

VOCAB_SIZE = 10000
MAX_LENGTH = 200
EMBEDDING_DIM = 64


# ==========================
# Load IMDB Dataset
# ==========================

print("Loading IMDB dataset...")

(X_train, y_train), (X_test, y_test) = imdb.load_data(
    num_words=VOCAB_SIZE
)


# ==========================
# Padding Sequences
# ==========================

print("Padding sequences...")

X_train = pad_sequences(
    X_train,
    maxlen=MAX_LENGTH
)

X_test = pad_sequences(
    X_test,
    maxlen=MAX_LENGTH
)


# ==========================
# Build LSTM Model
# ==========================

print("Building LSTM model...")

model = Sequential([
    
    Embedding(
        input_dim=VOCAB_SIZE,
        output_dim=EMBEDDING_DIM
    ),

    LSTM(
        64
    ),

    Dropout(
        0.5
    ),

    Dense(
        32,
        activation="relu"
    ),

    Dense(
        1,
        activation="sigmoid"
    )
])


# ==========================
# Compile Model
# ==========================

model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)


model.summary()


# ==========================
# Train Model
# ==========================

print("Training LSTM model...")


history = model.fit(
    X_train,
    y_train,
    epochs=5,
    batch_size=128,
    validation_split=0.2
)


# ==========================
# Evaluate Model
# ==========================

loss, accuracy = model.evaluate(
    X_test,
    y_test
)


print(
    f"Test Accuracy: {accuracy:.4f}"
)


# ==========================
# Save LSTM Model
# ==========================

model.save(
    "lstm_model.keras"
)


# ==========================
# Save Word Dictionary
# ==========================

word_index = imdb.get_word_index()

with open(
    "word_index.pkl",
    "wb"
) as file:

    pickle.dump(
        word_index,
        file
    )


# ==========================
# Save Training History
# ==========================

with open(
    "history.pkl",
    "wb"
) as file:

    pickle.dump(
        history.history,
        file
    )


# ==========================
# Save Model Metrics
# ==========================

metrics = {
    "accuracy": accuracy,
    "loss": loss
}


with open(
    "metrics.pkl",
    "wb"
) as file:

    pickle.dump(
        metrics,
        file
    )


print(
    "LSTM model training completed successfully!"
)