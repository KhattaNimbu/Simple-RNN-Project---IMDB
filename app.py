from pathlib import Path

import numpy as np
import streamlit as st
from tensorflow.keras.datasets import imdb
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.text import text_to_word_sequence


MODEL_PATH = Path(__file__).with_name("simplernn_model.h5")
MAX_FEATURES = 10_000
MAX_LENGTH = 500
START_TOKEN = 1
UNKNOWN_TOKEN = 2
INDEX_OFFSET = 3


@st.cache_resource
def get_model():
    if not MODEL_PATH.is_file():
        st.error(
            f"Model file not found: {MODEL_PATH.name}. "
            "Run the notebook's save-model cell first."
        )
        st.stop()
    return load_model(MODEL_PATH, compile=False)


@st.cache_resource
def get_word_index():
    return imdb.get_word_index()


def encode_review(review: str, word_index: dict[str, int]) -> np.ndarray:
    tokens = text_to_word_sequence(review)
    sequence = [START_TOKEN]

    for token in tokens:
        index = word_index.get(token, UNKNOWN_TOKEN - INDEX_OFFSET)
        index += INDEX_OFFSET
        sequence.append(index if index < MAX_FEATURES else UNKNOWN_TOKEN)

    return pad_sequences(
        [sequence],
        maxlen=MAX_LENGTH,
        padding="pre",
        truncating="pre",
    )


st.set_page_config(
    page_title="IMDb Sentiment Analyzer",
    page_icon="🎬",
    layout="centered",
)

st.title("🎬 IMDb Sentiment Analyzer")
st.write(
    "Enter a movie review and the SimpleRNN model will estimate whether "
    "its sentiment is positive or negative."
)

review = st.text_area(
    "Movie review",
    placeholder="For example: The acting was excellent and I loved the story...",
    height=180,
)

if st.button("Analyze sentiment", type="primary", use_container_width=True):
    if not review.strip():
        st.warning("Enter a review before analyzing.")
    else:
        model = get_model()
        encoded_review = encode_review(review, get_word_index())
        score = float(model.predict(encoded_review, verbose=0)[0][0])

        if not np.isfinite(score):
            st.error(
                "The model returned an invalid score. "
                "Check the trained model for NaN weights and retrain it if needed."
            )
        else:
            if score >= 0.5:
                st.success("Predicted sentiment: Positive")
                confidence = score
            else:
                st.error("Predicted sentiment: Negative")
                confidence = 1 - score

            st.metric("Model score (positive)", f"{score:.1%}")
            st.progress(confidence, text=f"Confidence: {confidence:.1%}")

st.caption(
    "This demo uses the IMDb word-index encoding and 500-token padding "
    "used to train the saved model. Predictions are estimates, not guarantees."
)
