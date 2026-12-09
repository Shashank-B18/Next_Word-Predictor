import streamlit as st
import numpy as np
import pickle

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

# ==================================================
# PAGE CONFIG
# ==================================================

st.set_page_config(
    page_title="AI Quote Generator",
    page_icon="✨",
    layout="wide"
)

# ==================================================
# CUSTOM CSS
# ==================================================

st.markdown("""
<style>

.main {
    background-color: #0f1117;
}

.hero {
    text-align: center;
    padding: 20px;
}

.result-box {
    background: linear-gradient(
        135deg,
        #00c853,
        #009688
    );
    padding: 20px;
    border-radius: 15px;
    color: white;
    font-size: 20px;
    font-weight: bold;
}

.suggestion {
    background: #1e293b;
    padding: 12px;
    border-radius: 12px;
    text-align: center;
    font-weight: bold;
}

.footer {
    text-align: center;
    color: gray;
    padding: 20px;
}

</style>
""", unsafe_allow_html=True)

# ==================================================
# LOAD FILES
# ==================================================

@st.cache_resource
def load_assets():

    model = load_model(
        "lstm_quote_model.h5"
    )

    with open(
        "tokenizer.pkl",
        "rb"
    ) as f:

        tokenizer = pickle.load(f)

    with open(
        "max_len.pkl",
        "rb"
    ) as f:

        max_len = pickle.load(f)

    return model, tokenizer, max_len


model, tokenizer, max_len = load_assets()

vocab_size = len(
    tokenizer.word_index
) + 1

index_to_word = {

    index: word

    for word, index in
    tokenizer.word_index.items()
}

# ==================================================
# TEMPERATURE SAMPLING
# ==================================================

def sample_with_temperature(
    predictions,
    temperature=0.8
):

    predictions = np.asarray(
        predictions
    ).astype("float64")

    predictions = (
        np.log(predictions + 1e-8)
        / temperature
    )

    exp_preds = np.exp(
        predictions
    )

    predictions = (
        exp_preds
        / np.sum(exp_preds)
    )

    probas = np.random.multinomial(
        1,
        predictions,
        1
    )

    return np.argmax(probas)

# ==================================================
# NEXT WORD
# ==================================================

def predict_next_word(
    text,
    temperature=0.8
):

    seq = tokenizer.texts_to_sequences(
        [text]
    )[0]

    seq = pad_sequences(
        [seq],
        maxlen=max_len,
        padding="pre"
    )

    pred = model.predict(
        seq,
        verbose=0
    )[0]

    predicted_index = sample_with_temperature(
        pred,
        temperature
    )

    return index_to_word.get(
        predicted_index,
        ""
    )

# ==================================================
# TOP 5 SUGGESTIONS
# ==================================================

def predict_top_words(
    text,
    top_n=5
):

    seq = tokenizer.texts_to_sequences(
        [text]
    )[0]

    seq = pad_sequences(
        [seq],
        maxlen=max_len,
        padding="pre"
    )

    pred = model.predict(
        seq,
        verbose=0
    )[0]

    top_indices = pred.argsort()[
        -top_n:
    ][::-1]

    words = []

    for idx in top_indices:

        word = index_to_word.get(
            idx
        )

        if word:
            words.append(word)

    return words

# ==================================================
# GENERATE TEXT
# ==================================================

def generate_text(
    seed_text,
    next_words,
    temperature
):

    generated = seed_text

    for _ in range(next_words):

        next_word = predict_next_word(
            generated,
            temperature
        )

        if next_word == "":
            break

        generated += (
            " " + next_word
        )

    return generated

# ==================================================
# SIDEBAR
# ==================================================

with st.sidebar:

    st.title(
        "✨ AI Quote Generator"
    )

    st.markdown("""


An NLP based Deep Learning project
that uses an LSTM Neural Network to
generate quote-style text and predict
the next probable word.

Trained on inspirational quotes
using TensorFlow and Keras.
""")

    st.markdown("---")

    st.metric(
        "Vocabulary Size",
        vocab_size
    )

    st.metric(
        "Max Length",
        max_len
    )

    st.metric(
        "Model",
        "LSTM"
    )

    st.success(
        "✅ Model Loaded"
    )

   

    st.markdown("---")

    st.markdown("""
### 🚀 Project

Built with ❤️ by **Prit**
""")

# ==================================================
# HERO SECTION
# ==================================================

st.markdown("""
<div class="hero">
<h3>
Generate quote-style text using an
LSTM Neural Network
</h3>

</div>
""",
unsafe_allow_html=True)

# ==================================================
# INPUT
# ==================================================

seed_text = st.text_input(
    "Enter starting words",
    placeholder="life is"
)

num_words = st.slider(
    "Number of words to generate",
    min_value=5,
    max_value=50,
    value=15
)

temperature = st.slider(
    "Creativity",
    min_value=0.2,
    max_value=1.5,
    value=0.8,
    step=0.1
)

# ==================================================
# SUGGESTIONS
# ==================================================

if seed_text.strip():

    st.subheader(
        "💡 Top Next Word Suggestions"
    )

    suggestions = predict_top_words(
        seed_text
    )

    cols = st.columns(
        len(suggestions)
    )

    for col, word in zip(
        cols,
        suggestions
    ):

        col.markdown(
            f"""
            <div class="suggestion">
            {word}
            </div>
            """,
            unsafe_allow_html=True
        )

# ==================================================
# GENERATE BUTTON
# ==================================================

if st.button(
    "🚀 Generate Quote"
):

    if seed_text.strip():

        result = generate_text(
            seed_text,
            num_words,
            temperature
        )

        st.subheader(
            "✨ Generated Quote"
        )

        st.markdown(
            f"""
            <div class="result-box">
            {result}
            </div>
            """,
            unsafe_allow_html=True
        )

        st.code(result)

    else:

        st.warning(
            "Please enter some text."
        )

# ==================================================
# FOOTER
# ==================================================

st.markdown("---")

st.markdown("""
<div class="footer">

<h3>🚀 AI Quote Generator</h3>

<p>
A Deep Learning based NLP application
that uses an LSTM Neural Network to
generate quote-style text and predict
the next probable word from a sequence.
</p>

<p>
Built with ❤️ by <b>Prit</b>
</p>

</div>
""",
unsafe_allow_html=True)