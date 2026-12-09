# ✍️ Next Word Predictor

A deep learning NLP application that predicts the next word in a sentence using a pre-trained **LSTM (Long Short-Term Memory)** model trained on a dataset of **3,000+ quotes**.

## ✨ Features
- **Next-Word Prediction:** Takes an input text sequence and predicts the most probable next word using the trained LSTM model (`lstm_quote_model.h5`).
- **Top-5 Word Suggestions:** Generates the top 5 ranked next-word candidates for any given phrase so users can explore multiple continuations.
- **Trained on 3,000+ Quotes:** Learns natural phrasing and sentence flow from a curated quotes dataset.
- **Consistent Text Preprocessing:** Uses the saved tokenizer (`tokenizer.pkl`) and maximum sequence length (`max_len.pkl`) to convert text into padded sequences matching the training pipeline.

## 🛠️ Tech Stack
- **Language:** Python
- **Deep Learning & NLP:** TensorFlow / Keras (LSTM), Text Tokenization & Sequence Padding
- **Serialization:** Pickle, HDF5 (`.h5`)

## 📂 Project Structure
```text
Next_Word-Predictor/
├── app.py               # Main application with next-word & top-5 prediction logic
├── lstm_quote_model.h5  # Pre-trained LSTM model
├── tokenizer.pkl        # Saved word-to-index tokenizer
├── max_len.pkl          # Saved maximum input sequence length
├── requirements.txt     # Project dependencies
└── .gitignore           # Excludes virtual environment and cache files
```

## 👤 Author
**Shashank Kumar** — [GitHub](https://github.com/Shashank-B18)
