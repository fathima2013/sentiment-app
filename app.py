from flask import Flask, request, jsonify, render_template
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
import pickle
import numpy as np
import re
import os

app = Flask(__name__)

# Load model
model = load_model("sentiment_lstm.h5")

# Load IMDB word index
with open("word_index.pkl", "rb") as f:
    word_index = pickle.load(f)

# Constants
max_len = 200


# ✅ Text preprocessing + encoding
def encode_review(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z ]', '', text)  # remove special chars

    words = text.split()
    encoded = []

    for word in words:
        if word in word_index:
            encoded.append(word_index[word] + 3)
        else:
            encoded.append(2)  # unknown word

    # Avoid empty input
    if len(encoded) == 0:
        encoded = [2]

    return encoded


# ✅ Home route (HTML UI)
@app.route('/')
def home():
    return render_template("index.html")


# ✅ Prediction API
@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()

        # Validate input
        if not data or 'text' not in data:
            return jsonify({"error": "No input text provided"}), 400

        text = data['text']
        print("TEXT RECEIVED:", text)

        # Encode + Pad
        encoded = encode_review(text)
        padded = pad_sequences([encoded], maxlen=max_len)

        print("PADDED SHAPE:", padded.shape)

        # Predict
        pred = model.predict(padded)
        pred_value = float(pred[0][0])

        print("PREDICTION VALUE:", pred_value)

        # Sentiment + confidence
        if pred_value > 0.5:
            sentiment = "Positive 😊"
            confidence = round(pred_value * 100, 2)
        else:
            sentiment = "Negative 😞"
            confidence = round((1 - pred_value) * 100, 2)

        return jsonify({
            "sentiment": sentiment,
            "confidence": confidence
        })

    except Exception as e:
        print("ERROR OCCURRED:", e)
        return jsonify({"error": str(e)}), 500


# ✅ Run app (Render + local)
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 10000))
    app.run(host="0.0.0.0", port=port)