from flask import Flask, request, jsonify, render_template
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
import pickle
import numpy as np
import re
import os

app = Flask(__name__)

# ================================
# 🔹 Load model (SAFE PATH)
# ================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

model_path = os.path.join(BASE_DIR, "sentiment_lstm.h5")
model = load_model(model_path)

# ================================
# 🔹 Load word index (SAFE PATH)
# ================================
word_index_path = os.path.join(BASE_DIR, "word_index.pkl")

with open(word_index_path, "rb") as f:
    word_index = pickle.load(f)

# ================================
# 🔹 Constants
# ================================
max_len = 200


# ================================
# 🔹 Text preprocessing
# ================================
def encode_review(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z ]', '', text)

    words = text.split()
    encoded = []

    for word in words:
        if word in word_index:
            encoded.append(word_index[word] + 3)
        else:
            encoded.append(2)  # unknown

    if len(encoded) == 0:
        encoded = [2]

    return encoded


# ================================
# 🔹 Home route
# ================================
@app.route('/')
def home():
    return render_template("index.html")


# ================================
# 🔹 Prediction API
# ================================
@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()

        if not data or 'text' not in data:
            return jsonify({"error": "No input text provided"}), 400

        text = data['text']

        # Encode + pad
        encoded = encode_review(text)
        padded = pad_sequences([encoded], maxlen=max_len)

        # Predict
        pred = model.predict(padded)
        pred_value = float(pred[0][0])

        # Sentiment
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
        print("ERROR:", e)
        return jsonify({"error": str(e)}), 500


# ================================
# 🔹 Run app (Render compatible)
# ================================
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 10000))
    app.run(host="0.0.0.0", port=port)