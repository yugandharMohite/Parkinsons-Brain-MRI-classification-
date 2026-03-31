"""
app.py
------
Flask inference service for Parkinson's Disease Detection.

Endpoints:
  GET  /          → Upload UI (index.html)
  POST /predict   → JSON prediction from uploaded brain scan image
  GET  /health    → Health check
"""

import os
import sys
import io
import json
import base64
import numpy as np
import cv2
from flask import Flask, request, jsonify, render_template, send_from_directory
from flask_cors import CORS
from PIL import Image
import tensorflow as tf

# ─────────────────────────────────────────────
# Config
# ─────────────────────────────────────────────
BASE_DIR    = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
MODEL_PATH  = os.environ.get('MODEL_PATH', os.path.join(BASE_DIR, 'outputs', 'parkinsons_model.h5'))
IMAGE_SIZE  = (128, 128)
UPLOAD_DIR  = os.path.join(BASE_DIR, 'uploads')
os.makedirs(UPLOAD_DIR, exist_ok=True)

app = Flask(__name__, template_folder='templates')
CORS(app)

# ─────────────────────────────────────────────
# Load Model (once at startup)
# ─────────────────────────────────────────────
model = None

def load_model():
    global model
    if model is None:
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(
                f"Model not found at {MODEL_PATH}. Train the model first with: python src/train.py"
            )
        print(f"Loading model from: {MODEL_PATH}")
        model = tf.keras.models.load_model(MODEL_PATH)
        print("Model loaded successfully.")
    return model


# ─────────────────────────────────────────────
# Preprocessing
# ─────────────────────────────────────────────
def preprocess_image(image_bytes: bytes) -> np.ndarray:
    """
    Converts raw image bytes to a preprocessed numpy array
    ready for model inference.
    """
    from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

    img = Image.open(io.BytesIO(image_bytes)).convert('RGB')
    img = img.resize(IMAGE_SIZE, Image.LANCZOS)
    arr = np.array(img, dtype=np.float32)
    arr = preprocess_input(arr)
    return np.expand_dims(arr, axis=0)


def image_to_base64(image_bytes: bytes) -> str:
    """Returns a base64-encoded JPEG thumbnail for the response."""
    img = Image.open(io.BytesIO(image_bytes)).convert('RGB')
    img.thumbnail((200, 200))
    buf = io.BytesIO()
    img.save(buf, format='JPEG')
    return base64.b64encode(buf.getvalue()).decode('utf-8')


# ─────────────────────────────────────────────
# Routes
# ─────────────────────────────────────────────
@app.route('/', methods=['GET'])
def index():
    return render_template('index.html')


@app.route('/health', methods=['GET'])
def health():
    """Health check endpoint."""
    model_loaded = model is not None
    return jsonify({
        'status': 'ok',
        'model_loaded': model_loaded,
        'model_path': MODEL_PATH
    }), 200


@app.route('/predict', methods=['POST'])
def predict():
    """
    Predict Parkinson's disease from an uploaded brain scan image.

    Request:
        multipart/form-data with key 'file' containing the image.

    Response (200):
        {
            "label": "Parkinson's" | "Healthy",
            "confidence": float (0.0–1.0),
            "probability_parkinsons": float,
            "probability_healthy": float,
            "thumbnail": "<base64 JPEG>"
        }
    """
    if 'file' not in request.files:
        return jsonify({'error': 'No file part in request. Use key "file".'}), 400

    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No file selected.'}), 400

    allowed = {'.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff'}
    ext = os.path.splitext(file.filename)[1].lower()
    if ext not in allowed:
        return jsonify({'error': f'Unsupported file type: {ext}'}), 400

    image_bytes = file.read()

    try:
        m = load_model()
        arr = preprocess_image(image_bytes)
        prob_pd = float(m.predict(arr, verbose=0)[0][0])
        prob_healthy = 1.0 - prob_pd
        label = "Parkinson's" if prob_pd >= 0.5 else "Healthy"
        confidence = prob_pd if prob_pd >= 0.5 else prob_healthy
        thumbnail = image_to_base64(image_bytes)

        return jsonify({
            'label': label,
            'confidence': round(confidence, 4),
            'probability_parkinsons': round(prob_pd, 4),
            'probability_healthy': round(prob_healthy, 4),
            'thumbnail': thumbnail
        }), 200

    except FileNotFoundError as e:
        return jsonify({'error': str(e)}), 503

    except Exception as e:
        return jsonify({'error': f'Inference failed: {str(e)}'}), 500


# ─────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────
if __name__ == '__main__':
    # Pre-load model at startup
    try:
        load_model()
    except FileNotFoundError as e:
        print(f"WARNING: {e}")
        print("The /predict endpoint will return 503 until the model is trained.")

    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port, debug=False)
