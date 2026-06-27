"""
app.py
------
Flask web dashboard for the Smart Traffic Sign Recognition System.
Provides:
  - Upload image → CNN + Fuzzy classification result
  - Real-time webcam feed via MJPEG streaming
  - Model metrics overview
  - Prediction history log

Implements Chapter 3, Section 3.5.1 Decision Support Layer:
  "Presented predictions to users with route suggestions and travel time
   estimates, aiding traffic management."
"""

import os
import io
import json
import time
import base64
import threading
from pathlib import Path

import cv2
import numpy as np
from flask import (
    Flask, render_template, request, jsonify,
    Response, send_from_directory,
)
from werkzeug.utils import secure_filename

# ── App setup ─────────────────────────────────────────────────────────────────
BASE_DIR   = Path(__file__).parent
UPLOAD_DIR = BASE_DIR / 'uploads'
MODEL_PATH = BASE_DIR.parent / 'models' / 'best_model.h5'
METRICS_PATH = BASE_DIR.parent / 'results' / 'metrics.json'
ALLOWED_EXT = {'png', 'jpg', 'jpeg', 'ppm', 'bmp'}

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16 MB max upload

# ── Load model lazily ─────────────────────────────────────────────────────────
_recognizer = None
_recognizer_lock = threading.Lock()


def get_recognizer():
    global _recognizer
    with _recognizer_lock:
        if _recognizer is None:
            if not MODEL_PATH.exists():
                return None
            from src.model.cnn_model import load_trained_model
            from src.fuzzy.fuzzy_classifier import (
                FuzzyTrafficSignClassifier, TrafficSignRecognizer,
            )
            model = load_trained_model(str(MODEL_PATH))
            fuzzy = FuzzyTrafficSignClassifier()
            _recognizer = TrafficSignRecognizer(model, fuzzy)
        return _recognizer


def allowed_file(filename: str) -> bool:
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXT


# ── Prediction log (in-memory, last 50) ──────────────────────────────────────
_prediction_log = []
_log_lock = threading.Lock()
MAX_LOG = 50


def log_prediction(result: dict, filename: str = ''):
    entry = {
        'timestamp':          time.strftime('%Y-%m-%d %H:%M:%S'),
        'filename':           filename,
        'class_name':         result.get('class_name', ''),
        'cnn_confidence':     round(result.get('cnn_confidence', 0) * 100, 1),
        'refined_confidence': round(result.get('refined_confidence', 0) * 100, 1),
        'certainty_label':    result.get('certainty_label', ''),
        'image_quality':      round(result.get('image_quality', 0) * 100, 1),
    }
    with _log_lock:
        _prediction_log.insert(0, entry)
        if len(_prediction_log) > MAX_LOG:
            _prediction_log.pop()


# ── Routes ─────────────────────────────────────────────────────────────────────

@app.route('/')
def index():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    """Upload an image and get classification result."""
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400

    file = request.files['file']
    if file.filename == '' or not allowed_file(file.filename):
        return jsonify({'error': 'Invalid file type. Use PNG, JPG, PPM or BMP'}), 400

    recognizer = get_recognizer()
    if recognizer is None:
        return jsonify({'error': 'Model not loaded. Run train.py first.'}), 503

    filename = secure_filename(file.filename)
    save_path = UPLOAD_DIR / filename
    file.save(save_path)

    # Preprocess
    from src.utils.data_loader import load_single_image
    original_bgr = cv2.imread(str(save_path))
    preprocessed = load_single_image(str(save_path))
    result = recognizer.predict(preprocessed, original_bgr)
    log_prediction(result, filename)

    # Encode annotated image as base64 for inline display
    from src.utils.realtime_recognition import draw_prediction_overlay
    annotated = draw_prediction_overlay(original_bgr.copy(), result)
    _, buf = cv2.imencode('.jpg', annotated)
    img_b64 = base64.b64encode(buf).decode('utf-8')

    return jsonify({
        'class_id':           result['class_id'],
        'class_name':         result['class_name'],
        'cnn_confidence':     round(result['cnn_confidence'] * 100, 2),
        'refined_confidence': round(result['refined_confidence'] * 100, 2),
        'certainty_label':    result['certainty_label'],
        'image_quality':      round(result['image_quality'] * 100, 2),
        'quality_details': {
            k: round(v * 100, 1)
            for k, v in result['quality_details'].items()
        },
        'top5': result['top5_predictions'],
        'annotated_image': f"data:image/jpeg;base64,{img_b64}",
    })


@app.route('/history')
def history():
    with _log_lock:
        return jsonify(_prediction_log[:])


@app.route('/metrics')
def metrics():
    if METRICS_PATH.exists():
        with open(METRICS_PATH) as f:
            return jsonify(json.load(f))
    return jsonify({'status': 'Model not yet trained. Run train.py first.'})


# ── Webcam MJPEG stream ───────────────────────────────────────────────────────
_cam = None
_cam_lock = threading.Lock()


def get_camera():
    global _cam
    with _cam_lock:
        if _cam is None or not _cam.isOpened():
            _cam = cv2.VideoCapture(0)
    return _cam


def generate_frames():
    """MJPEG generator for /video_feed endpoint."""
    recognizer = get_recognizer()
    cam = get_camera()
    frame_count = 0
    last_result = None

    while True:
        success, frame = cam.read()
        if not success:
            break
        frame_count += 1

        if recognizer and frame_count % 5 == 0:
            from src.utils.data_loader import preprocess_image
            from src.utils.realtime_recognition import detect_sign_region
            boxes = detect_sign_region(frame)
            if boxes:
                box = max(boxes, key=lambda b: b[2] * b[3])
                x, y, bw, bh = box
                roi = frame[max(0, y-10):y+bh+10, max(0, x-10):x+bw+10]
                if roi.size > 0:
                    prep = preprocess_image(roi)
                    last_result = recognizer.predict(prep, roi)
                    last_result['_box'] = box
            else:
                prep = preprocess_image(frame)
                last_result = recognizer.predict(prep, frame)
                last_result['_box'] = None

        if last_result:
            from src.utils.realtime_recognition import draw_prediction_overlay
            frame = draw_prediction_overlay(frame, last_result, last_result.get('_box'))

        _, buf = cv2.imencode('.jpg', frame)
        yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n'
               + buf.tobytes() + b'\r\n')


@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')


@app.route('/uploads/<filename>')
def uploaded_file(filename):
    return send_from_directory(UPLOAD_DIR, filename)


if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
