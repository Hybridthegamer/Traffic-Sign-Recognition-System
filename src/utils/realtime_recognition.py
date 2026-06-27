"""
realtime_recognition.py
-----------------------
Real-time traffic sign recognition from webcam / video file using OpenCV.
Implements Chapter 3 (Section 3.1):
  "For real-time recognition, image processing techniques using tools like
   OpenCV are applied to detect traffic signs from live video input before
   classification."
"""

import cv2
import numpy as np
import time
from pathlib import Path

from src.utils.data_loader import preprocess_image, CLASS_NAMES, IMG_SIZE
from src.fuzzy.fuzzy_classifier import TrafficSignRecognizer


# ── Colour palette for certainty labels ───────────────────────────────────────
CERTAINTY_COLOURS = {
    'HIGH':      (0, 200, 0),    # Green
    'MEDIUM':    (0, 165, 255),  # Orange
    'LOW':       (0, 0, 255),    # Red
    'VERY_LOW':  (128, 0, 128),  # Purple
}


def detect_sign_region(frame: np.ndarray) -> list:
    """
    Lightweight colour-based sign region detection using HSV masking.
    Detects red (prohibition/warning) and blue (mandatory) sign regions.
    Returns list of bounding boxes [(x, y, w, h), ...].

    This complements the CNN by providing candidate regions before
    full-frame classification.
    """
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    # Red mask (two ranges due to hue wrap-around)
    red1 = cv2.inRange(hsv, np.array([0, 70, 70]),   np.array([10, 255, 255]))
    red2 = cv2.inRange(hsv, np.array([160, 70, 70]), np.array([180, 255, 255]))
    red_mask = cv2.bitwise_or(red1, red2)

    # Blue mask (mandatory signs)
    blue_mask = cv2.inRange(hsv, np.array([100, 100, 50]), np.array([140, 255, 255]))

    combined = cv2.bitwise_or(red_mask, blue_mask)

    # Morphological cleanup
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    combined = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, kernel)
    combined = cv2.morphologyEx(combined, cv2.MORPH_OPEN, kernel)

    contours, _ = cv2.findContours(combined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if 800 < area < frame.shape[0] * frame.shape[1] * 0.25:
            x, y, w, h = cv2.boundingRect(cnt)
            # Aspect ratio filter (signs are roughly square)
            aspect = w / max(h, 1)
            if 0.5 < aspect < 2.0:
                boxes.append((x, y, w, h))
    return boxes


def draw_prediction_overlay(frame: np.ndarray, result: dict,
                             box: tuple = None) -> np.ndarray:
    """Draw bounding box and prediction label overlay on frame."""
    h, w = frame.shape[:2]
    colour = CERTAINTY_COLOURS.get(result.get('certainty_label', 'LOW'), (0, 200, 0))

    if box:
        x, bx_y, bw, bh = box
        cv2.rectangle(frame, (x, bx_y), (x + bw, bx_y + bh), colour, 2)

    # Semi-transparent overlay panel
    panel_h = 130
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, panel_h), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

    name = result.get('class_name', '')[:35]
    cnn_conf = result.get('cnn_confidence', 0)
    fuzzy_conf = result.get('refined_confidence', 0)
    cert = result.get('certainty_label', '')

    cv2.putText(frame, f"Sign: {name}", (10, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
    cv2.putText(frame, f"CNN Conf: {cnn_conf:.1%}  |  Fuzzy: {fuzzy_conf:.1%}",
                (10, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (220, 220, 220), 1)
    cv2.putText(frame, f"Certainty: {cert}",
                (10, 85), cv2.FONT_HERSHEY_SIMPLEX, 0.55, colour, 2)

    # Top-3 predictions
    for i, pred in enumerate(result.get('top5_predictions', [])[:3]):
        cv2.putText(frame,
                    f"  {i+1}. {pred['class_name'][:28]} ({pred['probability']:.1%})",
                    (10, 110 + i * 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (180, 180, 180), 1)

    return frame


def run_realtime_recognition(recognizer: TrafficSignRecognizer,
                              source: int | str = 0,
                              output_path: str = None,
                              max_frames: int = None,
                              display: bool = True) -> None:
    """
    Run real-time traffic sign recognition on webcam or video file.

    Parameters
    ----------
    recognizer   : TrafficSignRecognizer  CNN + Fuzzy pipeline
    source       : int or str             0 = webcam, or path to video file
    output_path  : str or None            If set, save annotated video here
    max_frames   : int or None            Limit frames (useful for CI/testing)
    display      : bool                   Show live window (requires display)
    """
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video source: {source}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    fw  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    fh  = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    writer = None
    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(output_path, fourcc, fps, (fw, fh))

    frame_count = 0
    last_result = None
    t_start = time.time()

    print(f"Starting real-time recognition (source={source}). Press 'q' to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_count += 1
        if max_frames and frame_count > max_frames:
            break

        # Process every 3rd frame to maintain real-time performance
        if frame_count % 3 == 0:
            # ── Detect candidate sign regions ─────────────────────────────────
            boxes = detect_sign_region(frame)

            if boxes:
                # Pick the largest box
                box = max(boxes, key=lambda b: b[2] * b[3])
                x, y, bw, bh = box
                # Pad the crop slightly
                pad = 10
                x1 = max(0, x - pad); y1 = max(0, y - pad)
                x2 = min(fw, x + bw + pad); y2 = min(fh, y + bh + pad)
                roi = frame[y1:y2, x1:x2]
                if roi.size > 0:
                    prep = preprocess_image(roi)
                    last_result = recognizer.predict(prep, roi)
                    last_result['_box'] = box
            else:
                # Full-frame classification fallback
                prep = preprocess_image(frame)
                last_result = recognizer.predict(prep, frame)
                last_result['_box'] = None

        if last_result:
            frame = draw_prediction_overlay(frame, last_result, last_result.get('_box'))

        # FPS counter
        elapsed = time.time() - t_start
        live_fps = frame_count / max(elapsed, 0.001)
        cv2.putText(frame, f"FPS: {live_fps:.1f}", (fw - 110, fh - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

        if writer:
            writer.write(frame)

        if display:
            cv2.imshow('Traffic Sign Recognition — Press Q to quit', frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    cap.release()
    if writer:
        writer.release()
    if display:
        cv2.destroyAllWindows()
    print(f"Processed {frame_count} frames in {time.time() - t_start:.1f}s")
