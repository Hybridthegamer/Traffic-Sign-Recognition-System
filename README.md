# Smart Traffic Sign Recognition System

> A CNN + Fuzzy Logic system for automatic detection and classification of road traffic signs — Final Year Project, Computer Science (Gilbert Daniel James).

![Python](https://img.shields.io/badge/Python-3.9%2B-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.13%2B-orange)
![OpenCV](https://img.shields.io/badge/OpenCV-4.8%2B-green)
![License](https://img.shields.io/badge/License-MIT-yellow)

---

## 📖 Table of Contents
- [Overview](#overview)
- [Why This Tech Stack?](#why-this-tech-stack)
- [System Requirements](#system-requirements)
- [Project Structure](#project-structure)
- [Setup & Installation](#setup--installation)
- [Usage](#usage)
- [Dashboard](#dashboard)
- [System Architecture](#system-architecture)
- [Evaluation](#evaluation)

---

## Overview

This system implements a **Smart Traffic Sign Recognition System (STSR)** that automatically detects, classifies, and interprets road traffic signs using:

- 🧠 **Convolutional Neural Networks (CNN)** — deep feature extraction and 43-class sign classification
- 🔬 **Fuzzy Logic** — handles uncertainty from occluded, worn, or poorly-lit signs (Mamdani inference)
- 👁️ **OpenCV** — real-time video capture, preprocessing, and region-of-interest detection
- 🌐 **Flask Dashboard** — web-based interface for upload, live webcam, metrics, and prediction history

Trained on the **GTSRB (German Traffic Sign Recognition Benchmark)** dataset — 43 classes, 50,000+ samples.

---

## Why This Tech Stack?

### Python
**Justification (Chapter 3, Section 3.4):** The methodology specifies Python as the implementation language. Python provides the richest ecosystem for machine learning, computer vision, and scientific computing. It enables rapid prototyping with TensorFlow/Keras, OpenCV, and scikit-fuzzy — all critical components of this system — without the overhead of lower-level languages.

### TensorFlow / Keras (CNN)
**Justification (Chapter 3, Section 3.1 & 3.3):** The system explicitly requires a Convolutional Neural Network for automatic feature extraction (edges, shapes, colours) and classification into 43 sign categories. TensorFlow/Keras was chosen because:
- Provides high-level CNN building blocks (Conv2D, BatchNorm, MaxPool) matching the architecture specified in Chapter 3
- Supports GPU-accelerated training for the large GTSRB dataset (~50,000 images)
- Includes built-in data augmentation (rotation, brightness, zoom) as required by the preprocessing pipeline in Section 3.1
- `ModelCheckpoint`, `EarlyStopping`, and `ReduceLROnPlateau` callbacks enable robust training with automatic best-model saving
- **Alternatives considered:** PyTorch — equally capable but Keras's sequential API maps more cleanly onto the layer-by-layer architecture described in the project specification; Scikit-learn — insufficient for deep CNN architectures

### OpenCV
**Justification (Chapter 3, Section 3.1):** The project specification explicitly states: *"For real-time recognition, image processing techniques using tools like OpenCV are applied to detect traffic signs from live video input before classification."* OpenCV provides:
- `VideoCapture` for webcam/video frame extraction
- HSV colour-space masking for red/blue sign region detection (ROI extraction)
- Morphological operations (close/open) for noise removal in sign detection
- `imencode`/`resize` for image preprocessing pipeline
- **Alternatives considered:** PIL/Pillow — lacks real-time video processing; SimpleCV — unmaintained

### scikit-fuzzy (Fuzzy Logic)
**Justification (Chapter 1 Background & Chapter 3):** The project specification states: *"Fuzzy logic combined with traditional machine learning algorithms was applied as the core mechanism... Fuzzy logic allowed the system to handle uncertainties and ambiguities in real-world traffic environments, such as partially obscured or worn-out signs."* scikit-fuzzy provides:
- Mamdani-style fuzzy inference system with trapezoidal/triangular membership functions
- `ControlSystem` and `ControlSystemSimulation` for rule-based inference
- The fuzzy system takes CNN softmax confidence + computed image quality score → returns refined confidence with linguistic certainty labels (HIGH/MEDIUM/LOW/VERY_LOW)
- **Alternatives considered:** simpful — minimal, lacks the Mamdani control system API needed; custom implementation — introduces unnecessary complexity

### Flask (Dashboard)
**Justification (Chapter 3, Section 3.5 Decision Support Layer):** The system requires a decision support interface presenting predictions to users. Flask provides:
- Lightweight WSGI server for the web dashboard with zero frontend build step
- MJPEG streaming endpoint for live webcam feed
- REST API endpoints (`/predict`, `/metrics`, `/history`) consumed by the frontend
- **Alternatives considered:** Django — excessive for a single-purpose dashboard; FastAPI — comparable but less mature template support; Streamlit — insufficient control over custom UI layouts

### GTSRB Dataset
**Justification (Chapter 3, Section 3.1):** Explicitly specified in the project: *"a dataset of traffic sign images is collected from sources such as the German Traffic Sign Recognition benchmark (GTSRB) or Kaggle."* GTSRB is the standard benchmark for traffic sign recognition research with 43 classes covering all major sign categories (speed limits, warnings, mandatory, prohibition).

---

## System Requirements

### Development / Training Machine
| Requirement | Minimum | Recommended |
|---|---|---|
| OS | Windows 10+, Ubuntu 20.04+, macOS 12+ | Ubuntu 22.04 |
| Python | 3.9+ | 3.11+ |
| RAM | 8 GB | 16 GB |
| GPU | — (CPU training possible) | NVIDIA GPU with CUDA 11.8+ |
| Disk Space | 5 GB (dataset + model) | 10 GB |

### Runtime (Inference Only)
| Requirement | Minimum |
|---|---|
| Python | 3.9+ |
| RAM | 4 GB |
| Camera | Webcam/USB camera (for live recognition) |
| Browser | Chrome 80+, Firefox 79+, Edge 80+ (for dashboard) |

---

## Project Structure

```
Traffic-Sign-Recognition-System/
├── train.py                        # Main training script
├── predict.py                      # Inference CLI (image / video / webcam)
├── requirements.txt
├── README.md
│
├── src/
│   ├── model/
│   │   ├── cnn_model.py            # CNN architecture (build, compile, train, predict)
│   │   └── evaluate.py             # Accuracy, confusion matrix, training plots
│   ├── fuzzy/
│   │   └── fuzzy_classifier.py     # Mamdani fuzzy system + TrafficSignRecognizer pipeline
│   ├── utils/
│   │   ├── data_loader.py          # GTSRB loading, preprocessing, augmentation
│   │   └── realtime_recognition.py # OpenCV real-time sign detection + overlay
│   └── dashboard/
│       ├── app.py                  # Flask web application
│       └── templates/
│           └── index.html          # Dashboard UI
│
├── data/
│   └── raw/                        # Place GTSRB dataset here
│       ├── Train/
│       │   ├── 0/ *.ppm
│       │   ├── 1/ *.ppm
│       │   └── ...
│       ├── Test/ *.ppm
│       └── Test.csv
│
├── models/                         # Saved trained models (auto-created)
├── results/                        # Training plots, metrics JSON (auto-created)
│   ├── training_history.png
│   ├── confusion_matrix.png
│   ├── sample_predictions.png
│   └── metrics.json
│
└── tests/
    ├── test_preprocessing.py
    ├── test_fuzzy.py
    └── test_cnn_model.py
```

---

## Setup & Installation

### 1. Clone the Repository

```bash
git clone https://github.com/Hybridthegamer/Traffic-Sign-Recognition-System.git
cd Traffic-Sign-Recognition-System
```

### 2. Create a Virtual Environment

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Download the GTSRB Dataset

Download from one of:
- **Official**: https://benchmark.ini.rub.de/gtsrb_dataset.html
- **Kaggle**: https://www.kaggle.com/datasets/meowmeowmeowmeowmeow/gtsrb-german-traffic-sign

Extract and place in `data/raw/` so the structure matches:
```
data/raw/
├── Train/
│   ├── 0/    ← class 0 images (.ppm)
│   ├── 1/
│   └── ...42/
├── Test/     ← test images (.ppm)
└── Test.csv  ← test labels
```

---

## Usage

### Training the CNN

```bash
# Default settings (50 epochs, batch=64, augmentation on)
python train.py --data_dir data/raw

# Custom settings
python train.py \
  --data_dir  data/raw \
  --model_path models/best_model.h5 \
  --epochs    100 \
  --batch_size 32 \
  --lr        0.001

# Without data augmentation
python train.py --data_dir data/raw --no_augment
```

Training outputs:
- `models/best_model.h5` — best validation accuracy checkpoint
- `results/training_history.png` — accuracy and loss curves
- `results/confusion_matrix.png` — normalised confusion matrix
- `results/sample_predictions.png` — sample test predictions
- `results/metrics.json` — test accuracy, top-5 accuracy, loss

### Single Image Inference

```bash
python predict.py --input path/to/sign.jpg --model models/best_model.h5
```

### Video File

```bash
python predict.py --input path/to/video.mp4 --model models/best_model.h5 --video
```

### Live Webcam

```bash
python predict.py --webcam --model models/best_model.h5
```

### Run Tests

```bash
pip install pytest
pytest tests/ -v
```

---

## Dashboard

Start the Flask web dashboard:

```bash
cd src/dashboard
python app.py
```

Open **http://localhost:5000** in your browser.

Features:
| Tab | Functionality |
|-----|--------------|
| 🖼 Image Upload | Upload any traffic sign image → CNN + Fuzzy classification result with annotated output |
| 📷 Live Webcam | MJPEG stream with real-time overlay (certainty label, confidence bars, top-3 predictions) |
| 📋 History | Log of recent predictions with timestamp, confidence, and certainty scores |
| 📊 Metrics | Live model accuracy, top-5 accuracy, and loss from `results/metrics.json` |

---

## System Architecture

```
Input Image / Video Frame
         │
         ▼
   ┌─────────────┐
   │  OpenCV     │  ← resize, normalize, HSV colour masking (ROI detection)
   │ Preprocessing│
   └─────────────┘
         │
         ▼
   ┌─────────────┐
   │  CNN Model  │  ← Conv → BN → ReLU → Pool (×3 blocks) → Dense → Softmax
   │  (Keras)    │    43-class probability distribution
   └─────────────┘
         │ cnn_confidence + image
         ▼
   ┌─────────────┐
   │ Fuzzy Logic │  ← Mamdani inference
   │ Classifier  │    inputs:  CNN confidence, image quality
   │ (scikit-    │    output:  refined_confidence, certainty_label
   │  fuzzy)     │    labels:  HIGH / MEDIUM / LOW / VERY_LOW
   └─────────────┘
         │
         ▼
   ┌─────────────┐
   │  Flask      │  ← REST API + MJPEG stream
   │ Dashboard   │    Decision support layer
   └─────────────┘
```

---

## Evaluation

The system is evaluated using (Chapter 3, Section 3.1):

| Metric | Description |
|--------|-------------|
| **Accuracy** | Primary metric — % correctly classified signs on test set |
| **Top-5 Accuracy** | Whether true class is in top-5 predicted classes |
| **Confusion Matrix** | Normalised per-class classification heatmap |
| **Classification Report** | Per-class precision, recall, F1-score for all 43 classes |
| **Fuzzy Certainty** | HIGH / MEDIUM / LOW / VERY_LOW label from fuzzy inference |

---

## License

MIT © 2024
