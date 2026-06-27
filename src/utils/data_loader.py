"""
data_loader.py
--------------
Handles loading, preprocessing, and augmentation of GTSRB traffic sign dataset.
As specified in Chapter 3 (Section 3.1 Methodology):
  - Resize images to uniform size
  - Normalize pixel values
  - Apply data augmentation (rotation, brightness adjustment)
"""

import os
import csv
import numpy as np
import cv2
from pathlib import Path
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# ── Constants ──────────────────────────────────────────────────────────────────
IMG_SIZE = 32          # Uniform resize target (32x32 pixels)
NUM_CLASSES = 43       # GTSRB has 43 traffic sign classes
RANDOM_STATE = 42

# GTSRB class label map (43 classes)
CLASS_NAMES = {
    0: 'Speed limit (20km/h)',
    1: 'Speed limit (30km/h)',
    2: 'Speed limit (50km/h)',
    3: 'Speed limit (60km/h)',
    4: 'Speed limit (70km/h)',
    5: 'Speed limit (80km/h)',
    6: 'End of speed limit (80km/h)',
    7: 'Speed limit (100km/h)',
    8: 'Speed limit (120km/h)',
    9: 'No passing',
    10: 'No passing for vehicles over 3.5 metric tons',
    11: 'Right-of-way at the next intersection',
    12: 'Priority road',
    13: 'Yield',
    14: 'Stop',
    15: 'No vehicles',
    16: 'Vehicles over 3.5 metric tons prohibited',
    17: 'No entry',
    18: 'General caution',
    19: 'Dangerous curve to the left',
    20: 'Dangerous curve to the right',
    21: 'Double curve',
    22: 'Bumpy road',
    23: 'Slippery road',
    24: 'Road narrows on the right',
    25: 'Road work',
    26: 'Traffic signals',
    27: 'Pedestrians',
    28: 'Children crossing',
    29: 'Bicycles crossing',
    30: 'Beware of ice/snow',
    31: 'Wild animals crossing',
    32: 'End of all speed and passing limits',
    33: 'Turn right ahead',
    34: 'Turn left ahead',
    35: 'Ahead only',
    36: 'Go straight or right',
    37: 'Go straight or left',
    38: 'Keep right',
    39: 'Keep left',
    40: 'Roundabout mandatory',
    41: 'End of no passing',
    42: 'End of no passing by vehicles over 3.5 metric tons',
}


def preprocess_image(img: np.ndarray, size: int = IMG_SIZE) -> np.ndarray:
    """
    Preprocessing pipeline (Chapter 3, Section 3.1):
      1. Resize to uniform size
      2. Convert to RGB (if needed)
      3. Normalize pixel values to [0, 1]
    """
    if img is None:
        raise ValueError("Empty image passed to preprocess_image")
    img = cv2.resize(img, (size, size))
    if len(img.shape) == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    elif img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2RGB)
    else:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = img.astype(np.float32) / 255.0
    return img


def load_gtsrb_from_directory(data_dir: str) -> tuple:
    """
    Load GTSRB dataset from a directory structure:
      data_dir/
        Train/
          0/ *.ppm
          1/ *.ppm
          ...
        Test/
          *.ppm  (with Test.csv labels)

    Returns: (X_train, X_val, X_test, y_train, y_val, y_test)
    """
    data_dir = Path(data_dir)
    X, y = [], []

    train_dir = data_dir / 'Train'
    if not train_dir.exists():
        raise FileNotFoundError(f"Train directory not found at {train_dir}")

    print(f"Loading training data from {train_dir} ...")
    for class_id in range(NUM_CLASSES):
        class_dir = train_dir / str(class_id)
        if not class_dir.exists():
            continue
        for img_path in class_dir.glob('*.ppm'):
            img = cv2.imread(str(img_path))
            if img is not None:
                X.append(preprocess_image(img))
                y.append(class_id)

    X = np.array(X, dtype=np.float32)
    y = np.array(y, dtype=np.int32)

    # Split into train / validation
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    # Load test set
    test_dir = data_dir / 'Test'
    test_csv = data_dir / 'Test.csv'
    X_test, y_test = [], []

    if test_csv.exists() and test_dir.exists():
        with open(test_csv) as f:
            reader = csv.DictReader(f)
            for row in reader:
                img_path = data_dir / row['Path']
                label = int(row['ClassId'])
                img = cv2.imread(str(img_path))
                if img is not None:
                    X_test.append(preprocess_image(img))
                    y_test.append(label)

    X_test = np.array(X_test, dtype=np.float32) if X_test else np.zeros((0, IMG_SIZE, IMG_SIZE, 3))
    y_test = np.array(y_test, dtype=np.int32) if y_test else np.zeros((0,), dtype=np.int32)

    print(f"Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)} samples")
    return X_train, X_val, X_test, y_train, y_val, y_test


def get_augmentation_generator() -> ImageDataGenerator:
    """
    Data augmentation (Chapter 3, Section 3.1):
      - Rotation
      - Brightness adjustment
      - Horizontal/Vertical shift
      - Zoom
    """
    return ImageDataGenerator(
        rotation_range=15,
        width_shift_range=0.1,
        height_shift_range=0.1,
        zoom_range=0.1,
        brightness_range=[0.7, 1.3],   # brightness adjustment
        horizontal_flip=False,          # traffic signs are not symmetric
        fill_mode='nearest',
    )


def load_single_image(path: str) -> np.ndarray:
    """Load and preprocess a single image for inference."""
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    return preprocess_image(img)


def encode_labels(y: np.ndarray, num_classes: int = NUM_CLASSES) -> np.ndarray:
    """One-hot encode integer labels."""
    return to_categorical(y, num_classes=num_classes)
