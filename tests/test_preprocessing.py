"""
test_preprocessing.py
---------------------
Unit tests for data loading and preprocessing pipeline.
"""

import numpy as np
import pytest
import cv2
from src.utils.data_loader import (
    preprocess_image, encode_labels, NUM_CLASSES, IMG_SIZE,
)


def make_bgr_image(h=60, w=60, channels=3):
    return np.random.randint(0, 255, (h, w, channels), dtype=np.uint8)


class TestPreprocessImage:
    def test_output_shape(self):
        img = make_bgr_image(60, 80)
        out = preprocess_image(img)
        assert out.shape == (IMG_SIZE, IMG_SIZE, 3)

    def test_normalized_range(self):
        img = make_bgr_image()
        out = preprocess_image(img)
        assert out.min() >= 0.0
        assert out.max() <= 1.0

    def test_dtype_float32(self):
        img = make_bgr_image()
        out = preprocess_image(img)
        assert out.dtype == np.float32

    def test_grayscale_input(self):
        gray = np.random.randint(0, 255, (48, 48), dtype=np.uint8)
        out = preprocess_image(gray)
        assert out.shape == (IMG_SIZE, IMG_SIZE, 3)

    def test_none_raises(self):
        with pytest.raises((ValueError, Exception)):
            preprocess_image(None)


class TestEncodeLabels:
    def test_shape(self):
        y = np.array([0, 5, 42])
        enc = encode_labels(y)
        assert enc.shape == (3, NUM_CLASSES)

    def test_one_hot(self):
        y = np.array([3])
        enc = encode_labels(y)
        assert enc[0, 3] == 1.0
        assert enc[0, :3].sum() == 0.0
        assert enc[0, 4:].sum() == 0.0

    def test_sum_per_row(self):
        y = np.arange(NUM_CLASSES)
        enc = encode_labels(y)
        np.testing.assert_array_almost_equal(enc.sum(axis=1), np.ones(NUM_CLASSES))
