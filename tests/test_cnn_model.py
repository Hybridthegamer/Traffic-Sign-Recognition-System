"""
test_cnn_model.py
-----------------
Unit tests for CNN model construction and forward pass.
"""

import numpy as np
import pytest
import tensorflow as tf
from src.model.cnn_model import build_cnn_model, compile_model, predict_single
from src.utils.data_loader import NUM_CLASSES, IMG_SIZE


class TestCNNModel:
    @pytest.fixture(scope='class')
    def model(self):
        m = build_cnn_model()
        return compile_model(m)

    def test_output_shape(self, model):
        dummy = np.zeros((1, IMG_SIZE, IMG_SIZE, 3), dtype=np.float32)
        out = model.predict(dummy, verbose=0)
        assert out.shape == (1, NUM_CLASSES)

    def test_output_sums_to_one(self, model):
        dummy = np.random.rand(4, IMG_SIZE, IMG_SIZE, 3).astype(np.float32)
        out = model.predict(dummy, verbose=0)
        np.testing.assert_array_almost_equal(out.sum(axis=1), np.ones(4), decimal=5)

    def test_predict_single(self, model):
        img = np.random.rand(IMG_SIZE, IMG_SIZE, 3).astype(np.float32)
        class_id, conf, probs = predict_single(model, img)
        assert 0 <= class_id < NUM_CLASSES
        assert 0.0 <= conf <= 1.0
        assert probs.shape == (NUM_CLASSES,)

    def test_model_has_layers(self, model):
        layer_names = [l.name for l in model.layers]
        assert 'conv1_1' in layer_names
        assert 'predictions' in layer_names

    def test_trainable_params(self, model):
        params = model.count_params()
        assert params > 100_000  # Should be a meaningful-sized model
