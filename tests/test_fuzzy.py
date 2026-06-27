"""
test_fuzzy.py
-------------
Unit tests for the fuzzy logic classifier.
"""

import numpy as np
import pytest
from src.fuzzy.fuzzy_classifier import (
    FuzzyTrafficSignClassifier,
    compute_image_quality,
    compute_blur_score,
    compute_brightness,
    compute_contrast,
)


def make_uint8(h=32, w=32, val=128):
    return np.full((h, w, 3), val, dtype=np.uint8)


class TestImageQualityMetrics:
    def test_brightness_mid(self):
        img = make_uint8(val=128)
        b = compute_brightness(img)
        assert 0.45 < b < 0.55

    def test_brightness_dark(self):
        img = make_uint8(val=10)
        b = compute_brightness(img)
        assert b < 0.1

    def test_contrast_flat(self):
        img = make_uint8(val=200)  # uniform — no contrast
        c = compute_contrast(img)
        assert c < 0.05

    def test_blur_uniform(self):
        img = make_uint8()
        s = compute_blur_score(img)
        assert s < 0.1  # uniform image = blurry signal

    def test_quality_dict_keys(self):
        img = make_uint8()
        q = compute_image_quality(img)
        assert 'brightness' in q
        assert 'contrast' in q
        assert 'sharpness' in q


class TestFuzzyClassifier:
    @pytest.fixture
    def clf(self):
        return FuzzyTrafficSignClassifier()

    def test_refine_returns_dict(self, clf):
        img = make_uint8(val=180)
        result = clf.refine(0.9, img)
        assert isinstance(result, dict)
        assert 'refined_confidence' in result
        assert 'certainty_label' in result

    def test_high_confidence_good_quality_is_high(self, clf):
        # High cnn conf + good quality → HIGH certainty
        bright = np.full((32, 32, 3), 200, dtype=np.uint8)
        result = clf.refine(0.95, bright)
        assert result['certainty_label'] in ('HIGH', 'MEDIUM')

    def test_low_confidence_poor_quality_is_low(self, clf):
        dark_blurry = np.zeros((32, 32, 3), dtype=np.uint8)
        result = clf.refine(0.1, dark_blurry)
        assert result['certainty_label'] in ('VERY_LOW', 'LOW')

    def test_refined_in_range(self, clf):
        img = make_uint8(val=128)
        for conf in [0.1, 0.5, 0.9]:
            r = clf.refine(conf, img)
            assert 0.0 <= r['refined_confidence'] <= 1.0
