"""
fuzzy_classifier.py
--------------------
Fuzzy Logic component for handling uncertainty in traffic sign recognition.

Implements Chapter 1 (Background) and Chapter 3 specs:
  "Fuzzy logic combined with traditional machine learning algorithms was
   applied as the core mechanism for developing the smart traffic sign
   recognition model. Fuzzy logic allowed the system to handle uncertainties
   and ambiguities in real-world traffic environments, such as partially
   obscured or worn-out signs."

The fuzzy system refines CNN raw softmax probabilities by incorporating:
  - Confidence score (from CNN output)
  - Image quality score (brightness, contrast, blur measure)
  - Sign visibility score (based on bounding area and edge clarity)

Output: a fuzzy-refined confidence score and a classification_certainty
        label (HIGH / MEDIUM / LOW) that the dashboard displays.
"""

import numpy as np
import cv2

try:
    import skfuzzy as fuzz
    from skfuzzy import control as ctrl
    SKFUZZY_AVAILABLE = True
except ImportError:
    SKFUZZY_AVAILABLE = False

from src.utils.data_loader import CLASS_NAMES


# ── Image Quality Metrics ─────────────────────────────────────────────────────

def compute_brightness(img_bgr: np.ndarray) -> float:
    """Return mean brightness (0–1 normalised)."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY) if len(img_bgr.shape) == 3 else img_bgr
    return float(np.mean(gray)) / 255.0


def compute_contrast(img_bgr: np.ndarray) -> float:
    """Return normalised standard deviation of pixel values (0–1)."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY) if len(img_bgr.shape) == 3 else img_bgr
    return float(np.std(gray)) / 128.0  # normalise; 128 = max std for binary img


def compute_blur_score(img_bgr: np.ndarray) -> float:
    """
    Laplacian variance blur measure.
    High value = sharp; low value = blurry.
    Normalised to [0, 1] with saturation at 500.
    """
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY) if len(img_bgr.shape) == 3 else img_bgr
    lap_var = cv2.Laplacian(gray, cv2.CV_64F).var()
    return min(float(lap_var) / 500.0, 1.0)


def compute_image_quality(img: np.ndarray) -> dict:
    """
    Compute composite image quality indicators.
    img: BGR or float32 RGB image.
    Returns dict with brightness, contrast, sharpness (0–1 each).
    """
    if img.dtype != np.uint8:
        img_u8 = (img * 255).astype(np.uint8)
    else:
        img_u8 = img

    brightness = compute_brightness(img_u8)
    contrast = compute_contrast(img_u8)
    sharpness = compute_blur_score(img_u8)

    return {
        'brightness': brightness,
        'contrast': min(contrast, 1.0),
        'sharpness': sharpness,
    }


# ── Fuzzy Logic System ────────────────────────────────────────────────────────

class FuzzyTrafficSignClassifier:
    """
    Mamdani-style fuzzy inference system that refines CNN predictions.

    Inputs  : cnn_confidence (0–1), image_quality (0–1)
    Output  : refined_confidence (0–1)

    Membership functions follow triangular and trapezoidal shapes for
    linguistic variables: LOW, MEDIUM, HIGH.
    """

    def __init__(self):
        self._build_fuzzy_system()

    def _build_fuzzy_system(self):
        if not SKFUZZY_AVAILABLE:
            self.sim = None
            return

        # ── Universe of discourse ─────────────────────────────────────────────
        cnn_conf = ctrl.Antecedent(np.arange(0, 1.01, 0.01), 'cnn_confidence')
        img_qual = ctrl.Antecedent(np.arange(0, 1.01, 0.01), 'image_quality')
        refined   = ctrl.Consequent(np.arange(0, 1.01, 0.01), 'refined_confidence')

        # ── Membership functions — CNN confidence ─────────────────────────────
        cnn_conf['low']    = fuzz.trapmf(cnn_conf.universe, [0,    0,    0.30, 0.50])
        cnn_conf['medium'] = fuzz.trimf(cnn_conf.universe,  [0.30, 0.55, 0.75])
        cnn_conf['high']   = fuzz.trapmf(cnn_conf.universe, [0.65, 0.80, 1.0,  1.0])

        # ── Membership functions — Image quality ──────────────────────────────
        img_qual['poor']   = fuzz.trapmf(img_qual.universe, [0,    0,    0.25, 0.45])
        img_qual['fair']   = fuzz.trimf(img_qual.universe,  [0.30, 0.50, 0.70])
        img_qual['good']   = fuzz.trapmf(img_qual.universe, [0.55, 0.75, 1.0,  1.0])

        # ── Membership functions — Refined confidence (output) ────────────────
        refined['very_low'] = fuzz.trapmf(refined.universe, [0,    0,    0.15, 0.30])
        refined['low']      = fuzz.trimf(refined.universe,  [0.15, 0.30, 0.50])
        refined['medium']   = fuzz.trimf(refined.universe,  [0.35, 0.55, 0.75])
        refined['high']     = fuzz.trimf(refined.universe,  [0.60, 0.75, 0.90])
        refined['very_high']= fuzz.trapmf(refined.universe, [0.80, 0.90, 1.0,  1.0])

        # ── Rule base (Mamdani) ───────────────────────────────────────────────
        rules = [
            # High quality image → refined confidence tracks CNN well
            ctrl.Rule(cnn_conf['high']   & img_qual['good'],  refined['very_high']),
            ctrl.Rule(cnn_conf['high']   & img_qual['fair'],  refined['high']),
            ctrl.Rule(cnn_conf['high']   & img_qual['poor'],  refined['medium']),
            # Medium CNN confidence
            ctrl.Rule(cnn_conf['medium'] & img_qual['good'],  refined['high']),
            ctrl.Rule(cnn_conf['medium'] & img_qual['fair'],  refined['medium']),
            ctrl.Rule(cnn_conf['medium'] & img_qual['poor'],  refined['low']),
            # Low CNN confidence → penalise further if image quality is also poor
            ctrl.Rule(cnn_conf['low']    & img_qual['good'],  refined['medium']),
            ctrl.Rule(cnn_conf['low']    & img_qual['fair'],  refined['low']),
            ctrl.Rule(cnn_conf['low']    & img_qual['poor'],  refined['very_low']),
        ]

        system = ctrl.ControlSystem(rules)
        self.sim = ctrl.ControlSystemSimulation(system)

    def refine(self, cnn_confidence: float, image: np.ndarray) -> dict:
        """
        Refine a CNN prediction using fuzzy logic.

        Parameters
        ----------
        cnn_confidence : float   Raw softmax max probability from CNN (0–1)
        image          : ndarray  The original image (BGR uint8 or float32 RGB)

        Returns
        -------
        dict with:
          refined_confidence : float  (0–1)
          certainty_label    : str    HIGH / MEDIUM / LOW / VERY_LOW
          image_quality      : float  (0–1)
          quality_details    : dict   brightness, contrast, sharpness
        """
        quality = compute_image_quality(image)
        img_quality_score = (
            quality['brightness'] * 0.3 +
            quality['contrast']   * 0.3 +
            quality['sharpness']  * 0.4
        )
        img_quality_score = float(np.clip(img_quality_score, 0.0, 1.0))
        cnn_confidence    = float(np.clip(cnn_confidence, 0.0, 1.0))

        if self.sim is not None:
            try:
                self.sim.input['cnn_confidence'] = cnn_confidence
                self.sim.input['image_quality']  = img_quality_score
                self.sim.compute()
                refined = float(self.sim.output['refined_confidence'])
            except Exception:
                refined = cnn_confidence * img_quality_score
        else:
            # Fallback without scikit-fuzzy: simple weighted blend
            refined = 0.7 * cnn_confidence + 0.3 * img_quality_score

        refined = float(np.clip(refined, 0.0, 1.0))

        if refined >= 0.80:
            label = 'HIGH'
        elif refined >= 0.55:
            label = 'MEDIUM'
        elif refined >= 0.30:
            label = 'LOW'
        else:
            label = 'VERY_LOW'

        return {
            'refined_confidence': refined,
            'certainty_label':    label,
            'image_quality':      img_quality_score,
            'quality_details':    quality,
        }


# ── Full Recognition Pipeline ─────────────────────────────────────────────────

class TrafficSignRecognizer:
    """
    End-to-end traffic sign recognition pipeline.
    Combines CNN classification with fuzzy logic refinement.
    """

    def __init__(self, cnn_model, fuzzy_classifier: FuzzyTrafficSignClassifier = None):
        self.cnn = cnn_model
        self.fuzzy = fuzzy_classifier or FuzzyTrafficSignClassifier()

    def predict(self, preprocessed_img: np.ndarray,
                original_img: np.ndarray = None) -> dict:
        """
        Full prediction pipeline.

        Parameters
        ----------
        preprocessed_img : ndarray  Float32 RGB (H, W, 3) — model input
        original_img     : ndarray  BGR uint8 — for quality analysis

        Returns complete prediction dict.
        """
        from src.model.cnn_model import predict_single

        class_id, cnn_confidence, all_probs = predict_single(self.cnn, preprocessed_img)

        # Use original image for quality assessment if provided
        quality_img = original_img if original_img is not None else preprocessed_img
        fuzzy_result = self.fuzzy.refine(cnn_confidence, quality_img)

        # Top-5 predictions
        top5_idx = np.argsort(all_probs)[::-1][:5]
        top5 = [
            {'class_id': int(i), 'class_name': CLASS_NAMES.get(int(i), str(i)),
             'probability': float(all_probs[i])}
            for i in top5_idx
        ]

        return {
            'class_id':           class_id,
            'class_name':         CLASS_NAMES.get(class_id, f'Class {class_id}'),
            'cnn_confidence':     cnn_confidence,
            'refined_confidence': fuzzy_result['refined_confidence'],
            'certainty_label':    fuzzy_result['certainty_label'],
            'image_quality':      fuzzy_result['image_quality'],
            'quality_details':    fuzzy_result['quality_details'],
            'top5_predictions':   top5,
        }
