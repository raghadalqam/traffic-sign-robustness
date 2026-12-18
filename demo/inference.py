"""
inference.py
Real model inference for the Poster Day demo.

Nothing here is new research code: every step calls the SAME functions that were used
in the experiments (src/data_utils.py, src/degradations.py, src/hog_features.py) and the
SAME saved models (models/hog_svm_seed*.joblib, models/cnn_seed*.keras).
Models are only READ. Nothing is trained, and nothing in the research folders is written.

Steps for one image:
  1. load_image()          crop to the sign + resize to 32x32 (cv2.INTER_AREA)  [data_utils.py]
  2. apply_condition()     blur / dark / fog with the experiment parameters      [degradations.py]
  3a. HOG+SVM: extract_hog_features() -> saved pipeline (StandardScaler + linear SVM)
  3b. CNN:     pixels / 255           -> saved Keras model (softmax over 43 classes)
"""
import os
import sys
import time
from pathlib import Path

import numpy as np

# Speed for ONE image at a time: TensorFlow's oneDNN optimisation is made for big batches and was
# about 70x slower here (350 ms vs 5 ms per image on this laptop). Turning it off only changes the
# order of floating-point additions; test_demo.py checks that every predicted class is still
# identical to the saved research predictions. Must be set before TensorFlow is imported.
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")      # hide TensorFlow start-up messages

# make the research code in src/ importable (config.py, degradations.py, ...)
SRC_DIR = Path(__file__).resolve().parent.parent / "src"
sys.path.insert(0, str(SRC_DIR))

import joblib                                   # noqa: E402
from config import (MODELS_DIR, IMAGE_SIZE, CLASS_NAMES, DEGRADATIONS,  # noqa: E402
                    MODEL_SEEDS)
from data_utils import load_image               # noqa: E402
from degradations import apply_condition        # noqa: E402
from hog_features import extract_hog_features   # noqa: E402

DEFAULT_SEED = 42
_models = {}          # cache: (model_name, seed) -> loaded model


# ---------------------------------------------------------------- models
def get_svm(seed):
    """Load the saved HOG+SVM pipeline for one seed (only once, then cached)."""
    key = ("svm", seed)
    if key not in _models:
        _models[key] = joblib.load(MODELS_DIR / f"hog_svm_seed{seed}.joblib")
    return _models[key]


def get_cnn(seed):
    """Load the saved CNN for one seed (only once, then cached)."""
    key = ("cnn", seed)
    if key not in _models:
        from tensorflow import keras           # imported here: TensorFlow is slow to import
        _models[key] = keras.models.load_model(MODELS_DIR / f"cnn_seed{seed}.keras")
    return _models[key]


def load_all_models():
    """Load every saved model at start-up, so the first click on Poster Day is fast."""
    for seed in MODEL_SEEDS:
        get_svm(seed)
        get_cnn(seed)
    # one warm-up prediction per CNN (the first Keras call is always slow)
    blank = np.zeros((1, IMAGE_SIZE, IMAGE_SIZE, 3), dtype="float32")
    for seed in MODEL_SEEDS:
        get_cnn(seed).predict_on_batch(blank)


# ---------------------------------------------------------------- input image
def prepare_image(path, roi=None):
    """Exactly the research preprocessing (data_utils.load_image):
    crop to the region of interest, then resize to 32x32 with cv2.INTER_AREA.
    roi = (x1, y1, x2, y2). If roi is None the whole file is the sign
    (demo samples and uploads are already cropped)."""
    if roi is None:
        import cv2
        height, width = cv2.imread(str(path)).shape[:2]
        roi = (0, 0, width - 1, height - 1)
    x1, y1, x2, y2 = roi
    return load_image(str(path), x1, y1, x2, y2, IMAGE_SIZE)     # uint8 RGB (32, 32, 3)


def condition_parameter(condition, severity):
    """Look up the experiment parameter (sigma / factor / transmission) in config.DEGRADATIONS."""
    if condition == "clean":
        return None
    for name, value in DEGRADATIONS[condition]:
        if name == severity:
            return value
    raise ValueError(f"Unknown severity {severity} for {condition}")


def degrade(image32, condition, severity):
    """Apply the research degradation function to ONE 32x32 image."""
    parameter = condition_parameter(condition, severity)
    return apply_condition(image32[np.newaxis], condition, parameter)[0], parameter


# ---------------------------------------------------------------- predictions
def predict_svm(image32, seed):
    """HOG features -> saved linear SVM. Returns the class and the SVM decision scores.
    A linear SVM trained with hinge loss gives NO probabilities, so none are shown."""
    model = get_svm(seed)
    start = time.perf_counter()
    features = extract_hog_features(image32[np.newaxis])          # (1, 1764)
    predicted = int(model.predict(features)[0])
    scores = model.decision_function(features)[0]                 # 43 signed distances
    milliseconds = (time.perf_counter() - start) * 1000
    top = np.argsort(scores)[::-1][:3]
    return {
        "class_id": predicted,
        "class_name": CLASS_NAMES[predicted],
        "decision_score": float(scores[predicted]),
        "margin_to_second": float(scores[top[0]] - scores[top[1]]),
        "top3": [{"class_id": int(c), "class_name": CLASS_NAMES[c], "score": float(scores[c])}
                 for c in top],
        "time_ms": milliseconds,
    }


def predict_cnn(image32, seed):
    """Pixels / 255 (as in training) -> saved CNN -> softmax probabilities."""
    model = get_cnn(seed)
    start = time.perf_counter()
    x = image32[np.newaxis].astype("float32") / 255.0
    # predict_on_batch = model.predict for one batch, without predict()'s extra set-up per call
    # (dropout is off, exactly as in the evaluation)
    probabilities = model.predict_on_batch(x)[0]                  # 43 probabilities, sum = 1
    milliseconds = (time.perf_counter() - start) * 1000
    predicted = int(np.argmax(probabilities))
    top = np.argsort(probabilities)[::-1][:3]
    return {
        "class_id": predicted,
        "class_name": CLASS_NAMES[predicted],
        "confidence": float(probabilities[predicted]),
        "top3": [{"class_id": int(c), "class_name": CLASS_NAMES[c],
                  "probability": float(probabilities[c])} for c in top],
        "time_ms": milliseconds,
    }


def run_models(image32, condition, severity, models, seed, true_class=None):
    """Degrade one image and classify it with the selected models.
    models: list containing "svm" and/or "cnn"."""
    degraded, parameter = degrade(image32, condition, severity)
    result = {"condition": condition, "severity": severity, "parameter": parameter,
              "seed": seed, "degraded": degraded, "predictions": {}}
    if "svm" in models:
        result["predictions"]["svm"] = predict_svm(degraded, seed)
    if "cnn" in models:
        result["predictions"]["cnn"] = predict_cnn(degraded, seed)
    for prediction in result["predictions"].values():
        prediction["correct"] = None if true_class is None else prediction["class_id"] == true_class
    return result
