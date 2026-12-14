"""
train_hog_svm.py
Model 1 (baseline): HOG features + linear Support Vector Machine.

Steps
 1. load the 32x32 train / validation images (the test set is NOT touched here)
 2. compute HOG features
 3. try C in {0.01, 0.1, 1.0} with seed 42 -> choose the C with the best validation Macro-F1
 4. train the chosen C with seeds 42, 123, 2026 and save each model

Run:  python src/train_hog_svm.py
"""
import json
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.metrics import f1_score, accuracy_score

from config import (PROCESSED_DIR, MODELS_DIR, TABLES_DIR, IMAGE_SIZE,
                    SVM_C_VALUES, MODEL_SEEDS)
from hog_features import extract_hog_features


def build_svm(c_value, seed):
    """StandardScaler (fitted on training features only) followed by a linear SVM."""
    return make_pipeline(
        StandardScaler(),
        LinearSVC(C=c_value, max_iter=5000, random_state=seed),
    )


def main():
    MODELS_DIR.mkdir(exist_ok=True)
    data = np.load(PROCESSED_DIR / f"gtsrb_{IMAGE_SIZE}.npz")
    y_train, y_val = data["y_train"], data["y_val"]

    start = time.time()
    hog_train = extract_hog_features(data["X_train"])
    hog_val = extract_hog_features(data["X_val"])
    hog_seconds = time.time() - start
    print(f"HOG features: train {hog_train.shape}, val {hog_val.shape} ({hog_seconds:.1f}s)")

    # ---------- Step 3: choose C on the validation set ----------
    tuning_rows = []
    for c_value in SVM_C_VALUES:
        start = time.time()
        model = build_svm(c_value, seed=42)
        model.fit(hog_train, y_train)
        seconds = time.time() - start
        val_pred = model.predict(hog_val)
        row = {"C": c_value, "val_macro_f1": f1_score(y_val, val_pred, average="macro"),
               "val_accuracy": accuracy_score(y_val, val_pred), "train_seconds": seconds}
        tuning_rows.append(row)
        print(row)
    tuning = pd.DataFrame(tuning_rows)
    tuning.to_csv(TABLES_DIR / "svm_tuning_validation.csv", index=False)
    best_c = float(tuning.loc[tuning["val_macro_f1"].idxmax(), "C"])
    print("Chosen C =", best_c)

    # ---------- Step 4: final models, one per seed ----------
    final_rows = []
    for seed in MODEL_SEEDS:
        start = time.time()
        model = build_svm(best_c, seed)
        model.fit(hog_train, y_train)
        seconds = time.time() - start
        val_pred = model.predict(hog_val)
        joblib.dump(model, MODELS_DIR / f"hog_svm_seed{seed}.joblib")
        row = {"seed": seed, "C": best_c,
               "val_macro_f1": f1_score(y_val, val_pred, average="macro"),
               "val_accuracy": accuracy_score(y_val, val_pred),
               "train_seconds": seconds}
        final_rows.append(row)
        print(row)
    pd.DataFrame(final_rows).to_csv(TABLES_DIR / "svm_final_validation.csv", index=False)

    with open(MODELS_DIR / "hog_svm_config.json", "w") as f:
        json.dump({"hog": {"orientations": 9, "pixels_per_cell": [4, 4],
                           "cells_per_block": [2, 2], "block_norm": "L2-Hys",
                           "input": "grayscale 32x32", "feature_length": int(hog_train.shape[1])},
                   "classifier": "StandardScaler + LinearSVC (one-vs-rest, squared hinge)",
                   "C_candidates": SVM_C_VALUES, "chosen_C": best_c, "max_iter": 5000,
                   "selection_metric": "validation Macro-F1 (seed 42)",
                   "seeds": MODEL_SEEDS,
                   "hog_extraction_seconds_train_plus_val": hog_seconds}, f, indent=2)


if __name__ == "__main__":
    main()
