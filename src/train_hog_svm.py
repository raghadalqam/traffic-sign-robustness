"""
train_hog_svm.py
Model 1 (baseline): HOG features + linear Support Vector Machine.

The linear SVM is trained with Stochastic Gradient Descent (SGDClassifier, loss="hinge").
The hinge loss + L2 penalty is exactly the linear-SVM objective; SGD is just a faster
way to minimise it on 31k samples than liblinear (which was far too slow here,
see EXPERIMENT_PLAN.md "Deviations").

Steps
 1. load the 32x32 train / validation images (the test set is NOT touched here)
 2. compute HOG features
 3. try alpha in {1e-5, 1e-4, 1e-3} with seed 42 -> choose the best validation Macro-F1
 4. train the chosen alpha with seeds 42, 123, 2026 and save each model

Run:  python src/train_hog_svm.py
"""
import json
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import f1_score, accuracy_score

from config import (PROCESSED_DIR, MODELS_DIR, TABLES_DIR, IMAGE_SIZE,
                    SVM_ALPHA_VALUES, SVM_MAX_EPOCHS, MODEL_SEEDS)
from hog_features import extract_hog_features


def build_svm(alpha, seed):
    """StandardScaler (fitted on training features only) + linear SVM (hinge loss, L2).
    One-vs-rest for the 43 classes; n_jobs=-1 trains the 43 binary SVMs in parallel."""
    return make_pipeline(
        StandardScaler(),
        SGDClassifier(loss="hinge", penalty="l2", alpha=alpha,
                      max_iter=SVM_MAX_EPOCHS, tol=1e-3,
                      random_state=seed, n_jobs=-1),
    )


def main():
    MODELS_DIR.mkdir(exist_ok=True)
    data = np.load(PROCESSED_DIR / f"gtsrb_{IMAGE_SIZE}.npz")
    y_train, y_val = data["y_train"], data["y_val"]

    start = time.time()
    hog_train = extract_hog_features(data["X_train"])
    hog_val = extract_hog_features(data["X_val"])
    hog_seconds = time.time() - start
    print(f"HOG features: train {hog_train.shape}, val {hog_val.shape} ({hog_seconds:.1f}s)", flush=True)

    # ---------- Step 3: choose alpha on the validation set ----------
    tuning_rows = []
    for alpha in SVM_ALPHA_VALUES:
        start = time.time()
        model = build_svm(alpha, seed=42)
        model.fit(hog_train, y_train)
        seconds = time.time() - start
        val_pred = model.predict(hog_val)
        row = {"alpha": alpha, "val_macro_f1": f1_score(y_val, val_pred, average="macro"),
               "val_accuracy": accuracy_score(y_val, val_pred), "train_seconds": seconds,
               "epochs_used": int(model[-1].n_iter_)}
        tuning_rows.append(row)
        print(row, flush=True)
    tuning = pd.DataFrame(tuning_rows)
    tuning.to_csv(TABLES_DIR / "svm_tuning_validation.csv", index=False)
    best_alpha = float(tuning.loc[tuning["val_macro_f1"].idxmax(), "alpha"])
    print("Chosen alpha =", best_alpha, flush=True)

    # ---------- Step 4: final models, one per seed ----------
    final_rows = []
    for seed in MODEL_SEEDS:
        start = time.time()
        model = build_svm(best_alpha, seed)
        model.fit(hog_train, y_train)
        seconds = time.time() - start
        val_pred = model.predict(hog_val)
        joblib.dump(model, MODELS_DIR / f"hog_svm_seed{seed}.joblib")
        row = {"seed": seed, "alpha": best_alpha,
               "val_macro_f1": f1_score(y_val, val_pred, average="macro"),
               "val_accuracy": accuracy_score(y_val, val_pred),
               "train_seconds": seconds, "epochs_used": int(model[-1].n_iter_)}
        final_rows.append(row)
        print(row, flush=True)
    pd.DataFrame(final_rows).to_csv(TABLES_DIR / "svm_final_validation.csv", index=False)

    with open(MODELS_DIR / "hog_svm_config.json", "w") as f:
        json.dump({"hog": {"orientations": 9, "pixels_per_cell": [4, 4],
                           "cells_per_block": [2, 2], "block_norm": "L2-Hys",
                           "input": "grayscale 32x32", "feature_length": int(hog_train.shape[1])},
                   "classifier": "StandardScaler + SGDClassifier(loss='hinge', penalty='l2') "
                                 "= linear SVM, one-vs-rest",
                   "alpha_candidates": SVM_ALPHA_VALUES, "chosen_alpha": best_alpha,
                   "max_epochs": SVM_MAX_EPOCHS, "tol": 1e-3,
                   "selection_metric": "validation Macro-F1 (seed 42)",
                   "seeds": MODEL_SEEDS,
                   "hog_extraction_seconds_train_plus_val": hog_seconds}, f, indent=2)


if __name__ == "__main__":
    main()
