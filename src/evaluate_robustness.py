"""
evaluate_robustness.py
Final evaluation on the OFFICIAL TEST SET (run only after both models are frozen).

For each of the 10 conditions (clean + 3 degradations x 3 severities):
  1. make a degraded copy of the 32x32 test images
  2. HOG+SVM: grayscale -> HOG -> saved SVM model   (3 seeds)
  3. CNN:     pixels/255 -> saved CNN model          (3 seeds)
  4. compute Macro-F1, accuracy, per-class recall, confusion matrix

Outputs: results/tables/*.csv and results/predictions_*.npz

Run:  python src/evaluate_robustness.py
"""
import json

import joblib
import numpy as np
import pandas as pd
from tensorflow import keras
from sklearn.metrics import f1_score, accuracy_score, recall_score, confusion_matrix

from config import (PROCESSED_DIR, MODELS_DIR, TABLES_DIR, RESULTS_DIR, IMAGE_SIZE,
                    NUM_CLASSES, MODEL_SEEDS, DEGRADATIONS)
from degradations import apply_condition
from hog_features import extract_hog_features


def list_conditions():
    """[('clean','none',None), ('blur','mild',1.0), ...]"""
    conditions = [("clean", "none", None)]
    for name, levels in DEGRADATIONS.items():
        for severity, parameter in levels:
            conditions.append((name, severity, parameter))
    return conditions


def main():
    data = np.load(PROCESSED_DIR / f"gtsrb_{IMAGE_SIZE}.npz", allow_pickle=True)
    X_test, y_test = data["X_test"], data["y_test"]
    test_filenames = data["test_filenames"]

    # 8 test images are byte-identical to training images (see DATASET_DOSSIER.md)
    duplicates = pd.read_csv(TABLES_DIR / "exact_duplicates_train_vs_test.csv")
    keep_mask = ~np.isin(test_filenames, duplicates["filename_test"].values)

    svm_models = {s: joblib.load(MODELS_DIR / f"hog_svm_seed{s}.joblib") for s in MODEL_SEEDS}
    cnn_models = {s: keras.models.load_model(MODELS_DIR / f"cnn_seed{s}.keras") for s in MODEL_SEEDS}

    rows, recall_rows = [], []
    predictions = {}
    for condition, severity, parameter in list_conditions():
        degraded = apply_condition(X_test, condition, parameter)
        hog_test = extract_hog_features(degraded)
        cnn_input = degraded.astype("float32") / 255.0

        for seed in MODEL_SEEDS:
            for model_name in ["HOG+SVM", "CNN"]:
                if model_name == "HOG+SVM":
                    y_pred = svm_models[seed].predict(hog_test)
                else:
                    y_pred = np.argmax(cnn_models[seed].predict(cnn_input, verbose=0), axis=1)

                key = f"{model_name}|{condition}|{severity}|{seed}"
                predictions[key] = y_pred.astype(np.int16)
                rows.append({
                    "model": model_name, "condition": condition, "severity": severity,
                    "parameter": parameter, "seed": seed,
                    "macro_f1": f1_score(y_test, y_pred, average="macro"),
                    "accuracy": accuracy_score(y_test, y_pred),
                    "macro_f1_without_8_duplicates": f1_score(y_test[keep_mask], y_pred[keep_mask],
                                                              average="macro"),
                    "accuracy_without_8_duplicates": accuracy_score(y_test[keep_mask], y_pred[keep_mask]),
                })
                per_class = recall_score(y_test, y_pred, average=None, labels=range(NUM_CLASSES),
                                         zero_division=0)
                for class_id, value in enumerate(per_class):
                    recall_rows.append({"model": model_name, "condition": condition,
                                        "severity": severity, "seed": seed,
                                        "class_id": class_id, "recall": value})
                if seed == MODEL_SEEDS[0]:
                    cm = confusion_matrix(y_test, y_pred, labels=range(NUM_CLASSES))
                    np.save(RESULTS_DIR / "tables" /
                            f"confusion_{model_name.replace('+', '_')}_{condition}_{severity}_seed{seed}.npy", cm)
        print(f"done: {condition} {severity}")

    per_seed = pd.DataFrame(rows)
    per_seed.to_csv(TABLES_DIR / "test_results_per_seed.csv", index=False)
    pd.DataFrame(recall_rows).to_csv(TABLES_DIR / "test_per_class_recall.csv", index=False)
    np.savez_compressed(RESULTS_DIR / "test_predictions.npz", y_test=y_test, **predictions)

    # ---- mean and std over the 3 seeds ----
    summary = (per_seed.groupby(["model", "condition", "severity", "parameter"], dropna=False)
               .agg(macro_f1_mean=("macro_f1", "mean"), macro_f1_std=("macro_f1", "std"),
                    accuracy_mean=("accuracy", "mean"), accuracy_std=("accuracy", "std"))
               .reset_index())
    # ---- drop in percentage points compared with clean images (same model) ----
    clean = summary[summary["condition"] == "clean"].set_index("model")
    summary["macro_f1_drop_pp"] = [100 * (clean.loc[m, "macro_f1_mean"] - v)
                                   for m, v in zip(summary["model"], summary["macro_f1_mean"])]
    summary["accuracy_drop_pp"] = [100 * (clean.loc[m, "accuracy_mean"] - v)
                                   for m, v in zip(summary["model"], summary["accuracy_mean"])]
    # sort rows in a readable order: clean, blur, dark, fog / mild, moderate, severe
    condition_order = {"clean": 0, "blur": 1, "dark": 2, "fog": 3}
    severity_order = {"none": 0, "mild": 1, "moderate": 2, "severe": 3}
    summary["condition_rank"] = summary["condition"].map(condition_order)
    summary["severity_rank"] = summary["severity"].map(severity_order)
    summary = summary.sort_values(["model", "condition_rank", "severity_rank"])
    summary = summary.drop(columns=["condition_rank", "severity_rank"])
    summary.to_csv(TABLES_DIR / "test_results_summary.csv", index=False)
    print(summary.round(4).to_string(index=False))

    with open(TABLES_DIR / "test_evaluation_info.json", "w") as f:
        json.dump({"test_images": int(len(y_test)), "excluded_in_sensitivity_check": int((~keep_mask).sum()),
                   "conditions": [list(c) for c in list_conditions()], "seeds": MODEL_SEEDS}, f, indent=2)


if __name__ == "__main__":
    main()
