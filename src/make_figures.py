"""
make_figures.py
Create the result figures used in the paper and poster from the saved result tables.
(No model is trained or evaluated here: it only reads results/.)

Run:  python src/make_figures.py
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import (PROCESSED_DIR, TABLES_DIR, FIGURES_DIR, LOGS_DIR, RESULTS_DIR, IMAGE_SIZE,
                    DEGRADATIONS, MODEL_SEEDS, CLASS_NAMES, NUM_CLASSES)
from degradations import apply_condition

MODEL_COLORS = {"HOG+SVM": "#2a78b5", "CNN": "#e07b28"}
SEVERITIES = ["none", "mild", "moderate", "severe"]
CONDITION_TITLES = {"blur": "Gaussian blur", "dark": "Reduced brightness", "fog": "Simulated fog"}


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / name, dpi=200)
    plt.close(fig)
    print("saved", name)


def figure_degradation_examples(X_test, y_test):
    """Rows: 4 example signs. Columns: clean + 3 severities for each condition."""
    examples = [np.where(y_test == c)[0][0] for c in [1, 14, 25, 38]]
    columns = [("clean", "none", None)] + [(c, s, p) for c, levels in DEGRADATIONS.items()
                                           for s, p in levels]
    fig, axes = plt.subplots(len(examples), len(columns), figsize=(15, 6.4))
    for col, (condition, severity, parameter) in enumerate(columns):
        degraded = apply_condition(X_test[examples], condition, parameter)
        for row in range(len(examples)):
            axes[row, col].imshow(degraded[row])
            axes[row, col].axis("off")
        title = "clean" if condition == "clean" else f"{condition}\n{severity} ({parameter})"
        axes[0, col].set_title(title, fontsize=9)
    fig.suptitle("Test images under the simulated visibility conditions (32x32 model input)")
    save(fig, "degradation_examples.png")


def figure_performance_vs_severity(summary):
    """Main result: Macro-F1 (mean ± std over seeds) vs severity, one panel per condition."""
    clean = summary[summary["condition"] == "clean"]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), sharey=True)
    for ax, condition in zip(axes, DEGRADATIONS):
        for model, color in MODEL_COLORS.items():
            part = pd.concat([clean[clean["model"] == model],
                              summary[(summary["model"] == model) & (summary["condition"] == condition)]])
            ax.errorbar(range(4), 100 * part["macro_f1_mean"], yerr=100 * part["macro_f1_std"],
                        marker="o", color=color, label=model, capsize=3)
        ax.set_xticks(range(4)); ax.set_xticklabels(["clean", "mild", "moderate", "severe"])
        ax.set_title(CONDITION_TITLES[condition]); ax.grid(alpha=0.3)
    axes[0].set_ylabel("Test Macro-F1 (%)"); axes[0].legend()
    fig.suptitle("Macro-F1 versus degradation severity (mean ± std over 3 seeds)")
    save(fig, "macro_f1_vs_severity.png")


def figure_drop_bars(summary):
    """Bar chart of the drop in Macro-F1 (percentage points) for every degraded condition."""
    degraded = summary[summary["condition"] != "clean"].copy()
    degraded["label"] = degraded["condition"] + "\n" + degraded["severity"]
    labels = degraded[degraded["model"] == "CNN"]["label"].tolist()
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(12, 4.2))
    for i, (model, color) in enumerate(MODEL_COLORS.items()):
        values = degraded[degraded["model"] == model]["macro_f1_drop_pp"].values
        ax.bar(x + (i - 0.5) * 0.38, values, width=0.38, color=color, label=model)
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("Drop in Macro-F1 (percentage points)")
    ax.set_title("Performance drop compared with clean test images (lower = more robust)")
    ax.legend(); ax.grid(axis="y", alpha=0.3)
    save(fig, "macro_f1_drop_bars.png")


def figure_training_curves():
    """CNN training/validation accuracy and loss for each seed."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for seed in MODEL_SEEDS:
        history = pd.read_csv(LOGS_DIR / f"cnn_seed{seed}_history.csv")
        epochs = history["epoch"] + 1
        axes[0].plot(epochs, history["accuracy"], "--", label=f"train (seed {seed})")
        axes[0].plot(epochs, history["val_accuracy"], label=f"val (seed {seed})")
        axes[1].plot(epochs, history["loss"], "--", label=f"train (seed {seed})")
        axes[1].plot(epochs, history["val_loss"], label=f"val (seed {seed})")
    axes[0].set_title("CNN accuracy"); axes[1].set_title("CNN loss")
    for ax in axes:
        ax.set_xlabel("Epoch"); ax.grid(alpha=0.3); ax.legend(fontsize=7)
    save(fig, "cnn_training_curves.png")


def figure_confusion_matrices():
    """Clean-test confusion matrices (seed 42), rows normalised to recall."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 6.5))
    for ax, model in zip(axes, ["HOG_SVM", "CNN"]):
        cm = np.load(TABLES_DIR / f"confusion_{model}_clean_none_seed{MODEL_SEEDS[0]}.npy")
        cm_norm = cm / cm.sum(axis=1, keepdims=True)
        image = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
        ax.set_title(f"{model.replace('_', '+')}: clean test (seed {MODEL_SEEDS[0]})")
        ax.set_xlabel("Predicted class"); ax.set_ylabel("True class")
    fig.colorbar(image, ax=axes, shrink=0.7, label="fraction of true class")
    fig.savefig(FIGURES_DIR / "confusion_matrices_clean.png", dpi=200); plt.close(fig)
    print("saved confusion_matrices_clean.png")


def figure_per_class_recall(recall):
    """Per-class recall on clean test images and under severe fog (mean over seeds)."""
    fig, axes = plt.subplots(2, 1, figsize=(14, 7), sharex=True)
    for ax, (condition, severity) in zip(axes, [("clean", "none"), ("fog", "severe")]):
        part = recall[(recall["condition"] == condition) & (recall["severity"] == severity)]
        means = part.groupby(["model", "class_id"])["recall"].mean().unstack(0)
        x = np.arange(NUM_CLASSES)
        for i, (model, color) in enumerate(MODEL_COLORS.items()):
            ax.bar(x + (i - 0.5) * 0.4, 100 * means[model], width=0.4, color=color, label=model)
        ax.set_ylabel("Recall (%)"); ax.set_title(f"Per-class recall: {condition} {severity}")
        ax.grid(axis="y", alpha=0.3)
    axes[0].legend(); axes[1].set_xticks(np.arange(NUM_CLASSES)); axes[1].set_xlabel("Class id")
    save(fig, "per_class_recall.png")


def main():
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    data = np.load(PROCESSED_DIR / f"gtsrb_{IMAGE_SIZE}.npz", allow_pickle=True)
    figure_degradation_examples(data["X_test"], data["y_test"])
    figure_training_curves()
    summary_file = TABLES_DIR / "test_results_summary.csv"
    if summary_file.exists():
        summary = pd.read_csv(summary_file)
        figure_performance_vs_severity(summary)
        figure_drop_bars(summary)
        figure_confusion_matrices()
        figure_per_class_recall(pd.read_csv(TABLES_DIR / "test_per_class_recall.csv"))


if __name__ == "__main__":
    main()
