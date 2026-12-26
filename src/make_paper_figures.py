"""
make_paper_figures.py
Draws the extra figures of the paper and saves the error-analysis numbers.
It only READS saved outputs (processed images, saved test predictions, training logs). It trains nothing.

Outputs:
- results/paper_figures/*.png                 (paper Figs. 1, 2, 6, 8, 9)
- results/tables/within_group_errors.csv      (share of errors inside the same visual sign group, seed 42)
- results/tables/top_confusions_seed42.csv    (most common mistakes, paper Table VII)

Run:  python src/make_paper_figures.py
"""
from collections import Counter

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import (CLASS_NAMES, DEGRADATIONS, IMAGE_SIZE, LOGS_DIR, MODEL_SEEDS, NUM_CLASSES,
                    PROCESSED_DIR, RESULTS_DIR, TABLES_DIR)
from degradations import apply_condition

OUT = RESULTS_DIR / "paper_figures"
SEED = MODEL_SEEDS[0]        # error counts in the paper use seed 42

# six visual groups of signs (same idea as Stallkamp et al., 2012)
GROUPS = {
    "speed limit": [0, 1, 2, 3, 4, 5, 7, 8],
    "other prohibitory": [9, 10, 15, 16, 17],
    "end of restriction": [6, 32, 41, 42],
    "mandatory (blue)": [33, 34, 35, 36, 37, 38, 39, 40],
    "danger (triangle)": [11] + list(range(18, 32)),
    "unique shape": [12, 13, 14],
}
GROUP_OF = np.empty(NUM_CLASSES, dtype=object)
for group_name, class_ids in GROUPS.items():
    GROUP_OF[class_ids] = group_name


def save(fig, name):
    fig.savefig(OUT / name, dpi=300, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    print("saved", name)


def figure_classes(X, y):
    """One training image per class: the image closest to the 75th brightness percentile of its class."""
    brightness = X.reshape(len(X), -1).mean(axis=1)
    fig, axes = plt.subplots(5, 9, figsize=(3.4, 2.15))
    for k, ax in enumerate(axes.ravel()):
        ax.axis("off")
        if k < NUM_CLASSES:
            idx = np.where(y == k)[0]
            best = idx[np.argmin(np.abs(brightness[idx] - np.percentile(brightness[idx], 75)))]
            ax.imshow(X[best])
            ax.set_title(str(k), fontsize=5.5, pad=1)
    fig.subplots_adjust(wspace=0.08, hspace=0.3)
    save(fig, "classes.png")


def figure_class_distribution():
    counts = pd.read_csv(TABLES_DIR / "class_distribution.csv")
    fig, ax = plt.subplots(figsize=(3.4, 1.9))
    ax.bar(counts.class_id - 0.2, counts.train_images, 0.4, label="training", color="#1f6fb2")
    ax.bar(counts.class_id + 0.2, counts.test_images, 0.4, label="test", color="#d9731a")
    ax.set_xlabel("Class number"); ax.set_ylabel("Images"); ax.set_xticks(range(0, 43, 6)); ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    save(fig, "class_distribution.png")


def figure_training_loss():
    fig, ax = plt.subplots(figsize=(3.4, 2.0))
    for seed, color in zip(MODEL_SEEDS, ["#1f6fb2", "#d9731a", "#3a923a"]):
        history = pd.read_csv(LOGS_DIR / f"cnn_seed{seed}_history.csv")
        epochs = np.arange(1, len(history) + 1)
        ax.plot(epochs, history.loss, "--", color=color, lw=1)
        ax.plot(epochs, history.val_loss, "-", color=color, lw=1.3, label=f"seed {seed}")
    ax.set_xlabel("Epoch"); ax.set_ylabel("Loss"); ax.set_xticks(range(2, 19, 2)); ax.legend(frameon=False)
    ax.set_title("solid: validation, dashed: training", fontsize=7.5)
    ax.spines[["top", "right"]].set_visible(False)
    save(fig, "training_loss.png")


def figure_confusion_fog():
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.9))
    for ax, model in zip(axes, ["HOG_SVM", "CNN"]):
        cm = np.load(TABLES_DIR / f"confusion_{model}_fog_severe_seed{SEED}.npy").astype(float)
        cm = 100 * cm / cm.sum(axis=1, keepdims=True)
        image = ax.imshow(cm, cmap="Blues", vmin=0, vmax=100)
        ax.set_title(f"{model.replace('_', ' + ')}: severe fog (seed {SEED})", fontsize=10)
        ax.set_xlabel("Predicted class"); ax.set_ylabel("True class")
        ax.set_xticks(range(0, 43, 6)); ax.set_yticks(range(0, 43, 6))
    fig.colorbar(image, ax=axes, fraction=0.025, pad=0.02, label="% of true class (row-normalised)")
    save(fig, "confusion_fog_severe.png")


def figure_fog_errors(X_test, y_test, pred):
    """First test image of each of the six most common CNN mistakes under severe fog."""
    cnn, svm = pred[f"CNN|fog|severe|{SEED}"], pred[f"HOG+SVM|fog|severe|{SEED}"]
    mistakes = Counter((t, p) for t, p in zip(y_test.tolist(), cnn.tolist()) if t != p)
    t_value = dict(DEGRADATIONS["fog"])["severe"]
    fig, axes = plt.subplots(2, 6, figsize=(7.1, 2.75))
    for j, ((true, wrong), _) in enumerate(mistakes.most_common(6)):
        i = np.where((y_test == true) & (cnn == wrong))[0][0]
        axes[0, j].imshow(X_test[i])
        axes[1, j].imshow(apply_condition(X_test[i][None], "fog", t_value)[0])
        axes[0, j].set_title(CLASS_NAMES[true].replace(" for ", "\nfor ").replace("End of ", "End of\n"), fontsize=7)
        svm_text = "correct" if svm[i] == true else CLASS_NAMES[svm[i]]
        axes[1, j].set_xlabel(f"CNN: {CLASS_NAMES[wrong]}\nSVM: {svm_text}", fontsize=6.3)
    for ax in axes.ravel():
        ax.set_xticks([]); ax.set_yticks([])
    axes[0, 0].set_ylabel("clean image"); axes[1, 0].set_ylabel("severe fog")
    fig.subplots_adjust(wspace=0.12, hspace=0.06)
    save(fig, "fog_errors.png")


def error_tables(y_test, pred):
    conditions = [("clean", "none")] + [(c, s) for c, levels in DEGRADATIONS.items() for s, _ in levels]
    group_rows, confusion_rows = [], []
    for model in ["HOG+SVM", "CNN"]:
        for condition, severity in conditions:
            p = pred[f"{model}|{condition}|{severity}|{SEED}"]
            wrong = p != y_test
            same = GROUP_OF[y_test[wrong]] == GROUP_OF[p[wrong]]
            group_rows.append({"model": model, "condition": condition, "severity": severity, "errors": int(wrong.sum()),
                               "errors_in_same_group_pct": round(100 * same.mean(), 1)})
            pairs = Counter(zip(y_test[wrong].tolist(), p[wrong].tolist()))
            for (t, q), n in pairs.most_common(5):
                confusion_rows.append({"model": model, "condition": condition, "severity": severity,
                                       "true": CLASS_NAMES[t], "predicted": CLASS_NAMES[q], "images": n})
    pd.DataFrame(group_rows).to_csv(TABLES_DIR / "within_group_errors.csv", index=False)
    pd.DataFrame(confusion_rows).to_csv(TABLES_DIR / "top_confusions_seed42.csv", index=False)
    print("saved within_group_errors.csv and top_confusions_seed42.csv")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 8})
    data = np.load(PROCESSED_DIR / f"gtsrb_{IMAGE_SIZE}.npz", allow_pickle=True)
    pred = np.load(RESULTS_DIR / "test_predictions.npz")
    y_test = pred["y_test"]
    figure_classes(data["X_train"], data["y_train"])
    figure_class_distribution()
    figure_training_loss()
    figure_confusion_fog()
    figure_fog_errors(data["X_test"], y_test, pred)
    error_tables(y_test, pred)


if __name__ == "__main__":
    main()
