"""
analyze_dataset.py
Step 1: understand the dataset BEFORE training anything.

Checks: number of images/classes, class balance, image sizes, file formats,
corrupted files, label validity, track structure, exact and near duplicates.
Outputs go to results/tables and results/figures.

Run:  python src/analyze_dataset.py
"""
import hashlib
import json

import cv2
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import (NUM_CLASSES, CLASS_NAMES, FIGURES_DIR, TABLES_DIR)
from data_utils import load_train_annotations, load_test_annotations


def file_md5(path):
    """MD5 fingerprint of the raw file bytes (identical files -> identical MD5)."""
    with open(path, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()


def difference_hash(image_rgb):
    """A 64-bit 'perceptual' fingerprint (dHash).
    Visually almost identical images get the same hash even if bytes differ."""
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    small = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    bits = small[:, 1:] > small[:, :-1]          # compare neighbouring pixels
    return "".join("1" if b else "0" for b in bits.flatten())


def check_images(annotations):
    """Open every image once: detect corrupt files, read real size and format,
    and compute both fingerprints."""
    corrupt, md5s, dhashes, real_sizes, magic = [], [], [], [], []
    for row in annotations.itertuples(index=False):
        with open(row.path, "rb") as f:
            magic.append(f.read(2).decode("ascii", errors="replace"))   # 'P6' for PPM
        image = cv2.imread(row.path)
        if image is None:
            corrupt.append(row.path)
            md5s.append(None); dhashes.append(None); real_sizes.append((0, 0))
            continue
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        crop = image[row.roi_y1:row.roi_y2 + 1, row.roi_x1:row.roi_x2 + 1]
        md5s.append(file_md5(row.path))
        dhashes.append(difference_hash(crop))
        real_sizes.append((image.shape[1], image.shape[0]))
    annotations = annotations.copy()
    annotations["md5"] = md5s
    annotations["dhash"] = dhashes
    annotations["real_width"] = [s[0] for s in real_sizes]
    annotations["real_height"] = [s[1] for s in real_sizes]
    annotations["magic"] = magic
    return annotations, corrupt


def main():
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    train = load_train_annotations()
    test = load_test_annotations()
    print("Training images:", len(train), "| Test images:", len(test))

    train, corrupt_train = check_images(train)
    test, corrupt_test = check_images(test)

    # ---- Labels ----
    bad_train_labels = int((~train["class_id"].between(0, NUM_CLASSES - 1)).sum())
    bad_test_labels = int((~test["class_id"].between(0, NUM_CLASSES - 1)).sum())

    # ---- Class distribution ----
    train_counts = train["class_id"].value_counts().sort_index()
    test_counts = test["class_id"].value_counts().sort_index()
    class_table = pd.DataFrame({
        "class_id": range(NUM_CLASSES),
        "class_name": CLASS_NAMES,
        "train_images": train_counts.reindex(range(NUM_CLASSES), fill_value=0).values,
        "train_tracks": train.groupby("class_id")["group_id"].nunique()
                             .reindex(range(NUM_CLASSES), fill_value=0).values,
        "test_images": test_counts.reindex(range(NUM_CLASSES), fill_value=0).values,
    })
    class_table.to_csv(TABLES_DIR / "class_distribution.csv", index=False)

    # ---- Track structure ----
    images_per_track = train.groupby("group_id").size()

    # ---- Duplicates ----
    exact_dup_train = int(train["md5"].duplicated(keep=False).sum())
    exact_dup_train_test = int(test["md5"].isin(set(train["md5"])).sum())
    # near duplicates ACROSS different tracks (inside a track they are expected)
    hash_groups = train.groupby("dhash")["group_id"].nunique()
    cross_track_hashes = hash_groups[hash_groups > 1].index
    near_dup_cross_track_images = int(train["dhash"].isin(cross_track_hashes).sum())
    near_dup_train_test = int(test["dhash"].isin(set(train["dhash"])).sum())

    # save the exact train/test duplicate pairs so they can be inspected by eye
    exact_pairs = test[["filename", "class_id", "md5"]].merge(
        train[["filename", "class_id", "group_id", "md5"]], on="md5",
        suffixes=("_test", "_train"))
    exact_pairs.to_csv(TABLES_DIR / "exact_duplicates_train_vs_test.csv", index=False)
    exact_pairs_same_label = int((exact_pairs["class_id_test"] == exact_pairs["class_id_train"]).sum())

    # for near-duplicate test images: does the matching train image have the same class?
    near_pairs = test[["filename", "class_id", "dhash"]].merge(
        train[["class_id", "dhash"]].drop_duplicates(), on="dhash", suffixes=("_test", "_train"))
    near_pairs_same_label = int((near_pairs["class_id_test"] == near_pairs["class_id_train"]).sum())

    # ---- Image sizes ----
    size_stats = {}
    for name, table in [("train", train), ("test", test)]:
        size_stats[name] = {
            "width_min": int(table["real_width"].min()), "width_max": int(table["real_width"].max()),
            "width_median": float(table["real_width"].median()),
            "height_min": int(table["real_height"].min()), "height_max": int(table["real_height"].max()),
            "height_median": float(table["real_height"].median()),
            "csv_size_mismatches": int(((table["real_width"] != table["width"]) |
                                        (table["real_height"] != table["height"])).sum()),
        }

    summary = {
        "train_images": len(train), "test_images": len(test),
        "total_images": len(train) + len(test),
        "num_classes_train": int(train["class_id"].nunique()),
        "num_classes_test": int(test["class_id"].nunique()),
        "file_formats_train": train["magic"].value_counts().to_dict(),
        "file_formats_test": test["magic"].value_counts().to_dict(),
        "corrupt_train": len(corrupt_train), "corrupt_test": len(corrupt_test),
        "invalid_labels_train": bad_train_labels, "invalid_labels_test": bad_test_labels,
        "missing_labels_train": int(train["class_id"].isna().sum()),
        "missing_labels_test": int(test["class_id"].isna().sum()),
        "num_tracks_train": int(train["group_id"].nunique()),
        "images_per_track_min": int(images_per_track.min()),
        "images_per_track_max": int(images_per_track.max()),
        "images_per_track_mode": int(images_per_track.mode()[0]),
        "class_imbalance_ratio_train": float(train_counts.max() / train_counts.min()),
        "largest_class_train": int(train_counts.idxmax()), "largest_class_count": int(train_counts.max()),
        "smallest_class_train": int(train_counts.idxmin()), "smallest_class_count": int(train_counts.min()),
        "exact_duplicate_files_within_train": exact_dup_train,
        "exact_duplicate_files_train_vs_test": exact_dup_train_test,
        "near_duplicate_images_sharing_dhash_across_different_train_tracks": near_dup_cross_track_images,
        "exact_duplicate_pairs_with_same_label": exact_pairs_same_label,
        "test_images_whose_dhash_appears_in_train": near_dup_train_test,
        "near_duplicate_test_train_pairs": len(near_pairs),
        "near_duplicate_test_train_pairs_same_label": near_pairs_same_label,
        "image_sizes": size_stats,
    }
    with open(TABLES_DIR / "dataset_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))

    # ---- Figures ----
    # 1) class distribution
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.bar(class_table["class_id"], class_table["train_images"], label="train")
    ax.bar(class_table["class_id"], class_table["test_images"], label="test", alpha=0.7)
    ax.set_xlabel("Class id"); ax.set_ylabel("Number of images")
    ax.set_title("GTSRB class distribution"); ax.legend()
    fig.tight_layout(); fig.savefig(FIGURES_DIR / "class_distribution.png", dpi=150); plt.close(fig)

    # 2) image size histogram
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(train["real_width"], bins=50, alpha=0.7, label="train width")
    ax.hist(test["real_width"], bins=50, alpha=0.7, label="test width")
    ax.set_xlabel("Width (pixels)"); ax.set_ylabel("Images"); ax.legend()
    ax.set_title("Original image widths")
    fig.tight_layout(); fig.savefig(FIGURES_DIR / "image_size_histogram.png", dpi=150); plt.close(fig)

    # 3) one example image per class
    fig, axes = plt.subplots(5, 9, figsize=(14, 8))
    for class_id, ax in zip(range(NUM_CLASSES), axes.flatten()):
        row = train[train["class_id"] == class_id].iloc[15]
        image = cv2.cvtColor(cv2.imread(row["path"]), cv2.COLOR_BGR2RGB)
        ax.imshow(image); ax.set_title(str(class_id), fontsize=9)
    for ax in axes.flatten():
        ax.axis("off")
    fig.suptitle("One training example per class (original size, uncropped)")
    fig.tight_layout(); fig.savefig(FIGURES_DIR / "sample_per_class.png", dpi=150); plt.close(fig)

    # 4) one full track (30 images of ONE physical sign)
    first_group = train["group_id"].iloc[0]
    track = train[train["group_id"] == first_group]
    fig, axes = plt.subplots(3, 10, figsize=(14, 4.5))
    for (_, row), ax in zip(track.iterrows(), axes.flatten()):
        ax.imshow(cv2.cvtColor(cv2.imread(row["path"]), cv2.COLOR_BGR2RGB)); ax.axis("off")
    fig.suptitle(f"One track = 30 images of the same physical sign (group {first_group})")
    fig.tight_layout(); fig.savefig(FIGURES_DIR / "example_track.png", dpi=150); plt.close(fig)

    print("Saved tables and figures.")


if __name__ == "__main__":
    main()
