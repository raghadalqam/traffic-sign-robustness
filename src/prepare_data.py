"""
prepare_data.py
Step 2: create the track-aware train/validation split and the resized image arrays.

Why track-aware? The 30 images of one track show the SAME physical sign.
If some go to training and others to validation, validation becomes too easy
(the model has already "seen" that sign) -> optimistic, leaky estimate.
StratifiedGroupKFold keeps every track (group) completely on one side
and keeps the class proportions similar on both sides.

The official test set is NOT split, NOT used for any decision; it is only resized.

Run:  python src/prepare_data.py
"""
import json

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

from config import (IMAGE_SIZE, SPLIT_SEED, VALIDATION_FOLDS, PROCESSED_DIR, TABLES_DIR)
from data_utils import load_train_annotations, load_test_annotations, load_images


def make_track_aware_split(annotations):
    """Return a list 'train'/'val' for every training image."""
    splitter = StratifiedGroupKFold(n_splits=VALIDATION_FOLDS, shuffle=True,
                                    random_state=SPLIT_SEED)
    # we only need the FIRST of the 5 folds: ~80% train, ~20% validation
    train_index, val_index = next(splitter.split(
        X=np.zeros(len(annotations)), y=annotations["class_id"],
        groups=annotations["group_id"]))
    split = np.array(["train"] * len(annotations), dtype=object)
    split[val_index] = "val"
    return split


def main():
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    train_all = load_train_annotations()
    test = load_test_annotations()

    train_all["split"] = make_track_aware_split(train_all)

    # ---- Safety check: no track is on both sides ----
    train_groups = set(train_all.loc[train_all["split"] == "train", "group_id"])
    val_groups = set(train_all.loc[train_all["split"] == "val", "group_id"])
    overlap = train_groups & val_groups
    assert len(overlap) == 0, "Leakage: a track appears in train AND validation!"

    # save the split so anyone can reproduce it exactly
    train_all[["filename", "class_id", "track_id", "group_id", "split"]].to_csv(
        PROCESSED_DIR / "split_assignment.csv", index=False)

    # per-class counts in each split
    counts = (train_all.groupby(["class_id", "split"]).size().unstack(fill_value=0))
    counts["test"] = test["class_id"].value_counts().sort_index()
    counts.to_csv(TABLES_DIR / "split_class_counts.csv")

    split_info = {
        "method": "StratifiedGroupKFold (scikit-learn), first of 5 folds used as validation",
        "group": "group_id = class_id + '_' + track_id (one physical sign)",
        "seed": SPLIT_SEED,
        "train_images": int((train_all["split"] == "train").sum()),
        "val_images": int((train_all["split"] == "val").sum()),
        "test_images": len(test),
        "train_tracks": len(train_groups),
        "val_tracks": len(val_groups),
        "overlapping_tracks": len(overlap),
        "classes_in_val": int(train_all.loc[train_all["split"] == "val", "class_id"].nunique()),
        "image_size": IMAGE_SIZE,
        "crop": "each image cropped to its annotated ROI before resizing (cv2.INTER_AREA)",
    }
    with open(TABLES_DIR / "split_info.json", "w") as f:
        json.dump(split_info, f, indent=2)
    print(json.dumps(split_info, indent=2))

    # ---- Load + resize images (uint8, 0-255). Normalisation happens later per model ----
    train_part = train_all[train_all["split"] == "train"]
    val_part = train_all[train_all["split"] == "val"]
    np.savez_compressed(
        PROCESSED_DIR / f"gtsrb_{IMAGE_SIZE}.npz",
        X_train=load_images(train_part, IMAGE_SIZE), y_train=train_part["class_id"].values,
        X_val=load_images(val_part, IMAGE_SIZE), y_val=val_part["class_id"].values,
        X_test=load_images(test, IMAGE_SIZE), y_test=test["class_id"].values,
        test_filenames=test["filename"].values,
    )
    print("Saved", PROCESSED_DIR / f"gtsrb_{IMAGE_SIZE}.npz")


if __name__ == "__main__":
    main()
