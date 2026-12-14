"""
data_utils.py
Simple functions to read GTSRB annotations and images.
No classes, only plain functions, so every step is easy to follow.
"""
import numpy as np
import pandas as pd
import cv2

from config import TRAIN_IMAGES_DIR, TEST_IMAGES_DIR, TEST_GT_CSV, NUM_CLASSES


def load_train_annotations():
    """Read the 43 training CSV files and return ONE table (DataFrame).

    Each row = one training image. Extra columns we add:
      path      : full path of the image file
      track_id  : first part of the filename (XXXXX in XXXXX_YYYYY.ppm)
      group_id  : "class_track" -> unique id of one physical traffic sign
    """
    tables = []
    for class_id in range(NUM_CLASSES):
        class_dir = TRAIN_IMAGES_DIR / f"{class_id:05d}"
        csv_path = class_dir / f"GT-{class_id:05d}.csv"
        table = pd.read_csv(csv_path, sep=";")
        table["path"] = [str(class_dir / name) for name in table["Filename"]]
        tables.append(table)

    annotations = rename_columns(pd.concat(tables, ignore_index=True))
    annotations["track_id"] = annotations["filename"].str.split("_").str[0]
    annotations["group_id"] = (annotations["class_id"].astype(str) + "_"
                               + annotations["track_id"])
    return annotations


def load_test_annotations():
    """Read the official test ground-truth CSV (12,630 rows)."""
    annotations = rename_columns(pd.read_csv(TEST_GT_CSV, sep=";"))
    annotations["path"] = [str(TEST_IMAGES_DIR / name) for name in annotations["filename"]]
    return annotations


def load_image(path, x1, y1, x2, y2, size):
    """Read one image, crop it to the sign's bounding box (ROI), resize it.

    Returns a uint8 RGB array with shape (size, size, 3).
    """
    image_bgr = cv2.imread(path)                      # OpenCV reads in BGR order
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    cropped = image_rgb[y1:y2 + 1, x1:x2 + 1]          # keep only the sign
    resized = cv2.resize(cropped, (size, size), interpolation=cv2.INTER_AREA)
    return resized


def load_images(annotations, size):
    """Load all images listed in an annotation table into one NumPy array."""
    images = np.zeros((len(annotations), size, size, 3), dtype=np.uint8)
    for i, row in enumerate(annotations.itertuples(index=False)):
        images[i] = load_image(row.path, row.roi_x1, row.roi_y1,
                               row.roi_x2, row.roi_y2, size)
    return images


def rename_columns(table):
    """Give the CSV columns simple Python-friendly names."""
    return table.rename(columns={
        "Filename": "filename", "Width": "width", "Height": "height",
        "Roi.X1": "roi_x1", "Roi.Y1": "roi_y1", "Roi.X2": "roi_x2", "Roi.Y2": "roi_y2",
        "ClassId": "class_id",
    })
