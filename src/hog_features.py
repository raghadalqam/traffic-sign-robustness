"""
hog_features.py
Turn images into HOG feature vectors for the SVM.

HOG = Histogram of Oriented Gradients. For every small cell (4x4 pixels) it counts
in which directions the edges point (9 direction bins). Neighbouring cells are grouped
into blocks (2x2 cells) and normalised, so the features depend on edge SHAPE more than
on absolute brightness.
For a 32x32 image: 8x8 cells -> 7x7 block positions -> 7*7*2*2*9 = 1764 numbers.
"""
import numpy as np
import cv2
from skimage.feature import hog

from config import HOG_ORIENTATIONS, HOG_PIXELS_PER_CELL, HOG_CELLS_PER_BLOCK


def extract_hog_features(images_rgb):
    """images_rgb: uint8 array (N, 32, 32, 3)  ->  float32 array (N, 1764)."""
    features = []
    for image in images_rgb:
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)   # HOG works on intensity
        vector = hog(gray,
                     orientations=HOG_ORIENTATIONS,
                     pixels_per_cell=HOG_PIXELS_PER_CELL,
                     cells_per_block=HOG_CELLS_PER_BLOCK,
                     block_norm="L2-Hys")
        features.append(vector)
    return np.array(features, dtype=np.float32)
