"""
config.py
Central place for all paths and fixed experiment settings.
Every other script imports from here, so one change here changes the whole project.
"""
import os
from pathlib import Path

# ---------- Paths ----------
# All paths are built from the project folder, so the code works on Windows, Linux and Colab.
PROJECT_DIR = Path(__file__).resolve().parent.parent
# Folder with the unzipped GTSRB files. Default: data/raw/GTSRB_extracted.
# The environment variable GTSRB_RAW_DIR can point somewhere else (the notebooks use
# /content/GTSRB_extracted on Google Colab, because reading 50,000 small files from Drive is slow).
RAW_ROOT = Path(os.environ.get("GTSRB_RAW_DIR", PROJECT_DIR / "data" / "raw" / "GTSRB_extracted"))
RAW_DIR = RAW_ROOT / "GTSRB"
TRAIN_IMAGES_DIR = RAW_DIR / "Final_Training" / "Images"
TEST_IMAGES_DIR = RAW_DIR / "Final_Test" / "Images"
TEST_GT_CSV = RAW_ROOT / "GT-final_test.csv"

PROCESSED_DIR = PROJECT_DIR / "data" / "processed"
MODELS_DIR = PROJECT_DIR / "models"
RESULTS_DIR = PROJECT_DIR / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
TABLES_DIR = RESULTS_DIR / "tables"
LOGS_DIR = PROJECT_DIR / "logs"

# ---------- Fixed settings (decided BEFORE looking at test results) ----------
NUM_CLASSES = 43
IMAGE_SIZE = 32            # all images are resized to IMAGE_SIZE x IMAGE_SIZE
SPLIT_SEED = 42            # seed used to create the train/validation split
VALIDATION_FOLDS = 5       # 1 of 5 folds (about 20% of tracks) becomes validation
MODEL_SEEDS = [42, 123, 2026]   # each model is trained once per seed

# HOG settings (scikit-image)
HOG_ORIENTATIONS = 9
HOG_PIXELS_PER_CELL = (4, 4)
HOG_CELLS_PER_BLOCK = (2, 2)

# Linear SVM trained with SGD (hinge loss). alpha = regularisation strength
# (alpha is roughly 1 / (C * number_of_samples): small alpha = large C).
# Values tried on the validation set (small tuning budget, 3 values).
SVM_ALPHA_VALUES = [1e-5, 1e-4, 1e-3]
SVM_MAX_EPOCHS = 1000      # upper limit; SGD stops earlier when the loss stops improving

# CNN training settings
CNN_BATCH_SIZE = 64
CNN_MAX_EPOCHS = 30
CNN_LEARNING_RATE = 0.001
CNN_EARLY_STOP_PATIENCE = 5

# Robustness conditions: name -> list of (severity_name, parameter)
# blur: Gaussian sigma in pixels (on the 32x32 image)
# dark: brightness multiplication factor
# fog: transmission t in  I_fog = I * t + A * (1 - t)
DEGRADATIONS = {
    "blur": [("mild", 1.0), ("moderate", 1.5), ("severe", 2.0)],
    "dark": [("mild", 0.6), ("moderate", 0.35), ("severe", 0.15)],
    "fog":  [("mild", 0.7), ("moderate", 0.5), ("severe", 0.3)],
}
FOG_AIRLIGHT = 230         # brightness of the fog "veil" (0-255)

# 43 GTSRB class names (official class ids 0..42)
CLASS_NAMES = [
    "Speed limit 20", "Speed limit 30", "Speed limit 50", "Speed limit 60",
    "Speed limit 70", "Speed limit 80", "End of speed limit 80", "Speed limit 100",
    "Speed limit 120", "No passing", "No passing for trucks", "Right-of-way at next intersection",
    "Priority road", "Yield", "Stop", "No vehicles", "Trucks prohibited", "No entry",
    "General caution", "Dangerous curve left", "Dangerous curve right", "Double curve",
    "Bumpy road", "Slippery road", "Road narrows on the right", "Road work",
    "Traffic signals", "Pedestrians", "Children crossing", "Bicycles crossing",
    "Beware of ice/snow", "Wild animals crossing", "End of all limits", "Turn right ahead",
    "Turn left ahead", "Ahead only", "Go straight or right", "Go straight or left",
    "Keep right", "Keep left", "Roundabout mandatory", "End of no passing",
    "End of no passing for trucks",
]
