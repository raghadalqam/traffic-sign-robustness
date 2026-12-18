"""
make_demo_samples.py
Copies a few ILLUSTRATIVE sign crops from the official GTSRB test set into demo/sample_images/
so the demo works reliably on Poster Day.

Selection rule (fixed in advance, NOT based on the models' predictions):
  * one image for each class in DEMO_CLASSES (well-known signs that visitors recognise)
  * only images whose sign crop is at least MIN_SIZE pixels wide (so they are visible on screen)
  * among those, one is picked at random with a fixed seed (2026)
The models are never run here, so the samples were not chosen because they are easy.
They are examples, NOT evidence of model performance (see results/tables/ for that).

Run once:  .venv\\Scripts\\python.exe demo\\make_demo_samples.py
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

DEMO_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(DEMO_DIR.parent / "src"))
from config import CLASS_NAMES                 # noqa: E402
from data_utils import load_test_annotations   # noqa: E402

DEMO_CLASSES = [14, 13, 1, 2, 5, 17, 12, 18, 25, 28, 33, 40]
MIN_SIZE = 50
SELECTION_SEED = 2026
OUT_DIR = DEMO_DIR / "sample_images"


def main():
    OUT_DIR.mkdir(exist_ok=True)
    test = load_test_annotations()
    test["crop_width"] = test["roi_x2"] - test["roi_x1"] + 1
    rng = np.random.default_rng(SELECTION_SEED)
    samples = []
    for class_id in DEMO_CLASSES:
        candidates = test[(test["class_id"] == class_id) & (test["crop_width"] >= MIN_SIZE)]
        row = candidates.iloc[rng.integers(len(candidates))]
        image = cv2.imread(row["path"])                                   # BGR, original size
        crop = image[row["roi_y1"]:row["roi_y2"] + 1, row["roi_x1"]:row["roi_x2"] + 1]
        name = f"test_{Path(row['filename']).stem}_class{class_id:02d}.png"
        cv2.imwrite(str(OUT_DIR / name), crop)                            # PNG = lossless
        samples.append({"id": len(samples), "file": name, "test_filename": row["filename"],
                        "test_index": int(row.name), "class_id": class_id,
                        "class_name": CLASS_NAMES[class_id],
                        "crop_size": [int(crop.shape[1]), int(crop.shape[0])]})
        print(f"{class_id:2d} {CLASS_NAMES[class_id]:<35} {row['filename']}  {crop.shape[1]}x{crop.shape[0]}")

    info = {"note": "Illustrative examples from the official GTSRB test set. Chosen by a fixed rule "
                    "(class list, crop width >= 50 px, random pick with seed 2026) WITHOUT running the "
                    "models. Not evidence of general model performance.",
            "selection_seed": SELECTION_SEED, "min_crop_width": MIN_SIZE, "samples": samples}
    with open(OUT_DIR / "samples.json", "w") as f:
        json.dump(info, f, indent=2)


if __name__ == "__main__":
    main()
