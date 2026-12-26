# Smart Traffic Sign Recognition Simulator (Poster Day demo)

An interactive, educational demo of the research project
*Traffic Sign Classification under Simulated Poor Visibility: A Robustness Comparison of HOG + SVM and a Small CNN*.

A virtual car drives along a simulated road. When a traffic sign comes close, the **cropped sign image**
is sent to the **real saved models** (HOG + SVM and CNN), after the **same degradation function used in
the experiments** (blur, low brightness or fog at the experiment's mild / moderate / severe settings).
A dashboard next to it shows the **saved aggregate test results** of the study.

> **What it is not:** the models classify cropped sign images. They do not detect signs in the scene,
> do not control the car and make no driving decisions. Weather is simulated; nothing here shows
> real-world driving safety.

## Start the demo

**Option 1:** double-click `demo\RUN_DEMO.bat`.

**Option 2:** from the project folder, run:
```
.venv\Scripts\python.exe demo\server.py
```
The browser opens at http://127.0.0.1:8765 after about 10 seconds, while the 6 saved models load.
To stop the demo, close the black console window (or press Ctrl+C in it).

Requirements: the project's `.venv`, the GTSRB data and the trained models in `models/` (main README, steps 1 to 3).
The 12 example images are not in this repository. Create them once with `.venv\Scripts\python.exe demo\make_demo_samples.py`.
No internet, no paid service and no new Python package are needed: the server uses Python's
built-in `http.server`. The random-test-image option also needs the GTSRB test images in `data/raw/`
(main README, step 2).

## How to use it on Poster Day
| Control | What it does |
|---|---|
| **Start / Pause** (Space) | The car drives; it slows down at each sign, the sign is classified, then it drives on |
| **Next sign** (N) | Brings the next sign to the camera and classifies it at once |
| **Reset** (R) | Back to the start |
| **Visibility condition** + **Severity** | Changes the scene and re-runs the models on the current sign |
| **Model** | HOG + SVM, CNN, or Compare both (side by side) |
| **Trained model seed** | 42 (default), 123 or 2026: the three models trained in the study |
| **Sign images** | 12 illustrative examples, a random image of the official test set, or your own cropped sign |
| **Full screen** (F) | Presentation mode |

Every prediction shows: the original crop, the degraded 32×32 image the model receives, the ground
truth (if known), the predicted class, correct/incorrect, the inference time, and
- **CNN:** softmax confidence and top-3 probabilities;
- **HOG + SVM:** the decision score and the margin to the second class. These are **not probabilities**:
  a linear SVM trained with hinge loss gives no probability estimates, so none are shown.

The dashboard below shows the **measured** results (Macro-F1, mean ± std over 3 seeds, on all 12,630
test images) read from `results/tables/test_results_summary.csv`. It is labelled MEASURED so that it is not
confused with the **live** prediction for one image.

## Illustrative examples
`sample_images/` holds 12 sign crops from the official GTSRB test set (one per well-known class),
created by `make_demo_samples.py` with a fixed rule: crop width ≥ 50 px (visible on screen), then a
random pick with seed 2026. **The models were not run when choosing them**, so they were not picked
because they are easy. They are examples, **not evidence of model performance**; the dashboard
shows the real performance. (With seed 42, clean images: 11 of 12 correct for each model.)

## Files
| File | Purpose |
|---|---|
| `server.py` | Small local web server; answers the page's requests (`/api/predict`, `/api/results`, ...) |
| `inference.py` | Loads the saved models and runs them, using the project's own functions from `src/` |
| `make_demo_samples.py` | Creates the images in `sample_images/` (run once) |
| `test_demo.py` | Automatic checks (see below) |
| `web/` | The page: `index.html`, `style.css`, `scene.js` (road scene), `charts.js` (results), `app.js` (connects everything) |
| `RUN_DEMO.bat` | Double-click launcher |

## Checks
```
.venv\Scripts\python.exe demo\test_demo.py
```
The checks confirm the following:
- All 6 saved models load.
- The demo's 32×32 input is pixel-identical to the research data.
- The severities equal `src/config.py`.
- The demo predictions are **identical to the predictions saved by the experiment**
  (`results/test_predictions.npz`). This holds for the 12 examples and for 200 random test images, under all
  10 conditions, both models and all 3 seeds (12,720 comparisons).
- The web API works for every condition, both models, a random test image and an upload.

Result on 18-12-2026: all checks passed. Inference takes about 5 ms per model per image on the laptop CPU.

Speed note: the demo turns off TensorFlow's oneDNN optimisation (`TF_ENABLE_ONEDNN_OPTS=0`, set in
`inference.py`). It is designed for large batches and made a single image about 70× slower here.
It only changes the order of floating-point additions; the checks above confirm that every predicted
class stays identical to the research results.

## What the demo never changes
The demo only **reads** `models/`, `results/tables/`, `src/` and the test images. It does not train,
and it does not write to any research file. Uploaded images go to a temporary file and are deleted
immediately.
