# Evaluating the Robustness of Traffic Sign Recognition under Poor Visibility: A Comparative Study of SVM and CNN Models

MSc in AI and Data Analytics, Palestine Ahliya University. Course: Introduction to Deep Learning.
Student: **Raghad Alqam**. Course project #5: *Traffic Sign Recognition in Poor Visibility*.

**Research question.** How do Gaussian blur, reduced brightness and simulated fog affect the performance of a HOG + SVM model and a small CNN in traffic-sign recognition?

**What we do.** We train two models on GTSRB with the same track-aware split: a HOG + linear SVM baseline and a small Keras CNN.
We then test both on the official test set, first on clean images and then on 9 degraded copies (blur, darkness and fog, each at 3 severities).
The primary metric is Macro-F1. The full design was fixed before testing in [EXPERIMENT_PLAN.md](EXPERIMENT_PLAN.md).

## Run it in 3 steps (Windows, Python 3.13)

**1. Install** (from the project folder):
```powershell
py -3.13 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

**2. Get the data** (about 365 MB, downloaded once):
```powershell
.venv\Scripts\python.exe src\download_data.py
```
This downloads `GTSRB_Final_Training_Images.zip`, `GTSRB_Final_Test_Images.zip` and `GTSRB_Final_Test_GT.zip` from the official GTSRB mirror
(https://sid.erda.dk/public/archives/daaeac0d7ce1152aea9b61d9f1e19370/published-archive.html, linked from https://benchmark.ini.rub.de/gtsrb_dataset.html),
checks their SHA-256 checksums and unzips them into `data/raw/GTSRB_extracted/`. You can also download and unzip the three files by hand.

**3. Run the pipeline:**
```powershell
.venv\Scripts\python.exe src\run_all.py
```
This runs, in order: dataset checks → split + preprocessing → HOG+SVM → CNN → robustness evaluation → figures.
On an Intel i9-13900H CPU (no GPU) it took **36 minutes** (measured on 14-12-2026; a re-run from the raw images reproduced every reported number exactly). Results appear in `results/tables/` and `results/figures/`.

The six notebooks in `notebooks/` walk through the same steps with explanations and saved outputs.
`python src/make_final_submission.py` copies the paper, poster, code and results into `final_submission/`.

## Run the notebooks on Google Colab (optional, GPU)
The notebooks detect Colab automatically; nothing has to be edited.
1. Put the project folder `Traffic_Sign_Recognition_DL` in the root of **My Drive** (the contents of the code zip are enough).
2. Open a notebook from Drive with Google Colaboratory. For notebook 04 choose *Runtime → Change runtime type → T4 GPU*.
3. Run the setup cell and allow access to Google Drive. It installs `requirements_colab.txt` (Colab's own TensorFlow is kept, so the GPU works), downloads GTSRB once into `data/raw/zips/` on Drive and unzips it to Colab's local disk `/content/GTSRB_extracted`.

Models, checkpoints, logs and results are saved in the project folder on Drive. Missing models are trained automatically; existing ones are never overwritten. TensorFlow uses the GPU automatically when present. GPU runs may differ slightly from the CPU numbers reported in the paper.

## Poster Day demo: Smart Traffic Sign Recognition Simulator (optional)
This is an interactive page. A virtual car drives along a simulated road, and each traffic sign it reaches is cropped and classified **live** by the saved HOG + SVM and CNN models. The demo uses the same preprocessing and degradation functions and the same severities as the experiments.
- Start it with a double-click on `demo\RUN_DEMO.bat`, or with `.venv\Scripts\python.exe demo\server.py`. The browser opens at http://127.0.0.1:8765.
- You can choose the visibility condition, the severity, the model (HOG + SVM, CNN or both) and the seed (42 by default). Images can be illustrative examples, random official test images, or your own cropped sign.
- A dashboard shows the **saved** test results next to the single **live** prediction, and the two are clearly labelled.
- The demo needs the trained models in `models/` (step 3 above). It works offline, and it only reads research files: nothing is trained or changed.
- `demo/test_demo.py` checks that the demo predictions are identical to the predictions saved by the experiment.

Details are in [demo/README.md](demo/README.md), with an Arabic explanation in `demo/DEMO_EXPLANATION_AR.md`. The demo classifies cropped signs only. It does not detect signs in the scene, does not control the car, and shows nothing about real-world driving safety.

## Repository layout
| Path | Content |
|---|---|
| `src/config.py` | All paths and fixed settings (seeds, image size, HOG, CNN, degradation levels) |
| `src/download_data.py` | Downloads, checks (SHA-256) and unzips GTSRB |
| `src/notebook_utils.py` | Small helpers so the notebooks run locally and on Colab |
| `src/analyze_dataset.py` | Dataset checks (counts, balance, sizes, corrupt files, duplicates) |
| `src/prepare_data.py` | Track-aware train/validation split, ROI crop, resize to 32×32 |
| `src/hog_features.py`, `src/train_hog_svm.py` | Model 1: HOG + linear SVM (hinge loss, SGD) |
| `src/train_cnn.py` | Model 2: small CNN |
| `src/degradations.py` | Blur, darkness and fog functions |
| `src/evaluate_robustness.py` | Final test-set evaluation under 10 conditions |
| `src/make_figures.py` | Result figures |
| `notebooks/` | 01–06 educational notebooks (executed) |
| `results/` | Tables and figures used in the paper and poster |
| `demo/` | Poster Day demo: local web server, driving-scene page, live inference, checks |
| `EXPERIMENT_PLAN.md`, `EXPERIMENT_LOG.md` | Pre-registered plan and log of every run |
| `DATASET_DOSSIER.md` | Dataset documentation |
| `research/` | Verified literature, notes, PDFs |

## Results
Official GTSRB test set, Macro-F1 (%), mean ± std over 3 seeds. Full table: `results/tables/test_results_summary.csv`.

| Condition (severe level) | HOG + SVM | CNN |
|---|---|---|
| Clean | 87.5 ± 0.1 | **96.2 ± 0.4** |
| Gaussian blur σ = 2 | 51.6 (−35.9 pp) | **80.5** (−15.8 pp) |
| Brightness × 0.15 | 83.5 (−4.0 pp) | **85.3** (−10.9 pp) |
| Fog t = 0.3 | **86.4** (−1.1 pp) | 70.0 ± 10.2 (−26.2 pp) |

Main finding: the CNN is better on clean images and under blur, but much less robust to darkness and fog. Under severe fog the HOG + SVM is the better model. Higher clean accuracy did not mean higher robustness.

## Citation
If you use this code, cite the dataset:
> J. Stallkamp, M. Schlipsing, J. Salmen, C. Igel. The German Traffic Sign Recognition Benchmark: A multi-class classification competition. IEEE IJCNN 2011, pp. 1453–1460. doi:10.1109/IJCNN.2011.6033395

## License
Code: MIT License (see `LICENSE`). The GTSRB images are **not** included and are not covered by this license; they belong to their creators (INI, Ruhr-Universität Bochum) and are used for academic research with citation. The only exception is 12 small sign crops from the GTSRB test set in `demo/sample_images/`, kept for the demo. They are also covered by the GTSRB terms and this citation, not by the MIT License.

## Known limitations
- Degradations are **simulated** (mathematical blur, darkening and uniform fog). They are not recordings of real weather or night driving.
- German signs only, one dataset, cropped signs (no detection step).
- CPU-only training, a small tuning budget and one fixed CNN architecture. Results describe these two models, not every SVM or CNN.
- 8 official test images are byte-identical to training images; metrics are also reported without them.
- No claim about real-world driving safety.

## AI assistance
This project was developed with the help of an AI assistant (Claude, Anthropic). See [AI_USAGE_LOG.md](AI_USAGE_LOG.md) and [CONTRIBUTION_LOG.md](CONTRIBUTION_LOG.md).
