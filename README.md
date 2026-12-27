# Traffic Sign Classification under Simulated Poor Visibility

**A robustness comparison of HOG + SVM and a small CNN on GTSRB**

![Python 3.13](https://img.shields.io/badge/Python-3.13-blue) ![TensorFlow 2.22](https://img.shields.io/badge/TensorFlow-2.22-orange) ![License: MIT](https://img.shields.io/badge/Code%20license-MIT-green)

Raghad Alqam, M.Sc. in Artificial Intelligence and Data Analytics, Palestine Ahliya University.
Course project for *Introduction to Deep Learning*, December 2026.

![Test Macro-F1 of both models under blur, reduced brightness and fog](results/figures/macro_f1_vs_severity.png)

**[Try the demo in your browser](https://raghadalqam.github.io/traffic-sign-robustness/)**: it works on a phone, nothing to install.

## At a glance
| | |
|---|---|
| **Question** | How do blur, darkness and fog affect a classical model and a small CNN? |
| **Design** | Same data split, same degraded images, 3 seeds, 10 test conditions fixed before testing |
| **Clean images** | CNN **96.2** vs. HOG + SVM 87.5 (Macro-F1, %) |
| **Severe blur** | CNN **80.5** vs. HOG + SVM 51.6 |
| **Severe darkness** | CNN 85.3 vs. HOG + SVM 83.5: comparable |
| **Severe fog** | HOG + SVM **86.4** vs. CNN 70.0 |

**Main finding.** The CNN is better on clean and blurred images, but under severe simulated fog the simpler HOG + SVM model is better than all three CNN seeds. High performance on clean images does not guarantee robustness.

## Contents
[Research question](#research-question) · [Dataset](#dataset) · [Method](#method) · [Models](#models) · [Results](#results) · [Run it](#run-it-in-3-steps) · [Colab](#google-colab) · [Demo](#interactive-demo) · [Limitations](#known-limitations) · [Citation](#citation-and-license) · [AI assistance](#ai-assistance-disclosure)

## Research question
> How do Gaussian blur, reduced brightness and simulated fog affect the Macro-F1 of a HOG + SVM model and a small CNN in traffic sign classification?

**Hypothesis, written before testing:** both models lose performance as the degradation becomes stronger, but the size of the loss may differ between the models and the degradation types.

The contribution is a controlled comparison, not a new model.

## Dataset
[German Traffic Sign Recognition Benchmark (GTSRB)](https://benchmark.ini.rub.de/gtsrb_dataset.html): cropped photos of real German traffic signs in 43 classes.

| Set | Images | Tracks | Use |
|---|---|---|---|
| Training | 31,349 | 1,045 | train the models |
| Validation | 7,860 | 262 | choose settings, stop training |
| Official test | 12,630 | not given | final evaluation only |

- **Track-aware split.** A track is a series of about 30 images of one physical sign. No track is in both training and validation.
- **Class imbalance** is 10.7 : 1, so the main metric is Macro-F1.
- **Duplicates.** Eight test images are exact copies of training images. Without them, Macro-F1 changes by at most 0.07 percentage points (pp).
- **The dataset is not included here.** `src/download_data.py` downloads it from the official archive and checks it.

Details: [DATASET_DOSSIER.md](DATASET_DOSSIER.md).

## Method
```mermaid
flowchart LR
    A[GTSRB<br>43 classes] --> B[Track-aware split<br>31,349 / 7,860]
    B --> C[Crop and resize<br>32 x 32]
    C --> D[HOG + linear SVM<br>3 seeds]
    C --> E[Small CNN<br>3 seeds]
    D --> F[Official test set<br>clean + 9 degraded copies]
    E --> F
    F --> G[Macro-F1<br>and error analysis]
```

1. Crop each image to the sign and resize it to 32 × 32.
2. Train both models on the same clean training images, with seeds 42, 123 and 2026. No data augmentation.
3. Test the final models on the official test set: once clean, and on nine degraded copies.

| Degradation | Operation | Mild | Moderate | Severe |
|---|---|---|---|---|
| Gaussian blur | Gaussian filter with σ (pixels) | 1.0 | 1.5 | 2.0 |
| Reduced brightness | image × f | 0.60 | 0.35 | 0.15 |
| Simulated fog | image × t + 230 × (1 − t) | 0.7 | 0.5 | 0.3 |

All levels were fixed before testing: see [EXPERIMENT_PLAN.md](EXPERIMENT_PLAN.md). All runs, also the failed ones, are in [EXPERIMENT_LOG.md](EXPERIMENT_LOG.md).

![Four test images in the ten test conditions](results/figures/degradation_examples.png)

## Models
| | HOG + linear SVM | Small CNN |
|---|---|---|
| Input | 32 × 32 grayscale | 32 × 32 RGB, divided by 255 |
| Features | HOG: 9 bins, 4 × 4 cells, 2 × 2 blocks, 1,764 values | learned from pixels |
| Structure | standardised features, linear SVM trained with SGD (hinge loss) | 2 × Conv 32, pooling, 2 × Conv 64, pooling, Dense 128, dropout 0.5, softmax |
| Trainable parameters | one linear classifier per class | 595,531 |
| Setting chosen on validation data | α = 0.0001 from three values | epoch with the lowest validation loss |

Both models are trained from scratch. No pretrained model is used.

## Results
Official test set, Macro-F1 in %, mean ± standard deviation over three seeds. In brackets: change from the clean result in pp.

| Condition | HOG + SVM | CNN |
|---|---|---|
| Clean | 87.5 ± 0.1 | **96.2 ± 0.4** |
| Blur, mild | 83.7 ± 0.1 (−3.8) | **95.0 ± 0.4** (−1.2) |
| Blur, moderate | 67.9 ± 0.1 (−19.6) | **90.7 ± 1.8** (−5.6) |
| Blur, severe | 51.6 ± 0.0 (−35.9) | **80.5 ± 3.5** (−15.8) |
| Darkness, mild | 87.2 ± 0.1 (−0.3) | **96.0 ± 0.4** (−0.3) |
| Darkness, moderate | 86.7 ± 0.0 (−0.8) | **94.2 ± 0.8** (−2.1) |
| Darkness, severe | 83.5 ± 0.1 (−4.0) | 85.3 ± 3.8 (−10.9) |
| Fog, mild | 87.4 ± 0.0 (−0.1) | **93.9 ± 1.2** (−2.4) |
| Fog, moderate | 87.1 ± 0.1 (−0.4) | 85.7 ± 5.1 (−10.5) |
| Fog, severe | **86.4 ± 0.0** (−1.1) | 70.0 ± 10.2 (−26.2) |

Bold marks the better model. No model is marked where the difference is smaller than the standard deviation between CNN seeds; there, the two models are comparable.

- **Blur** harms the SVM more than the CNN.
- **Darkness and fog** harm the CNN more than the SVM.
- **The CNN is less stable in fog:** the three seeds reach 71.8, 79.2 and 59.1 under severe fog.

A possible explanation, which was not tested: HOG block normalisation reduces the effect of brightness and contrast changes, while this CNN receives pixels without contrast normalisation.

![Recall of each class on clean images and under severe fog](results/figures/per_class_recall.png)

Accuracy, per-class recall, confusion matrices and all predictions are in [`results/`](results).

## Run it in 3 steps
Tested on Windows 11 with Python 3.13. Open PowerShell in the repository folder.

**1. Install the libraries**
```powershell
py -3.13 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

**2. Download the dataset** (about 365 MB, only once)
```powershell
.venv\Scripts\python.exe src\download_data.py
```

**3. Run the full pipeline**
```powershell
.venv\Scripts\python.exe src\run_all.py
```
This runs the dataset checks, split, both trainings, the robustness test and the figures. It took about 36 minutes on an Intel i9-13900H laptop without a GPU. It **replaces** the saved files in `results/`.

On Linux or macOS, use `python3.13 -m venv .venv` and `.venv/bin/python` instead (not tested).

**The original model files are not included.** Step 3 creates them in `models/`. Only the compact weights of the browser demo are in `docs/`. A full second run on the original computer gave identical results; other hardware or library versions can give small differences. The predictions of the original models are in `results/test_predictions.npz`, so the results can be checked without training.

## Notebooks
The six notebooks in [`notebooks/`](notebooks) explain the same steps and contain their saved outputs. The explanations are in Arabic; the code is in English.
```powershell
.venv\Scripts\python.exe -m notebook notebooks
```

## Google Colab
The notebooks contain a set-up cell for Colab. **This path has not been tested on Colab yet.**

1. In a new Colab notebook, copy the repository to your Drive. The folder name must be `Traffic_Sign_Recognition_DL`:
   ```python
   from google.colab import drive
   drive.mount("/content/drive")
   !git clone https://github.com/raghadalqam/traffic-sign-robustness.git /content/drive/MyDrive/Traffic_Sign_Recognition_DL
   ```
2. In Google Drive, open a notebook from `Traffic_Sign_Recognition_DL/notebooks` with Google Colaboratory.
3. For notebook 04 (CNN training), choose **Runtime > Change runtime type > GPU**.
4. Run the cells in order. The notebooks download the data and create missing models.

## Interactive demo
### In the browser
**https://raghadalqam.github.io/traffic-sign-robustness/**

Choose a test sign, add blur, darkness or fog, and compare both models. The saved models run on the visitor's own device; nothing is uploaded. The page shows 96 images drawn at random from the test set, as 32 × 32 model inputs. On 1,000 test images in all 10 conditions with 3 seeds (30,000 predictions per model), the browser version gave the saved HOG + SVM prediction every time and a different CNN prediction 3 times.

The files are in [`docs/`](docs); [`demo/build_web_demo.py`](demo/build_web_demo.py) creates the weights and `data.json` from the trained models.

### On your computer
A local web page with a simulated road scene. It classifies cropped signs with the trained models and shows the effect of blur, darkness and fog. It does not detect signs and does not drive.

This demo needs the dataset and the trained models, so run the three steps above first. Then:
```powershell
.venv\Scripts\python.exe demo\make_demo_samples.py
.venv\Scripts\python.exe demo\server.py
```
Open http://127.0.0.1:8765. The first command creates the 12 example images from the test set; they are not included in this repository. More information: [demo/README.md](demo/README.md).

## Repository structure
| Path | Content |
|---|---|
| `src/config.py` | The one configuration file: seeds, image size, HOG, CNN and degradation settings |
| `src/download_data.py`, `src/analyze_dataset.py`, `src/prepare_data.py` | Download, dataset checks, split and preprocessing |
| `src/train_hog_svm.py`, `src/train_cnn.py` | Training |
| `src/degradations.py`, `src/evaluate_robustness.py` | Degradations and final test |
| `src/make_figures.py`, `src/make_paper_figures.py` | Figures and error-analysis tables |
| `notebooks/` | Six executed notebooks |
| `results/` | Saved tables, figures and predictions; the main table is `results/tables/test_results_summary.csv` |
| `logs/`, `models/` | Training logs and model settings |
| `demo/` | Interactive demo for a computer |
| `docs/` | Browser demo (GitHub Pages) |
| `REFERENCES.md`, `CITATION.cff` | References and citation file |
| `CONTRIBUTION_LOG.md`, `AI_USAGE_LOG.md` | Contributions and use of AI |

**Git history.** The commits keep their original dates, messages and author. Before publication the history was filtered: paper and poster drafts, study material, course files, copyrighted articles, dataset image galleries and personal file paths were removed, so the commit IDs differ from the local repository.

## Known limitations
- The degradations are simulated. They are not real weather or real night images.
- One dataset with German, cropped signs. Detection in a full scene is not studied.
- Two small models with little tuning and different inputs. The results are not general rules for all SVMs or CNNs.
- Three seeds and no significance test.
- The results do not show that either model is safe for real driving.

## Citation and license
To cite this project, use [CITATION.cff](CITATION.cff). Please also cite the dataset:

> J. Stallkamp, M. Schlipsing, J. Salmen, and C. Igel, "The German Traffic Sign Recognition Benchmark: A multi-class classification competition," in *Proc. Int. Joint Conf. Neural Networks (IJCNN)*, 2011, pp. 1453–1460, doi: [10.1109/IJCNN.2011.6033395](https://doi.org/10.1109/IJCNN.2011.6033395).

All references are in [REFERENCES.md](REFERENCES.md).

The code has an [MIT License](LICENSE). The license does not cover GTSRB. No explicit license was found on the official dataset pages (last checked on 2026-12-26); they ask users to cite the paper above. The data is therefore used only for study and with citation, and the dataset files are not redistributed. A small number of low-resolution example images remain in the figures and notebook outputs, and 96 images of 32 × 32 pixels are in the browser demo, only to explain the method and the errors. They belong to the dataset authors and will be removed on request.

## AI assistance disclosure
The author selected the research topic, defined project requirements, approved the experimental design, manually revised the manuscript, and approved the final corrections. Claude (Anthropic) was extensively used: it suggested the experimental design, implemented most of the code, ran the experiments, searched the literature, and drafted the analysis, the manuscript, and the poster. ChatGPT (OpenAI) was used for conceptual explanation, research guidance, code understanding, and paper review. HumanizeAI was used for language revision of the manuscript, including rewording of sentences. The author is solely responsible for the content of the paper, results interpretation, and conclusions.

See [AI_USAGE_LOG.md](AI_USAGE_LOG.md).
