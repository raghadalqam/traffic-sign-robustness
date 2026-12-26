# Dataset Dossier: German Traffic Sign Recognition Benchmark (GTSRB)

Structure follows the instructor's "Dataset Dossier" slide (items 01–06) plus the "Before training" checks.
All numbers below were **measured by `src/analyze_dataset.py` and `src/prepare_data.py`** (outputs in `results/tables/`), not copied from the literature.

## 01. Source, owner, version, access date
| Item | Value |
|---|---|
| Name | German Traffic Sign Recognition Benchmark (GTSRB), final release |
| Owner / creators | Real-Time Computer Vision group, Institut für Neuroinformatik (INI), Ruhr-Universität Bochum: J. Stallkamp, M. Schlipsing, J. Salmen, C. Igel |
| Official page | https://benchmark.ini.rub.de/gtsrb_dataset.html (on 2026-12-14 it redirected to the maintainer's page https://github.com/houbensebastian/GermanTrafficSignBenchmarks) |
| Download host | Official mirror linked from that page: `https://sid.erda.dk/public/archives/daaeac0d7ce1152aea9b61d9f1e19370/` |
| Files used | `GTSRB_Final_Training_Images.zip` (276,294,756 B), `GTSRB_Final_Test_Images.zip` (88,978,620 B), `GTSRB_Final_Test_GT.zip` (99,620 B). The two test file sizes match the host's file list. |
| Archive date on host | 2019-05-10 (files themselves dated 2010–2011) |
| Version | "Final" training set (= online-competition training + test data) and official final test set, IJCNN 2011 |
| Access / download date | 2026-12-14 |
| Integrity | SHA-256 checksums in `src/download_data.py` (the host publishes no checksums, so these are for our own reproducibility) |

**Citation (required by the maintainers):**
J. Stallkamp, M. Schlipsing, J. Salmen, C. Igel. *The German Traffic Sign Recognition Benchmark: A multi-class classification competition.* Proc. IEEE IJCNN, pp. 1453–1460, 2011. doi:10.1109/IJCNN.2011.6033395.
Full description: J. Stallkamp et al., *Man vs. computer: Benchmarking machine learning algorithms for traffic sign recognition*, Neural Networks 32, 2012. doi:10.1016/j.neunet.2012.02.016.

## 02. License and permitted use
- The official page and the bundled readme files contain **no explicit license text** (checked 2026-12-14).
- The maintainers publish the data openly for "computer vision and machine learning research" and ask users to cite the papers above. The test readme says results published on GTSRB must use the final test set only for final testing, which is what we do.
- **Our use:** non-commercial academic coursework, with citation, without redistributing the images. The raw data is **not** included in our repository; the README links to the official source instead.
- **Remaining uncertainty (documented honestly):** because there is no formal license, any use beyond academic research (e.g., commercial use or redistribution) would need permission from the owners. This is not a blocker for a course project.

## 03. What each example represents and how labels were created
- One example = one RGB image of **one** real traffic sign, cropped from video recorded while driving in Germany (Stallkamp et al., 2012, Sec. 3).
- Each image has a 10% margin (at least 5 px) around the sign, and the CSV gives the exact sign bounding box (ROI).
- Labels: one of **43 classes** (class id 0–42). They were created by **semi-automatic annotation with human operators** using the NISYS ADAF software (Stallkamp et al., 2012, Sec. 3.1).
- **Tracks:** a track is the sequence of images of **one physical sign** captured as the car passes it. In the final dataset each track holds 30 images (sampled at equal intervals from longer tracks), and each physical sign appears only once (Stallkamp et al., 2012, Sec. 3.2).
  Filenames are `TTTTT_NNNNN.ppm` (track number, then image number). Track numbers restart in every class, so a unique group id is `class_id + "_" + track_id`.

## 04. Inputs, target labels, missing data, class balance (measured)
| Check | Training | Test |
|---|---|---|
| Images | **39,209** | **12,630** |
| Total | **51,839** (matches the expected number) | |
| Classes present | 43 | 43 |
| File format | PPM P6 for all files | PPM P6 for all files |
| Corrupted / unreadable files | 0 | 0 |
| Missing labels | 0 | 0 |
| Labels outside 0–42 | 0 | 0 |
| Width × height in CSV ≠ real size | 0 | 0 |
| Image width (min / median / max) | 25 / 43 / 243 px | 25 / 43 / 266 px |
| Image height (min / median / max) | 25 / 43 / 225 px | 25 / 43 / 232 px |
| Tracks | 1,307 (29–30 images each, mostly 30) | no track information (shuffled on purpose) |

**Class imbalance:** the largest training class is 2 "Speed limit 50" (2,250 images) and the smallest are class 0 "Speed limit 20", 19 and 37 (210 images each), a **ratio of 10.7 : 1**. Speed-limit signs make up about a third of the data. The test set has similar proportions. Per-class counts: `results/tables/class_distribution.csv`; figure: `results/figures/class_distribution.png`.
→ This is why **Macro-F1** (every class has equal weight) is the primary metric.

Class names (0–42) are listed in `src/config.py` and `results/tables/class_distribution.csv`.

## 05. Split and duplicate checks
### Our split (track-aware)
| Split | Images | Tracks | Classes |
|---|---|---|---|
| Train | 31,349 | 1,045 | 43 |
| Validation | 7,860 | 262 | 43 |
| Test (official, untouched until final evaluation) | 12,630 | not available | 43 |

- Method: `sklearn.model_selection.StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)`; fold 1 = validation. Groups = physical-sign tracks, stratified by class.
- **Overlapping tracks between train and validation: 0** (checked with an `assert` in the code).
- Why: images in one track are very similar. A random image-level split would put the same physical sign in train and validation and give an over-optimistic validation score (data leakage). The dataset authors made their own train/test split in the same way: "taking into account class and track membership" (Stallkamp et al., 2012, Sec. 3.2).
- The split is written to `data/processed/split_assignment.csv` by `src/prepare_data.py`; per-class counts: `results/tables/split_class_counts.csv`.

### Duplicates (measured)
| Check | Result |
|---|---|
| Byte-identical files inside training set | 0 |
| **Test images byte-identical to a training image** | **8** (all class 14 "Stop", all from training track `14_00023`; same label). List: `results/tables/exact_duplicates_train_vs_test.csv` |
| Training images sharing a 64-bit perceptual hash (dHash) with an image from a *different* track | 238 |
| Test images whose dHash appears in training | 128 (172 hash matches, 104 with the same label) |

**Interpretation.**
- The 8 exact duplicates are unexpected, because the authors state that each physical sign appears only once. They are a small data-integrity issue (0.06% of the test set). We **keep the official test set unchanged**, so our results stay comparable with other GTSRB work, and we also report all metrics **without these 8 images** as a sensitivity check (`results/tables/test_results_per_seed.csv`).
- The dHash matches are only *candidates*. A 64-bit hash of a tiny, low-contrast image often collides for images that merely look similar (e.g., dark, blurry signs); 68 of the 172 matches even have different labels. We do not treat them as proven duplicates.
- Within-track near-duplicates are expected by design; the track-aware split handles them.

## 06. Known limits, sensitive content, possible bias
- **Geography and time:** German signs only, recorded around 2010 with one camera setup. Results may not transfer to other countries' sign designs, other cameras or other years.
- **Visibility conditions are not labelled.** The data contains natural low light, blur and low contrast, but there is no "fog" or "night" label. This is why our poor-visibility conditions are **simulated**, and simulated degradation is not the same as real fog, rain or night driving.
- **Cropped signs only:** the task is classification of already-detected signs. Detection failures are not studied.
- **Class imbalance (10.7 : 1)** may bias models toward frequent classes (speed limits).
- **Low resolution:** half of the images are ≤ 43 px wide, so fine details (e.g., digits in speed limits) are hard to see even for humans (Stallkamp et al., 2012, Sec. 7.5).
- **Privacy / sensitive content:** images are tight crops around signs; no faces or licence plates are the subject of the images. No personal data is used.
- **Ethics of use:** a benchmark result does not show that a system is safe for real driving. We make no such claim.

## Before-training checks (instructor slide 08)
| Check | Status |
|---|---|
| Integrity: duplicates and labels checked | ✅ see above |
| Test set kept separate | ✅ used only in `src/evaluate_robustness.py`, after models were frozen |
| Preprocessing fitted on training data only | ✅ StandardScaler (SVM) fitted on train; CNN uses a fixed /255 |
| Representation: class balance inspected | ✅ ratio 10.7 : 1, Macro-F1 chosen |
| Privacy | ✅ no personal data |
| Validity: one main metric matching the question | ✅ Macro-F1, fixed in EXPERIMENT_PLAN.md before testing |
| Stop conditions (no lawful access / target leakage / test used for tuning) | None triggered. The 8 duplicates are not target leakage into inputs; they are reported. |

## Representative samples
The first two files are not in the public repository, because GTSRB has no explicit license. `src/analyze_dataset.py` creates them.
- `results/figures/sample_per_class.png`: one image per class
- `results/figures/example_track.png`: one complete track (30 images of the same physical sign)
- `results/figures/image_size_histogram.png`: original image sizes
