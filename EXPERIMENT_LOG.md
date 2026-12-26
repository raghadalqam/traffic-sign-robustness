# Experiment Log

Every run is recorded here, including failed or repeated runs. Times are local (Windows laptop, CPU only).

| # | Date / time | Script | What | Result | Status |
|---|---|---|---|---|---|
| 1 | 2026-12-14 22:20 | `analyze_dataset.py` | Full dataset check | 51,839 images, 43 classes, 0 corrupt, 8 exact train/test duplicates | ✅ |
| 2 | 2026-12-14 22:22 | `analyze_dataset.py` (re-run) | Added duplicate-pair details | Same numbers + `exact_duplicates_train_vs_test.csv` | ✅ |
| 3 | 2026-12-14 22:23 | `prepare_data.py` | Track-aware split, ROI crop, 32×32 | train 31,349 / val 7,860 / test 12,630; 0 overlapping tracks | ✅ |
| 4 | 2026-12-14 22:25 | Git commit | Experiment plan committed **before** any model training/testing | commit "Stage 1 ..." | ✅ |
| 5 | 2026-12-14 22:25 | `train_hog_svm.py` (LinearSVC) | C ∈ {0.01, 0.1, 1}, then 3 seeds | **Stopped manually at 22:49** after 23 min without finishing the first C value (no results produced) | ❌ too slow |
| 5a | 2026-12-14 22:39 | diagnostic | LinearSVC on a 1/8 subset (3,919 images), dual solver | >10 min, stopped | ❌ |
| 5b | 2026-12-14 22:50 | diagnostic | LinearSVC primal solver, parallel one-vs-rest (8 jobs), 1/8 subset, C=0.1 | 393 s for one fit (481 iterations); extrapolated: hours for full data | ❌ too slow |
| 5c | 2026-12-14 22:52 | diagnostic | Random data 2000×1764, 5 classes: LinearSVC dual 19.5 s, primal 69 s (200 iters, not converged) vs SGDClassifier hinge 0.7 s | Decision D1: switch to SGD linear SVM | ✅ |
| 6 | 2026-12-14 22:49 | `train_cnn.py` | 3 seeds, early stopping (started automatically after #5 was stopped) | Validation Macro-F1: seed 42 = 0.9820 (best epoch 8 of 13), seed 123 = 0.9704 (11/16), seed 2026 = 0.9803 (13/18). **Mean 0.9776 ± 0.0063.** Training 199 / 238 / 293 s (CPU shared with #7). 595,531 trainable parameters | ✅ |
| 7 | 2026-12-14 22:55 | `train_hog_svm.py` (SGD hinge) | Tuning (seed 42): alpha 1e-5 → 0.8881, **1e-4 → 0.8896**, 1e-3 → 0.8848 validation Macro-F1. Chosen alpha = 1e-4 | Final seeds: 42 = 0.8896, 123 = 0.8903, 2026 = 0.8871. **Mean 0.8890 ± 0.0017.** HOG extraction (train+val) 61 s; each fit 34–41 s | ✅ |
| 8 | 2026-12-14 23:05 | notebooks 03, 04 | Executed with saved models | No errors | ✅ |
| — | 2026-12-14 23:06 | **Models frozen** | All 6 models saved and committed; no further training or tuning after this point | | 🔒 |
| 9 | 2026-12-14 23:10 | `evaluate_robustness.py` | **Official test set, run once**, 10 conditions × 2 models × 3 seeds | Clean Macro-F1: CNN 96.2 ± 0.4, SVM 87.5 ± 0.1. Severe drops (pp): blur CNN 15.8 / SVM 35.9; dark 10.9 / 4.0; fog 26.2 / 1.1. Full table: `results/tables/test_results_summary.csv` | ✅ |
| 10 | 2026-12-14 23:12 | `make_figures.py`, notebooks 05–06 | Figures and error analysis | No errors | ✅ |
| 11 | 2026-12-14 23:16–23:52 | `run_all.py` in a **separate copy** of the code + raw data (reproducibility check, after the results were final) | Whole pipeline from raw images: analysis, split, both models retrained from scratch, the same frozen test protocol, figures. Nothing was chosen from this run; the submitted results were not overwritten | Split, processed arrays, dataset summary: **identical**. Validation and test Macro-F1 for every model, seed and condition: **identical** (difference 0.0000). CNN best epochs identical (8 / 11 / 13). Total time **35.9 min** (CPU; partly shared with notebook execution) | ✅ reproducible |
| 12 | 2026-12-14 23:30 | notebooks 01–06 | Re-executed after adding local/Colab support (no change to any analysis) | No errors; same outputs | ✅ |

**Surprises (recorded as required by the course):**
1. Under fog the simple HOG + SVM was almost unaffected, while the CNN dropped strongly; under severe fog the SVM beat the CNN for every seed.
2. The CNN's seed variance grows from 0.4 pp (clean) to 10.2 pp (severe fog).
3. The 8 duplicated test images had almost no effect on Macro-F1 (< 0.01 pp on clean images, at most 0.07 pp over all conditions and seeds).
