# Experiment Log

Every run is recorded here, including failed or repeated runs. Times are local (Windows laptop, CPU only).

| # | Date / time | Script | What | Result | Status |
|---|---|---|---|---|---|
| 1 | 2026-12-14 22:20 | `analyze_dataset.py` | Full dataset check | 51,839 images, 43 classes, 0 corrupt, 8 exact train/test duplicates | ✅ |
| 2 | 2026-12-14 22:22 | `analyze_dataset.py` (re-run) | Added duplicate-pair details | Same numbers + `exact_duplicates_train_vs_test.csv` | ✅ |
| 3 | 2026-12-14 22:23 | `prepare_data.py` | Track-aware split, ROI crop, 32×32 | train 31,349 / val 7,860 / test 12,630; 0 overlapping tracks | ✅ |
| 4 | 2026-12-14 22:25 | Git commit | Experiment plan committed **before** any model training/testing | commit "Stage 1 ..." | ✅ |
| 5 | 2026-12-14 22:25 | `train_hog_svm.py` | C ∈ {0.01, 0.1, 1}, then 3 seeds | *running* | 🔄 |
| 6 | queued | `train_cnn.py` | 3 seeds, early stopping | *queued after #5* | ⏳ |
