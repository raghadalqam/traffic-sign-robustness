# Experiment Plan (pre-specified)

**Written:** 2026-12-14, before any model was evaluated on the official test set.
**Status:** frozen. The plan was fixed in the local Git history before testing; it was not published in a public registry. Any later change is listed in the "Deviations" section at the bottom with a reason.

## 1. Research question
How do Gaussian blur, reduced brightness and simulated fog affect the traffic-sign
classification performance of a HOG + SVM baseline and a small CNN?

**Expected result (hypothesis, not a conclusion):** both models will lose performance as
degradation severity increases; the size of the drop may differ between models and between
degradation types. We do **not** assume the CNN is more robust.

## 2. Data
| Item | Decision |
|---|---|
| Dataset | GTSRB, official Final_Training (39,209) + Final_Test (12,630) |
| Train / validation | Track-aware `StratifiedGroupKFold` (5 folds, `shuffle=True`, `random_state=42`); fold 1 = validation |
| Split sizes | train 31,349 images (1,045 tracks) · val 7,860 images (262 tracks) · test 12,630 |
| Group id | `class_id + "_" + track_id` (one physical sign); 0 tracks overlap |
| Test set | Official test set, used **once**, after all model choices are frozen |
| Saved split | `data/processed/split_assignment.csv` |

## 3. Preprocessing (identical underlying samples for both models)
1. Crop each image to its annotated ROI (bounding box supplied by the dataset).
2. Resize to **32 × 32** with `cv2.INTER_AREA`, stored as uint8 RGB.
   *Justification:* median original size is 43 px, so 32 px keeps most detail without upsampling most images.
   32 × 32 is also the input size of the well-known GTSRB CNN of Sermanet & LeCun (2011), and it keeps CPU training feasible.
3. Model-specific steps only:
   - **HOG + SVM:** RGB → grayscale (HOG uses gradients of intensity), HOG features, `StandardScaler` fitted on **train only**.
   - **CNN:** RGB, pixel values divided by 255 (fixed constant, nothing is fitted).
4. **No data augmentation.** Augmenting with blur/brightness would leak the test conditions into training.
5. **Class imbalance:** no re-weighting or re-sampling (keeps both models simple and identical). Its effect is measured with Macro-F1 and per-class recall.

## 4. Models
### Model 1: HOG + linear SVM (baseline)
- HOG (`skimage.feature.hog`): 9 orientations, 4×4 pixels per cell, 2×2 cells per block, `L2-Hys` → 1,764 features.
- Classifier: `sklearn.svm.LinearSVC` (one-vs-rest, squared hinge loss). A linear SVM is chosen because an RBF SVM on 31k × 1,764 features is much slower on a laptop CPU.
  **→ changed to `SGDClassifier(loss="hinge")`, see Deviation D1.**
- Tuning budget: C ∈ {0.01, 0.1, 1.0}, picked by **validation Macro-F1** (seed 42). That C is then used for every seed. **→ alpha ∈ {1e-5, 1e-4, 1e-3} (D1).**

### Model 2: Small CNN (TensorFlow / Keras)
```
Input 32×32×3
Conv2D(32, 3×3, same, ReLU) → Conv2D(32, 3×3, same, ReLU) → MaxPool 2×2
Conv2D(64, 3×3, same, ReLU) → Conv2D(64, 3×3, same, ReLU) → MaxPool 2×2
Flatten → Dense(128, ReLU) → Dropout(0.5) → Dense(43, Softmax)
```
- Loss: sparse categorical cross-entropy · Optimizer: Adam, lr = 0.001 · batch 64.
- Max 30 epochs; **EarlyStopping** on validation loss, patience 5, `restore_best_weights=True`; ModelCheckpoint saves the best validation-loss model.
- No architecture search (fixed in advance, to keep the tuning budget small).

## 5. Seeds and repetitions
Each model is trained with seeds **42, 123, 2026** (the data split stays fixed, seed 42).
We report mean ± standard deviation over the 3 seeds. If time runs out, the limitation will be stated.

## 6. Robustness experiment (the additional experiment)
Applied to **copies** of the 32 × 32 RGB test images, after resizing, identically for both models.
All transforms are deterministic: every model sees exactly the same degraded pixels.
Results are rounded and clipped to uint8 (like a camera image).

| Condition | Formula | Mild | Moderate | Severe |
|---|---|---|---|---|
| Gaussian blur | `cv2.GaussianBlur(img, (0,0), sigma)` | σ = 1.0 | σ = 1.5 | σ = 2.0 |
| Reduced brightness | `img × factor` | 0.60 | 0.35 | 0.15 |
| Simulated fog | `img × t + A × (1 − t)`, A = 230 (uniform atmospheric-scattering model) | t = 0.7 | t = 0.5 | t = 0.3 |

Plus the original (clean) test set → 1 + 3 × 3 = **10 test conditions**.
These parameters were fixed **before** any test evaluation. They are simulations, not real weather.

## 7. Metrics
- **Primary metric: Macro-F1** (chosen before testing). Every class counts equally, which matters because the classes are imbalanced (ratio 10.7 : 1).
- Secondary: accuracy, per-class recall, confusion matrix.
- Robustness: **absolute drop in percentage points** = metric(clean) − metric(degraded).
- Sensitivity check: clean-test metrics also reported **without** the 8 test images that are byte-identical to training images (see DATASET_DOSSIER.md).

## 8. Stopping rules
- CNN: early stopping (above). Maximum 30 epochs per run.
- A run is called "failed" if validation Macro-F1 < 0.50 or training crashes. It is logged in EXPERIMENT_LOG.md and not hidden.
- No further tuning after test evaluation.

## 9. Compute environment
Windows 11, Intel i9-13900H (14 cores / 20 threads), 16 GB RAM, Python 3.13.7, TensorFlow 2.22 (CPU only:
native Windows TensorFlow ≥ 2.11 cannot use the RTX 4050 GPU). Exact versions: `requirements.txt`.

## Deviations
| # | Date | Change | Reason | Made before test evaluation? |
|---|---|---|---|---|
| D1 | 2026-12-14 22:50 | SVM solver: `LinearSVC` (liblinear) → `SGDClassifier(loss="hinge", penalty="l2")`, still a **linear SVM** (same objective: hinge loss + L2 penalty), one-vs-rest, trained by stochastic gradient descent. Tuning grid C ∈ {0.01, 0.1, 1} replaced by the equivalent regularisation grid **alpha ∈ {1e-5, 1e-4, 1e-3}** (3 values, same budget), max 1,000 epochs, tol 1e-3. | Measured cost: liblinear did not finish the first C value in 23 min on the full data. On a 1/8 subset (3,919 images), the primal solver needed 393 s for a single fit, which extrapolates to several hours for the 6 planned fits. | **Yes.** No model had been evaluated on validation or test when this was changed. |
| D2 | 2026-12-14 22:50 | The CNN and SVM trainings ran **at the same time** (not one after the other, as planned) | Time saving after D1 | Yes. Training times reported are therefore approximate (shared CPU). |

**Approval:** the student (Raghad Alqam) reviewed and approved Deviation D1 and the overall design on 2026-12-14, after the results were reported to her in chat.
