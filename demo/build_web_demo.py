"""
build_web_demo.py
Prepares the phone version of the demo: a static page that runs the SAVED models inside the browser.
It only READS models/, results/ and data/processed/. Nothing is trained.

  weights : CNN as float16, linear SVM (scaler folded into the weights) as float32
  samples : 96 random test images, only as 32x32 model inputs (no original dataset files)

Run:  .venv\\Scripts\\python.exe -B demo\\build_web_demo.py
"""
import base64
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "demo")]
import numpy as np                              # noqa: E402
import pandas as pd                             # noqa: E402
import inference                                # noqa: E402
from config import CLASS_NAMES, DEGRADATIONS, FOG_AIRLIGHT, MODEL_SEEDS, PROCESSED_DIR, TABLES_DIR  # noqa: E402

SITE = ROOT / "docs"
N_SIGNS = 96                                    # 8 pages of 12


def blur_kernel(sigma):
    """The 8-bit fixed-point kernel of cv2.GaussianBlur for uint8 images."""
    n = int(round(sigma * 6 + 1)) | 1
    x = np.arange(n) - n // 2
    v = np.exp(-x * x / (2 * sigma * sigma)); v /= v.sum()
    k, err = [0] * n, 0.0
    for i in range(n // 2):
        a = v[i] * 256 + err; q = int(np.rint(a)); err = a - q
        k[i] = k[n - 1 - i] = q
    k[n // 2] = 256 - sum(k)
    return k


def main():
    SITE.mkdir(exist_ok=True)
    for seed in MODEL_SEEDS:
        net = inference.get_cnn(seed)
        weights = net.get_weights()
        assert [w.shape for w in weights] == [(3, 3, 3, 32), (32,), (3, 3, 32, 32), (32,), (3, 3, 32, 64), (64,),
                                              (3, 3, 64, 64), (64,), (4096, 128), (128,), (128, 43), (43,)]
        layers = [x for x in net.layers if x.get_weights()]
        assert [x.activation.__name__ for x in layers] == ["relu"] * 5 + ["softmax"]
        assert all(x.padding == "same" for x in layers[:4])
        np.concatenate([w.ravel() for w in weights]).astype("<f2").tofile(SITE / f"cnn_{seed}.bin")
        scaler, svm = (s for _, s in inference.get_svm(seed).steps)
        w = svm.coef_ / scaler.scale_
        b = svm.intercept_ - (w * scaler.mean_).sum(axis=1)
        np.concatenate([w.ravel(), b]).astype("<f4").tofile(SITE / f"svm_{seed}.bin")

    # a plain random draw from the official test set: no look at classes, quality or predictions
    test = np.load(PROCESSED_DIR / "gtsrb_32.npz", allow_pickle=True)
    chosen = np.random.default_rng(2026).choice(len(test["X_test"]), N_SIGNS, replace=False)
    samples = [{"class_id": int(test["y_test"][i]), "test_index": int(i),
                "rgb": base64.b64encode(test["X_test"][i].tobytes()).decode()} for i in chosen]

    table = pd.read_csv(TABLES_DIR / "test_results_summary.csv").fillna({"severity": "none"})
    measured = {}
    for r in table.itertuples():
        measured.setdefault(f"{r.condition}|{r.severity}", {})["svm" if r.model == "HOG+SVM" else "cnn"] = \
            [round(100 * r.macro_f1_mean, 1), round(100 * r.macro_f1_std, 1)]
    data = {"classes": CLASS_NAMES, "seeds": MODEL_SEEDS, "airlight": FOG_AIRLIGHT, "degradations": DEGRADATIONS,
            "blurKernels": {str(p): blur_kernel(p) for _, p in DEGRADATIONS["blur"]}, "samples": samples, "measured": measured}
    (SITE / "data.json").write_text(json.dumps(data), "utf8")
    for f in sorted(SITE.iterdir()):
        print(f"{f.name:<14}{f.stat().st_size / 1e6:6.2f} MB")


if __name__ == "__main__":
    main()
