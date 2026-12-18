"""
test_demo.py
Automatic checks for the Poster Day demo. Run:  .venv\\Scripts\\python.exe demo\\test_demo.py

1. Both saved models (all 3 seeds) load.
2. The demo preprocessing gives exactly the same 32x32 pixels as the research data
   (data/processed/gtsrb_32.npz) for every demo sample.
3. The severities used in the demo are the ones in src/config.py (the experiment settings).
4. Demo predictions are identical to the research predictions saved in
   results/test_predictions.npz for the same image, condition, model and seed.
   (This proves the demo shows real model inference, not invented answers.)
5. The HTTP API answers for every condition and for both models.
"""
import json
import sys
import threading
import time
import urllib.request
from pathlib import Path

import numpy as np

DEMO_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(DEMO_DIR))
import inference                                                    # noqa: E402
from config import PROCESSED_DIR, RESULTS_DIR, DEGRADATIONS, MODEL_SEEDS, IMAGE_SIZE  # noqa: E402

SAMPLES = json.loads((DEMO_DIR / "sample_images" / "samples.json").read_text())["samples"]
CONDITIONS = [("clean", "none")] + [(c, s) for c, levels in DEGRADATIONS.items() for s, _ in levels]


def check(name, ok):
    print(("PASS  " if ok else "FAIL  ") + name)
    if not ok:
        raise SystemExit(1)


def main():
    start = time.time()
    inference.load_all_models()
    check(f"models loaded: {sorted(inference._models)}", len(inference._models) == 2 * len(MODEL_SEEDS))

    data = np.load(PROCESSED_DIR / f"gtsrb_{IMAGE_SIZE}.npz", allow_pickle=True)
    X_test = data["X_test"]
    same = [np.array_equal(inference.prepare_image(DEMO_DIR / "sample_images" / s["file"]),
                           X_test[s["test_index"]]) for s in SAMPLES]
    check(f"demo preprocessing == research arrays for {sum(same)}/{len(SAMPLES)} samples", all(same))

    check("severity parameters == config.DEGRADATIONS",
          all(inference.condition_parameter(c, s) == p
              for c, levels in DEGRADATIONS.items() for s, p in levels))

    saved = np.load(RESULTS_DIR / "test_predictions.npz")
    compared = mismatches = 0
    for sample in SAMPLES:
        image32 = X_test[sample["test_index"]]
        for condition, severity in CONDITIONS:
            for seed in MODEL_SEEDS:
                result = inference.run_models(image32, condition, severity, ["svm", "cnn"], seed,
                                              sample["class_id"])
                for short, long in [("svm", "HOG+SVM"), ("cnn", "CNN")]:
                    research = int(saved[f"{long}|{condition}|{severity}|{seed}"][sample["test_index"]])
                    compared += 1
                    mismatches += result["predictions"][short]["class_id"] != research
    check(f"demo predictions == saved research predictions ({compared - mismatches}/{compared})",
          mismatches == 0)

    # the same check on 200 random test images (not only the 12 illustrative ones)
    indexes = np.random.default_rng(0).choice(len(X_test), 200, replace=False)
    compared = mismatches = 0
    for index in indexes:
        for condition, severity in CONDITIONS:
            for seed in MODEL_SEEDS:
                result = inference.run_models(X_test[index], condition, severity, ["svm", "cnn"], seed)
                for short, long in [("svm", "HOG+SVM"), ("cnn", "CNN")]:
                    compared += 1
                    mismatches += (result["predictions"][short]["class_id"]
                                   != int(saved[f"{long}|{condition}|{severity}|{seed}"][index]))
    check(f"200 random test images: demo == saved research predictions ({compared - mismatches}/{compared})",
          mismatches == 0)

    # ---- HTTP API ----
    import os
    os.environ["DEMO_NO_BROWSER"] = "1"
    import server
    httpd = server.ThreadingHTTPServer(("127.0.0.1", 8766), server.DemoHandler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()

    def post(path, payload):
        request = urllib.request.Request("http://127.0.0.1:8766" + path, json.dumps(payload).encode(),
                                         {"Content-Type": "application/json"})
        return json.loads(urllib.request.urlopen(request).read())

    info = json.loads(urllib.request.urlopen("http://127.0.0.1:8766/api/info").read())
    check(f"/api/info ({len(info['samples'])} samples, test set available: {info['test_set_available']})",
          len(info["samples"]) == len(SAMPLES))
    results = json.loads(urllib.request.urlopen("http://127.0.0.1:8766/api/results").read())
    check(f"/api/results ({len(results['summary'])} summary rows)", len(results["summary"]) == 20)
    page = urllib.request.urlopen("http://127.0.0.1:8766/").read().decode()
    check("index page served", "Smart Traffic Sign Recognition Simulator" in page)

    times = []
    for condition, severity in CONDITIONS:
        answer = post("/api/predict", {"source": "sample", "sample_id": 0, "condition": condition,
                                       "severity": severity, "models": ["svm", "cnn"], "seed": 42})
        times += [answer["predictions"]["svm"]["time_ms"], answer["predictions"]["cnn"]["time_ms"]]
        ok = set(answer["predictions"]) == {"svm", "cnn"} and answer["severity"] == severity
        check(f"/api/predict {condition}/{severity}: SVM={answer['predictions']['svm']['class_name']}, "
              f"CNN={answer['predictions']['cnn']['class_name']} "
              f"({answer['predictions']['cnn']['confidence']:.2f})", ok)
    single = post("/api/predict", {"source": "sample", "sample_id": 1, "condition": "fog",
                                   "severity": "severe", "models": ["cnn"], "seed": 123})
    check("single-model request returns only that model, seed 123",
          list(single["predictions"]) == ["cnn"] and single["seed"] == 123)
    if info["test_set_available"]:
        picked = post("/api/test_image", {})
        answer = post("/api/predict", {"source": "test", "test_index": picked["test_index"],
                                       "condition": "dark", "severity": "moderate",
                                       "models": ["svm", "cnn"], "seed": 2026})
        research = int(saved[f"CNN|dark|moderate|2026"][picked["test_index"]])
        check(f"random test image {picked['test_index']} via API matches research prediction",
              answer["predictions"]["cnn"]["class_id"] == research)
    upload = base64_png(DEMO_DIR / "sample_images" / SAMPLES[2]["file"])
    answer = post("/api/predict", {"source": "upload", "image": upload, "condition": "blur",
                                   "severity": "mild", "models": ["svm", "cnn"], "seed": 42})
    check("upload works (ground truth unknown -> correct = None)",
          answer["ground_truth"] is None and answer["predictions"]["svm"]["correct"] is None)
    httpd.shutdown()
    print(f"inference time per model: median {np.median(times):.1f} ms, max {max(times):.1f} ms")
    print(f"all checks passed in {time.time() - start:.0f} s")


def base64_png(path):
    import base64
    return "data:image/png;base64," + base64.b64encode(Path(path).read_bytes()).decode()


if __name__ == "__main__":
    main()
