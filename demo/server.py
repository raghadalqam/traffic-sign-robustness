"""
server.py
Local web server for the "Smart Traffic Sign Recognition Simulator" (Poster Day demo).

It uses only the Python standard library (http.server), so no new packages are needed.
The browser page (demo/web/) asks this server for predictions; the server runs the REAL
saved models through demo/inference.py and sends the answer back as JSON.

Start:  .venv\\Scripts\\python.exe demo\\server.py        (or double-click demo\\RUN_DEMO.bat)
Then open http://127.0.0.1:8765  (the browser opens automatically)

The server only READS research files (models, result tables, test images).
Uploaded images are kept in a temporary file for a moment and deleted at once.
"""
import base64
import json
import os
import random
import tempfile
import threading
import webbrowser
from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

import inference
from config import CLASS_NAMES, DEGRADATIONS, MODEL_SEEDS, TABLES_DIR, TEST_IMAGES_DIR, TEST_GT_CSV
from data_utils import load_test_annotations

HOST, PORT = "127.0.0.1", 8765
DEMO_DIR = Path(__file__).resolve().parent
WEB_DIR = DEMO_DIR / "web"
SAMPLES_DIR = DEMO_DIR / "sample_images"
SAMPLES = json.loads((SAMPLES_DIR / "samples.json").read_text())["samples"]
MODEL_LOCK = threading.Lock()      # one prediction at a time (simple and safe)

# official test annotations (only needed for "random test image"; optional)
TEST_TABLE = load_test_annotations() if TEST_GT_CSV.exists() and TEST_IMAGES_DIR.exists() else None
RESULTS_SUMMARY = pd.read_csv(TABLES_DIR / "test_results_summary.csv")
RESULTS_PER_SEED = pd.read_csv(TABLES_DIR / "test_results_per_seed.csv")
PER_CLASS_RECALL = pd.read_csv(TABLES_DIR / "test_per_class_recall.csv")


# ---------------------------------------------------------------- small helpers
def png_base64(image_rgb):
    """RGB uint8 array -> base64 PNG text that the browser can show."""
    ok, buffer = cv2.imencode(".png", cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR))
    return "data:image/png;base64," + base64.b64encode(buffer.tobytes()).decode()


def read_crop(source, payload):
    """Return (original crop RGB for display, 32x32 model input, true class or None, label)."""
    if source == "sample":
        sample = SAMPLES[int(payload["sample_id"])]
        path = SAMPLES_DIR / sample["file"]
        crop = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
        return crop, inference.prepare_image(path), sample["class_id"], f"Test image {sample['test_filename']}"

    if source == "test":
        row = TEST_TABLE.iloc[int(payload["test_index"])]
        roi = (row["roi_x1"], row["roi_y1"], row["roi_x2"], row["roi_y2"])
        full = cv2.cvtColor(cv2.imread(row["path"]), cv2.COLOR_BGR2RGB)
        crop = full[roi[1]:roi[3] + 1, roi[0]:roi[2] + 1]
        return crop, inference.prepare_image(row["path"], roi), int(row["class_id"]), f"Test image {row['filename']}"

    if source == "upload":
        data = base64.b64decode(payload["image"].split(",")[-1])
        handle, temp_path = tempfile.mkstemp(suffix=".png")        # system temp folder
        try:
            with os.fdopen(handle, "wb") as f:
                f.write(data)
            image = cv2.imread(temp_path)
            if image is None:
                raise ValueError("The uploaded file is not an image OpenCV can read.")
            crop = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            model_input = inference.prepare_image(temp_path)
        finally:
            os.remove(temp_path)
        return crop, model_input, None, "Uploaded image"
    raise ValueError(f"Unknown source {source}")


def measured_recall(true_class, condition, severity, seed):
    """Research result (official test set): recall of this class under this condition."""
    if true_class is None:
        return None
    rows = PER_CLASS_RECALL[(PER_CLASS_RECALL["class_id"] == true_class)
                           & (PER_CLASS_RECALL["condition"] == condition)
                           & (PER_CLASS_RECALL["severity"] == severity)
                           & (PER_CLASS_RECALL["seed"] == seed)]
    return {("svm" if r.model == "HOG+SVM" else "cnn"): float(r.recall) for r in rows.itertuples()}


# ---------------------------------------------------------------- API answers
def api_info():
    return {"class_names": CLASS_NAMES, "seeds": MODEL_SEEDS, "default_seed": inference.DEFAULT_SEED,
            "degradations": {name: [{"severity": s, "parameter": p} for s, p in levels]
                             for name, levels in DEGRADATIONS.items()},
            "samples": SAMPLES, "test_set_available": TEST_TABLE is not None,
            "test_set_size": 0 if TEST_TABLE is None else len(TEST_TABLE)}


def api_results():
    """Aggregate research results exactly as saved in results/tables/ (no new numbers)."""
    summary = RESULTS_SUMMARY.fillna({"parameter": 0}).to_dict(orient="records")
    per_seed = RESULTS_PER_SEED[["model", "condition", "severity", "seed", "macro_f1",
                                 "accuracy"]].to_dict(orient="records")
    return {"source": "results/tables/test_results_summary.csv and test_results_per_seed.csv",
            "summary": summary, "per_seed": per_seed}


def api_test_image(payload):
    """Pick one image of the official test set (random or by index) for the road scene."""
    if TEST_TABLE is None:
        raise ValueError("The GTSRB test images are not on this computer (see README).")
    index = payload.get("test_index")
    index = random.randrange(len(TEST_TABLE)) if index is None else int(index)
    crop, _, true_class, label = read_crop("test", {"test_index": index})
    return {"test_index": index, "class_id": true_class, "class_name": CLASS_NAMES[true_class],
            "label": label, "crop": png_base64(crop)}


def api_predict(payload):
    condition = payload.get("condition", "clean")
    severity = payload.get("severity", "none") if condition != "clean" else "none"
    seed = int(payload.get("seed", inference.DEFAULT_SEED))
    models = [m for m in payload.get("models", ["svm", "cnn"]) if m in ("svm", "cnn")]
    if seed not in MODEL_SEEDS:
        raise ValueError(f"Seed {seed} has no saved model.")

    crop, image32, true_class, label = read_crop(payload["source"], payload)
    with MODEL_LOCK:
        result = inference.run_models(image32, condition, severity, models, seed, true_class)
    return {
        "label": label,
        "original": png_base64(crop),
        "model_input": png_base64(image32),
        "degraded": png_base64(result.pop("degraded")),
        "ground_truth": None if true_class is None else {"class_id": true_class,
                                                         "class_name": CLASS_NAMES[true_class]},
        "measured_class_recall": measured_recall(true_class, condition, severity, seed),
        **result,
    }


# ---------------------------------------------------------------- HTTP handling
class DemoHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(WEB_DIR), **kwargs)

    def end_headers(self):                                     # always send the newest page files
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def send_json(self, data, status=200):
        body = json.dumps(data).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/api/info":
            return self.send_json(api_info())
        if self.path == "/api/results":
            return self.send_json(api_results())
        if self.path.startswith("/samples/"):                  # sample crops for the road scene
            file = SAMPLES_DIR / Path(self.path).name
            if file.suffix == ".png" and file.exists():
                body = file.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "image/png")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                return self.wfile.write(body)
        return super().do_GET()                                # files in demo/web/

    def do_POST(self):
        try:
            length = int(self.headers.get("Content-Length", 0))
            payload = json.loads(self.rfile.read(length) or b"{}")
            if self.path == "/api/predict":
                return self.send_json(api_predict(payload))
            if self.path == "/api/test_image":
                return self.send_json(api_test_image(payload))
            return self.send_json({"error": "unknown address"}, 404)
        except Exception as error:                             # show the problem in the page
            return self.send_json({"error": str(error)}, 400)

    def log_message(self, format, *args):                     # keep the console quiet
        if self.path.startswith("/api/predict"):
            print("prediction request:", self.command, self.path)


def main():
    print("Loading the saved models (HOG+SVM and CNN, seeds", MODEL_SEEDS, ") ...")
    inference.load_all_models()
    print("Models loaded. No training happens in this demo.")
    server = ThreadingHTTPServer((HOST, PORT), DemoHandler)
    url = f"http://{HOST}:{PORT}"
    print(f"Demo running at {url}   (close this window or press Ctrl+C to stop)")
    if os.environ.get("DEMO_NO_BROWSER") != "1":
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("Demo stopped.")


if __name__ == "__main__":
    main()
