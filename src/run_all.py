"""
run_all.py
Runs the whole pipeline in the correct order (step 3 of the README).

Run:  python src/run_all.py
"""
import subprocess
import sys
import time
from pathlib import Path

SRC = Path(__file__).resolve().parent
STEPS = ["analyze_dataset.py", "prepare_data.py", "train_hog_svm.py",
         "train_cnn.py", "evaluate_robustness.py", "make_figures.py", "make_paper_figures.py"]

start = time.time()
for step in STEPS:
    print(f"\n===== Running {step} =====", flush=True)
    result = subprocess.run([sys.executable, str(SRC / step)])
    if result.returncode != 0:
        sys.exit(f"Step {step} failed. Stopping.")
print(f"\nAll steps finished in {(time.time() - start) / 60:.1f} minutes.")
