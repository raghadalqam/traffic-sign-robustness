"""
notebook_utils.py
Small helpers used by the notebooks, so that the same notebook works locally and on Google Colab.
"""
import subprocess
import sys

from config import PROJECT_DIR, PROCESSED_DIR, IMAGE_SIZE
from download_data import ensure_dataset


def run_script(name, *arguments):
    """Run one of our scripts in src/ and print its output live inside the notebook."""
    command = [sys.executable, "-u", str(PROJECT_DIR / "src" / name)] + [str(a) for a in arguments]
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in process.stdout:
        print(line, end="")
    if process.wait() != 0:
        raise RuntimeError(f"{name} failed (see the output above).")


def ensure_processed_data():
    """Make sure data/processed/gtsrb_32.npz exists; create it if it is missing."""
    if (PROCESSED_DIR / f"gtsrb_{IMAGE_SIZE}.npz").exists():
        print("Processed data found.")
        return
    ensure_dataset()
    run_script("prepare_data.py")


def show_device():
    """Print whether TensorFlow can use a GPU (CNN training is much faster on a GPU)."""
    import tensorflow as tf
    gpus = tf.config.list_physical_devices("GPU")
    print("TensorFlow", tf.__version__, "| GPU:", gpus[0].name if gpus else "none (training will use the CPU)")
    return len(gpus) > 0
