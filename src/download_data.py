"""
download_data.py
Downloads the official GTSRB files (only if they are missing), checks them, and unzips them.
Works the same on Windows, Linux and Google Colab.

Run:  python src/download_data.py

Where the files go:
- zip files  -> data/raw/zips/          (kept, so they are downloaded only once)
- images     -> RAW_ROOT from config.py (data/raw/GTSRB_extracted/ by default;
                on Colab the notebooks point it to /content/GTSRB_extracted, a fast local disk)
"""
import hashlib
import urllib.request
import zipfile

from config import PROJECT_DIR, RAW_ROOT, TRAIN_IMAGES_DIR, TEST_IMAGES_DIR, TEST_GT_CSV

# Official mirror, linked from https://benchmark.ini.rub.de/gtsrb_dataset.html
BASE_URL = "https://sid.erda.dk/public/archives/daaeac0d7ce1152aea9b61d9f1e19370/"
ZIPS_DIR = PROJECT_DIR / "data" / "raw" / "zips"

# SHA-256 of the files we downloaded on 2026-12-14 (used to detect broken downloads)
FILES = {
    "GTSRB_Final_Training_Images.zip": "d32ac4b5fa9a1cbd1994768413902e8193599d9434cf0a8eb9cfd00a6d3a290c",
    "GTSRB_Final_Test_Images.zip": "48ba6fab7e877eb64eaf8de99035b0aaecfbc279bee23e35deca4ac1d0a837fa",
    "GTSRB_Final_Test_GT.zip": "f94e5a7614d75845c74c04ddb26b8796b9e483f43541dd95dd5b726504e16d6d",
}


def sha256_of(path):
    """SHA-256 checksum of a file, read in 1 MB pieces."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for piece in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(piece)
    return digest.hexdigest()


def download_zip(name):
    """Download one zip file if it is not already there, then check its checksum."""
    ZIPS_DIR.mkdir(parents=True, exist_ok=True)
    path = ZIPS_DIR / name
    if not path.exists():
        print(f"Downloading {name} ...", flush=True)
        urllib.request.urlretrieve(BASE_URL + name, path)
    if sha256_of(path) != FILES[name]:
        path.unlink()   # remove the broken file so the next run downloads it again
        raise RuntimeError(f"{name}: checksum does not match. The file was deleted; run again.")
    print(f"{name}: OK ({path.stat().st_size / 1e6:.0f} MB)")
    return path


def dataset_is_ready():
    """True if the extracted images and the test labels are already in place."""
    return TRAIN_IMAGES_DIR.exists() and TEST_IMAGES_DIR.exists() and TEST_GT_CSV.exists()


def ensure_dataset():
    """Make sure the GTSRB images are ready to use (download + unzip only what is missing)."""
    if dataset_is_ready():
        print("Dataset found in", RAW_ROOT)
        return
    RAW_ROOT.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        path = download_zip(name)
        print(f"Unzipping {name} ...", flush=True)
        with zipfile.ZipFile(path) as z:
            z.extractall(RAW_ROOT)
    if not dataset_is_ready():
        raise RuntimeError("Unzipping finished but the expected folders are missing.")
    print("Dataset ready in", RAW_ROOT)


if __name__ == "__main__":
    ensure_dataset()
