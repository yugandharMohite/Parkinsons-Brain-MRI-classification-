"""
download_dataset.py
--------------------
Downloads the Parkinson's Disease fMRI + Images dataset from Kaggle
using kagglehub (the modern Kaggle download library).

Dataset : salmaneunus/parkinsons-disease-fmri-images
Contains : DICOM (.dcm) and/or regular image files
Classes  : HC (Healthy Control) and PD (Parkinson's Disease)

─────────────────────────────────────────────────────────────
KAGGLE API KEY SETUP  (one-time, ~1 minute)
─────────────────────────────────────────────────────────────
1.  Go to  https://www.kaggle.com/settings
2.  Scroll to the "API" section
3.  Click  "Create New Token"  → downloads  kaggle.json
4.  Place kaggle.json at:
      Windows :  C:\\Users\\<YourName>\\.kaggle\\kaggle.json
      Mac/Linux:  ~/.kaggle/kaggle.json

    The file should look like:
      {"username":"your_user","key":"xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx"}

5.  (Optional) Instead of a file you can set environment variables:
      set KAGGLE_USERNAME=your_user
      set KAGGLE_KEY=xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx

─────────────────────────────────────────────────────────────
Usage
─────────────────────────────────────────────────────────────
  pip install kagglehub pydicom pillow tqdm
  python src/download_dataset.py
"""

import os
import sys
import json
import shutil
import random
from pathlib import Path
from tqdm import tqdm

# ─────────────────────────────────────────────
# Config
# ─────────────────────────────────────────────
DATASET_SLUG = "salmaneunus/parkinsons-disease-fmri-images"
BASE_DIR     = Path(__file__).resolve().parent.parent
DATASET_DIR  = BASE_DIR / "dataset"
IMAGE_SIZE   = (128, 128)

TRAIN_RATIO  = 0.70
VAL_RATIO    = 0.15
# Test = remaining 0.15

SEED = 42

# Class name detection (maps raw folder/file keywords → canonical label)
CLASS_MAP = {
    "hc": "healthy", "healthy": "healthy", "normal": "healthy",
    "control": "healthy", "nc": "healthy",
    "pd": "parkinsons", "parkinsons": "parkinsons",
    "parkinson": "parkinsons", "patient": "parkinsons"
}

SUPPORTED_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".dcm"}


# ─────────────────────────────────────────────
# Step 0: Check Kaggle credentials
# ─────────────────────────────────────────────
def check_credentials() -> bool:
    kaggle_json = Path.home() / ".kaggle" / "kaggle.json"
    if kaggle_json.exists():
        with open(kaggle_json) as f:
            creds = json.load(f)
        print(f"✓ kaggle.json found  →  user: {creds.get('username', '?')}")
        return True
    elif os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY"):
        print(f"✓ Credentials via env  →  user: {os.environ['KAGGLE_USERNAME']}")
        return True
    else:
        print("""
╔══════════════════════════════════════════════════════╗
║          ❌  Kaggle API key not found!               ║
╠══════════════════════════════════════════════════════╣
║  1. Visit  https://www.kaggle.com/settings           ║
║  2. Scroll to "API" section                          ║
║  3. Click  "Create New Token"  → saves kaggle.json   ║
║  4. Place the file at:                               ║
║       Windows:  C:\\Users\\YOU\\.kaggle\\kaggle.json   ║
║       Mac/Linux: ~/.kaggle/kaggle.json               ║
║                                                      ║
║  OR set environment variables:                       ║
║       set KAGGLE_USERNAME=your_username              ║
║       set KAGGLE_KEY=your_api_key                    ║
╚══════════════════════════════════════════════════════╝
""")
        return False


# ─────────────────────────────────────────────
# Step 1: Download with kagglehub
# ─────────────────────────────────────────────
def download_dataset() -> Path:
    try:
        import kagglehub
    except ImportError:
        print("❌ kagglehub not installed. Run:  pip install kagglehub")
        sys.exit(1)

    print(f"\n📥 Downloading: {DATASET_SLUG}")
    print("   (kagglehub caches downloads — subsequent runs are instant)\n")
    path = kagglehub.dataset_download(DATASET_SLUG)
    download_path = Path(path)
    print(f"\n✓ Dataset files at: {download_path}")
    return download_path


# ─────────────────────────────────────────────
# Step 2: Scan downloaded files
# ─────────────────────────────────────────────
def scan_files(root: Path) -> dict:
    """
    Walk the download folder and classify each file as healthy or parkinsons
    based on its parent folder name.
    Returns: {"healthy": [Path, ...], "parkinsons": [Path, ...]}
    """
    class_files: dict = {"healthy": [], "parkinsons": []}
    unknown = []

    for dirpath, dirnames, filenames in os.walk(root):
        for fname in filenames:
            ext = Path(fname).suffix.lower()
            if ext not in SUPPORTED_EXTS:
                continue

            fpath = Path(dirpath) / fname

            # Try to detect class from folder hierarchy
            parts = [p.lower() for p in fpath.parts]
            label = None
            for part in parts:
                for key, val in CLASS_MAP.items():
                    if key in part:
                        label = val
                        break
                if label:
                    break

            if label:
                class_files[label].append(fpath)
            else:
                unknown.append(fpath)

    if unknown:
        print(f"  ⚠ {len(unknown)} files could not be classified and were skipped.")
        print(f"    First few: {[str(u) for u in unknown[:3]]}")

    return class_files


# ─────────────────────────────────────────────
# Step 3: Convert DICOM → PNG (if needed)
# ─────────────────────────────────────────────
def convert_dicom_to_array(dcm_path: Path):
    """
    Reads a DICOM file and returns a normalized PIL Image (RGB).
    Falls back gracefully if pydicom is unavailable.
    """
    try:
        import pydicom
        import numpy as np
        from PIL import Image

        ds  = pydicom.dcmread(str(dcm_path))
        arr = ds.pixel_array.astype(float)

        # Normalize to 0-255
        mn, mx = arr.min(), arr.max()
        if mx > mn:
            arr = (arr - mn) / (mx - mn) * 255
        arr = arr.astype("uint8")

        # Handle multi-frame (take middle frame)
        if arr.ndim == 3 and arr.shape[0] > 3:
            arr = arr[arr.shape[0] // 2]

        img = Image.fromarray(arr)
        img = img.convert("RGB")
        return img

    except Exception as e:
        print(f"    ⚠ DICOM read failed for {dcm_path.name}: {e}")
        return None


# ─────────────────────────────────────────────
# Step 4: Organize into dataset/
# ─────────────────────────────────────────────
def organize_dataset(class_files: dict):
    """
    Splits images 70/15/15 and copies into:
      dataset/train/{healthy,parkinsons}/
      dataset/val/{healthy,parkinsons}/
      dataset/test/{healthy,parkinsons}/
    All images are standardized to 128×128 RGB PNG.
    """
    from PIL import Image

    random.seed(SEED)

    if DATASET_DIR.exists():
        shutil.rmtree(DATASET_DIR)

    for split in ("train", "val", "test"):
        for cls in class_files:
            (DATASET_DIR / split / cls).mkdir(parents=True, exist_ok=True)

    print("\n📂 Organizing & standardizing images (128×128 RGB)…")
    stats = {}

    for cls, paths in class_files.items():
        random.shuffle(paths)
        n = len(paths)
        n_train = int(n * TRAIN_RATIO)
        n_val   = int(n * VAL_RATIO)

        split_paths = {
            "train": paths[:n_train],
            "val":   paths[n_train:n_train + n_val],
            "test":  paths[n_train + n_val:]
        }
        stats[cls] = {s: 0 for s in ("train", "val", "test")}
        stats[cls]["total"] = n

        for split, img_list in split_paths.items():
            out_dir = DATASET_DIR / split / cls
            for i, src in enumerate(tqdm(img_list, desc=f"  {split}/{cls}", leave=False)):
                dst = out_dir / f"{cls}_{i:04d}.png"
                try:
                    if src.suffix.lower() == ".dcm":
                        img = convert_dicom_to_array(src)
                    else:
                        img = Image.open(src).convert("RGB")

                    if img is None:
                        continue

                    img = img.resize(IMAGE_SIZE, Image.LANCZOS)
                    img.save(dst)
                    stats[cls][split] += 1

                except Exception as e:
                    print(f"    ⚠ Skipped {src.name}: {e}")

    # Summary table
    print("\n✅ Dataset ready!")
    print(f"   Location: {DATASET_DIR}\n")
    print(f"  {'Class':<15} {'Total':>7} {'Train':>7} {'Val':>7} {'Test':>7}")
    print("  " + "─" * 46)
    for cls, s in stats.items():
        print(f"  {cls:<15} {s['total']:>7} {s['train']:>7} {s['val']:>7} {s['test']:>7}")


# ─────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────
def main():
    print("═" * 56)
    print("  Parkinson's fMRI Dataset  —  kagglehub Downloader")
    print("═" * 56)

    # 0. Credentials
    if not check_credentials():
        sys.exit(1)

    # 1. Download
    dl_path = download_dataset()

    # 2. Scan
    print(f"\n🔍 Scanning files in: {dl_path}")
    class_files = scan_files(dl_path)

    total = sum(len(v) for v in class_files.values())
    if total == 0:
        print("\n❌ No usable images found. Contents of download folder:")
        for item in dl_path.rglob("*"):
            print(f"   {item.relative_to(dl_path)}")
        sys.exit(1)

    print("\nDetected class counts:")
    for cls, files in class_files.items():
        print(f"  {cls:>12} : {len(files)} files")

    if len(class_files.get("healthy", [])) == 0 or len(class_files.get("parkinsons", [])) == 0:
        print("\n⚠ Warning: One or both classes have 0 images.")
        print("  Check the dataset structure and update CLASS_MAP if needed.")

    # 3. Organize
    organize_dataset(class_files)

    print("\n🎉 All done! Next steps:")
    print("   python src/preprocess.py   ← verify pipeline")
    print("   python src/train.py        ← train model")
    print("   python src/visualize.py    ← brain slice visualization")


if __name__ == "__main__":
    main()
