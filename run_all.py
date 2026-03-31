"""
run_all.py
----------
Convenience script that runs the full Parkinson's Disease Detection
pipeline end-to-end:

  1. Download real fMRI dataset from Kaggle (kagglehub)
  2. Verify preprocessing pipeline
  3. Train MobileNetV2 model (Phase 1 + Phase 2 fine-tuning)
  4. Generate brain slice visualizations (montage, Grad-CAM, augmentation)
  5. (Optional) Launch Flask inference API

Usage:
  python run_all.py              # runs steps 1–4
  python run_all.py --serve      # also starts the Flask API at the end
  python run_all.py --skip-download  # skip dataset download (already done)
"""

import subprocess
import sys
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
SRC      = BASE_DIR / "src"
DATASET  = BASE_DIR / "dataset" / "train"


def run(script: str, label: str):
    """Runs a Python script as a subprocess and exits on failure."""
    print(f"\n{'='*60}")
    print(f"  ▶  {label}")
    print(f"{'='*60}\n")
    result = subprocess.run([sys.executable, str(SRC / script)])
    if result.returncode != 0:
        print(f"\n❌ Step failed: {label}")
        sys.exit(result.returncode)
    print(f"\n✓ Done: {label}")


def serve():
    """Starts the Flask inference API (blocking)."""
    print(f"\n{'='*60}")
    print("  ▶  Starting Flask Inference API")
    print(f"{'='*60}")
    print("   → Open http://localhost:5000 in your browser")
    print("   → Press Ctrl+C to stop\n")
    subprocess.run([sys.executable, str(BASE_DIR / "app" / "app.py")])


def main():
    args = sys.argv[1:]
    skip_download = "--skip-download" in args
    serve_api     = "--serve"         in args

    print("\n╔══════════════════════════════════════════════════════╗")
    print("║    Parkinson's Disease Detection  —  Full Pipeline   ║")
    print("╚══════════════════════════════════════════════════════╝\n")

    # Step 1: Download dataset
    if not skip_download:
        run("download_dataset.py", "Step 1 — Download fMRI Dataset from Kaggle")
    else:
        if not DATASET.exists():
            print("⚠ --skip-download set but dataset not found. Running synthetic generator...")
            run("dataset_generator.py", "Step 1 — Generate Synthetic Dataset")
        else:
            print("⚡ Skipping download (dataset already present)")

    # Step 2: Preprocessing check
    run("preprocess.py", "Step 2 — Verify Preprocessing Pipeline")

    # Step 3: Train model
    run("train.py", "Step 3 — Train MobileNetV2 (Phase 1 + Fine-tuning)")

    # Step 4: Visualizations
    run("visualize.py", "Step 4 — Brain Slice Visualization + Grad-CAM")

    print("\n╔══════════════════════════════════════════════════════╗")
    print("║  ✅  All steps complete!                             ║")
    print("║     Outputs → outputs/                              ║")
    print("╚══════════════════════════════════════════════════════╝\n")

    if serve_api:
        serve()
    else:
        print("Tip: Run  python run_all.py --serve  to start the inference API.")


if __name__ == "__main__":
    main()
