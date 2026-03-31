# Experiment 7: Parkinson's Disease Detection Using Brain Imaging

**Aim:** Detect Parkinson's disease from MRI/DaTscan images using deep learning.

**CO Mapping:** CO1, CO2, CO3, CO4

---

## 📁 Project Structure

```
Experiment 3/
├── src/
│   ├── download_dataset.py    # Kaggle fMRI dataset downloader (kagglehub + DICOM support)
│   ├── preprocess.py          # Image preprocessing + augmentation pipeline
│   ├── model.py               # MobileNetV2 transfer learning model
│   ├── train.py               # Training + fine-tuning + evaluation
│   ├── visualize.py           # Brain montage, Grad-CAM, augmentation preview
│   └── dataset_generator.py   # (Fallback) Synthetic dataset generator
├── app/
│   ├── app.py                 # Flask inference API
│   └── templates/
│       └── index.html         # Web upload UI
├── dataset/                   # Created by download_dataset.py
│   ├── train/{healthy,parkinsons}/
│   ├── val/{healthy,parkinsons}/
│   └── test/{healthy,parkinsons}/
├── outputs/                   # Model + plots (created by train.py)
│   ├── parkinsons_model.h5
│   ├── training_curves.png
│   ├── confusion_matrix.png
│   ├── roc_curve.png
│   ├── brain_montage.png
│   ├── gradcam.png
│   └── ...
├── Dockerfile
├── docker-compose.yml
├── .dockerignore
└── requirements.txt
```

---

## ⚙️ Setup

```bash
# Create and activate virtual environment
python -m venv venv
# Windows:
venv\Scripts\activate

# Install dependencies (includes kagglehub + pydicom)
pip install -r requirements.txt
```

---

## 🔑 Kaggle API Key Setup (One-time)

This project downloads **Parkinson's Disease fMRI images** (`salmaneunus/parkinsons-disease-fmri-images`) via `kagglehub`.

1. Create a free account at [kaggle.com](https://www.kaggle.com)
2. Go to **Settings → API → Create New Token** → downloads `kaggle.json`
3. The file looks like:
   ```json
   {"username": "your_name", "key": "xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx"}
   ```
4. Place it at:
   ```
   Windows:   C:\Users\YourName\.kaggle\kaggle.json
   Mac/Linux: ~/.kaggle/kaggle.json
   ```
   *(kagglehub reads this automatically — no extra config needed)*

---

## 🚀 Usage

### Step 1 — Download Real fMRI Dataset from Kaggle
```bash
python src/download_dataset.py
```
Downloads `salmaneunus/parkinsons-disease-fmri-images` (real fMRI/DICOM brain images),
auto-converts DICOM → PNG, detects HC/PD classes, and organizes into:
```
dataset/
  train/{healthy,parkinsons}/   ← 70%
  val/{healthy,parkinsons}/     ← 15%
  test/{healthy,parkinsons}/    ← 15%
```

---

### Step 2 — Preprocess (verify pipeline)
```bash
python src/preprocess.py
```

---

### Step 3 — Train Model
```bash
python src/train.py
```
Outputs in `outputs/`:
- `parkinsons_model.h5` — trained model
- `training_curves.png` — accuracy & loss over epochs
- `confusion_matrix.png`
- `roc_curve.png`

Training runs in **2 phases**:
1. Phase 1 (15 epochs) – frozen MobileNetV2 base, trains classification head
2. Phase 2 (10 epochs) – fine-tunes top MobileNetV2 layers at lower LR

---

### Step 4 — Visualize Brain Images
```bash
python src/visualize.py
```
Outputs in `outputs/`:
- `brain_montage.png` — grid of sample scans
- `augmentation_preview.png` — augmented variants
- `class_distribution.png` — bar chart
- `gradcam.png` — Grad-CAM heatmap overlay *(requires trained model)*

---

### Step 5 — Run Inference API (locally)
```bash
cd app
python app.py
```
Open browser: `http://localhost:5000`

#### API Endpoints
| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/` | Web upload UI |
| GET | `/health` | Health check |
| POST | `/predict` | Predict from uploaded image |

**Example cURL:**
```bash
curl -X POST http://localhost:5000/predict \
  -F "file=@path/to/brain_scan.png"
```

**Response:**
```json
{
  "label": "Parkinson's",
  "confidence": 0.872,
  "probability_parkinsons": 0.872,
  "probability_healthy": 0.128,
  "thumbnail": "<base64>"
}
```

---

## 🐳 Docker

### Build and Run
```bash
# Train model first (outputs must exist)
python src/train.py

# Build + start
docker-compose up --build

# Stop
docker-compose down
```

Service available at: `http://localhost:5000`

**Health check:**
```bash
curl http://localhost:5000/health
```

---

## 🧠 Model Architecture

| Component | Details |
|-----------|---------|
| Base | MobileNetV2 (ImageNet pretrained) |
| Head | GAP → Dense(256) → BN → Dropout(0.5) → Dense(128) → Dropout(0.3) → Sigmoid |
| Input | 128×128×3 RGB |
| Output | Binary (Healthy / Parkinson's) |
| Loss | Binary Crossentropy |
| Metrics | Accuracy, AUC, Precision, Recall |

---

## 🖼️ Preprocessing & Augmentation

| Step | Details |
|------|---------|
| Resize | 128×128 |
| Normalization | MobileNetV2 `preprocess_input` (scales to [-1, 1]) |
| CLAHE | Adaptive histogram equalization |
| Skull Stripping | Otsu threshold + largest contour mask |
| Augmentation | Flip, Rotate ±15°, Zoom ±10%, Shift ±10%, Brightness 80–120%, Shear 8° |

---

## 📊 CO Mapping

| Task | CO |
|------|----|
| Image preprocessing + augmentation | CO1, CO2 |
| CNN / Transfer Learning model | CO2, CO3 |
| Brain slice visualization (Grad-CAM) | CO3 |
| Dockerized inference service | CO4 |

---

> ⚠️ **Disclaimer:** This project is for academic/research purposes only. Do not use for clinical diagnosis.
