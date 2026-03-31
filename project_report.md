# Project Report: Parkinson’s Disease Detection using Brain Imaging

**Date:** April 1, 2026  
**Subject:** Deep Learning-based Differential Diagnosis of Parkinson's Disease  
**Prepared by:** Antigravity AI Assistant  

---

## 1. Introduction
Parkinson’s Disease (PD) is a progressive neurodegenerative disorder primarily affecting the motor system. Early and accurate diagnosis is critical for effective management. This project implements a Deep Learning pipeline to detect PD from brain imaging (fMRI/DaTscan) using Transfer Learning with the MobileNetV2 architecture.

## 2. Dataset Information
The project utilizes the **Parkinson's Disease fMRI Images** dataset (Source: Kaggle - `salmaneunus/parkinsons-disease-fmri-images`).

*   **Classes:** Binary Classification (Healthy Control / Parkinson’s Disease).
*   **Data Format:** The original dataset consists of DICOM (Digital Imaging and Communications in Medicine) files, which are converted to high-resolution PNG images for model consumption.
*   **Split Strategy:**
    *   **Training (70%):** Used for model weight optimization.
    *   **Validation (15%):** Used for hyperparameter tuning and early stopping.
    *   **Test (15%):** Used for final unbiased performance evaluation.

## 3. Preprocessing Techniques
To enhance the signal-to-noise ratio and focus on relevant brain structures, a multi-stage preprocessing pipeline was implemented:

*   **Resizing:** All images are standardized to **128x128 pixels** to ensure uniform input to the neural network.
*   **CLAHE (Contrast Limited Adaptive Histogram Equalization):** This technique enhances the local contrast of brain scans, making subtle textural differences in the substantia nigra and other regions more apparent.
*   **Skull Stripping:** An approximate skull-stripping algorithm (Otsu thresholding + Largest Contour detection) was used to remove non-brain tissue (skull, scalp), reducing background noise.
*   **Normalization:** Pixel values are scaled using MobileNetV2's `preprocess_input` (mapping to [-1, 1]).
*   **Data Augmentation:** To prevent overfitting and improve generalization, the following real-time augmentations were applied:
    *   Rotation (±15°), Zoom (±10%), Horizontal Flips.
    *   Width/Height Shifts (±10%), Shear (8°), and Brightness variation (80%–120%).

## 4. Model Architecture
The system employs **Transfer Learning** using the **MobileNetV2** architecture, pre-trained on ImageNet.

| Layer | Type | Details |
| :--- | :--- | :--- |
| **Base** | MobileNetV2 | Feature extraction (Inverted Residual Blocks) |
| **Pooling** | GlobalAveragePooling2D | Reduces spatial dimensions to a feature vector |
| **Dense 1** | Fully Connected | 256 units, ReLU activation |
| **Regularization** | Batch Normalization | Stabilizes learning & speeds up convergence |
| **Regularization** | Dropout (0.5) | Prevents overfitting by randomly silencing neurons |
| **Dense 2** | Fully Connected | 128 units, ReLU activation |
| **Regularization** | Dropout (0.3) | Secondary dropout for robustness |
| **Output** | Dense | 1 unit, Sigmoid activation (Probability 0.0 to 1.0) |

## 5. Model Training & Configuration
Training was conducted in a two-phase approach to maximize accuracy:

*   **Phase 1 (Frozen Base):** The MobileNetV2 base was frozen. Only the custom classification head was trained for 15 epochs at a Learning Rate of **1e-4**.
*   **Phase 2 (Fine-tuning):** The top layers (from layer 100 onwards) were unfrozen and trained for another 10 epochs at a reduced Learning Rate of **1e-5**.
*   **Optimization:** Adam optimizer with Binary Cross-Entropy loss.
*   **Callbacks:**
    *   **EarlyStopping:** Monitored `val_auc` to prevent over-training.
    *   **ReduceLROnPlateau:** Dynamically lowered LR if validation loss stagnated.

## 6. Data Visualization Strategy
The project provides comprehensive visual analytics to bridge the gap between model predictions and clinical interpretation.

### Python-based Visualizations
*   **Training Curves:** Plots of Accuracy and Loss (Training vs. Validation).
*   **Confusion Matrix:** Breakdown of True Positives, True Negatives, False Positives (Type I Error), and False Negatives (Type II Error).
*   **ROC-AUC Curve:** Visualization of the model's ability to distinguish between classes across all thresholds.
*   **Grad-CAM:** Class Activation Maps that highlight the specific brain regions the model focused on when making a prediction (Explainable AI).

### Power BI Dashboard (Conceptual Design)
For clinical or management-level reporting, the following Power BI visualizations are proposed:
*   **Accuracy KPI Card:** A prominent visual displaying the overall model accuracy percentage.
*   **Training Synergy Chart:** A line chart comparing Training Accuracy and Validation Accuracy over epochs to detect variance.
*   **Class Distribution Bar Chart:** Visual representation of the dataset balance.
*   **Confidence Gauge:** A radial gauge showing the model's average confidence level on the test set.

## 7. Conclusion
The implemented system successfully leverages MobileNetV2 and advanced image preprocessing to identify signs of Parkinson's Disease from brain scans. The combination of CLAHE-enhanced contrast and surgical fine-tuning results in a robust model capable of high sensitivity. Future work involves extending the system to support multi-modal data and longitudinal analysis of disease progression.

---
**Disclaimer:** This report is for research purposes and does not constitute medical advice.
