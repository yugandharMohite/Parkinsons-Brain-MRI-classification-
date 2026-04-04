"""
train.py
--------
Training script for Parkinson's Disease Detection.

Pipeline:
  1. Generate dataset (if not present)
  2. Load and augment data
  3. Train MobileNetV2 transfer learning model (frozen base)
  4. Fine-tune top layers
  5. Evaluate on test set
  6. Save model + plots
"""

import os
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_curve, auc
)
import tensorflow as tf

# Local imports
sys.path.insert(0, os.path.dirname(__file__))
from preprocess import get_train_generator, get_val_generator
from model import build_transfer_model, unfreeze_for_fine_tuning, save_model

# ─────────────────────────────────────────────
# Paths
# ─────────────────────────────────────────────
BASE_DIR   = os.path.join(os.path.dirname(__file__), '..')
DATASET    = os.path.join(BASE_DIR, 'dataset')
TRAIN_DIR  = os.path.join(DATASET, 'train')
VAL_DIR    = os.path.join(DATASET, 'val')
TEST_DIR   = os.path.join(DATASET, 'test')
OUTPUT_DIR = os.path.join(BASE_DIR, 'outputs')
MODEL_PATH = os.path.join(OUTPUT_DIR, 'parkinsons_model.keras')
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ─────────────────────────────────────────────
# Hyperparameters
# ─────────────────────────────────────────────
BATCH_SIZE       = 16
PHASE1_EPOCHS    = 15    # frozen base
PHASE2_EPOCHS    = 10    # fine-tuning
FINE_TUNE_FROM   = 100
PHASE1_LR        = 1e-4
PHASE2_LR        = 1e-5


# ─────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────
def plot_history(h1, h2, save_path):
    """Plots combined Phase 1 + Phase 2 training curves."""
    acc_k = next((k for k in h1.history.keys() if 'acc' in k and not k.startswith('val_')), 'accuracy')
    vacc_k = next((k for k in h1.history.keys() if 'acc' in k and k.startswith('val_')), 'val_accuracy')
    acc  = h1.history.get(acc_k, [0]*PHASE1_EPOCHS) + h2.history.get(acc_k, [0]*PHASE2_EPOCHS)
    val  = h1.history.get(vacc_k, [0]*PHASE1_EPOCHS) + h2.history.get(vacc_k, [0]*PHASE2_EPOCHS)
    loss = h1.history.get('loss', [])      + h2.history.get('loss', [])
    vloss= h1.history.get('val_loss', [])  + h2.history.get('val_loss', [])
    ep   = range(1, len(loss) + 1)
    ft   = PHASE1_EPOCHS  # fine-tune start

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Parkinson's Disease Detector – Training", fontsize=14, fontweight='bold')

    # Accuracy
    axes[0].plot(ep, acc, 'b-o', markersize=4, label='Train Acc')
    axes[0].plot(ep, val, 'r-o', markersize=4, label='Val Acc')
    axes[0].axvline(ft, color='gray', linestyle='--', label='Fine-tune start')
    axes[0].set_title('Accuracy'); axes[0].set_xlabel('Epoch')
    axes[0].legend(); axes[0].grid(alpha=0.3)

    # Loss
    axes[1].plot(ep, loss,  'b-o', markersize=4, label='Train Loss')
    axes[1].plot(ep, vloss, 'r-o', markersize=4, label='Val Loss')
    axes[1].axvline(ft, color='gray', linestyle='--', label='Fine-tune start')
    axes[1].set_title('Loss'); axes[1].set_xlabel('Epoch')
    axes[1].legend(); axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Training curves saved: {save_path}")


def plot_confusion_matrix(y_true, y_pred_bin, save_path):
    cm = confusion_matrix(y_true, y_pred_bin)
    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm, annot=True, fmt='d', cmap='Blues',
        xticklabels=['Healthy', 'Parkinson\'s'],
        yticklabels=['Healthy', 'Parkinson\'s']
    )
    plt.title("Confusion Matrix", fontweight='bold')
    plt.ylabel('True Label'); plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Confusion matrix saved: {save_path}")


def plot_roc_curve(y_true, y_scores, save_path):
    fpr, tpr, _ = roc_curve(y_true, y_scores)
    roc_auc = auc(fpr, tpr)
    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC (AUC = {roc_auc:.3f})')
    plt.plot([0, 1], [0, 1], 'k--', lw=1)
    plt.xlabel('False Positive Rate'); plt.ylabel('True Positive Rate')
    plt.title("ROC Curve – Parkinson's Detection", fontweight='bold')
    plt.legend(); plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"ROC curve saved: {save_path}")


# ─────────────────────────────────────────────
# Main training pipeline
# ─────────────────────────────────────────────
def train():
    # 1. Check dataset
    if not os.path.exists(TRAIN_DIR):
        print("=" * 60)
        print("ERROR: Dataset not found at:")
        print(f"  {TRAIN_DIR}")
        print()
        print("Please download the real Parkinson's Brain MRI dataset first:")
        print("  python src/download_dataset.py")
        print()
        print("This requires a free Kaggle account and API token.")
        print("See src/download_dataset.py for full instructions.")
        print("=" * 60)
        sys.exit(1)

    # 2. Data generators
    print("\n[1/4] Loading data generators...")
    train_gen = get_train_generator(TRAIN_DIR, BATCH_SIZE)
    val_gen   = get_val_generator(VAL_DIR, BATCH_SIZE)
    test_gen  = get_val_generator(TEST_DIR, BATCH_SIZE)
    print(f"      Classes: {train_gen.class_indices}")

    # 3. Build model
    print("\n[2/4] Building model...")
    model = build_transfer_model(freeze_base=True, learning_rate=PHASE1_LR)
    model.summary()

    # 4. Callbacks
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor='val_auc', patience=5, restore_best_weights=True, mode='max'
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss', factor=0.5, patience=3, min_lr=1e-7, verbose=1
        ),
        tf.keras.callbacks.ModelCheckpoint(
            MODEL_PATH, monitor='val_auc', save_best_only=True, mode='max', verbose=1
        )
    ]

    # 5. Phase 1: frozen base
    print(f"\n[3/4] Phase 1 Training (frozen base, {PHASE1_EPOCHS} epochs)...")
    history1 = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=PHASE1_EPOCHS,
        callbacks=callbacks
    )

    # 6. Phase 2: fine-tuning
    print(f"\n[4/4] Phase 2 Fine-tuning (layers {FINE_TUNE_FROM}+, {PHASE2_EPOCHS} epochs)...")
    model = unfreeze_for_fine_tuning(model, FINE_TUNE_FROM, PHASE2_LR)
    history2 = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=PHASE2_EPOCHS,
        callbacks=callbacks
    )

    # 7. Save model
    save_model(model, MODEL_PATH)

    # 8. Evaluate on test set
    print("\n=== Test Set Evaluation ===")
    test_gen.reset()
    y_scores = model.predict(test_gen, verbose=1).flatten()
    y_pred   = (y_scores >= 0.5).astype(int)
    y_true   = test_gen.classes

    print(classification_report(y_true, y_pred, target_names=['Healthy', "Parkinson's"]))
    results = model.evaluate(test_gen, verbose=0)
    metrics = dict(zip(model.metrics_names, results))
    print("  Test Metrics:")
    for key, val in metrics.items():
        print(f"    {key} : {val:.4f}")

    # 9. Plots
    print("\nGenerating evaluation plots...")
    plot_history(history1, history2, os.path.join(OUTPUT_DIR, 'training_curves.png'))
    plot_confusion_matrix(y_true, y_pred, os.path.join(OUTPUT_DIR, 'confusion_matrix.png'))
    plot_roc_curve(y_true, y_scores, os.path.join(OUTPUT_DIR, 'roc_curve.png'))

    print(f"\nAll outputs saved to: {os.path.abspath(OUTPUT_DIR)}")
    print("Training complete!")


if __name__ == '__main__':
    # Reproducibility
    tf.random.set_seed(42)
    np.random.seed(42)
    train()
