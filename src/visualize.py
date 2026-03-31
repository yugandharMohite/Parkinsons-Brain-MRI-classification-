"""
visualize.py
------------
Brain slice visualization for Parkinson's Disease Detection.

Features:
  1. Dataset montage     – grid of sample brain scan slices
  2. Grad-CAM heatmap    – class activation map overlay on a single image
  3. Augmentation preview – shows augmented variants of one image
  4. Class distribution  – bar chart of dataset splits
"""

import os
import sys
import numpy as np
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from PIL import Image
import tensorflow as tf
from tensorflow.keras.models import Model

sys.path.insert(0, os.path.dirname(__file__))

BASE_DIR    = os.path.join(os.path.dirname(__file__), '..')
DATASET_DIR = os.path.join(BASE_DIR, 'dataset')
OUTPUT_DIR  = os.path.join(BASE_DIR, 'outputs')
MODEL_PATH  = os.path.join(OUTPUT_DIR, 'parkinsons_model.h5')
IMAGE_SIZE  = (128, 128)

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ─────────────────────────────────────────────
# 1. Dataset Montage
# ─────────────────────────────────────────────
def plot_brain_montage(split: str = 'train', n_per_class: int = 5, save_path: str = None):
    """
    Displays a grid of random brain scan slices from both classes.
    Rows: classes | Columns: individual images.
    """
    classes = ['healthy', 'parkinsons']
    fig, axes = plt.subplots(
        len(classes), n_per_class,
        figsize=(n_per_class * 2.5, len(classes) * 2.8)
    )
    fig.suptitle(f"Brain Scan Montage  ({split} split)", fontsize=14, fontweight='bold', y=1.01)

    for r, cls in enumerate(classes):
        cls_dir = os.path.join(DATASET_DIR, split, cls)
        files   = [f for f in os.listdir(cls_dir) if f.endswith('.png')]
        chosen  = np.random.choice(files, min(n_per_class, len(files)), replace=False)
        for c, fname in enumerate(chosen):
            img = np.array(Image.open(os.path.join(cls_dir, fname)).resize(IMAGE_SIZE))
            axes[r, c].imshow(img, cmap='gray' if img.ndim == 2 else None)
            axes[r, c].axis('off')
            if c == 0:
                axes[r, c].set_title(cls.capitalize(), fontsize=10, fontweight='bold', loc='left')

    plt.tight_layout()
    out = save_path or os.path.join(OUTPUT_DIR, 'brain_montage.png')
    plt.savefig(out, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Brain montage saved: {out}")
    return out


# ─────────────────────────────────────────────
# 2. Grad-CAM
# ─────────────────────────────────────────────
def compute_gradcam(model: tf.keras.Model, img_array: np.ndarray, last_conv_layer_name: str):
    """
    Computes Grad-CAM heatmap for a single image.

    Args:
        model: Trained Keras model.
        img_array: Preprocessed image array, shape (1, H, W, 3).
        last_conv_layer_name: Name of the last convolutional layer.

    Returns:
        heatmap: Numpy array [0, 1] of shape (H, W).
    """
    is_outer = False
    for layer in model.layers:
        if layer.name == last_conv_layer_name:
            is_outer = True
            break
            
    if is_outer:
        grad_model = Model(
            inputs=model.inputs,
            outputs=[model.get_layer(last_conv_layer_name).output, model.output]
        )
    else:
        # Rebuild model to expose the inner conv output
        inputs = tf.keras.Input(shape=model.input_shape[1:])
        x = inputs
        conv_outs = None
        for layer in model.layers:
            if isinstance(layer, tf.keras.layers.InputLayer):
                continue
            if hasattr(layer, 'layers'):
                # Check if this submodel has the target layer
                has_layer = any(l.name == last_conv_layer_name for l in layer.layers)
                if has_layer:
                    sub_layer = layer.get_layer(last_conv_layer_name)
                    # Create a submodel that outputs both conv output and final output
                    sub_grad_model = Model(inputs=layer.input, outputs=[sub_layer.output, layer.output])
                    conv_outs, x = sub_grad_model(x)
                    continue
            x = layer(x)
                
        grad_model = Model(inputs=inputs, outputs=[conv_outs, x])

    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_array)
        loss = predictions[:, 0]

    grads = tape.gradient(loss, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    conv_outputs = conv_outputs[0].numpy()
    pooled_grads = pooled_grads.numpy()

    for i in range(pooled_grads.shape[-1]):
        conv_outputs[:, :, i] *= pooled_grads[i]

    heatmap = np.mean(conv_outputs, axis=-1)
    heatmap = np.maximum(heatmap, 0)
    if heatmap.max() > 0:
        heatmap /= heatmap.max()
    return heatmap


def overlay_gradcam(original_img: np.ndarray, heatmap: np.ndarray, alpha: float = 0.45):
    """Overlays Grad-CAM heatmap onto the original image."""
    h, w = original_img.shape[:2]
    heatmap_resized = cv2.resize(heatmap, (w, h))
    heatmap_uint8   = np.uint8(255 * heatmap_resized)
    heatmap_color   = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    heatmap_rgb     = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)

    if original_img.max() <= 1.0:
        original_img = (original_img * 255).astype(np.uint8)

    superimposed = cv2.addWeighted(original_img.astype(np.uint8), 1 - alpha,
                                   heatmap_rgb, alpha, 0)
    return superimposed


def find_last_conv_layer(model: tf.keras.Model) -> str:
    """Finds the name of the last Conv2D layer in the model."""
    for layer in reversed(model.layers):
        if isinstance(layer, tf.keras.layers.Conv2D):
            return layer.name
        if hasattr(layer, 'layers'):  # Sub-model (e.g. MobileNetV2)
            for sub in reversed(layer.layers):
                if isinstance(sub, tf.keras.layers.Conv2D):
                    return sub.name
    raise ValueError("No Conv2D layer found in model.")


def plot_gradcam(model: tf.keras.Model, image_path: str, true_label: str = None,
                 save_path: str = None):
    """
    Generates and saves a Grad-CAM visualization with 3 panels:
    original | heatmap | overlay.
    """
    from preprocess import load_and_preprocess_image

    # Load + preprocess image for model
    img_preprocessed = load_and_preprocess_image(image_path)

    # Load raw image for display
    img_raw = np.array(Image.open(image_path).resize(IMAGE_SIZE).convert('RGB'))

    last_conv = find_last_conv_layer(model)
    heatmap   = compute_gradcam(model, img_preprocessed, last_conv)
    overlay   = overlay_gradcam(img_raw, heatmap)

    # Prediction
    pred_prob = float(model.predict(img_preprocessed, verbose=0)[0][0])
    pred_label = "Parkinson's" if pred_prob >= 0.5 else "Healthy"
    confidence = pred_prob if pred_prob >= 0.5 else 1 - pred_prob

    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    fig.suptitle(
        f"Grad-CAM  |  Prediction: {pred_label} ({confidence:.1%})"
        + (f"  |  True: {true_label}" if true_label else ""),
        fontsize=12, fontweight='bold'
    )

    axes[0].imshow(img_raw, cmap='gray')
    axes[0].set_title('Original Scan'); axes[0].axis('off')

    im = axes[1].imshow(heatmap, cmap='jet')
    axes[1].set_title('Grad-CAM Heatmap'); axes[1].axis('off')
    plt.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04)

    axes[2].imshow(overlay)
    axes[2].set_title('Overlay'); axes[2].axis('off')

    plt.tight_layout()
    out = save_path or os.path.join(OUTPUT_DIR, 'gradcam.png')
    plt.savefig(out, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Grad-CAM saved: {out}")
    return out


# ─────────────────────────────────────────────
# 3. Augmentation Preview
# ─────────────────────────────────────────────
def plot_augmentation_preview(image_path: str, n_augmented: int = 8, save_path: str = None):
    """Shows original + n augmented variants of a single brain scan."""
    from tensorflow.keras.preprocessing.image import ImageDataGenerator, img_to_array, load_img
    from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

    img = load_img(image_path, target_size=IMAGE_SIZE)
    img_arr = img_to_array(img)
    img_arr = np.expand_dims(img_arr, 0)

    datagen = ImageDataGenerator(
        horizontal_flip=True, rotation_range=15, zoom_range=0.12,
        width_shift_range=0.1, height_shift_range=0.1,
        brightness_range=[0.7, 1.3], shear_range=8
    )

    n_cols = 4
    n_rows = (n_augmented + 1 + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols * 2.5, n_rows * 2.5))
    axes = axes.flatten()
    fig.suptitle("Augmentation Preview", fontsize=13, fontweight='bold')

    # First panel: original
    axes[0].imshow(np.array(img))
    axes[0].set_title('Original', fontsize=9)
    axes[0].axis('off')

    gen = datagen.flow(img_arr, batch_size=1)
    for i in range(1, n_augmented + 1):
        aug = next(gen)[0].astype(np.uint8)
        aug = np.clip(aug, 0, 255)
        axes[i].imshow(aug)
        axes[i].set_title(f'Aug #{i}', fontsize=9)
        axes[i].axis('off')

    for j in range(n_augmented + 1, len(axes)):
        axes[j].axis('off')

    plt.tight_layout()
    out = save_path or os.path.join(OUTPUT_DIR, 'augmentation_preview.png')
    plt.savefig(out, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Augmentation preview saved: {out}")
    return out


# ─────────────────────────────────────────────
# 4. Class Distribution
# ─────────────────────────────────────────────
def plot_class_distribution(save_path: str = None):
    """Bar chart of dataset class counts across train/val/test splits."""
    splits  = ['train', 'val', 'test']
    classes = ['healthy', 'parkinsons']
    colors  = ['#4CAF50', '#F44336']

    data = {}
    for split in splits:
        data[split] = {}
        for cls in classes:
            path = os.path.join(DATASET_DIR, split, cls)
            count = len(os.listdir(path)) if os.path.exists(path) else 0
            data[split][cls] = count

    x = np.arange(len(splits))
    width = 0.35
    fig, ax = plt.subplots(figsize=(9, 5))

    for i, (cls, color) in enumerate(zip(classes, colors)):
        counts = [data[s][cls] for s in splits]
        bars = ax.bar(x + (i - 0.5) * width, counts, width, label=cls.capitalize(), color=color, alpha=0.85)
        ax.bar_label(bars, padding=3, fontsize=10)

    ax.set_title("Dataset Class Distribution", fontsize=13, fontweight='bold')
    ax.set_xlabel("Split"); ax.set_ylabel("Number of Images")
    ax.set_xticks(x); ax.set_xticklabels([s.capitalize() for s in splits])
    ax.legend(); ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()

    out = save_path or os.path.join(OUTPUT_DIR, 'class_distribution.png')
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"Class distribution saved: {out}")
    return out


# ─────────────────────────────────────────────
# Main – run all visualizations
# ─────────────────────────────────────────────
if __name__ == '__main__':
    import random

    if not os.path.exists(DATASET_DIR):
        print("Dataset not found. Run src/dataset_generator.py first.")
        sys.exit(1)

    print("=== Brain Slice Visualization ===\n")

    # 1. Class distribution
    plot_class_distribution()

    # 2. Montage
    plot_brain_montage(split='train', n_per_class=5)

    # 3. Augmentation preview
    healthy_dir = os.path.join(DATASET_DIR, 'train', 'healthy')
    sample_img = os.path.join(healthy_dir, random.choice(os.listdir(healthy_dir)))
    plot_augmentation_preview(sample_img)

    # 4. Grad-CAM (only if model exists)
    if os.path.exists(MODEL_PATH):
        print("\nLoading model for Grad-CAM...")
        model = tf.keras.models.load_model(MODEL_PATH)
        pd_dir = os.path.join(DATASET_DIR, 'test', 'parkinsons')
        pd_img = os.path.join(pd_dir, random.choice(os.listdir(pd_dir)))
        plot_gradcam(model, pd_img, true_label="Parkinson's")
    else:
        print("\nModel not found – skipping Grad-CAM. Run train.py first.")

    print(f"\nAll visualizations saved to: {os.path.abspath(OUTPUT_DIR)}")
