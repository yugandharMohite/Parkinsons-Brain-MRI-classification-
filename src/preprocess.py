"""
preprocess.py
-------------
Image preprocessing and augmentation pipeline for brain MRI images.
Includes:
  - Normalization
  - Resizing
  - Keras ImageDataGenerator augmentation
  - Utility functions for loading and preparing data
"""

import os
import numpy as np
import cv2
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input


# ─────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────
IMAGE_SIZE = (128, 128)
BATCH_SIZE = 32
DATASET_DIR = os.path.join(os.path.dirname(__file__), '..', 'dataset')


# ─────────────────────────────────────────────
# Augmentation Generators
# ─────────────────────────────────────────────
def get_train_generator(train_dir: str, batch_size: int = BATCH_SIZE):
    """
    Returns an augmented ImageDataGenerator for the training set.
    Augmentations applied:
        - Horizontal flip
        - Rotation (±15°)
        - Zoom (±10%)
        - Width/Height shift (±10%)
        - Brightness variation (80%–120%)
        - Shear (±8°)
    """
    datagen = ImageDataGenerator(
        preprocessing_function=preprocess_input,
        horizontal_flip=True,
        rotation_range=15,
        zoom_range=0.10,
        width_shift_range=0.10,
        height_shift_range=0.10,
        brightness_range=[0.8, 1.2],
        shear_range=8,
        fill_mode='nearest'
    )
    return datagen.flow_from_directory(
        train_dir,
        target_size=IMAGE_SIZE,
        batch_size=batch_size,
        class_mode='binary',
        shuffle=True,
        seed=42
    )


def get_val_generator(val_dir: str, batch_size: int = BATCH_SIZE):
    """Returns a non-augmented generator for validation/test sets."""
    datagen = ImageDataGenerator(preprocessing_function=preprocess_input)
    return datagen.flow_from_directory(
        val_dir,
        target_size=IMAGE_SIZE,
        batch_size=batch_size,
        class_mode='binary',
        shuffle=False
    )


# ─────────────────────────────────────────────
# Image Utilities
# ─────────────────────────────────────────────
def load_and_preprocess_image(image_path: str) -> np.ndarray:
    """
    Loads a single image, resizes to IMAGE_SIZE, and applies MobileNetV2
    preprocessing. Returns a float32 array of shape (1, 128, 128, 3).
    """
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Image not found: {image_path}")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, IMAGE_SIZE, interpolation=cv2.INTER_AREA)
    img = img.astype(np.float32)
    img = preprocess_input(img)
    return np.expand_dims(img, axis=0)


def normalize_image(img: np.ndarray) -> np.ndarray:
    """Normalizes pixel values to [0, 1]."""
    return img.astype(np.float32) / 255.0


def apply_clahe(img_bgr: np.ndarray) -> np.ndarray:
    """
    Applies CLAHE (Contrast Limited Adaptive Histogram Equalization) to
    enhance local contrast in brain MRI images.
    """
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l_clahe = clahe.apply(l)
    enhanced = cv2.merge([l_clahe, a, b])
    return cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR)


def skull_strip_approx(img_gray: np.ndarray) -> np.ndarray:
    """
    Approximate skull stripping using Otsu thresholding + largest contour.
    Returns a masked grayscale image.
    """
    blurred = cv2.GaussianBlur(img_gray, (5, 5), 0)
    _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    mask = np.zeros_like(img_gray)
    if contours:
        largest = max(contours, key=cv2.contourArea)
        cv2.drawContours(mask, [largest], -1, 255, thickness=cv2.FILLED)
    return cv2.bitwise_and(img_gray, img_gray, mask=mask)


# ─────────────────────────────────────────────
# Quick test / demo
# ─────────────────────────────────────────────
if __name__ == '__main__':
    train_dir = os.path.join(DATASET_DIR, 'train')
    val_dir = os.path.join(DATASET_DIR, 'val')

    if not os.path.exists(train_dir):
        print("Dataset not found. Run src/dataset_generator.py first.")
    else:
        train_gen = get_train_generator(train_dir)
        val_gen = get_val_generator(val_dir)
        print(f"Train batches  : {len(train_gen)}")
        print(f"Val batches    : {len(val_gen)}")
        print(f"Class indices  : {train_gen.class_indices}")
        batch_x, batch_y = next(train_gen)
        print(f"Batch shape    : {batch_x.shape}")
        print(f"Label sample   : {batch_y[:8]}")
        print("Preprocessing pipeline OK.")
