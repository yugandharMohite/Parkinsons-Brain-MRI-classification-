"""
model.py
--------
CNN / Transfer Learning model for Parkinson's Disease detection.

Architecture:
  - Base: MobileNetV2 (pretrained on ImageNet, fine-tunable)
  - Custom head: GlobalAveragePooling → Dense(128) → Dropout → Dense(1, sigmoid)
  - Binary classification: healthy (0) vs parkinsons (1)
"""

import os
import tensorflow as tf
from tensorflow.keras import layers, models, regularizers
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.optimizers import Adam


IMAGE_SIZE = (128, 128)
INPUT_SHAPE = (128, 128, 3)


# ─────────────────────────────────────────────
# Transfer Learning Model
# ─────────────────────────────────────────────
def build_transfer_model(
    input_shape: tuple = INPUT_SHAPE,
    freeze_base: bool = True,
    fine_tune_from: int = 100,
    learning_rate: float = 1e-4,
    l2_reg: float = 1e-4
) -> tf.keras.Model:
    """
    Builds a MobileNetV2-based binary classifier.

    Args:
        input_shape: Image input shape (H, W, C).
        freeze_base: If True, freezes all base layers initially.
        fine_tune_from: Layer index from which to unfreeze (for fine-tuning).
        learning_rate: Adam optimizer learning rate.
        l2_reg: L2 regularization factor.

    Returns:
        Compiled Keras model.
    """
    base_model = MobileNetV2(
        input_shape=input_shape,
        include_top=False,
        weights='imagenet'
    )
    base_model.trainable = not freeze_base

    inputs = layers.Input(shape=input_shape, name='brain_scan_input')

    # Base feature extraction
    x = base_model(inputs, training=False)

    # Custom classification head
    x = layers.GlobalAveragePooling2D(name='gap')(x)
    x = layers.Dense(
        256,
        activation='relu',
        kernel_regularizer=regularizers.l2(l2_reg),
        name='dense_256'
    )(x)
    x = layers.BatchNormalization(name='bn_head')(x)
    x = layers.Dropout(0.5, name='dropout_50')(x)
    x = layers.Dense(
        128,
        activation='relu',
        kernel_regularizer=regularizers.l2(l2_reg),
        name='dense_128'
    )(x)
    x = layers.Dropout(0.3, name='dropout_30')(x)
    outputs = layers.Dense(1, activation='sigmoid', name='output')(x)

    model = models.Model(inputs=inputs, outputs=outputs, name='ParkinsonsDetector')

    _compile_model(model, learning_rate)
    return model


def _compile_model(model: tf.keras.Model, lr: float = 1e-4) -> None:
    """Compiles the model with Adam + binary crossentropy."""
    model.compile(
        optimizer=Adam(learning_rate=lr),
        loss='binary_crossentropy',
        metrics=[
            'accuracy',
            tf.keras.metrics.AUC(name='auc'),
            tf.keras.metrics.Precision(name='precision'),
            tf.keras.metrics.Recall(name='recall')
        ]
    )


def unfreeze_for_fine_tuning(
    model: tf.keras.Model,
    fine_tune_from: int = 100,
    learning_rate: float = 1e-5
) -> tf.keras.Model:
    """
    Unfreezes the base model from `fine_tune_from` layer onward
    and recompiles with a lower learning rate.
    """
    base_model = model.layers[1]  # MobileNetV2 is second layer
    base_model.trainable = True

    for layer in base_model.layers[:fine_tune_from]:
        layer.trainable = False

    _compile_model(model, learning_rate)
    print(f"Fine-tuning from layer {fine_tune_from} / {len(base_model.layers)}")
    print(f"Trainable params: {sum(tf.size(w).numpy() for w in model.trainable_weights):,}")
    return model


# ─────────────────────────────────────────────
# Custom CNN (lightweight fallback)
# ─────────────────────────────────────────────
def build_custom_cnn(
    input_shape: tuple = INPUT_SHAPE,
    learning_rate: float = 1e-3
) -> tf.keras.Model:
    """
    Lightweight custom CNN for environments where MobileNetV2 weights
    cannot be downloaded.
    """
    inputs = layers.Input(shape=input_shape, name='input')

    x = layers.Conv2D(32, (3, 3), activation='relu', padding='same')(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D()(x)

    x = layers.Conv2D(64, (3, 3), activation='relu', padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D()(x)

    x = layers.Conv2D(128, (3, 3), activation='relu', padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D()(x)

    x = layers.Conv2D(256, (3, 3), activation='relu', padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.GlobalAveragePooling2D()(x)

    x = layers.Dense(128, activation='relu')(x)
    x = layers.Dropout(0.5)(x)
    outputs = layers.Dense(1, activation='sigmoid', name='output')(x)

    model = models.Model(inputs=inputs, outputs=outputs, name='CustomCNN')
    _compile_model(model, learning_rate)
    return model


# ─────────────────────────────────────────────
# Model persistence
# ─────────────────────────────────────────────
def save_model(model: tf.keras.Model, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    model.save(path)
    print(f"Model saved to: {path}")


def load_model(path: str) -> tf.keras.Model:
    import keras
    model = keras.models.load_model(path)
    print(f"Model loaded from: {path}")
    return model


# ─────────────────────────────────────────────
# Quick summary
# ─────────────────────────────────────────────
if __name__ == '__main__':
    print("=== Transfer Learning Model (MobileNetV2) ===")
    model = build_transfer_model()
    model.summary()

    print("\n=== Custom CNN ===")
    cnn = build_custom_cnn()
    cnn.summary()
