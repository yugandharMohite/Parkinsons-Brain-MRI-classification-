#!/usr/bin/env python
# coding: utf-8

# # Experiment 7: Parkinson's Disease Detection Using Brain Imaging
# 
# **Objective:** To detect Parkinson's disease from fMRI/DaTscan images using Deep Learning.
# 

# In[ ]:


import os
import random
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from PIL import Image


SEED = 42
os.environ['PYTHONHASHSEED'] = str(SEED)
random.seed(SEED)
np.random.seed(SEED)

try:
    import tensorflow as tf
    tf.random.set_seed(SEED)

    from tensorflow.keras.preprocessing.image import ImageDataGenerator
    from tensorflow.keras.applications.mobilenet_v2 import preprocess_input, MobileNetV2
    from tensorflow.keras import layers, models, regularizers
    from tensorflow.keras.optimizers import Adam

    print("✅ TensorFlow Version:", tf.__version__)

except ImportError as e:
    print("TensorFlow Import Error Detected")
    print("Reason:", e)
    print("\n Fix by running:")
    print("pip install tensorflow==2.15.0 protobuf==3.20.3")
    exit()

from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc


try:
    import kagglehub
    print("✅ KaggleHub Loaded")
except ImportError:
    print("⚠️ KaggleHub not installed (optional)")


# In[ ]:


DATASET_SLUG = "salmaneunus/parkinsons-disease-fmri-images"
DATASET_PATH = Path("./dataset")
# Skip download if dataset already exists
skip_dl = DATASET_PATH.exists() and any(DATASET_PATH.iterdir())

if not skip_dl:
    print(f"Downloading dataset: {DATASET_SLUG}...")
    raw_dataset_path = kagglehub.dataset_download(DATASET_SLUG)
    print(f"Dataset downloaded to: {raw_dataset_path}")
else:
    print("✅ Dataset already exists. Skipping download.")
    raw_dataset_path = None


# In[ ]:


# Execute the same logic built for the actual pipeline (import logic from our project)
import sys
from pathlib import Path
PROJECT_ROOT = Path(".").resolve()
sys.path.append(str(PROJECT_ROOT / "src"))

if not skip_dl:
    try:
        from download_dataset import scan_files, organize_dataset
        print("Scanning files mapping raw folders to HC and PD classes...")
        raw_path = Path(raw_dataset_path)
        class_files = scan_files(raw_path)
        print("Organizing dataset into train, val, and test splits...")
        organize_dataset(class_files)
    except Exception as e:
        print(f"Error organizing dataset: {e}")
else:
    print("✅ Using existing organized dataset.")


# In[ ]:


IMAGE_SIZE = (128, 128)
BATCH_SIZE = 16
DATASET_PATH = Path("./dataset")  # Standard output directory of `download_dataset.py`

train_dir = DATASET_PATH / 'train'
val_dir = DATASET_PATH / 'val'
test_dir = DATASET_PATH / 'test'

# Augmented train generator
train_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input,
    horizontal_flip=True,
    rotation_range=15,
    zoom_range=0.10,
    width_shift_range=0.10,
    height_shift_range=0.10,
    brightness_range=[0.8, 1.2],
    shear_range=8
)

# Non-augmented validation/test generator
val_datagen = base_datagen = ImageDataGenerator(preprocessing_function=preprocess_input)

print("Loading Train Data...")
train_gen = train_datagen.flow_from_directory(
    train_dir, target_size=IMAGE_SIZE, batch_size=BATCH_SIZE, class_mode='binary', shuffle=True, seed=SEED
)

print("Loading Val Data...")
val_gen = val_datagen.flow_from_directory(
    val_dir, target_size=IMAGE_SIZE, batch_size=BATCH_SIZE, class_mode='binary', shuffle=False
)

print("Loading Test Data...")
test_gen = val_datagen.flow_from_directory(
    test_dir, target_size=IMAGE_SIZE, batch_size=BATCH_SIZE, class_mode='binary', shuffle=False
)


# In[ ]:


input_shape = (*IMAGE_SIZE, 3)

# Pre-trained Base Model
base_model = MobileNetV2(input_shape=input_shape, include_top=False, weights='imagenet')
base_model.trainable = False  # Freeze the base for Phase 1

inputs = layers.Input(shape=input_shape)
x = base_model(inputs, training=False)

# Custom Head
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dense(256, activation='relu', kernel_regularizer=regularizers.l2(1e-4))(x)
x = layers.BatchNormalization()(x)
x = layers.Dropout(0.5)(x)
x = layers.Dense(128, activation='relu', kernel_regularizer=regularizers.l2(1e-4))(x)
x = layers.Dropout(0.3)(x)
outputs = layers.Dense(1, activation='sigmoid')(x)

model = models.Model(inputs=inputs, outputs=outputs)

model.compile(
    optimizer=Adam(learning_rate=1e-4),
    loss='binary_crossentropy',
    metrics=['accuracy', tf.keras.metrics.AUC(name='auc'), tf.keras.metrics.Precision(name='precision')]
)

model.summary()


# In[ ]:


EPOCHS_PHASE1 = 2

callbacks = [
    tf.keras.callbacks.EarlyStopping(monitor='val_auc', patience=5, restore_best_weights=True, mode='max'),
    tf.keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, min_lr=1e-7)
]

print("Starting Phase 1 Training...")
history1 = model.fit(
    train_gen,
    validation_data=val_gen,
    epochs=EPOCHS_PHASE1,
    callbacks=callbacks,
    verbose=1
)


# In[ ]:


base_model.trainable = True
FINE_TUNE_FROM = 100

# Freeze the layers before `FINE_TUNE_FROM`
for layer in base_model.layers[:FINE_TUNE_FROM]:
    layer.trainable = False

# Recompile with a very low learning rate
model.compile(
    optimizer=Adam(learning_rate=1e-5),
    loss='binary_crossentropy',
    metrics=['accuracy', tf.keras.metrics.AUC(name='auc'), tf.keras.metrics.Precision(name='precision')]
)

EPOCHS_PHASE2 = 2
print(f"Starting Phase 2 Fine-tuning (Unfreezing layer {FINE_TUNE_FROM}+)...")

history2 = model.fit(
    train_gen,
    validation_data=val_gen,
    epochs=EPOCHS_PHASE2,
    callbacks=callbacks,
    verbose=1
)


# In[ ]:


test_gen.reset()
y_scores = model.predict(test_gen, verbose=1).flatten()
y_pred = (y_scores >= 0.5).astype(int)
y_true = test_gen.classes

print("\nClassification Report:")
print(classification_report(y_true, y_pred, target_names=['Healthy', "Parkinson's"]))

results = model.evaluate(test_gen, verbose=0)
print(f"\nTest Accuracy : {results[1]:.4f}")
print(f"Test AUC      : {results[2]:.4f}")


# In[ ]:


# Plot Confusion Matrix
cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=['Healthy', "Parkinson's"], 
            yticklabels=['Healthy', "Parkinson's"])
plt.title("Confusion Matrix")
plt.xlabel('Predicted')
plt.ylabel('True')
plt.show()

# Plot ROC Curve
fpr, tpr, _ = roc_curve(y_true, y_scores)
roc_auc = auc(fpr, tpr)
plt.figure(figsize=(6, 5))
plt.plot(fpr, tpr, color='orange', lw=2, label=f'ROC (AUC = {roc_auc:.3f})')
plt.plot([0, 1], [0, 1], 'k--', lw=1)
plt.title("ROC Curve")
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.legend()
plt.grid(alpha=0.3)
plt.show()

