"""
train_model.py — End-to-End Fine-Tuning Pipeline
=================================================
1. Downloads the Brain MRI dataset from Kaggle
2. Organises it into Train (70%) / Val (15%) / Test (15%) splits
3. Applies strong data augmentation & EfficientNetB0 preprocessing
4. Builds an EfficientNetB0 transfer-learning model (custom head)
5. Phase 1 Training: Freezes base layers, trains head only (15 Epochs)
6. Phase 2 Fine-Tuning: Unfreezes TOP 20 base layers only, trains with low LR
7. Evaluates and saves performance plots (smooth curves)

FIXES APPLIED:
  FIX 1 — Replaced rescale=1/255 with EfficientNetB0 preprocess_input ✅
  FIX 2 — Phase 2 now unfreezes only top 20 layers (not entire base) ✅
  FIX 3 — Phase 1 increased from 10 to 15 epochs ✅
  FIX 4 — Batch size increased from 16 to 32 ✅
"""

import os
import sys
import shutil
import random
import json

import numpy as np
import matplotlib
matplotlib.use("Agg")  # non-interactive backend for saving plots
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter1d

import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import (
    EarlyStopping,
    ModelCheckpoint,
    ReduceLROnPlateau,
)
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)
from sklearn.utils.class_weight import compute_class_weight

# ── Paths ──────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
TRAIN_DIR = os.path.join(DATASET_DIR, "train")
VAL_DIR = os.path.join(DATASET_DIR, "val")
TEST_DIR = os.path.join(DATASET_DIR, "test")

MODEL_DIR = os.path.join(BASE_DIR, "models")
MODEL_PATH = os.path.join(MODEL_DIR, "best_model.keras")
METRICS_PATH = os.path.join(MODEL_DIR, "metrics.json")

IMG_SIZE = (224, 224)
BATCH_SIZE = 32   # ✅ FIX 4: Increased from 16 → 32 for stable gradients
SEED = 42

# ══════════════════════════════════════════════════════════════════════
#  STEP 1 — Download & organise dataset (70/15/15)
# ══════════════════════════════════════════════════════════════════════

def download_dataset():
    """Download the Brain MRI dataset from Kaggle."""
    if os.path.isdir(TRAIN_DIR) and os.path.isdir(VAL_DIR) and os.path.isdir(TEST_DIR):
        print("[INFO] Dataset directories already exist — skipping download.")
        return

    print("[INFO] Downloading dataset from Kaggle …")
    from kaggle.api.kaggle_api_extended import KaggleApi
    import zipfile

    api = KaggleApi()
    api.authenticate()
    api.dataset_download_files(
        "navoneel/brain-mri-images-for-brain-tumor-detection",
        path=BASE_DIR,
        unzip=False,
    )

    zip_path = os.path.join(BASE_DIR, "brain-mri-images-for-brain-tumor-detection.zip")
    print("[INFO] Extracting dataset …")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(BASE_DIR)
    os.remove(zip_path)

    raw_dir = None
    for name in os.listdir(BASE_DIR):
        candidate = os.path.join(BASE_DIR, name)
        if os.path.isdir(candidate) and name.lower().startswith("brain") and name != "dataset":
            raw_dir = candidate
            break

    if raw_dir is None:
        raise FileNotFoundError("Could not locate the extracted dataset folder.")

    organise_dataset(raw_dir)


def organise_dataset(raw_dir):
    """Split raw images into train (70%), val (15%), test (15%)."""
    print("[INFO] Organising dataset into 70/15/15 train/val/test splits …")

    if os.path.exists(DATASET_DIR):
        shutil.rmtree(DATASET_DIR)

    class_map = {"yes": "tumor", "no": "no_tumor"}

    for src_name, dst_name in class_map.items():
        src_folder = os.path.join(raw_dir, src_name)
        if not os.path.isdir(src_folder):
            for entry in os.listdir(raw_dir):
                if entry.lower() == src_name.lower():
                    src_folder = os.path.join(raw_dir, entry)
                    break

        if not os.path.isdir(src_folder):
            continue

        images = [
            f for f in os.listdir(src_folder)
            if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".tif"))
        ]
        random.seed(SEED)
        random.shuffle(images)

        train_split = int(len(images) * 0.70)
        val_split   = int(len(images) * 0.85)

        train_imgs = images[:train_split]
        val_imgs   = images[train_split:val_split]
        test_imgs  = images[val_split:]

        splits = [("train", train_imgs), ("val", val_imgs), ("test", test_imgs)]
        for subset, file_list in splits:
            dest = os.path.join(DATASET_DIR, subset, dst_name)
            os.makedirs(dest, exist_ok=True)
            for fname in file_list:
                shutil.copy2(os.path.join(src_folder, fname), dest)

    shutil.rmtree(raw_dir, ignore_errors=True)
    print("[INFO] Dataset organised successfully.")


# ══════════════════════════════════════════════════════════════════════
#  STEP 2 — Data generators with correct EfficientNetB0 preprocessing
# ══════════════════════════════════════════════════════════════════════

def create_generators():
    """Create data generators with correct EfficientNetB0 preprocessing."""

    # ✅ FIX 1: EfficientNetB0 requires its own preprocess_input, NOT rescale=1/255
    # rescale=1/255 was sending wrong pixel values [0,1] instead of [-1,1] range
    # This was the ROOT CAUSE of the ~55% stuck accuracy
    train_datagen = ImageDataGenerator(
        preprocessing_function=tf.keras.applications.efficientnet.preprocess_input,
        rotation_range=20,
        width_shift_range=0.1,
        height_shift_range=0.1,
        zoom_range=0.15,
        brightness_range=[0.8, 1.2],
        horizontal_flip=True,
        fill_mode="nearest"
    )

    # ✅ FIX 1 (continued): Val & Test also need same preprocess_input, NOT rescale
    eval_datagen = ImageDataGenerator(
        preprocessing_function=tf.keras.applications.efficientnet.preprocess_input
    )

    train_gen = train_datagen.flow_from_directory(
        TRAIN_DIR,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode="binary",
        seed=SEED,
        shuffle=True
    )

    val_gen = eval_datagen.flow_from_directory(
        VAL_DIR,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode="binary",
        seed=SEED,
        shuffle=False
    )

    test_gen = eval_datagen.flow_from_directory(
        TEST_DIR,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode="binary",
        seed=SEED,
        shuffle=False
    )

    return train_gen, val_gen, test_gen


# ══════════════════════════════════════════════════════════════════════
#  STEP 3 — Model architecture
# ══════════════════════════════════════════════════════════════════════

def build_model():
    """Build the EfficientNetB0-based binary classifier (Phase 1)."""
    base = tf.keras.applications.EfficientNetB0(
        include_top=False,
        weights="imagenet",
        input_shape=(224, 224, 3)
    )

    # Phase 1: Freeze entire base model
    base.trainable = False

    # Functional API — pass training=False so BatchNorm layers stay frozen
    inputs = tf.keras.Input(shape=(224, 224, 3))
    x = base(inputs, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(0.5)(x)
    outputs = layers.Dense(1, activation="sigmoid")(x)

    model = tf.keras.Model(inputs, outputs)

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="binary_crossentropy",
        metrics=["accuracy"]
    )
    return model


# ══════════════════════════════════════════════════════════════════════
#  STEP 4 — 2-Phase Training Loop
# ══════════════════════════════════════════════════════════════════════

def compute_weights(train_gen):
    """Compute sklearn class weights for imbalanced data."""
    labels = train_gen.classes
    weights = compute_class_weight("balanced", classes=np.unique(labels), y=labels)
    return dict(enumerate(weights))


def get_callbacks():
    """Returns EarlyStopping, Checkpoint, and LR Plateau callbacks."""
    return [
        EarlyStopping(
            monitor="val_loss", patience=5, restore_best_weights=True, verbose=1
        ),
        ModelCheckpoint(
            MODEL_PATH, monitor="val_loss", save_best_only=True, verbose=1
        ),
        ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=3, min_lr=1e-6, verbose=1
        ),
    ]


def train_2_phase(model, train_gen, val_gen):
    """Perform Phase 1 (Head) and Phase 2 (Fine-tuning) training."""
    os.makedirs(MODEL_DIR, exist_ok=True)
    class_weights = compute_weights(train_gen)
    print(f"[INFO] Computed Class Weights: {class_weights}")

    # ── Phase 1: Train Classification Head ────────────────────────────
    print("\n" + "═"*50)
    print("  PHASE 1: Training Classification Head (15 Epochs)")  # ✅ FIX 3
    print("═"*50)

    h1 = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=15,              # ✅ FIX 3: Increased from 10 → 15 epochs
        class_weight=class_weights,
        callbacks=get_callbacks()
    )

    # ── Phase 2: Fine-Tune Top 20 Layers Only ─────────────────────────
    print("\n" + "═"*50)
    print("  PHASE 2: Fine-Tuning Top 20 Base Layers (30 Epochs)")  # ✅ FIX 2
    print("═"*50)

    # Reload best weights from Phase 1 before unfreezing
    if os.path.exists(MODEL_PATH):
        model.load_weights(MODEL_PATH)

    # ✅ FIX 2: Unfreeze ONLY top 20 layers — NOT the entire base model
    # Unfreezing all layers destroys pretrained ImageNet knowledge
    # and causes the wild zigzagging seen in the training curves
    base_model = model.layers[1]
    base_model.trainable = True
    for layer in base_model.layers[:-20]:   # Keep all layers EXCEPT last 20 frozen
        layer.trainable = False

    # Recompile with very low LR after changing trainability
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
        loss="binary_crossentropy",
        metrics=["accuracy"]
    )

    model.summary()

    h2 = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=30,
        class_weight=class_weights,
        callbacks=get_callbacks()
    )

    # Combine Phase 1 + Phase 2 histories for plotting
    history = {}
    for k in h1.history.keys():
        history[k] = h1.history[k] + h2.history[k]

    return history


# ══════════════════════════════════════════════════════════════════════
#  STEP 5 & 6 — Evaluation & Smooth Visualization
# ══════════════════════════════════════════════════════════════════════

def evaluate(model, test_gen, history):
    """Evaluate on held-out test set and plot smoothed curves."""
    print("\n[INFO] Loading best model weights for evaluation...")
    if os.path.exists(MODEL_PATH):
        model.load_weights(MODEL_PATH)

    test_gen.reset()
    y_pred_prob = model.predict(test_gen, verbose=1).ravel()
    y_true = test_gen.classes
    y_pred = (y_pred_prob >= 0.5).astype(int)

    acc  = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred)
    rec  = recall_score(y_true, y_pred)
    f1   = f1_score(y_true, y_pred)
    try:
        auc = roc_auc_score(y_true, y_pred_prob)
    except ValueError:
        auc = 0.0

    print("\n════════════ Test Set Results ════════════")
    print(f"  Accuracy  : {acc:.4f}")
    print(f"  Precision : {prec:.4f}")
    print(f"  Recall    : {rec:.4f}")
    print(f"  F1 Score  : {f1:.4f}")
    print(f"  ROC-AUC   : {auc:.4f}")
    print("══════════════════════════════════════════\n")
    print(classification_report(y_true, y_pred, target_names=["No Tumor", "Tumor"]))

    metrics = {
        "accuracy":  round(acc,  4),
        "precision": round(prec, 4),
        "recall":    round(rec,  4),
        "f1_score":  round(f1,   4),
        "roc_auc":   round(auc,  4),
    }
    with open(METRICS_PATH, "w") as f:
        json.dump(metrics, f, indent=2)

    _plot_training_curves(history)
    _plot_confusion_matrix(y_true, y_pred)
    _plot_roc_curve(y_true, y_pred_prob, auc)


def smooth_curve(points, sigma=1.0):
    """Smooth zigzagging metrics using Gaussian filter."""
    return gaussian_filter1d(points, sigma=sigma)


def _plot_training_curves(history):
    """Plot smoothed accuracy & loss curves with Phase boundary marker."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    acc     = smooth_curve(history["accuracy"])
    val_acc = smooth_curve(history["val_accuracy"])
    loss    = smooth_curve(history["loss"])
    val_loss= smooth_curve(history["val_loss"])

    ax1.plot(acc,     label="Train Acc (Smoothed)", color="blue",   lw=2)
    ax1.plot(val_acc, label="Val Acc (Smoothed)",   color="orange", lw=2)
    ax1.axvline(x=14.5, color="gray", linestyle="--", alpha=0.5, label="Phase 2 Start")
    ax1.set_title("Training and Validation Accuracy")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Accuracy")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.plot(loss,     label="Train Loss (Smoothed)", color="blue",   lw=2)
    ax2.plot(val_loss, label="Val Loss (Smoothed)",   color="orange", lw=2)
    ax2.axvline(x=14.5, color="gray", linestyle="--", alpha=0.5)
    ax2.set_title("Training and Validation Loss")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Loss")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    fig.tight_layout()
    path = os.path.join(MODEL_DIR, "training_curves.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"[INFO] Training curves saved to {path}")


def _plot_confusion_matrix(y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    ax.set_title("Confusion Matrix (Test Set)")
    fig.colorbar(im, ax=ax)
    classes = ["No Tumor", "Tumor"]
    ticks = np.arange(len(classes))
    ax.set_xticks(ticks);      ax.set_xticklabels(classes)
    ax.set_yticks(ticks);      ax.set_yticklabels(classes)

    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, format(cm[i, j], "d"), ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black")

    ax.set_ylabel("True Label")
    ax.set_xlabel("Predicted Label")
    fig.tight_layout()
    fig.savefig(os.path.join(MODEL_DIR, "confusion_matrix.png"), dpi=150)
    plt.close(fig)


def _plot_roc_curve(y_true, y_pred_prob, auc_score):
    fpr, tpr, _ = roc_curve(y_true, y_pred_prob)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr, color="darkorange", lw=2, label=f"ROC (AUC = {auc_score:.4f})")
    ax.plot([0, 1], [0, 1], color="navy", lw=2, linestyle="--")
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve")
    ax.legend(loc="lower right")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(MODEL_DIR, "roc_curve.png"), dpi=150)
    plt.close(fig)


# ══════════════════════════════════════════════════════════════════════
#  Main Pipeline Execution
# ══════════════════════════════════════════════════════════════════════

def main():
    print("=" * 60)
    print("  DeepVision — 2-Phase Fine-Tuning Pipeline (V3 FIXED)")
    print("=" * 60)

    download_dataset()
    train_gen, val_gen, test_gen = create_generators()

    model = build_model()
    history = train_2_phase(model, train_gen, val_gen)

    evaluate(model, test_gen, history)

    print("\n✅  Pipeline complete! Model saved to:", MODEL_PATH)


if __name__ == "__main__":
    main()