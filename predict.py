"""
predict.py — Single-Image Prediction Utility
==============================================
Loads the trained model and provides a function to predict whether a
given MRI image contains a brain tumor, along with a Grad-CAM
explanation.

FIX APPLIED:
  FIX 3 — Replaced img/255.0 with efficientnet.preprocess_input ✅
  This MUST match the preprocessing used during training in train_model.py
  Otherwise the model receives completely different pixel values at
  inference time vs training time → wrong predictions!
"""

import os
import numpy as np
import cv2
import tensorflow as tf
from gradcam import find_last_conv_layer, make_gradcam_heatmap, overlay_gradcam

# ── Constants ──────────────────────────────────────────────────────────
IMG_SIZE = (224, 224)
MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
MODEL_PATH = os.path.join(MODEL_DIR, "best_model.keras")


def load_model():
    """Load the trained Keras model from disk."""
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Trained model not found at {MODEL_PATH}. "
            "Run train_model.py first."
        )
    model = tf.keras.models.load_model(MODEL_PATH)
    return model


def preprocess_image(image_path=None, image_array=None):
    """
    Read and preprocess an image for model inference.

    Parameters
    ----------
    image_path : str, optional
        Path to the image file on disk.
    image_array : np.ndarray, optional
        Image already loaded as a NumPy array (RGB, uint8).

    Returns
    -------
    img_original : np.ndarray
        The original image (RGB, resized to 224x224, uint8).
        Used for display and Grad-CAM overlay — NOT normalized.
    img_tensor : np.ndarray
        The preprocessed image tensor of shape (1, 224, 224, 3), float32
        preprocessed using EfficientNetB0's preprocess_input.
    """
    if image_array is not None:
        img = image_array
    elif image_path is not None:
        img = cv2.imread(image_path)
        if img is None:
            raise ValueError(f"Could not read image: {image_path}")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    else:
        raise ValueError("Provide either image_path or image_array.")

    img_resized = cv2.resize(img, IMG_SIZE)

    # Save a uint8 copy for display and Grad-CAM overlay BEFORE preprocessing
    img_original = img_resized.copy()

    # ✅ FIX 3: Use EfficientNetB0's preprocess_input instead of /255.0
    # The old code used img/255.0 which sends pixel values in [0, 1] range
    # But EfficientNetB0 was trained expecting values in [-1, 1] range
    # This mismatch caused wrong predictions at inference time
    img_tensor = img_resized.astype("float32")
    img_tensor = np.expand_dims(img_tensor, axis=0)                              # (1, 224, 224, 3)
    img_tensor = tf.keras.applications.efficientnet.preprocess_input(img_tensor) # ✅ correct range

    return img_original, img_tensor


def predict_single(model, image_path=None, image_array=None):
    """
    Run prediction on a single MRI image.

    Returns
    -------
    result : dict
        Keys: label, confidence, gradcam_overlay, original_image.
    """
    img_original, img_tensor = preprocess_image(
        image_path=image_path, image_array=image_array
    )

    # ── Prediction ─────────────────────────────────────────────────────
    prediction = model.predict(img_tensor, verbose=0)[0][0]
    label = "Tumor Detected" if prediction >= 0.5 else "No Tumor"
    confidence = float(prediction) if prediction >= 0.5 else float(1 - prediction)

    # ── Grad-CAM ───────────────────────────────────────────────────────
    last_conv, base_name = find_last_conv_layer(model)
    heatmap = make_gradcam_heatmap(img_tensor, model, last_conv, base_name)
    gradcam_overlay = overlay_gradcam(img_original, heatmap)

    return {
        "label": label,
        "confidence": confidence,
        "gradcam_overlay": gradcam_overlay,
        "original_image": img_original,
    }


# ── CLI entry-point ───────────────────────────────────────────────────
if __name__ == "__main__":
    import sys
    import matplotlib.pyplot as plt

    if len(sys.argv) < 2:
        print("Usage: python predict.py <path_to_mri_image>")
        sys.exit(1)

    image_file = sys.argv[1]
    loaded_model = load_model()
    result = predict_single(loaded_model, image_path=image_file)

    print(f"Prediction : {result['label']}")
    print(f"Confidence : {result['confidence']:.2%}")

    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    axes[0].imshow(result["original_image"])
    axes[0].set_title("Original MRI")
    axes[0].axis("off")
    axes[1].imshow(result["gradcam_overlay"])
    axes[1].set_title("Grad-CAM Overlay")
    axes[1].axis("off")
    plt.tight_layout()
    plt.savefig("prediction_result.png", dpi=150)
    plt.show()
    print("Result saved to prediction_result.png")