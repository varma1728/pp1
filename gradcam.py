"""
gradcam.py — Grad-CAM Explainability Module
=============================================
Generates Gradient-weighted Class Activation Map (Grad-CAM) heatmaps to
highlight the regions of an MRI image that most influenced the model's
prediction.

FIX: Complete rewrite using direct GradientTape watching conv_outputs.
This approach correctly maintains gradient flow through EfficientNetB0.
"""

import numpy as np
import cv2
import tensorflow as tf


def find_last_conv_layer(model):
    """
    Find the last Conv2D layer name by scanning the full model graph,
    including inside nested sub-models like EfficientNetB0.
    Returns (layer_name, base_model_name_or_None).
    """
    for layer in reversed(model.layers):
        if hasattr(layer, "layers"):
            for sub_layer in reversed(layer.layers):
                if isinstance(sub_layer, tf.keras.layers.Conv2D):
                    return sub_layer.name, layer.name
        if isinstance(layer, tf.keras.layers.Conv2D):
            return layer.name, None
    raise ValueError("No Conv2D layer found in the model.")


def make_gradcam_heatmap(img_array, model, last_conv_layer_name,
                         base_model_name=None):
    """
    Compute Grad-CAM heatmap by watching the conv layer output directly
    inside GradientTape so gradient flow is always maintained.
    """
    img_tensor = tf.cast(img_array, tf.float32)

    # Get base model (EfficientNetB0) and build a conv-output sub-model
    base_model = model.get_layer(base_model_name) if base_model_name else model
    target_layer = base_model.get_layer(last_conv_layer_name)

    # Sub-model: input → last conv layer output
    conv_model = tf.keras.Model(
        inputs=base_model.inputs,
        outputs=target_layer.output,
        name="conv_model"
    )

    with tf.GradientTape() as tape:
        # Run image through base model up to conv layer
        conv_outputs = conv_model(img_tensor, training=False)

        # CRITICAL: explicitly watch conv_outputs so gradients flow back to it
        tape.watch(conv_outputs)

        # Manually run remaining layers (after EfficientNetB0) on conv_outputs
        x = conv_outputs
        after_base = False
        for layer in model.layers:
            # Skip layers until we pass the base model
            if layer.name == base_model_name:
                after_base = True
                continue
            if after_base:
                x = layer(x, training=False)

        predictions = x
        loss = predictions[:, 0]   # sigmoid binary output

    # Gradients of loss w.r.t conv feature maps
    grads = tape.gradient(loss, conv_outputs)

    # Safety fallback — return blank heatmap instead of crashing
    if grads is None:
        fallback_h = conv_outputs.shape[1] if conv_outputs.shape[1] else 7
        fallback_w = conv_outputs.shape[2] if conv_outputs.shape[2] else 7
        return np.zeros((fallback_h, fallback_w), dtype=np.float32)

    # Global average pool → per-channel importance weights
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))   # (C,)

    # Weight channels and sum → (H, W) heatmap
    conv_out = conv_outputs[0]                              # (H, W, C)
    heatmap  = conv_out @ pooled_grads[..., tf.newaxis]     # (H, W, 1)
    heatmap  = tf.squeeze(heatmap)                          # (H, W)

    # ReLU + normalise
    heatmap  = tf.nn.relu(heatmap)
    max_val  = tf.reduce_max(heatmap)
    if max_val == 0:
        return np.zeros(heatmap.shape, dtype=np.float32)

    heatmap = heatmap / (max_val + tf.keras.backend.epsilon())
    return heatmap.numpy()


def overlay_gradcam(original_image, heatmap, alpha=0.4):
    """
    Overlay the Grad-CAM heatmap on the original image.

    Parameters
    ----------
    original_image : np.ndarray  — RGB (H, W, 3), uint8 0-255
    heatmap        : np.ndarray  — float32 (H, W) values in [0, 1]
    alpha          : float       — heatmap blend strength

    Returns
    -------
    superimposed   : np.ndarray  — RGB (H, W, 3), uint8 0-255
    """
    heatmap_resized = cv2.resize(
        heatmap, (original_image.shape[1], original_image.shape[0])
    )
    heatmap_uint8 = np.uint8(255 * heatmap_resized)
    jet = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    jet = cv2.cvtColor(jet, cv2.COLOR_BGR2RGB)
    superimposed = np.uint8(jet * alpha + original_image * (1 - alpha))
    return superimposed