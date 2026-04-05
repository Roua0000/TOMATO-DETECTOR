"""
Preprocessing utilities for tomato leaf classification.

This file contains:
- image normalization for CNN
- preprocessing for MobileNetV2
- data augmentation
- single-image preprocessing for inference
"""

from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import tensorflow as tf
from PIL import Image


# ----------------------------------------------------------------------------
# Dataset-level preprocessing
# ----------------------------------------------------------------------------

def normalize_for_cnn(image: tf.Tensor, label: tf.Tensor):
    """Normalize images to [0, 1] for the simple CNN baseline."""
    image = tf.cast(image, tf.float32) / 255.0
    return image, label


def preprocess_for_mobilenet(image: tf.Tensor, label: tf.Tensor):
    """Apply MobileNetV2 preprocessing (maps RGB values to roughly [-1, 1])."""
    image = tf.cast(image, tf.float32)
    image = tf.keras.applications.mobilenet_v2.preprocess_input(image)
    return image, label


def create_augmentation() -> tf.keras.Sequential:
    """Create a simple augmentation pipeline for training data only."""
    return tf.keras.Sequential(
        [
            tf.keras.layers.RandomFlip("horizontal"),
            tf.keras.layers.RandomRotation(0.15),
            tf.keras.layers.RandomZoom(0.15),
            tf.keras.layers.RandomContrast(0.1),
        ],
        name="data_augmentation",
    )


def prepare_dataset(
    dataset: tf.data.Dataset,
    model_type: str,
    augmentation: Optional[tf.keras.Sequential] = None,
    training: bool = False,
) -> tf.data.Dataset:
    """
    Prepare a dataset according to the selected model type.

    Args:
        dataset: Raw dataset from data_loader.py (resized, batched)
        model_type: "cnn" or "mobilenet"
        augmentation: optional augmentation layer
        training: set True only for training dataset
    """
    if training and augmentation is not None:
        dataset = dataset.map(
            lambda x, y: (augmentation(x, training=True), y),
            num_parallel_calls=tf.data.AUTOTUNE,
        )

    if model_type == "cnn":
        dataset = dataset.map(normalize_for_cnn, num_parallel_calls=tf.data.AUTOTUNE)
    elif model_type == "mobilenet":
        dataset = dataset.map(preprocess_for_mobilenet, num_parallel_calls=tf.data.AUTOTUNE)
    else:
        raise ValueError("model_type must be 'cnn' or 'mobilenet'")

    return dataset.prefetch(tf.data.AUTOTUNE)


# ----------------------------------------------------------------------------
# Single image preprocessing for prediction
# ----------------------------------------------------------------------------


def preprocess_single_image(
    image_path: str,
    model_type: str = "cnn",
    target_size: Tuple[int, int] = (224, 224),
) -> np.ndarray:
    """
    Preprocess one image and return shape (1, 224, 224, 3).

    - CNN: values in [0, 1]
    - MobileNetV2: tf.keras.applications.mobilenet_v2.preprocess_input
    """
    path = Path(image_path)
    if not path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")

    image = Image.open(path)
    if image.mode != "RGB":
        image = image.convert("RGB")
    image = image.resize(target_size, Image.Resampling.LANCZOS)
    image_array = np.array(image, dtype=np.float32)

    if model_type == "cnn":
        image_array = image_array / 255.0
    elif model_type == "mobilenet":
        image_array = tf.keras.applications.mobilenet_v2.preprocess_input(image_array)
        image_array = np.array(image_array, dtype=np.float32)
    else:
        raise ValueError("model_type must be 'cnn' or 'mobilenet'")

    image_array = np.expand_dims(image_array, axis=0)
    return image_array


def load_raw_image(image_path: str) -> np.ndarray:
    """Load image for visualization only (no preprocessing)."""
    path = Path(image_path)
    if not path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")

    image = Image.open(path)
    if image.mode != "RGB":
        image = image.convert("RGB")
    return np.array(image)
