"""
Centralized model definitions for tomato leaf disease classification.

Contains:
- CNN baseline builder
- MobileNetV2 transfer learning builder
- MobileNetV2 fine-tuning utility
"""

import tensorflow as tf


def build_cnn_model(
    input_shape=(224, 224, 3),
    num_classes=3,
    learning_rate=1e-3,
):
    """
    Build and compile a beginner-friendly CNN model.

    Architecture:
    - 3 Conv2D + MaxPooling blocks
    - Flatten + Dense + Dropout
    - Softmax output for 3 classes
    """
    model = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=input_shape),
            tf.keras.layers.Conv2D(32, 3, padding="same", activation="relu"),
            tf.keras.layers.MaxPooling2D(pool_size=2),
            tf.keras.layers.Conv2D(64, 3, padding="same", activation="relu"),
            tf.keras.layers.MaxPooling2D(pool_size=2),
            tf.keras.layers.Conv2D(128, 3, padding="same", activation="relu"),
            tf.keras.layers.MaxPooling2D(pool_size=2),
            tf.keras.layers.Flatten(),
            tf.keras.layers.Dense(128, activation="relu"),
            tf.keras.layers.Dropout(0.5),
            tf.keras.layers.Dense(num_classes, activation="softmax"),
        ],
        name="simple_cnn",
    )

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def build_mobilenet_model(
    input_shape=(224, 224, 3),
    num_classes=3,
    dropout_rate=0.3,
    learning_rate=1e-3,
    alpha: float = 1.0,
):
    """
    Build and compile MobileNetV2 transfer learning model.

    Notes:
    - Uses ImageNet pretrained weights
    - Base model is frozen at first
    - Input preprocessing must use MobileNetV2 preprocess_input
      (handled in preprocessing.py)
    """
    base_model = tf.keras.applications.MobileNetV2(
        input_shape=input_shape,
        include_top=False,
        weights="imagenet",
        alpha=alpha,
    )
    base_model.trainable = False

    inputs = tf.keras.Input(shape=input_shape)
    x = base_model(inputs, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(dropout_rate)(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax")(x)

    model = tf.keras.Model(inputs=inputs, outputs=outputs, name="mobilenetv2_classifier")

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def _get_mobilenet_base(model: tf.keras.Model) -> tf.keras.Model:
    """Find the MobileNetV2 base model inside the classifier model."""
    for layer in model.layers:
        if isinstance(layer, tf.keras.Model) and "mobilenet" in layer.name.lower():
            return layer
    raise ValueError("MobileNetV2 base model was not found inside this model.")


def enable_fine_tuning(
    model: tf.keras.Model,
    unfreeze_layers: int = 20,
    learning_rate: float = 1e-5,
) -> tf.keras.Model:
    """
    Optional fine-tuning step.

    Unfreezes the top `unfreeze_layers` of MobileNetV2 and recompiles
    with a lower learning rate.
    """
    base_model = _get_mobilenet_base(model)
    base_model.trainable = True

    if unfreeze_layers <= 0:
        raise ValueError("unfreeze_layers must be > 0")

    split_index = max(0, len(base_model.layers) - unfreeze_layers)
    for layer in base_model.layers[:split_index]:
        layer.trainable = False

    for layer in base_model.layers[split_index:]:
        if isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = False
        else:
            layer.trainable = True

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    print(
        "[INFO] Fine-tuning enabled: "
        f"top {unfreeze_layers} MobileNetV2 layers unfrozen, "
        f"learning_rate={learning_rate}"
    )
    return model
