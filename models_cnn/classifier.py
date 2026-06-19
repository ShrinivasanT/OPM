"""
Compact CNN for image-level pollutant classification.
Input: a multi-band patch (H, W, C). Output: single sigmoid probability that
the patch CONTAINS the target pollutant (marine debris).

Designed for small datasets (~1k patches) on CPU: BatchNorm + GlobalAveragePooling
keep it light and regularized so it can beat the majority-class baseline.
"""

from tensorflow import keras
from tensorflow.keras import layers
from typing import Tuple


def conv_block(x, filters: int):
    x = layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.MaxPooling2D(2)(x)
    return x


def build_classifier(
    input_shape: Tuple[int, int, int],
    filters: Tuple[int, ...] = (32, 64, 128, 256),
    dropout: float = 0.4,
) -> keras.Model:
    """Binary patch classifier (pollutant present vs. not)."""
    inputs = layers.Input(shape=input_shape)
    x = inputs
    for f in filters:
        x = conv_block(x, f)
    # Concat average + max pooling: max preserves small/localized debris signals
    # that average pooling would wash out across the patch.
    gap = layers.GlobalAveragePooling2D()(x)
    gmp = layers.GlobalMaxPooling2D()(x)
    x = layers.Concatenate()([gap, gmp])
    x = layers.Dropout(dropout)(x)
    x = layers.Dense(64, activation="relu")(x)
    x = layers.Dropout(dropout)(x)
    outputs = layers.Dense(1, activation="sigmoid")(x)
    return keras.Model(inputs, outputs, name="debris_classifier")
