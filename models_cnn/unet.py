"""
U-Net CNN for binary (e.g. plastic debris) or multi-class segmentation.
"""

from tensorflow import keras
from tensorflow.keras import layers
from typing import Tuple


def build_unet(
    input_shape: Tuple[int, int, int],
    num_classes: int = 2,
    filters: Tuple[int, ...] = (64, 128, 256, 512),
) -> keras.Model:
    """
    U-Net for segmentation.
    - input_shape: (H, W, C)
    - num_classes: 2 for binary (debris/background), or 16 for MARIDA full.
    """
    inputs = layers.Input(shape=input_shape)
    skip = []

    # Encoder
    x = inputs
    for f in filters:
        x = layers.Conv2D(f, (3, 3), activation="relu", padding="same")(x)
        x = layers.Conv2D(f, (3, 3), activation="relu", padding="same")(x)
        skip.append(x)
        x = layers.MaxPooling2D((2, 2))(x)

    # Bottleneck
    x = layers.Conv2D(filters[-1] * 2, (3, 3), activation="relu", padding="same")(x)
    x = layers.Conv2D(filters[-1] * 2, (3, 3), activation="relu", padding="same")(x)

    # Decoder
    for f, s in zip(reversed(filters), reversed(skip)):
        x = layers.UpSampling2D((2, 2))(x)
        x = layers.Concatenate()([x, s])
        x = layers.Conv2D(f, (3, 3), activation="relu", padding="same")(x)
        x = layers.Conv2D(f, (3, 3), activation="relu", padding="same")(x)

    if num_classes == 1:
        outputs = layers.Conv2D(1, (1, 1), activation="sigmoid")(x)
    else:
        outputs = layers.Conv2D(num_classes, (1, 1), activation="softmax")(x)

    return keras.Model(inputs=inputs, outputs=outputs)
