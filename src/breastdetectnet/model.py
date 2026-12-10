"""BreastDetectNet: an Inception-style CNN for 3-class breast ultrasound classification.

Architecture reconstructed from the thesis (Hossain, 2025, Fig. 3.4 and Sec. 3.8).
The reconstruction reproduces the reported parameter counts exactly:

    total params        2,832,403
    non-trainable           1,472   (BatchNorm moving mean/variance)

Details the thesis does not state are marked ``ASSUMPTION`` below and exposed as
arguments so they can be changed once the original training code is recovered.
"""

from __future__ import annotations

import keras
from keras import layers

CLASS_NAMES = ("benign", "malignant", "normal")

# (1x1, 3x3 reduce, 3x3, 5x5 reduce, 5x5, pool proj), from Fig. 3.4 of the thesis.
INCEPTION_CONFIGS = {
    "1a": (64, 32, 64, 16, 32, 32),
    "1b": (96, 48, 96, 24, 48, 48),
    "2a": (128, 64, 128, 32, 64, 64),
    "2b": (160, 80, 160, 40, 80, 80),
    "3a": (256, 128, 256, 64, 128, 128),
}


def inception_module(x, filters, name: str, activation: str = "relu"):
    """GoogLeNet-style inception block with 1x1 dimensionality reduction.

    ASSUMPTION: branch convolutions use ReLU and no BatchNorm. The thesis counts
    only 4 BatchNorm layers in the whole network, so the blocks cannot carry BN.
    """
    f1, r3, f3, r5, f5, pp = filters
    conv = lambda f, k, n: layers.Conv2D(f, k, padding="same", activation=activation, name=f"{name}_{n}")

    b1 = conv(f1, 1, "1x1")(x)
    b3 = conv(f3, 3, "3x3")(conv(r3, 1, "3x3_reduce")(x))
    b5 = conv(f5, 5, "5x5")(conv(r5, 1, "5x5_reduce")(x))
    bp = layers.MaxPooling2D(3, strides=1, padding="same", name=f"{name}_pool")(x)
    bp = conv(pp, 1, "pool_proj")(bp)
    return layers.Concatenate(name=f"{name}_concat")([b1, b3, b5, bp])


def build_breastdetectnet(
    input_shape=(224, 224, 3),
    num_classes: int = len(CLASS_NAMES),
    leaky_relu_slope: float = 0.3,  # ASSUMPTION: Keras default; not stated in thesis
    clipped_relu_max: float = 6.0,  # ASSUMPTION: cap value of the "clipped ReLU" not stated
    dropout: float = 0.5,
    dense_units: int = 512,
) -> keras.Model:
    inputs = keras.Input(shape=input_shape, name="image")

    # Stem: conv 7x7/2 -> LeakyReLU -> BN -> maxpool 3x3/2
    x = layers.Conv2D(32, 7, strides=2, padding="same", name="conv1")(inputs)
    x = layers.LeakyReLU(negative_slope=leaky_relu_slope, name="conv1_lrelu")(x)
    x = layers.BatchNormalization(name="conv1_bn")(x)
    x = layers.MaxPooling2D(3, strides=2, padding="same", name="pool1")(x)  # 56x56

    # conv 3x3/1 -> LeakyReLU -> BN -> maxpool 5x5/2 (Fig. 3.4 lists a 5x5 pool here)
    x = layers.Conv2D(64, 3, padding="same", name="conv2")(x)
    x = layers.LeakyReLU(negative_slope=leaky_relu_slope, name="conv2_lrelu")(x)
    x = layers.BatchNormalization(name="conv2_bn")(x)
    x = layers.MaxPooling2D(5, strides=2, padding="same", name="pool2")(x)  # 28x28

    x = inception_module(x, INCEPTION_CONFIGS["1a"], "inc1a")  # 192 ch
    x = inception_module(x, INCEPTION_CONFIGS["1b"], "inc1b")  # 288 ch
    x = layers.MaxPooling2D(3, strides=2, padding="same", name="pool3")(x)  # 14x14
    x = inception_module(x, INCEPTION_CONFIGS["2a"], "inc2a")  # 384 ch
    x = inception_module(x, INCEPTION_CONFIGS["2b"], "inc2b")  # 480 ch
    x = layers.MaxPooling2D(3, strides=2, padding="same", name="pool4")(x)  # 7x7
    x = inception_module(x, INCEPTION_CONFIGS["3a"], "inc3a")  # 768 ch

    # Head: two 320-filter convs with clipped ReLU + BN
    x = layers.Conv2D(320, 1, padding="same", name="conv3")(x)
    x = layers.ReLU(max_value=clipped_relu_max, name="conv3_crelu")(x)
    x = layers.BatchNormalization(name="conv3_bn")(x)
    x = layers.Conv2D(320, 3, padding="same", name="conv4")(x)
    x = layers.ReLU(max_value=clipped_relu_max, name="conv4_crelu")(x)
    x = layers.BatchNormalization(name="conv4_bn")(x)

    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dense(dense_units, activation="relu", name="fc")(x)
    x = layers.Dropout(dropout, name="dropout")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="predictions")(x)
    return keras.Model(inputs, outputs, name="BreastDetectNet")


if __name__ == "__main__":
    build_breastdetectnet().summary()
