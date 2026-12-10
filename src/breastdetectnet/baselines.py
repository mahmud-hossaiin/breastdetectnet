"""Transfer-learning baselines used for comparison in the thesis.

ASSUMPTION: the thesis does not give the classification head or the fine-tuning
schedule. We use ImageNet weights, GlobalAveragePooling, Dropout(0.5) and a
softmax layer, and fine-tune the whole backbone. Each backbone gets its own
ImageNet preprocessing, applied inside the model so it receives images in [0, 1]
like BreastDetectNet does.
"""

from __future__ import annotations

import keras
from keras import layers
from keras import ops
from keras.applications import EfficientNetB0, ResNet50, VGG16


@keras.saving.register_keras_serializable(package="breastdetectnet")
class ImageNetPreprocess(layers.Layer):
    """Maps images in [0, 1] to what an ImageNet backbone expects.

    "caffe" (ResNet50, VGG16): RGB->BGR, scale to [0, 255], subtract ImageNet mean.
    "none" (EfficientNetB0): scale to [0, 255]; the backbone normalises internally.
    A layer instead of a Lambda so the saved .keras file loads without unsafe mode.
    """

    def __init__(self, mode: str = "caffe", **kwargs):
        super().__init__(**kwargs)
        self.mode = mode

    def call(self, x):
        x = x * 255.0
        if self.mode == "caffe":
            x = x[..., ::-1] - ops.convert_to_tensor([103.939, 116.779, 123.68], dtype=x.dtype)
        return x

    def get_config(self):
        return {**super().get_config(), "mode": self.mode}


BACKBONES = {
    "resnet50": (ResNet50, "caffe"),
    "vgg16": (VGG16, "caffe"),
    "efficientnetb0": (EfficientNetB0, "none"),
}


def build_transfer_model(
    name: str,
    input_shape=(224, 224, 3),
    num_classes: int = 3,
    weights: str | None = "imagenet",
    trainable_backbone: bool = True,
    dropout: float = 0.5,
) -> keras.Model:
    name = name.lower()
    if name not in BACKBONES:
        raise ValueError(f"Unknown backbone '{name}'. Choose from {sorted(BACKBONES)}")
    backbone_cls, preprocess = BACKBONES[name]

    inputs = keras.Input(shape=input_shape, name="image")
    x = ImageNetPreprocess(preprocess, name="imagenet_preprocess")(inputs)
    backbone = backbone_cls(include_top=False, weights=weights, input_shape=input_shape)
    backbone.trainable = trainable_backbone
    x = backbone(x)
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dropout(dropout, name="dropout")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="predictions")(x)
    return keras.Model(inputs, outputs, name=f"{name}_transfer")
