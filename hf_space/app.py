"""Gradio demo of BreastDetectNet for a Hugging Face Space.

Research demo only. It is not a medical device and must not be used for diagnosis.
"""

import os

import gradio as gr
import keras
import numpy as np
from huggingface_hub import hf_hub_download

MODEL_REPO = os.environ.get("MODEL_REPO", "YOUR_HF_USERNAME/breastdetectnet")
CLASS_NAMES = ("benign", "malignant", "normal")

model = keras.saving.load_model(hf_hub_download(MODEL_REPO, "breastdetectnet.keras"))


def classify(image):
    if image is None:
        return {}
    x = np.asarray(image.convert("RGB").resize((224, 224)), dtype="float32")[None] / 255.0
    probs = model.predict(x, verbose=0)[0]
    return {c: float(p) for c, p in zip(CLASS_NAMES, probs)}


demo = gr.Interface(
    fn=classify,
    inputs=gr.Image(type="pil", label="Breast ultrasound image"),
    outputs=gr.Label(num_top_classes=3, label="Model output"),
    title="BreastDetectNet: breast ultrasound classification (research demo)",
    description=(
        "Inception-style CNN (2.8M parameters) trained on the public BUSI dataset to sort "
        "ultrasound images into benign, malignant or normal. **Research demo only: not a "
        "medical device and not for diagnosis.** Code: https://github.com/YOUR_GITHUB_USERNAME/breastdetectnet"
    ),
    flagging_mode="never",
)

if __name__ == "__main__":
    demo.launch()
