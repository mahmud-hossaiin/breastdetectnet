"""The reconstructed architecture must match the parameter counts reported in the thesis."""

import numpy as np

from breastdetectnet import build_breastdetectnet
from breastdetectnet.metrics import compute_metrics

THESIS_TOTAL_PARAMS = 2_832_403
THESIS_NON_TRAINABLE = 1_472


def test_param_counts_match_thesis():
    model = build_breastdetectnet()
    non_trainable = sum(int(np.prod(w.shape)) for w in model.non_trainable_weights)
    assert model.count_params() == THESIS_TOTAL_PARAMS
    assert non_trainable == THESIS_NON_TRAINABLE


def test_output_is_probability_over_three_classes():
    model = build_breastdetectnet()
    out = model.predict(np.random.rand(2, 224, 224, 3).astype("float32"), verbose=0)
    assert out.shape == (2, 3)
    np.testing.assert_allclose(out.sum(1), 1.0, rtol=1e-5)


def test_metrics_reproduce_thesis_confusion_matrix():
    # Fig. 4.1 of the thesis: rows = actual, cols = predicted (benign, malignant, normal)
    cm = np.array([[85, 2, 1], [9, 31, 2], [1, 0, 23]])
    y_true = np.repeat(np.arange(3), cm.sum(1))
    y_pred = np.concatenate([np.repeat(np.arange(3), row) for row in cm])
    m = compute_metrics(y_true, np.eye(3)[y_pred])
    assert round(m["accuracy"], 2) == 0.90
    assert round(m["weighted"]["precision"], 2) == 0.91
    assert round(m["per_class"]["malignant"]["sensitivity"], 3) == 0.738
