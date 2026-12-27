"""
Tests with real Teachable Machine exports (see tests/data/README.md).

The other tests use small models made for testing. These load actual floating point and
quantized exports and compare their predictions with values calculated separately in
TensorFlow 2.3.0, so they also catch pixels prepared in the wrong way.
"""

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from teachable_machine_lite import TeachableMachineLite

DATA = Path(__file__).parent / "data"
SIZE = 224
CLASSES = ["Circle", "Triangle", "Stripes"]

# Confidence in percent for each class, in the order of CLASSES.
FLOAT_EXPECTED = {
    "circle": [99.9953, 0.0019, 0.0028],
    "triangle": [0.0009, 99.9984, 0.0007],
    "stripes": [0.0003, 0.0004, 99.9993],
    "half_circle": [95.3856, 4.1439, 0.4705],
    "square": [14.6067, 78.5259, 6.8674],
    "gradient": [24.3598, 9.0120, 66.6282],
    "two_bars": [11.6007, 7.4163, 80.9830],
}
QUANTIZED_EXPECTED = {
    "circle": [99.6094, 0.0, 0.0],
    "triangle": [0.0, 99.6094, 0.0],
    "stripes": [0.0, 0.0, 99.6094],
    "half_circle": [89.8438, 8.9844, 1.5625],
    "square": [2.7344, 94.5312, 2.7344],
    "gradient": [7.4219, 5.8594, 87.1094],
    "two_bars": [5.0781, 7.0312, 88.2812],
}


def paint(mask, foreground, background):
    return np.where(mask[..., None], foreground, background)


def pattern(name):
    """Return a generated 224x224 RGB test image."""
    y, x = np.mgrid[0:SIZE, 0:SIZE]
    distance = (x - 112) ** 2 + (y - 112) ** 2
    if name == "circle":
        pixels = paint(distance <= 60**2, (120, 30, 60), (215, 225, 240))
    elif name == "triangle":
        inside = (y >= 60) & (y <= 164) & (abs(x - 112) <= (y - 60) * 0.6)
        pixels = paint(inside, (20, 40, 100), (240, 220, 210))
    elif name == "stripes":
        pixels = paint(x // 15 % 2 == 0, (30, 60, 30), (225, 240, 215))
    elif name == "half_circle":
        pixels = paint((distance <= 70**2) & (y <= 112), (90, 20, 20), (230, 230, 230))
    elif name == "square":
        pixels = paint((abs(x - 112) < 50) & (abs(y - 112) < 50), (20, 60, 160), (250, 230, 190))
    elif name == "gradient":
        pixels = np.stack([x, y, SIZE - 1 - x], axis=-1)
    elif name == "two_bars":
        pixels = paint(x // 56 % 2 == 0, (200, 60, 20), (250, 220, 180))
    else:
        raise ValueError(name)
    return Image.fromarray(pixels.astype(np.uint8))


@pytest.fixture(scope="module")
def float_model():
    return TeachableMachineLite(
        model_path=str(DATA / "model_unquant.tflite"), labels_file_path=str(DATA / "labels.txt"))


@pytest.fixture(scope="module")
def quantized_model():
    return TeachableMachineLite(
        model_path=str(DATA / "model.tflite"), labels_file_path=str(DATA / "labels.txt"))


def check(model, image, expected, tolerance):
    result = model.classify_image(image, top_k=len(CLASSES))
    confidences = {item["label"]: item["confidence"] for item in result["predictions"]}
    np.testing.assert_allclose([confidences[label] for label in CLASSES], expected, atol=tolerance)
    assert result["label"] == CLASSES[int(np.argmax(expected))]


@pytest.mark.parametrize("name", FLOAT_EXPECTED)
def test_float_export_matches_tensorflow(float_model, tmp_path, name):
    path = tmp_path / f"{name}.png"
    pattern(name).save(path)
    check(float_model, str(path), FLOAT_EXPECTED[name], tolerance=0.1)


@pytest.mark.parametrize("name", QUANTIZED_EXPECTED)
def test_quantized_export_matches_tensorflow(quantized_model, tmp_path, name):
    # Runtimes round quantized calculations differently: LiteRT 2.5 is up to 2.6 points
    # away from TensorFlow 2.3 on these images.
    path = tmp_path / f"{name}.png"
    pattern(name).save(path)
    check(quantized_model, str(path), QUANTIZED_EXPECTED[name], tolerance=4)


def test_exports_accept_camera_frames(float_model, quantized_model):
    frame = np.asarray(pattern("square"))[..., ::-1]
    check(float_model, frame, FLOAT_EXPECTED["square"], tolerance=0.1)
    check(quantized_model, frame, QUANTIZED_EXPECTED["square"], tolerance=4)
