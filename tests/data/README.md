# Test models

A real [Teachable Machine](https://teachablemachine.withgoogle.com/) image model with three classes
(Circle, Triangle and Stripes), exported by the site as TensorFlow Lite.

| File | What it is |
|---|---|
| `model_unquant.tflite` | The **Floating point** export |
| `model.tflite` | The **Quantized** export of the same trained model |
| `labels.txt` | The labels file included in both downloads |
| `shapes.tm` | The Teachable Machine project, with the 72 training images |

- **Source:** trained and exported on 27 December 2026 with Teachable Machine 2.4.19 and its default
  settings (50 epochs, batch size 16, learning rate 0.001). The training images are shapes drawn by a
  script. There are no photos.
- **License:** the training images and the trained classes are part of this project, under its MIT
  License. The models also contain the weights of Google's MobileNet V2, which Teachable Machine
  builds on. Google publishes it in [tensorflow/models](https://github.com/tensorflow/models) under
  the Apache License 2.0 (`LICENSE-APACHE-2.0.txt`).
- **Changes:** none. The files are exactly as downloaded.

To export the models again, open `shapes.tm` in Teachable Machine, train, and choose
**Export Model → Tensorflow Lite**. Every training run gives slightly different weights, so the
expected values change too.

The expected predictions in `tests/test_exported_models.py` were calculated with the interpreter in
TensorFlow 2.3.0, without this package.
