# Roadmap

Written 27 December 2026, against v1.3.0. Each item says whether it was **tested** while writing this
plan or only **read** about. See [What was checked](#what-was-checked).

## Summary

1. **Two kinds of users get a package that installs but can't load a model**: Macs with an Intel
   processor, and 32-bit Raspberry Pi OS. Both get an old runtime built for NumPy 1, together with
   NumPy 2. Limiting NumPy on those systems fixes it.
2. **Python 3.9 on Windows can't install the package at all**, although the documentation says it can.
3. **No system can use Python 3.15 yet**, because LiteRT has no version for it. Tools that pick the newest
   Python, such as pixi, fail until you choose 3.14 or earlier.
4. **uv, Poetry, PDM, Pipenv and pixi work** with a supported Python. They only need documentation.
5. **conda is blocked**: the runtime, `ai-edge-litert`, isn't on conda-forge.
6. **The best new feature is sound models.** Teachable Machine exports them as TensorFlow Lite.

## Teachable Machine today

The site is online (release 2.4.19). All three TensorFlow Lite exports of an image model worked:

| Export | File in the download | Size | Supported here |
|---|---|---|---|
| Floating point | `model_unquant.tflite` | 2.1 MB | Yes |
| Quantized | `model.tflite` | 0.8 MB | Yes |
| Edge TPU | `model_edgetpu.tflite` | 0.9 MB | No. It contains an operation that only Google's Coral hardware runs |

Each download also holds `labels.txt`. Conversion took from under a minute to about two minutes.

## What users get today

This is what installing v1.3.0 gives on each system.

| System | Python 3.9 | Python 3.10 | Python 3.11 | Python 3.12 – 3.14 |
|---|---|---|---|---|
| Linux, 64-bit (PC and ARM) | LiteRT 2.1.0 | LiteRT 2.4.1 | LiteRT 2.5.0 | LiteRT 2.5.0 |
| Windows, x86-64 | **Fails** | LiteRT 2.4.1 | LiteRT 2.5.0 | LiteRT 2.5.0 |
| Windows, ARM | **Fails** | **Fails** | LiteRT 2.5.0 | LiteRT 2.5.0 |
| Mac, Apple silicon | LiteRT 2.0.3 | LiteRT 2.4.1 | LiteRT 2.5.0 | LiteRT 2.5.0 |
| Mac, Intel | **Installs, can't load models** | **Installs, can't load models** | **Installs, can't load models** | **Fails** |

- **Python 3.9 and 3.10** stay on the versions above. LiteRT 2.5.0 needs Python 3.11 or later, so they
  won't get new ones.
- **Intel Macs** get LiteRT 1.0.1 from August 2024. The LiteRT team
  [says it only supports Apple silicon](https://github.com/google-ai-edge/LiteRT/issues/4794).

32-bit Raspberry Pi OS uses `tflite-runtime` 2.14.0, last released in 2023:

| 32-bit system | Result |
|---|---|
| Python 3.9 – 3.11, 32-bit kernel | **Installs, can't load models** until NumPy is below 2 |
| Python 3.12 or later, such as Trixie | Installs without a runtime, so importing it fails |
| Any Python on a 64-bit kernel, the default on Pi 4 and Pi 5 | **Fails**: pip sees a 64-bit processor and looks for LiteRT |
| Pi 1, Zero and Zero W (ARMv6) | Fails: no runtime exists |

## Releases

Sizes are relative: **S** is a small change, **M** is several connected changes, **L** is a project of
its own.

### 1.3.1: works where it says it works

**Status:** implemented, not released yet.

No change to how the package behaves.

| Change | Why | Size | Checked |
|---|---|---|---|
| Require NumPy below 2 on Intel Macs and 32-bit ARM | Models can't load there otherwise | S | Tested |
| Correct the supported systems, including Python 3.15, Intel Macs, Windows on Python 3.9 and 32-bit Raspberry Pi OS | The documentation promises systems that fail | S | Tested |
| Say that Edge TPU exports don't work | The documentation doesn't mention them | S | Read |
| Test real exports, floating point and quantized | All earlier test models are synthetic | M | Tested |
| Run the tests every week | A new LiteRT, NumPy or Pillow can break the package without any change here | S | Read |
| Also test Intel Mac, Windows on ARM, Python 3.10 and 3.14 on Windows, 3.14 on Mac, and 3.11 on Linux ARM | CI tests Windows, Mac and Linux ARM only on Python 3.13 | S | Read |
| Add install steps for uv, Poetry, PDM, Pipenv and pixi | They work, but nothing says so | S | Tested |
| Improve the PyPI page: shorter summary, keywords, issues link, classifiers | It has no keywords, and the summary is 175 characters | S | Read |
| Save `requirements.txt` as UTF-8 | It is UTF-16, so Git treats it as a binary file and shows no changes | S | Tested |

### 1.3.2: bug fix

| Change | Why | Size | Checked |
|---|---|---|---|
| Load models from folders with non-English names on Windows | A model in a folder named in Arabic fails with "Could not open", though `labels.txt` beside it loads. Reading the file in Python and passing its contents works | S | Tested |

### 1.4.0: easier to use

| Change | Why | Size | Checked |
|---|---|---|---|
| An option to crop the centre square | Teachable Machine crops its training images. This package squeezes wide camera frames instead, and users must crop by hand | S | Read |
| Open the downloaded `.zip` directly | No unzipping, and the labels always match the model | S | Read |
| A clear error for Edge TPU models | The runtime's own message doesn't explain the problem | S | Read |
| A command: `teachable-machine-lite photo.jpg --model model.zip` | Usable without writing Python | S | Read |
| Type hints and `teachable_machine_lite.__version__` | Better editor support. The version isn't available in the installed package | S | Read |

Cropping must stay off by default, because turning it on changes predictions.

### 1.5.0: sound models

| Change | Why | Size | Checked |
|---|---|---|---|
| Classify sound with Teachable Machine's audio export | People have asked Google for this since 2019 ([#36](https://github.com/googlecreativelab/teachablemachine-community/issues/36), [#261](https://github.com/googlecreativelab/teachablemachine-community/issues/261)). Google's converter puts the audio processing inside the model, so Python only passes in sound samples | M | Read |

First export one sound model and check that LiteRT runs it.

### When something changes elsewhere

- **Add Python 3.15** once LiteRT supports it: one CI job, one classifier and the documentation. (S, read)
- **Move the documentation off Material for MkDocs** before it reaches end of life on 5 May 2027. Its
  authors recommend Zensical, their successor to it. (M, read)

### 2.0.0: only when there is a reason

- **Drop Python 3.9 and 3.10.** Both have reached end of life and no longer get new LiteRT versions.
  [Releasing](docs/project/releasing.md) counts this as a breaking change.
- **Drop `tflite-runtime`** once 32-bit systems are no longer worth supporting.
- **Drop the TensorFlow fallback.** TensorFlow marks its built-in interpreter as deprecated and
  scheduled for removal.

### Not planned

- **Running on Edge TPU hardware.** Google archived its Python library for it, PyCoral, and testing
  needs the hardware. Reconsider if users ask.
- **Pose models.** Teachable Machine doesn't export them as TensorFlow Lite.
- **Automatic install on 32-bit Raspberry Pi OS with a 64-bit kernel.** Python's dependency rules can't
  tell it apart from a 64-bit system. Document the manual steps instead.

## Package managers

| Tool | Today | What to do | Size | Checked |
|---|---|---|---|---|
| pip | Works | Nothing | – | Tested |
| uv | Works | Document `uv add teachable-machine-lite` | S | Tested |
| Poetry | Works | Document `poetry add` | S | Tested |
| PDM | Works | Document `pdm add` | S | Tested |
| Pipenv | Works | Document `pipenv install` | S | Tested |
| pixi | Works with Python 3.14 or earlier | Document `pixi add --pypi` with a Python version | S | Tested |
| piwheels | Lists this package, but has no files for either runtime | Nothing: it can't help 32-bit users | – | Tested |
| **conda-forge** | **Not available** | Wait for the runtime, see below | L | Read |

### conda-forge

`ai-edge-litert` has to be there first. Someone
[asked for it](https://github.com/conda-forge/staged-recipes/issues/31754) in December 2025, and nobody
has added it. Building it from source is a large job.

Using conda-forge's TensorFlow instead isn't a good way around this. It brings back the large
dependency this package exists to avoid, its Windows version is 1.14, and its interpreter is
deprecated.

**Recommendation:** document pip inside a conda environment now, and follow that request. Once LiteRT
is available, the recipe for this package is small (S).

## Order of work

1. 1.3.1: correct dependencies, honest documentation, real test models.
2. 1.3.2: models in folders with non-English names on Windows.
3. 1.4.0: cropping, `.zip` files and the command.
4. 1.5.0: sound models.
5. conda-forge, whenever LiteRT arrives there.

## What was checked

- **Exports.** A three-class model was trained on the live site with generated shapes, then exported in
  all three formats. The floating point and quantized files now run in the test
  suite. LiteRT can't load the Edge TPU file.
- **Predictions.** The exported models were run in TensorFlow 2.3.0, without this package. Floating
  point predictions from LiteRT 2.5.0 match to within 0.00001. Quantized ones differ by up to 0.026
  on the test images, so the quantized test allows 0.04.
- **Installing.** uv worked out the versions in the table for every system. The full test suite also
  passed on Windows with Python 3.10 and 3.14, and on Linux with Python 3.9. pip on Windows with
  Python 3.9 failed.
- **Intel Macs.** No Intel Mac was used. LiteRT 1.0.1 for Linux failed to load every model with
  NumPy 2.4, and passed all tests with NumPy 1.26. The Mac version is built against the same NumPy.
- **32-bit ARM.** This ran in an emulator, not on a Raspberry Pi. No model loaded with NumPy 2.4. With
  NumPy 1.26 both real exports ran, floating point and quantized. A small quantized model made for the
  tests crashed the emulator. Whether that happens on a real Pi is unknown. The 64-bit kernel case was
  simulated.
- **Package managers.** uv, Poetry, PDM and Pipenv could all resolve v1.3.0. pixi installed it on
  Linux with Python 3.13, and failed with Python 3.15.
