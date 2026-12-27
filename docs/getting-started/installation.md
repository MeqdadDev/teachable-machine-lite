# Installation

## Install the package { #how-to-install-the-package }

=== "pip"

    ```bash
    pip install teachable-machine-lite
    ```

=== "uv"

    ```bash
    uv add teachable-machine-lite
    ```

=== "Poetry"

    ```bash
    poetry add teachable-machine-lite
    ```

=== "PDM"

    ```bash
    pdm add teachable-machine-lite
    ```

=== "Pipenv"

    ```bash
    pipenv install teachable-machine-lite
    ```

=== "pixi"

    ```bash
    pixi add "python=3.13"
    pixi add --pypi teachable-machine-lite
    ```

Except for pip, run these inside a project you have already created with that tool.

Use Python 3.14 or earlier: the LiteRT runtime has no version for Python 3.15 yet.

The right runtime for your system is installed automatically. Before you start, check that your
system and Python version are [supported](requirements.md#supported-platforms).

The webcam examples also need OpenCV. Its package is called `opencv-python`; install it the same way:

```bash
pip install opencv-python
```

## Install on Raspberry Pi OS { #how-to-install-on-raspberry-pi-os }

Raspberry Pi OS Bookworm and later don't allow `pip install` into the system Python
(you'll see `error: externally-managed-environment`). Create a virtual environment first.
`--system-site-packages` lets it use the Picamera2 and OpenCV packages installed with `apt`,
so you don't need `opencv-python` from pip:

```bash
sudo apt install -y python3-picamera2 python3-opencv
python -m venv --system-site-packages ~/tm-env
source ~/tm-env/bin/activate
pip install teachable-machine-lite
```

Run `source ~/tm-env/bin/activate` again in every new terminal before running your code.

On 32-bit Raspberry Pi OS, follow [these steps](#raspberry-pi-32-bit) instead of the last command.

## 32-bit Raspberry Pi OS { #raspberry-pi-32-bit }

The 64-bit system is the better choice. If you have to use the 32-bit one, you need Python 3.11 or
earlier. Check both with:

```bash
python -c "import platform, struct; print(platform.python_version(), struct.calcsize('P') * 8, platform.machine())"
```

- If it ends in `32 armv7l`, `pip install teachable-machine-lite` works.
- If it ends in `32 aarch64`, which is normal on Raspberry Pi 4 and 5, pip mistakes the system for a
  64-bit one and can't find a runtime. Install the parts yourself:

```bash
pip install "numpy<2" "Pillow>=10.1" tflite-runtime
pip install --no-deps teachable-machine-lite
```

Raspberry Pi 1, Zero and Zero W aren't supported, because no runtime is available for them.

## Intel Macs { #intel-macs }

Use Python 3.9, 3.10 or 3.11. LiteRT no longer releases versions for Intel Macs, and the last one,
from 2024, doesn't support newer Python versions. It also needs NumPy below 2, which is installed
automatically since version 1.3.1. Macs with Apple silicon aren't affected.

## Install with conda

The package isn't on conda-forge. Create a conda environment, then use pip inside it:

```bash
conda create -n teachable-machine-lite python=3.13 pip
conda activate teachable-machine-lite
pip install teachable-machine-lite
```

## Check the installation

This prints the TensorFlow Lite runtime the package is using:

```bash
python -c "import teachable_machine_lite as t; print(t.RUNTIME)"
```

On most systems it prints `ai-edge-litert`.

## Next step

[Export your model](export-model.md), then follow the [Quick Start](quickstart.md).
