# Requirements

## Python version

Python 3.9 to 3.14. LiteRT has no version for Python 3.15 yet.

## Dependencies

| Package | Version | When it's installed |
|---|---|---|
| `numpy` | 1.23.2 or later. Below 2 on Intel Macs and 32-bit ARM | Always |
| `Pillow` | 10.1 or later | Always |
| `ai-edge-litert` (LiteRT, Google's TensorFlow Lite runtime) | Newest for your Python version | Everywhere except 32-bit ARM (`armv7l`) |
| `tflite-runtime` | 2.14.0 or earlier | 32-bit ARM with Python 3.11 or earlier |

Installing the package picks the right runtime for your system.

## Supported platforms

| Platform | Python | Runtime |
|---|---|---|
| Linux 64-bit (x86-64 and ARM), including Raspberry Pi OS **64-bit** | 3.9 – 3.14 | `ai-edge-litert` |
| Windows (x86-64) | 3.10 – 3.14 | `ai-edge-litert` |
| Windows (ARM) | 3.11 – 3.14 | `ai-edge-litert` |
| macOS (Apple silicon) | 3.9 – 3.14 | `ai-edge-litert` |
| macOS (Intel) | 3.9 – 3.11 | `ai-edge-litert` 1.0.1 |
| Raspberry Pi OS **32-bit** (Pi 2 or newer) | 3.9 – 3.11 | `tflite-runtime` |

- **Python 3.9 and 3.10** get an older LiteRT, because new versions need Python 3.11 or later.
- **Python 3.9 on Windows** isn't supported: LiteRT was never released for it.
- **Intel Macs** need [Python 3.11 or earlier](installation.md#intel-macs).
- **32-bit Raspberry Pi OS** often needs [manual steps](installation.md#raspberry-pi-32-bit). Its Trixie
  version has Python 3.13, for which there is no runtime. Use the 64-bit system if you can.
- **Raspberry Pi 1, Zero and Zero W** aren't supported.
- **Linux without glibc**, such as Alpine, isn't supported.

The automated tests run on all of these except 32-bit Raspberry Pi OS, though not with every Python
version on every system.

If your system has no runtime but TensorFlow is installed, the package uses `tensorflow.lite`.

## About NumPy 2

NumPy 2 works everywhere except Intel Macs and 32-bit ARM. The last runtimes for those two are built
for NumPy 1, and can't load a model with NumPy 2. Since version 1.3.1 the right NumPy is installed
automatically. With version 1.3.0, install it yourself:

```bash
pip install "numpy<2"
```
