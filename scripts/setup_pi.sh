#!/usr/bin/env bash
# Python environment for the vision part on a 64-bit Raspberry Pi OS.
set -e
if [ "$(getconf LONG_BIT)" != "64" ]; then
  echo "This OS is 32-bit userland. Reflash 64-bit Raspberry Pi OS first." >&2
  exit 1
fi
sudo apt update
sudo apt install -y unzip python3-venv python3-numpy python3-opencv
python3 -m venv --system-site-packages ~/qcenv
source ~/qcenv/bin/activate
pip install onnxruntime
python -c "import onnxruntime, cv2, numpy; print('OK', onnxruntime.__version__, cv2.__version__)"
