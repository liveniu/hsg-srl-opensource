#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
python3 -m venv --system-site-packages "${HERE}/.venv"
"${HERE}/.venv/bin/python" -c 'import numpy, cv2, torch, yaml; print(numpy.__version__, cv2.__version__, torch.__version__)'
echo "Environment created with the Jetson host packages. See README.md for the measurement configuration."
