#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
PY="${PYTHON:-${HERE}/.venv/bin/python}"
"${PY}" -u "${HERE}/benchmark.py" "$@"
