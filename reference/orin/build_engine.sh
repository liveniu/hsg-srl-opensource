#!/usr/bin/env bash
# Export on the target board. Ultralytics workspace is in GiB: 0.5 = 512 MiB.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "${HERE}/../.." && pwd)"
export HSG_YOLO_PT="${HSG_YOLO_PT:-${ROOT}/data/models/yolo26l.pt}"
export HSG_ORIN_ENGINE="${HSG_ORIN_ENGINE:-${ROOT}/data/models/yolo26l.engine}"
PY="${PYTHON:-${HERE}/.venv/bin/python}"
"${PY}" - <<'PY'
import os
from pathlib import Path
from ultralytics import YOLO
weights = Path(os.environ['HSG_YOLO_PT'])
destination = Path(os.environ['HSG_ORIN_ENGINE'])
if not weights.is_file():
    raise SystemExit(f'Missing local weights: {weights}')
engine = Path(YOLO(str(weights)).export(format='engine', half=True, imgsz=[384,640], device=0, workspace=0.5))
destination.parent.mkdir(parents=True, exist_ok=True)
if engine.resolve() != destination.resolve():
    destination.write_bytes(engine.read_bytes())
print(destination)
PY
