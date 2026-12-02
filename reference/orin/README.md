# Jetson Orin runtime

Use the frozen `data/work/sites/` inputs and bundled `checkpoints/` on the target board.

## Reference environment

Jetson Orin Nano Super, MAXN_SUPER, 7.4 GiB RAM, swap disabled; L4T R39.2.1, NumPy 1.26.4, PyTorch 2.13.0, TensorRT 10.16.2.10, CUDA 13.2. Configure the board image and power/desktop state before measurement. The benchmark records device, software, memory, power mode and thread settings.

## CPU localization and association

```bash
bash reference/orin/setup.sh
bash reference/orin/run.sh
```

Setup creates a virtual environment using the board's installed packages. Each camera-frame call times HSG/features, overlap testing and seed-0 residual inference. The first ten calls are warm-up. The separate fusion pass measures queue insertion and association, checking merges every five synchronized batches.

| Domain | Timed localization frames | Fusion batches |
| --- | ---: | ---: |
| M6 | 32,384 | 5,399 |
| Town05 | 10,778 | 1,798 |
| Ko-PER | 19,329 | 4,836 |

Localization is measured in ms/camera-frame; fusion in ms/synchronized-batch. Component percentiles come from the same localization call. Read/loading/storage time is excluded.

## Detector pass

Place YOLO26l weights at `data/models/yolo26l.pt` and clips at `data/clips/<domain>/*.mp4`. Build the engine on the board and run:

```bash
bash reference/orin/build_engine.sh
bash reference/orin/run.sh --engine data/models/yolo26l.engine --clips-root data/clips
```

Export uses 384×640, FP16 and a 0.5 GiB workspace. The detector pass measures persistent YOLO26l/BoT-SORT calls with stationary-camera GMC disabled. Ko-PER has no detector measurement.

## Functional check

```bash
python reference/orin/benchmark.py --allow-host --site ko_per --limit-frames 30 --skip-fusion
```

Desktop results are labeled `host_smoke` and excluded from full-paper runtime tables. Measurements and board records are written to `results/orin/`. Runtime values must be measured on the target hardware.
