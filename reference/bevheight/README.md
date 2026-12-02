# BEVHeight reference

Domains: `lumpi_M6`, `lumpi_M3`, `synth_Town05_O_day`. Install the [official BEVHeight implementation](https://github.com/ADLab-AutoDrive/BEVHeight) separately for its model and CUDA operators.

## Environments

Packing/scoring use the main CPU environment; info generation also requires `pyquaternion`.

GPU reference stack: Linux, RTX 4090, Python 3.8, PyTorch 1.13.1+cu117, MMCV-full 1.7.1, MMDetection 2.28.2, MMDetection3D 1.0.0rc5, PyTorch Lightning 1.9.5. Follow the official [installation instructions](https://github.com/ADLab-AutoDrive/BEVHeight/blob/main/docs/install.md) and this directory's `requirements.txt`. Build operators with `TORCH_CUDA_ARCH_LIST=8.6+PTX`; TF32 is disabled by the adapter.

For the MMCV 1.7.1 version-guard conflict, add `--relax-mmcv-bound`. For other GPUs, add `--allow-other-gpu` to record the hardware variant.

## Prepare supervision packs

Run from the HSG-SRL repository root with public datasets under `data/external/`:

```bash
python reference/bevheight/prepare.py --action pack --external-root data/external
python -m pip install pyquaternion
python reference/bevheight/prepare.py --action infos
```

Output: `results/bevheight/packs/<domain>/`. Keep each pack's `frame_map.json` with its predictions. Packs use frozen chronological splits/clocks, KITTI `car` labels and the official RGB normalization in `settings.py`. Train/validation select the nearest image per 10 Hz label tick and apply KITTI-easy box filtering; test labels are empty.

Synthehicle RGB sources are selected in order: `out_rgb/video.mp4`, numbered JPEG/PNG files in `out_rgb/`, then `<camera>/video.avi`. Image filenames retain the dataset frame numbers.

## Fine-tune and infer

Copy the packs to the GPU machine. Place the official R50_140 pretrained weight at `data/models/R50_140.pth`, or pass `--ckpt-in`.

```bash
python reference/bevheight/run.py --action train --site lumpi_M6 --official-root /path/to/BEVHeight --ckpt-in data/models/R50_140.pth
python reference/bevheight/run.py --action infer --site lumpi_M6 --official-root /path/to/BEVHeight
```

Repeat for M3 and Town05. Defaults: batch size 2, official per-image learning-rate scaling, 20-epoch cap, 1% relative validation-loss improvement, patience 3, minimum 3 epochs. Inference uses the best validation checkpoint. Use `--data-root` and `--out-root` for other pack/output locations.

## Evaluate

Copy `detections.jsonl` to `results/bevheight/predictions/<domain>/`, preserving line and prediction order, then run:

```bash
python reference/bevheight/evaluate.py
```

Greedy matching uses the first unused fixed GT-matched detector box containing a projected prediction. Unique matching requires one containing box and one prediction. Localization reports median/RMSE/p90 and counts above 5 m on the common subsets. Full-input tracking replaces coordinates on the greedy subset and uses HSG elsewhere, followed by the common backend and TrackEval.

Expected greedy/unique subset sizes: M6 130,177/68,569; M3 80,002/32,341; Town05 15,983/11,021. Reports include prediction/frame-map hashes. Generate target-scene weights and predictions with these commands; they are separate from the frozen YOLO archive.
