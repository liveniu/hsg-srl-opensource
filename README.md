# HSG-SRL

**Geometry-Guided Metric Localization With Self-Supervised Residual Learning for Roadside Multi-Camera Vehicle Tracking**

The frozen YOLO26l/BoT-SORT inputs and evaluation references are a separate [Zenodo dataset](https://doi.org/10.5281/zenodo.24342141). Both `data/` and `results/` are excluded from Git. The final residual weights and small training/deployment recipes are included in `checkpoints/`.

## Layout

| Path | Purpose |
| --- | --- |
| `method/geometry.py` | HSG projection, normalized seven-dimensional features, overlap polygons |
| `method/residual.py` | Shared residual MLP, stopped-consensus loss, constant/affine controls |
| `method/association.py` | Fixed forward trajectory association |
| `preprocessing/` | Three public dataset readers, optional frozen front end, chronological split and causal pair preparation |
| `train.py` | Residual and control training; writes new weights under `results/trained/` |
| `eval.py`, `evaluation/` | Localization, full-input tracking, setup checks, sensitivity analysis, and table aggregation |
| `configs/` | Active paper settings, BoT-SORT configuration, positive-area overlap graphs |
| `checkpoints/` | Final three-seed models, controls, eligibility, and sample-order recipes |
| `reference/bevheight/` | Isolated supervised reference: pack, train/infer, containment matching, common-backend tracking |
| `reference/orin/` | Embedded CPU timing, optional TensorRT detector pass, board/environment recording |
| `third_party/TrackEval/` | Minimal upstream HOTA dependency, with license and commit notice |
| `docs/paper_map.md` | Manuscript/supplement coverage and reproduction commands |

## Direct evaluation with pretrained weights

Use Python 3.10 or newer in a virtual environment, then install the CPU reproduction dependencies:

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

Extract the Zenodo archive into `data/work/`, so a domain is located at `data/work/sites/ko_per/geometry.db`, for example.

```bash
# Quick real-data check; no detection, pair mining, or retraining.
python eval.py --site ko_per --methods hsg hsg_srl

# All thirteen domains, the four preset anchors, HSG, and all three SRL seeds.
python eval.py --task localization
python eval.py --task tracking --save-bins
python eval.py --task tables --methods main --table-components localization tracking
```

Localization pools matched detections; tracking evaluates all retained predictions with TrackEval at four distance gates. Dataset tracking summaries weight recordings equally.

The commands above cover the main-method subset. Full-paper aggregation requires all methods, diagnostics, BEVHeight and Jetson results. Missing inputs return exit code **2**; `--allow-partial` explicitly permits a **PARTIAL** report. See [reproduction](docs/reproduction.md) for the complete workflow and output status.

## Training and public-data preparation

```bash
# Validate the chronological split independently of annotations.
python preprocessing/prepare.py --action verify

# Rebuild the two causal pseudo-identity snapshots and frozen training inputs.
python preprocessing/prepare.py --action all
python train.py --models all

# Evaluate newly trained models instead of the bundled weights.
python eval.py --checkpoint-root results/trained
```

`configs/paper.yaml` defines training and evaluation settings. M0/M1 use HSG; other domains train on cameras supported in both pair pools.

For original public datasets, see [download links](docs/data.md#public-dataset-downloads), [folder layouts and placement](docs/data.md#placement), and [raw conversion commands](docs/data.md#run-raw-conversion).

## External reference and embedded evaluation

- [BEVHeight](reference/bevheight/README.md) uses a separate GPU environment. Its dependencies are unnecessary for HSG-SRL evaluation. The evaluator implements the paper's greedy and unique containment populations and HSG fallback for full-input tracking.
- [Jetson Orin](reference/orin/README.md) measures localization per camera frame, with detector and association measured in separate passes. Raw measurements are generated under `results/orin/`.

See [manuscript coverage](docs/paper_map.md) for table-to-command mapping and [implementation reference](docs/implementation.md) for model and data contracts.
