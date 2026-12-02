# Implementation reference

## Modules

| Module | Interface / purpose |
| --- | --- |
| `method/geometry.py` | `hsg_box` for scalar projection/features; `hsg_frame` for batched camera-frame evaluation |
| `method/residual.py` | Residual MLP, stopped-consensus loss, constant/affine controls |
| `method/association.py` | Cross-camera association and same-camera conflict guard |
| `preprocessing/pairs.py` | Train-end/pre-test identity snapshots, cross-view and temporal pairs |
| `evaluation/` | Localization, tracking, diagnostics and aggregation |

Settings are in `configs/paper.yaml`; camera-edge graphs are in `configs/overlap/`.

## Model and features

| Property | Value |
| --- | --- |
| Input | Seven geometric features, without camera ID |
| Architecture | 7–64–64–2, 4,802 parameters |
| Initialization | Xavier hidden layers, gain 0.1; zero output layer |
| Output | Per-coordinate 1 m tanh bound |
| Consensus target | Detached from the gradient |
| Temporal penalty | Coordinate MSE on at most the first 512 ordered adjacent training pairs |

Features are `[cx/W, cy/H, wm/10 m, hm/10 m, 1/rho, alpha, 4 alpha(1-alpha)]`; `rho=h/w` is clipped to [0.5, 3]. Metric extents use the anchor's homography Jacobian. Calibration is adapted to detector resolution. No dataset-fitted mean/std scaler is used.

Scalar projection uses the frozen float32/OpenCV convention. The batched interface evaluates a whole camera frame for profiling and geometric controls.

## Association and deployment

| Role | History | Merge frequency |
| --- | ---: | --- |
| Causal pseudo-identities | 60 samples | Every synchronized batch |
| Final tracking | 180 samples | Every five synchronized batches |

Both roles use positive-area camera-edge graphs. Training/validation snapshots exclude test observations; pair mining reads no GT identities or coordinates.

SRL applies only to cameras supported in both train/validation pools and to uncorrected HSG points inside calibrated overlaps. Polygon boundaries use a signed-distance tolerance of `-1e-6 m`. `no_spatial` removes the overlap test while retaining the camera-support gate.

## Dependencies and asset records

- [Checkpoint manifest](../checkpoints/manifest.json): distributed asset hashes and sizes.
- TrackEval: unchanged HOTA subset at commit `12c8791b303e0a0b50f753af204249e622d0281a`, with upstream MIT license. The local adapter supplies the NumPy compatibility shim.
- [BEVHeight](../reference/bevheight/README.md): separate GPU installation; RGB image normalization is defined in `reference/bevheight/settings.py`.
- [Jetson Orin](../reference/orin/README.md): target-board runtime measurements.
