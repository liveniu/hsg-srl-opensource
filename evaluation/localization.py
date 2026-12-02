"""Coordinate rules and detection-pooled localization evaluation."""
from __future__ import annotations
from pathlib import Path
import numpy as np
from protocol import CHECKPOINT_ROOT, DATA_ROOT, read_json
from dataio import load_observations
from method.geometry import hsg_frame, project_fixed
from method.residual import load_mlp, predict_residual

PRESET = {"center": 0.0, "bottom_center": 1.0, "stmc_anchor": 0.7, "interior_midpoint": 0.5}
LEARNED = ("hsg_srl", "constant", "affine", "penalties_only", "bound_only", "mvc_only", "no_spatial")
MAIN_METHODS = (*PRESET, "hsg", "hsg_srl")
ALL_METHODS = (*MAIN_METHODS, "sensitivity_only", "shape_only", "unlabeled_anchor", "training_gt_anchor", *LEARNED[1:])
TRACKING_METHODS = (*PRESET, "hsg", "hsg_srl", "constant", "no_spatial", "unlabeled_anchor")


def resolve_methods(methods):
    return list(dict.fromkeys(method for choice in methods for method in
                             (ALL_METHODS if choice == "all" else MAIN_METHODS if choice == "main" else (choice,))))


def stats(errors):
    values = np.asarray(errors, dtype=np.float64)
    if not len(values):
        return {"n": 0, "median": None, "rmse": None, "p90": None}
    return {"n": int(len(values)), "median": float(np.median(values)),
            "rmse": float(np.sqrt(np.mean(values ** 2))), "p90": float(np.percentile(values, 90))}


def seed_summary(values):
    values = np.asarray(values, dtype=np.float64)
    return {"mean": float(values.mean()), "sd": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
            "seeds": values.tolist()}


class CoordinateRules:
    def __init__(self, observations, config, checkpoint_root=CHECKPOINT_ROOT, *, features=None, inside=None, betas=None):
        self.obs, self.config = observations, config
        self.folder = Path(checkpoint_root) / observations.site
        self.support = read_json(self.folder / "support.json")
        self.features = features
        self.inside = inside
        self.betas = betas

    def geometric(self, method):
        out = np.empty_like(self.obs.xy)
        for camera, (h, scale, wh) in self.obs.calibrations.items():
            mask = self.obs.cameras == camera
            if method in PRESET:
                beta = PRESET[method]
            elif method in ("unlabeled_anchor", "training_gt_anchor"):
                if self.betas is None:
                    raise ValueError("Run preprocessing/prepare.py --action anchors before evaluating selected fixed anchors")
                beta = self.betas[method]
            else:
                metric_h = np.diag([1 / scale, 1 / scale, 1.0]) @ h
                _, _, terms = hsg_frame(self.obs.boxes[mask], metric_h, wh,
                                        s0_m=self.config["hsg"]["s0_m"], eta=self.config["hsg"]["eta"])
                beta = terms["alpha" if method == "sensitivity_only" else "phi"]
            out[mask] = project_fixed(self.obs.boxes[mask], h, scale, beta)
        return out

    def predict(self, method, seed=0):
        if method == "hsg":
            return self.obs.xy.copy(), np.zeros(len(self.obs.ids), bool)
        if method not in LEARNED:
            return self.geometric(method), np.zeros(len(self.obs.ids), bool)
        opened = self.support["eligible_cameras"]
        if not opened:
            return self.obs.xy.copy(), np.zeros(len(self.obs.ids), bool)
        active = np.isin(self.obs.cameras, opened)
        if method != "no_spatial":
            if self.inside is None:
                self.inside, _ = self.obs.overlap_mask()
            active &= self.inside
        if method == "constant":
            control = read_json(self.folder / f"constant_seed{seed}.json")
            residual = np.asarray([control["bias_m"][c] for c in self.obs.cameras], dtype=np.float64)
        else:
            if self.features is None:
                self.features = self.obs.features(self.config)
            if method == "affine":
                control = read_json(self.folder / f"affine_seed{seed}.json")
                indices = {c: i for i, c in enumerate(control["cameras"])}
                a, b = np.asarray(control["A"]), np.asarray(control["b"])
                ci = np.asarray([indices[c] for c in self.obs.cameras])
                residual = self.config["training"]["residual_bound_m"] * np.tanh(np.einsum("nij,nj->ni", a[ci], self.features[:, :2].astype(np.float64)) + b[ci])
            else:
                name = "hsg_srl" if method == "no_spatial" else method
                model = load_mlp(self.folder / f"{name}_seed{seed}.pt", bounded=name not in ("penalties_only", "mvc_only"))
                residual = predict_residual(model, self.features)
        out = self.obs.xy.copy()
        out[active] += residual[active]
        return out, active


def evaluate_localization(site, methods, seeds, config, data_root=DATA_ROOT, checkpoint_root=CHECKPOINT_ROOT, output=None):
    obs = load_observations(site, data_root, config)
    mask = obs.split_mask(Path(data_root) / site) & np.isfinite(obs.gt).all(axis=1)
    obs = obs.take(mask)
    betas_path = Path(output) / "prepared" / site / "anchors.json" if output is not None else None
    betas = read_json(betas_path) if betas_path is not None and betas_path.exists() else None
    rules = CoordinateRules(obs, config, checkpoint_root, betas=betas)
    errors, report = {}, {}
    for method in methods:
        for seed in seeds if method in LEARNED else [0]:
            tag = f"{method}_seed{seed}" if method in LEARNED else method
            prediction, active = rules.predict(method, seed)
            err = np.linalg.norm(prediction - obs.gt, axis=1)
            errors[tag] = err
            report[tag] = {**stats(err), "residual_applied_n": int(active.sum())}
    return obs, errors, report
