#!/usr/bin/env python3
"""Prepare public/frozen inputs, time splits, causal pairs, and anchor controls."""
from __future__ import annotations
import argparse
import csv
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from protocol import common_arguments, selected_sites, load_config, write_json, read_json
from dataio import load_observations, load_keys, split_bounds
from method.geometry import project_fixed
from method.residual import eligible_cameras


def make_splits(site, data_root, output, config, *, in_place=False):
    """Split unique timestamps, then assign every detection at a timestamp together."""
    obs = load_observations(site, data_root, config, include_gt=False)
    stamps = sorted(set(obs.times.tolist()))
    train_end = int(round(len(stamps) * config["split"][0]))
    val_end = int(round(len(stamps) * sum(config["split"][:2])))
    split_for = {stamp: "train" if i < train_end else "val" if i < val_end else "test" for i, stamp in enumerate(stamps)}
    destination = Path(data_root) / site if in_place else Path(output) / "prepared" / site
    destination.mkdir(parents=True, exist_ok=True)
    ordered = np.lexsort((obs.cameras, obs.frames, obs.times))
    rows = [(str(obs.cameras[i]), int(obs.tracks[i]), int(obs.frames[i]), f"{obs.times[i]:.6f}", split_for[float(obs.times[i])]) for i in ordered]
    with (destination / "dataset_split_manifest.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["camera_id", "local_track_id", "frame_index", "timestamp", "split"])
        writer.writerows(rows)
    counts, comparisons = {}, {}
    for split in ("train", "val", "test"):
        selected = [r[:3] for r in rows if r[4] == split]
        with (destination / f"{split}_keys.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["camera_id", "local_track_id", "frame_index"])
            writer.writerows(selected)
        counts[split] = len(selected)
        if not in_place and (Path(data_root) / site / f"{split}_keys.csv").is_file():
            comparisons[split] = set(selected) == load_keys(Path(data_root) / site, split)
    report = {"counts": counts, "unique_timestamps": len(stamps), "split_bounds": split_bounds(destination), "matches_archived_keys": comparisons}
    write_json(destination / "splits.json", report)
    if comparisons and not all(comparisons.values()):
        raise ValueError(f"{site}: timestamp split differs from archived keys; inspect {destination / 'splits.json'}")
    print(f"[split] {site}: {counts}", flush=True)
    return report


def choose_anchors(site, data_root, output, config):
    """Unlabeled cross-view MSE control and explicitly supervised training-GT control."""
    destination = Path(output) / "prepared" / site
    with np.load(destination / "pairs.npz") as arrays:
        meta = read_json(destination / "pairs.json")
        support = eligible_cameras(meta["cameras"], arrays["train_ca"], arrays["train_cb"], arrays["val_ca"], arrays["val_cb"])
        obs = load_observations(site, data_root, config)
        start, end, step = config["evaluation"]["beta_grid"]
        grid = np.round(np.arange(start, end + 1e-9, step), 2)
        unlabeled, best = 0.5, float("inf")
        if support:
            for beta in grid:
                predictions = []
                for side in ("a", "b"):
                    boxes = arrays[f"train_box{side}"]
                    xywh = np.column_stack([boxes[:, :2], boxes[:, 2:] - boxes[:, :2]])
                    indices = arrays[f"train_c{side}"]
                    pred = np.empty((len(boxes), 2), np.float64)
                    for ci, camera in enumerate(meta["cameras"]):
                        mask = indices == ci
                        h, scale, _ = obs.calibrations[camera]
                        pred[mask] = project_fixed(xywh[mask], h, scale, beta)
                    predictions.append(pred)
                score = float(np.mean(np.sum((predictions[0] - predictions[1]) ** 2, axis=1)))
                if score < best:
                    best, unlabeled = score, float(beta)
    train = obs.take(obs.split_mask(Path(data_root) / site, "train") & np.isfinite(obs.gt).all(axis=1))
    labeled, best_median = 0.5, float("inf")
    for beta in grid:
        prediction = np.empty_like(train.xy)
        for camera, (h, scale, _) in obs.calibrations.items():
            mask = train.cameras == camera
            prediction[mask] = project_fixed(train.boxes[mask], h, scale, beta)
        median = float(np.median(np.linalg.norm(prediction - train.gt, axis=1)))
        if median < best_median:
            best_median, labeled = median, float(beta)
    report = {"unlabeled_anchor": unlabeled, "training_gt_anchor": labeled,
              "unlabeled_fallback": not bool(support), "unlabeled_uses_gt": False, "labeled_uses_training_gt": True}
    write_json(destination / "anchors.json", report)
    print(f"[anchors] {site}: pairs={unlabeled:.2f}, training GT={labeled:.2f}", flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    common_arguments(parser)
    parser.add_argument("--action", choices=("verify", "split", "pairs", "anchors", "all", "raw"), default="verify")
    parser.add_argument("--fresh-order", action="store_true", help="new detections/settings: do not impose the released pair ordering")
    parser.add_argument("--external-root", type=Path, help="raw datasets under LUMPI/, ko_per/, synthehicle_core/")
    parser.add_argument("--model", type=Path, help="YOLO26l weights for raw conversion")
    args = parser.parse_args()
    cfg = load_config(args.config)
    for site in selected_sites(args):
        if args.action in ("verify", "split", "all"):
            make_splits(site, args.data_root, args.output, cfg)
        if args.action in ("pairs", "all"):
            from preprocessing.pairs import freeze_pairs
            freeze_pairs(site, args.data_root, args.output, cfg, fresh_order=args.fresh_order)
        if args.action in ("anchors", "all"):
            choose_anchors(site, args.data_root, args.output, cfg)
        if args.action == "raw":
            from preprocessing.frontend import prepare_raw
            prepare_raw(site, args.external_root, args.model, args.output, cfg)


if __name__ == "__main__":
    main()
