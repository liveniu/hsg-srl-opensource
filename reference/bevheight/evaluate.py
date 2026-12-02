#!/usr/bin/env python3
"""Greedy/unique containment and full-input tracking for the supervised reference."""
from __future__ import annotations
import argparse
import json
from collections import defaultdict
from pathlib import Path
import sys
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from protocol import DATA_ROOT, CHECKPOINT_ROOT, CONFIG_PATH, load_config, read_json, write_json, sha256
from dataio import connect_ro, load_observations
from evaluation.localization import CoordinateRules, stats
from evaluation.tracking import evaluate_tracking

SITES = ("lumpi_M6", "lumpi_M3", "synth_Town05_O_day")


def containment_matches(obs, frame_map, detections, origin, ground_z):
    """Preserve stored prediction order and original detector-box order."""
    by_frame = defaultdict(list)
    for i, (camera, frame) in enumerate(zip(obs.cameras, obs.frames)):
        by_frame[(str(camera), int(frame))].append(i)
    projected = []
    with Path(detections).open(encoding="utf-8") as handle:
        for line in handle:
            record = json.loads(line)
            frame = frame_map.get(record.get("sample_token"))
            if frame is None:
                continue
            key = str(frame["camera_id"]), int(frame["frame_index"])
            if key not in by_frame:
                continue
            lidar_to_world = np.asarray(frame["T_lidar_to_world"], dtype=np.float64)
            world_to_camera = np.asarray(frame["T_world_to_kitti_cam"], dtype=np.float64)
            k = np.asarray(frame["K"], dtype=np.float64)
            for box in record.get("boxes_lidar") or []:
                world = lidar_to_world @ np.asarray([box["x"], box["y"], box["z"] - .5 * box.get("h", 0), 1.0])
                camera = world_to_camera @ np.asarray([world[0], world[1], ground_z, 1.0])
                if camera[2] <= .5:
                    continue
                u = k[0, 0] * camera[0] / camera[2] + k[0, 2]
                v = k[1, 1] * camera[1] / camera[2] + k[1, 2]
                hits = []
                for i in by_frame[key]:
                    x, y, w, h = obs.boxes[i]
                    if x <= u <= x + w and y <= v <= y + h:
                        hits.append(i)
                projected.append((hits, world[:2] - origin))
    occupied, counts = set(), defaultdict(int)
    greedy, unique = [], []
    for hits, xy in projected:
        for i in hits:
            counts[i] += 1
        available = next((i for i in hits if i not in occupied), None)
        if available is not None:
            occupied.add(available)
            greedy.append((available, xy))
    for hits, xy in projected:
        if len(hits) == 1 and counts[hits[0]] == 1:
            unique.append((hits[0], xy))
    return greedy, unique


def evaluate_reference(site, data_root, checkpoint_root, pack_root, prediction_root, output, config, *, tracking=True):
    full = load_observations(site, data_root, config)
    obs = full.take(full.split_mask(Path(data_root) / site) & np.isfinite(full.gt).all(axis=1))
    frame_path = Path(pack_root) / site / "frame_map.json"
    detection_path = Path(prediction_root) / site / "detections.jsonl"
    if not frame_path.is_file() or not detection_path.is_file():
        raise FileNotFoundError(f"Run the BEVHeight pack/train/infer commands first. Required: {frame_path} and {detection_path}")
    with connect_ro(Path(data_root) / site / "origin.db") as conn:
        row = conn.execute("SELECT metadata_json FROM trajectory_batches WHERE scene_id=? AND batch_id=?", (site, config["detector"]["gt_batch"])).fetchone()
    metadata = json.loads(row[0])
    origin = np.asarray(metadata.get("origin_world", metadata.get("origin_carla_world")), dtype=np.float64)[:2]
    ground = float(metadata["z_ground"])
    greedy, unique = containment_matches(obs, read_json(frame_path), detection_path, origin, ground)
    prediction, _ = CoordinateRules(obs, config, checkpoint_root).predict("hsg_srl", 0)
    result = {"site": site, "frame_map_sha256": sha256(frame_path), "detections_sha256": sha256(detection_path)}
    for name, matches in (("greedy", greedy), ("unique", unique)):
        indices = np.asarray([i for i, _ in matches], dtype=np.int64)
        xy = np.asarray([xy for _, xy in matches], dtype=np.float64).reshape(-1, 2)
        values = {"n": len(matches)}
        for method, position in (("hsg", obs.xy[indices]), ("hsg_srl_seed0", prediction[indices]), ("bevheight", xy)):
            errors = np.linalg.norm(position - obs.gt[indices], axis=1)
            values[method] = {**stats(errors), "above5_count": int(np.sum(errors > 5))}
        result[name] = values
    if tracking:
        xy = full.xy.copy()
        lookup = {key: i for i, key in enumerate(full.keys())}
        replacements = 0
        for matched, reference in greedy:
            key = str(obs.cameras[matched]), int(obs.tracks[matched]), int(obs.frames[matched])
            xy[lookup[key]] = reference
            replacements += 1
        result["tracking"] = evaluate_tracking(full, xy, Path(data_root) / site, config)
        result["tracking_replaced_observations"] = replacements
    write_json(Path(output) / "bevheight" / f"{site}.json", result)
    print(f"[BEVHeight] {site}: greedy={len(greedy)}, unique={len(unique)}", flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--site", nargs="+", choices=SITES, default=list(SITES))
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--checkpoint-root", type=Path, default=CHECKPOINT_ROOT)
    parser.add_argument("--pack-root", type=Path, default=ROOT / "results/bevheight/packs")
    parser.add_argument("--prediction-root", type=Path, default=ROOT / "results/bevheight/predictions")
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    parser.add_argument("--localization-only", action="store_true")
    args = parser.parse_args()
    cfg = load_config(args.config)
    torch.set_num_threads(cfg["training"]["threads"])
    for site in args.site:
        evaluate_reference(site, args.data_root, args.checkpoint_root, args.pack_root, args.prediction_root, args.output, cfg,
                            tracking=not args.localization_only)


if __name__ == "__main__":
    main()
