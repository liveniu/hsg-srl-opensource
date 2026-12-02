#!/usr/bin/env python3
"""Measure CPU localization, separate fusion, and optional TensorRT front-end passes."""
from __future__ import annotations
import argparse
from collections import defaultdict
import importlib
import platform
from pathlib import Path
import shutil
import subprocess
import sys
import time
import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from protocol import DATA_ROOT, CHECKPOINT_ROOT, CONFIG_PATH, edges_for, load_config, write_json, read_json
from dataio import connect_ro, load_calibrations, load_observations
from method.geometry import hsg_frame, inside_mask, valid_fov_hull, polygons_from_hulls
from method.residual import load_mlp
from evaluation.tracking import association_pass

SITES = ("lumpi_M6", "synth_Town05_O_day", "ko_per")


def percentiles(samples):
    if not samples:
        return {"p50": None, "p95": None, "n": 0}
    return {"p50": float(np.percentile(samples, 50)), "p95": float(np.percentile(samples, 95)), "n": len(samples)}


def board_record():
    record = {"platform": platform.platform(), "python": sys.version, "interpreter": sys.executable,
              "torch_threads": torch.get_num_threads(), "cuda": torch.version.cuda}
    for name, path in (("model", "/proc/device-tree/model"), ("l4t", "/etc/nv_tegra_release"), ("memory", "/proc/meminfo")):
        file = Path(path)
        if file.exists():
            record[name] = file.read_text(errors="replace").replace("\x00", "").strip()
    for module in ("numpy", "cv2", "torch", "tensorrt", "ultralytics"):
        try:
            record[module] = str(getattr(importlib.import_module(module), "__version__", "unknown"))
        except ImportError:
            record[module] = "not installed"
    for command in (("nvpmodel", "-q"), ("systemctl", "is-active", "graphical.target")):
        if shutil.which(command[0]):
            result = subprocess.run(command, capture_output=True, text=True, timeout=15, check=False)
            record[command[0]] = (result.stdout + result.stderr).strip()
    return record


def time_localization(site, args, config):
    calibrations = load_calibrations(site, args.data_root, config)
    hulls = {c: valid_fov_hull(*cal)[0] for c, cal in calibrations.items()}
    polygons = polygons_from_hulls(hulls, edges_for(site))
    support = read_json(args.checkpoint_root / site / "support.json")
    opened = set(support["eligible_cameras"])
    model = load_mlp(args.checkpoint_root / site / "hsg_srl_seed0.pt")
    with connect_ro(args.data_root / site / "geometry.db") as conn:
        rows = conn.execute("""SELECT camera_name,frame_index,bbox_x,bbox_y,bbox_w,bbox_h
            FROM trajectory_observations WHERE scene_id=? AND batch_id=? AND bbox_w IS NOT NULL
            ORDER BY camera_name,frame_index""", (site, config["detector"]["batch"])).fetchall()
    grouped = defaultdict(list)
    for camera, frame, *box in rows:
        if None not in box:
            grouped[(camera, frame)].append(tuple(box))
    samples = {key: [] for key in ("path", "hsg", "overlap", "residual", "boxes", "active")}
    keys = list(grouped)[:args.limit_frames or None]
    for index, key in enumerate(keys):
        camera = key[0]
        boxes = np.asarray(grouped[key], dtype=np.float64)
        h, scale, wh = calibrations[camera]
        metric_h = np.diag([1 / scale, 1 / scale, 1.0]) @ h
        polys = [np.asarray(p, np.float32) for p in polygons[camera]]
        start = time.perf_counter()
        xy, feat, _ = hsg_frame(boxes, metric_h, wh)
        projected = time.perf_counter()
        mask = inside_mask(xy, polys)
        gated = time.perf_counter()
        active = 0
        if camera in opened and len(feat):
            batch = torch.from_numpy(feat)
            with torch.no_grad():
                residual = model(batch).numpy()
            _applied = residual * mask[:, None]
            active = int(mask.sum())
        finish = time.perf_counter()
        for name, value in (("path", finish - start), ("hsg", projected - start), ("overlap", gated - projected), ("residual", finish - gated)):
            samples[name].append(value * 1000)
        samples["boxes"].append(len(boxes))
        samples["active"].append(active)
        if index and index % 2000 == 0:
            print(f"[runtime] {site} {index}/{len(keys)}", flush=True)
    warmup = 10 if len(keys) > 20 else 0
    samples = {k: v[warmup:] for k, v in samples.items()}
    return {"site": site, "eligible_cameras": sorted(opened), "warmup_frames": warmup,
            "localization_ms": {k: percentiles(samples[k]) for k in ("path", "hsg", "overlap", "residual")},
            "boxes_per_frame": percentiles(samples["boxes"]), "activation_fraction": float(sum(samples["active"]) / max(sum(samples["boxes"]), 1))}


def time_detector(engine, clips, limit):
    from ultralytics import YOLO
    model = YOLO(str(engine), task="detect")
    samples = []
    for clip in clips:
        cap = cv2.VideoCapture(str(clip))
        count = 0
        while cap.isOpened():
            ok, image = cap.read()
            if not ok:
                break
            started = time.perf_counter()
            model.track(image, persist=True, imgsz=[384, 640], verbose=False, tracker=str(ROOT / "configs/botsort.yaml"))
            samples.append((time.perf_counter() - started) * 1000)
            count += 1
            if limit and count >= limit:
                break
        cap.release()
    return percentiles(samples[10:] if len(samples) > 10 else samples)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--site", nargs="+", choices=SITES, default=list(SITES))
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--checkpoint-root", type=Path, default=CHECKPOINT_ROOT)
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    parser.add_argument("--output", type=Path, default=ROOT / "results/orin")
    parser.add_argument("--limit-frames", type=int, default=0)
    parser.add_argument("--skip-fusion", action="store_true")
    parser.add_argument("--engine", type=Path)
    parser.add_argument("--clips-root", type=Path, default=ROOT / "data/clips")
    parser.add_argument("--allow-host", action="store_true", help="functional smoke test, recorded explicitly as a host run")
    args = parser.parse_args()
    board = board_record()
    jetson = "jetson" in board.get("model", "").lower() and "orin" in board.get("model", "").lower()
    if not jetson and not args.allow_host:
        parser.error("This is not a Jetson Orin; --allow-host permits a separately labeled functional smoke test")
    board["run_kind"] = "jetson_orin" if jetson else "host_smoke"
    cfg = load_config(args.config)
    write_json(args.output / "board.json", board)
    results = []
    for site in args.site:
        row = time_localization(site, args, cfg)
        if not args.skip_fusion and not args.limit_frames:
            obs = load_observations(site, args.data_root, cfg, include_gt=False)
            _, batches = association_pass(obs, obs.xy, edges_for(site), cfg, profile=True)
            row["fusion_ms_per_sync_batch"] = percentiles([b["elapsed_ms"] for b in batches])
        clips = sorted((args.clips_root / site).glob("*.mp4"))
        if args.engine is not None and clips:
            row["detector_ms_per_frame"] = time_detector(args.engine, clips, args.limit_frames)
        results.append(row)
        print(f"[runtime] {site}: {row['localization_ms']['path']}", flush=True)
    write_json(args.output / "runtime.json", {"board": board, "recordings": results})
    lines = ["# Measured localization latency", "", f"Run kind: {board['run_kind']}. Units: ms per camera frame.", "",
             "| Recording | Frames | Path p50 / p95 | HSG p50 / p95 | Overlap p50 / p95 | Residual p50 / p95 |",
             "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for row in results:
        timings = row["localization_ms"]
        pairs = [f"{timings[k]['p50']:.3f} / {timings[k]['p95']:.3f}" for k in ("path", "hsg", "overlap", "residual")]
        lines.append(f"| {row['site']} | {timings['path']['n']} | " + " | ".join(pairs) + " |")
    lines += ["", "Component percentiles are slices of the same call and must not be added to obtain a path percentile.",
              "Detector and fusion are separate passes; these values do not determine multi-stream throughput."]
    (args.output / "runtime.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
