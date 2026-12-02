"""From public calibration/video/annotations to the standalone frozen-input schema.

This optional conversion keeps only detector tracklets, geometry and evaluation
references. It has no BEV compositor, visualization loop, or production pipeline.
"""
from __future__ import annotations
import json
import shutil
import sqlite3
from collections import defaultdict
from pathlib import Path
import cv2
import numpy as np
import scipy.io as sio
from protocol import ROOT, SITES
from method.geometry import hsg_box, is_bbox_clipped, adapt_homography_to_resolution

SCHEMA = """
CREATE TABLE camera_calibrations (id INTEGER PRIMARY KEY,scene_id TEXT,camera_name TEXT,
    homography BLOB,scale_px_per_meter REAL);
CREATE TABLE trajectory_camera_config (scene_id TEXT,batch_id TEXT,camera_name TEXT,
    infer_w INTEGER,infer_h INTEGER,calib_w INTEGER,calib_h INTEGER,
    PRIMARY KEY(scene_id,batch_id,camera_name));
CREATE TABLE trajectory_batches (scene_id TEXT,batch_id TEXT,metadata_json TEXT,
    PRIMARY KEY(scene_id,batch_id));
CREATE TABLE trajectory_observations (id INTEGER PRIMARY KEY,scene_id TEXT,batch_id TEXT,
    camera_name TEXT,local_track_id INTEGER,global_id INTEGER,frame_index INTEGER,timestamp_sec REAL,
    image_x REAL,image_y REAL,world_x REAL,world_y REAL,final_world_x REAL,final_world_y REAL,
    outside_reference_x REAL,outside_reference_y REAL,outside_reference_image_x REAL,outside_reference_image_y REAL,
    bbox_x REAL,bbox_y REAL,bbox_w REAL,bbox_h REAL,confidence REAL,class_id INTEGER,class_name TEXT);
CREATE INDEX observation_order ON trajectory_observations(scene_id,batch_id,camera_name,local_track_id,timestamp_sec);
"""


def read_public_data(site, external_root, config):
    common = {"anchor_shape_eta": config["hsg"]["eta"], "max_bbox_clip_px": config["detector"]["clip_margin_px"],
              "max_bbox_clip_ratio": config["detector"]["clip_margin_ratio"]}
    kind = SITES[site]["kind"]
    if kind == "lumpi":
        from preprocessing import lumpi
        root = Path(external_root) / "LUMPI"
        return lumpi.read_recording(int(site.split("M")[-1]), root, lumpi.load_meta(root),
                                    z_ground=-2.0, **common)
    if kind == "koper":
        from preprocessing import koper
        return koper.read_recording(Path(external_root) / "ko_per", z_ground=0.0, max_sync_us=10000.0, **common)
    from preprocessing import synthehicle
    root = Path(external_root) / "synthehicle_core"
    scene = site.removeprefix("synth_").replace("_", "-")
    return synthehicle.read_recording(root / "train" / scene, root / "calibration", **common)


def write_origin(site, payload, folder, config):
    path = Path(folder) / "origin.db"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"{path} exists; select a new --output directory")
    cameras = set(SITES[site]["cameras"])
    with sqlite3.connect(path) as conn:
        conn.executescript(SCHEMA)
        for camera, calibration in payload["calibrations"].items():
            if camera not in cameras:
                continue
            conn.execute("INSERT INTO camera_calibrations(scene_id,camera_name,homography,scale_px_per_meter) VALUES(?,?,?,?)",
                         (site, camera, np.asarray(payload["homographies"][camera], np.float64).tobytes(), payload["scale"]))
            w, h = calibration.frame_wh
            conn.execute("INSERT INTO trajectory_camera_config VALUES(?,?,?,?,?,?,?)", (site, config["detector"]["gt_batch"], camera, w, h, w, h))
        local_ids = {}
        next_local = defaultdict(int)
        fields = ("image_x", "image_y", "world_x", "world_y", "outside_reference_x", "outside_reference_y",
                  "outside_reference_image_x", "outside_reference_image_y", "bbox_x", "bbox_y", "bbox_w", "bbox_h",
                  "confidence", "class_id", "class_name")
        rows = []
        for d in payload["drafts"]:
            if d.camera_name not in cameras:
                continue
            key = d.camera_name, d.global_id
            if key not in local_ids:
                next_local[d.camera_name] += 1
                local_ids[key] = next_local[d.camera_name]
            rows.append((site, config["detector"]["gt_batch"], d.camera_name, local_ids[key], d.global_id, d.frame_index,
                         d.timestamp_sec, *(getattr(d, field) for field in fields)))
        columns = "scene_id,batch_id,camera_name,local_track_id,global_id,frame_index,timestamp_sec," + ",".join(fields)
        conn.executemany("INSERT INTO trajectory_observations(" + columns + ") VALUES(" + ",".join("?" * len(rows[0])) + ")", rows)
        conn.execute("INSERT INTO trajectory_batches VALUES(?,?,?)", (site, config["detector"]["gt_batch"], json.dumps(payload["metadata"])))
    conn.close()
    return path


def video_frames(path, limit=None):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video {path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    index = 0
    while limit is None or index < limit:
        ok, image = cap.read()
        if not ok:
            break
        index = max(0, int(round(cap.get(cv2.CAP_PROP_POS_FRAMES))) - 1)
        millis = float(cap.get(cv2.CAP_PROP_POS_MSEC))
        timestamp = millis / 1000 if millis > 1e-3 else index / max(fps, 1e-6)
        yield index, timestamp, image
        index += 1
    cap.release()


def koper_frames(root, camera):
    from preprocessing.koper import load_camera_times, list_sequences, _only_mat
    sequences = list_sequences(root)
    clocks = {name: load_camera_times(root / name) for name in sequences}
    epoch = min(float(t[0]) for c in clocks.values() for t in c.values())
    folder = {"SK1": "KAB_SK_1_undist", "SK4": "KAB_SK_4_undist"}[camera]
    base = 0
    for sequence in sequences:
        result = sio.loadmat(_only_mat(root / sequence, "1"), squeeze_me=True, struct_as_record=False)["result"]
        stream = getattr(result, folder)
        seen = set()
        for i, item in enumerate(np.asarray(stream.data, dtype=object).ravel()):
            name = str(item.image)
            if name in seen:
                continue
            seen.add(name)
            image = cv2.imread(str(root / sequence / folder / name))
            if image is not None:
                yield base + i + 1, (float(clocks[sequence][camera][i]) - epoch) * 1e-6, image
        base += len(clocks[sequence][camera])


def detect_video(site, payload, external_root, weights, folder, config):
    from ultralytics import YOLO
    shutil.copy2(Path(folder) / "origin.db", Path(folder) / "geometry.db")
    kind = SITES[site]["kind"]
    with sqlite3.connect(Path(folder) / "geometry.db") as conn:
        for camera in SITES[site]["cameras"]:
            model = YOLO(str(weights))
            if kind == "koper":
                stream = koper_frames(Path(external_root) / "ko_per", camera)
            elif kind == "lumpi":
                video = Path(external_root) / "LUMPI" / f"Measurement{int(site.split('M')[-1])}" / "cam" / str(int(camera[1:])) / "video.mp4"
                stream = video_frames(video)
            else:
                from preprocessing import synthehicle
                scene = site.removeprefix("synth_").replace("_", "-")
                source = synthehicle.rgb_source(Path(external_root) / "synthehicle_core/train" / scene / camera)
                if source.is_file():
                    stream = video_frames(source)
                else:
                    paths = sorted((p for p in source.iterdir() if p.is_file() and p.stem.isdigit() and p.suffix.lower() in synthehicle.RGB_EXTENSIONS), key=lambda p: int(p.stem))
                    stream = ((int(p.stem) - 1, (int(p.stem) - 1) / 10, cv2.imread(str(p))) for p in paths)
            cfg = config["detector"]
            streaks = {}
            calibration_wh = payload["calibrations"][camera].frame_wh
            limit = SITES[site]["max_t"]
            count = 0
            for frame, stamp, image in stream:
                if image is None:
                    continue
                if limit is not None and stamp > limit:
                    break
                wh = image.shape[1], image.shape[0]
                h = adapt_homography_to_resolution(payload["homographies"][camera], calibration_wh, wh)
                result = model.track(image, persist=True, imgsz=cfg["imgsz"], conf=cfg["conf"], iou=cfg["iou"],
                    classes=cfg["classes"], tracker=str(ROOT / "configs/botsort.yaml"), verbose=False)[0]
                boxes = result.boxes
                present = set()
                if boxes is not None and boxes.id is not None:
                    for box, tid, conf, cls in zip(boxes.xyxy.cpu().numpy(), boxes.id.cpu().numpy().astype(int), boxes.conf.cpu().numpy(), boxes.cls.cpu().numpy().astype(int)):
                        tid, cls = int(tid), int(cls)
                        present.add(tid)
                        if is_bbox_clipped(box, wh, cfg["clip_margin_px"], cfg["clip_margin_ratio"]):
                            streaks[tid] = 0
                            continue
                        streaks[tid] = streaks.get(tid, 0) + 1
                        if streaks[tid] < cfg["min_valid_streak"]:
                            continue
                        anchor, xy, _, _ = hsg_box(box, h, payload["scale"], wh, s0_m=config["hsg"]["s0_m"], eta=config["hsg"]["eta"])
                        x1, y1, x2, y2 = map(float, box)
                        values = (site, cfg["batch"], camera, tid, tid, frame, stamp, *anchor, *xy, x1, y1, x2 - x1, y2 - y1, float(conf), cls, model.names[cls])
                        conn.execute("INSERT INTO trajectory_observations(scene_id,batch_id,camera_name,local_track_id,global_id,frame_index,timestamp_sec,image_x,image_y,world_x,world_y,bbox_x,bbox_y,bbox_w,bbox_h,confidence,class_id,class_name) VALUES(" + ",".join("?" * len(values)) + ")", values)
                        count += 1
                streaks = {tid: value for tid, value in streaks.items() if tid in present}
                if frame % 500 == 0:
                    conn.commit()
            conn.execute("INSERT OR REPLACE INTO trajectory_camera_config VALUES(?,?,?,?,?,?,?)", (site, cfg["batch"], camera, *wh, *calibration_wh))
            conn.commit()
            print(f"[detector] {site} {camera}: {count} observations", flush=True)
    conn.close()


def prepare_raw(site, external_root, weights, output, config):
    if external_root is None or weights is None or not Path(weights).is_file():
        raise ValueError("--action raw requires --external-root and --model pointing to local public datasets and YOLO26l weights")
    folder = Path(output) / "imported/sites" / site
    payload = read_public_data(site, external_root, config)
    write_origin(site, payload, folder, config)
    detect_video(site, payload, external_root, weights, folder, config)
    from evaluation.matching import attach_ground_truth
    from preprocessing.prepare import make_splits
    attach_ground_truth(site, folder, config)
    make_splits(site, folder.parent, output, config, in_place=True)
