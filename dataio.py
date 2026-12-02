"""Read-only adapter for the Zenodo geometry databases and public GT clocks."""
from __future__ import annotations
import csv
import sqlite3
from dataclasses import dataclass
from pathlib import Path
import numpy as np
from protocol import SITES, DATA_ROOT, edges_for, load_config, read_json
from method.geometry import adapt_homography_to_resolution, hsg_box, xywh_to_xyxy, valid_fov_hull, polygons_from_hulls, inside_mask


class ReadOnlyConnection(sqlite3.Connection):
    def __exit__(self, *args):
        try:
            return super().__exit__(*args)
        finally:
            self.close()


def connect_ro(path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. Extract the Zenodo archive into data/work/ (see docs/data.md).")
    return sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, factory=ReadOnlyConnection)


def load_keys(folder, split="test"):
    with (Path(folder) / f"{split}_keys.csv").open(encoding="utf-8-sig", newline="") as handle:
        return {(r.get("camera_id") or r.get("camera_name"), int(r["local_track_id"]), int(r["frame_index"])) for r in csv.DictReader(handle)}


def split_bounds(folder):
    stamps = {k: [] for k in ("train", "val", "test")}
    with (Path(folder) / "dataset_split_manifest.csv").open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            if row["split"] in stamps:
                stamps[row["split"]].append(float(row["timestamp"]))
    return {k: [min(v), max(v)] for k, v in stamps.items() if v}


def load_calibrations(site, data_root=DATA_ROOT, config=None):
    cfg = config or load_config()
    with connect_ro(Path(data_root) / site / "geometry.db") as conn:
        dims = {c: (int(iw), int(ih), int(cw or iw), int(ch or ih)) for c, iw, ih, cw, ch in conn.execute(
            "SELECT camera_name,infer_w,infer_h,calib_w,calib_h FROM trajectory_camera_config WHERE scene_id=? AND batch_id=?",
            (site, cfg["detector"]["batch"]))}
        result = {}
        for camera in SITES[site]["cameras"]:
            row = conn.execute("SELECT homography,scale_px_per_meter FROM camera_calibrations WHERE scene_id=? AND camera_name=? ORDER BY id DESC LIMIT 1", (site, camera)).fetchone()
            if row is None:
                raise ValueError(f"{site}: calibration missing for {camera}")
            h = np.frombuffer(row[0], dtype=np.float64).reshape(3, 3).copy()
            iw, ih, cw, ch = dims.get(camera, (1920, 1080, 1920, 1080))
            if (iw, ih) != (cw, ch):
                h = adapt_homography_to_resolution(h, (cw, ch), (iw, ih))
            result[camera] = (h, float(row[1]), (iw, ih))
    return result


@dataclass
class Observations:
    site: str
    ids: np.ndarray
    cameras: np.ndarray
    tracks: np.ndarray
    frames: np.ndarray
    times: np.ndarray
    boxes: np.ndarray
    xy: np.ndarray
    gt: np.ndarray
    image: np.ndarray
    calibrations: dict

    def keys(self):
        return zip(self.cameras.tolist(), self.tracks.tolist(), self.frames.tolist())

    def split_mask(self, folder, split="test"):
        keys = load_keys(folder, split)
        mask = np.fromiter((key in keys for key in self.keys()), dtype=bool, count=len(self.ids))
        limit = SITES[self.site]["max_t"]
        if limit is not None:
            mask &= self.times <= limit
        return mask

    def take(self, mask):
        fields = ("ids", "cameras", "tracks", "frames", "times", "boxes", "xy", "gt", "image")
        return Observations(self.site, *(getattr(self, name)[mask] for name in fields), self.calibrations)

    def features(self, config=None):
        cfg = (config or load_config())["hsg"]
        features = np.zeros((len(self.ids), 7), dtype=np.float32)
        for i, (camera, box) in enumerate(zip(self.cameras, self.boxes)):
            h, scale, wh = self.calibrations[camera]
            features[i] = hsg_box(xywh_to_xyxy(box), h, scale, wh, s0_m=cfg["s0_m"], eta=cfg["eta"], feature_scale_m=cfg["feature_scale_m"])[2]
        return features

    def overlap_mask(self):
        hulls = {c: valid_fov_hull(*cal)[0] for c, cal in self.calibrations.items()}
        polygons = polygons_from_hulls(hulls, edges_for(self.site))
        mask = np.zeros(len(self.ids), dtype=bool)
        for camera in self.calibrations:
            indices = np.flatnonzero(self.cameras == camera)
            mask[indices] = inside_mask(self.xy[indices], polygons[camera])
        return mask, polygons


def load_observations(site, data_root=DATA_ROOT, config=None, *, include_gt=True):
    cfg = config or load_config()
    with connect_ro(Path(data_root) / site / "geometry.db") as conn:
        reference_columns = "outside_reference_x,outside_reference_y" if include_gt else "NULL,NULL"
        rows = conn.execute("""SELECT id,camera_name,local_track_id,frame_index,timestamp_sec,
            bbox_x,bbox_y,bbox_w,bbox_h,world_x,world_y,""" + reference_columns + """,image_x,image_y
            FROM trajectory_observations WHERE scene_id=? AND batch_id=? AND world_x IS NOT NULL""",
            (site, cfg["detector"]["batch"])).fetchall()
    cameras = set(SITES[site]["cameras"])
    rows = [r for r in rows if r[1] in cameras]
    if not rows:
        raise ValueError(f"{site}: no frozen detector observations")
    def array(indices, dtype=np.float64):
        return np.asarray([[r[k] if r[k] is not None else np.nan for k in indices] for r in rows], dtype=dtype)
    return Observations(site, array([0], np.int64).ravel(), np.asarray([r[1] for r in rows]),
        array([2], np.int64).ravel(), array([3], np.int64).ravel(), array([4]).ravel(),
        array(range(5, 9)), array([9, 10]), array([11, 12]), array([13, 14]), load_calibrations(site, data_root, cfg))


def time_maps(folder):
    blob = read_json(Path(folder) / "det_gt_match_report.json")
    result = {}
    for camera, record in blob.get("cameras", blob).items():
        if not isinstance(record, dict) or "error" in record:
            continue
        if "time_map" in record:
            clock = record["time_map"]
            result[camera] = (float(clock["dt0"]) + float(clock["a"]), float(clock["b"]))
        else:
            result[camera] = (float(record.get("dt_applied_sec", 0)) + float(record.get("drift_const_ms", 0)) / 1000,
                              float(record.get("drift_slope_ms_per_min", 0)) / 60000)
    return result
