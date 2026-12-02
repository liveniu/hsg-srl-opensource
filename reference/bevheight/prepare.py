#!/usr/bin/env python3
"""Pack aligned public 3-D supervision and generate the official BEVHeight infos."""
from __future__ import annotations
import argparse
import csv
import json
import math
import sqlite3
import sys
from collections import defaultdict
from pathlib import Path
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from reference.bevheight.settings import SITE_SPECS, CARLA_TO_KITTI, DEFAULT_HW
from preprocessing import lumpi, synthehicle as synth
PRIOR = ROOT / 'data/work/sites'
EXTERNAL = ROOT / 'data/external'
PACK_WORK = ROOT / 'results/bevheight/packs'
PACK_OUT = ROOT / 'results/bevheight/audits'
GT_BATCH = 'l0hn_gt_001'
SITES = tuple(SITE_SPECS)
LABEL_FPS = 10.0
X_BOUND = (0.0, 140.8)
Y_BOUND = (-70.4, 70.4)
JPEG_QUALITY = 95

def _assert_write(path):
    path = Path(path).resolve()
    roots = (PACK_WORK.resolve(), PACK_OUT.resolve())
    if not any(path == root or root in path.parents for root in roots):
        raise ValueError(f'Output outside pack directories: {path}')
    return path

def frame_source(spec, camera):
    if spec.kind == 'lumpi':
        return EXTERNAL / 'LUMPI' / f'Measurement{spec.measurement}' / 'cam' / str(int(camera[1:])) / 'video.mp4'
    return synth.rgb_source(EXTERNAL / spec.data_rel / camera)

def label_time(stamp, ab):
    return stamp + ab[0] + ab[1] * stamp

def _kitti_P2(K: np.ndarray) -> str:
    fx, fy, cx, cy = (float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2]))
    return f'P2: {fx:.6f} 0 {cx:.6f} 0 0 {fy:.6f} {cy:.6f} 0 0 0 1 0\n'


def _plane_from_points(pts: np.ndarray) -> np.ndarray:
    p0, p1, p2 = pts
    n = np.cross(p1 - p0, p2 - p0)
    n = n / (np.linalg.norm(n) + 1e-12)
    d = -float(n @ p0)
    return np.array([n[0], n[1], n[2], d], dtype=np.float64)


def _denorm_from_w2c(T_w2c: np.ndarray, z_ground: float) -> np.ndarray:
    world = np.array([[0.0, 0.0, z_ground, 1.0], [1.0, 0.0, z_ground, 1.0], [0.0, 1.0, z_ground, 1.0]], dtype=np.float64)
    cam = (T_w2c @ world.T).T[:, :3]
    den = _plane_from_points(cam)
    if den[1] > 0:
        den = -den
    return den


def get_cam2lidar(denorm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Official BEVHeight get_cam2lidar (scripts/gen_info_rope3d.py)."""
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])
    Rz = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    origin = np.array([0.0, 1.0, 0.0])
    target = -np.array(denorm[:3], dtype=np.float64)
    target = target / (np.linalg.norm(target) + 1e-12)
    sita = math.acos(float(np.clip(np.inner(target, origin), -1.0, 1.0)))
    n_vec = np.cross(target, origin)
    n_n = np.linalg.norm(n_vec)
    if n_n < 1e-08:
        rot = np.eye(3)
    else:
        rot, _ = cv2.Rodrigues(n_vec / n_n * sita)
    cam2lidar = Rz @ Rx @ rot
    d = abs(float(denorm[3])) / (np.linalg.norm(denorm[:3]) + 1e-12)
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = cam2lidar
    T[:3, 3] = [0.0, 0.0, d]
    return (T, np.array([0.0, 0.0, d], dtype=np.float64))


def in_official_bev(xyz_lidar: np.ndarray) -> bool:
    return X_BOUND[0] <= xyz_lidar[0] <= X_BOUND[1] and Y_BOUND[0] <= xyz_lidar[1] <= Y_BOUND[1]


def token_of(cam: str, frame_index: int) -> str:
    return f'{cam}_{frame_index:06d}'


def write_kitti_label(path: Path, boxes: list[dict]) -> None:
    lines = []
    for b in boxes:
        trunc = int(b.get('truncated', 0))
        lines.append(f"{b['type']} {trunc} 0 {b['alpha']:.6f} {b['xmin']:.2f} {b['ymin']:.2f} {b['xmax']:.2f} {b['ymax']:.2f} {b['h']:.4f} {b['w']:.4f} {b['l']:.4f} {b['lx']:.4f} {b['ly']:.4f} {b['lz']:.4f} {b['ry']:.6f}")
    path.write_text('\n'.join(lines) + ('\n' if lines else ''), encoding='utf-8')


def kitti_box(loc_cam: np.ndarray, dims: tuple[float, float, float], ry: float, box2d: tuple[float, float, float, float]) -> dict | None:
    if loc_cam[2] < 0.5:
        return None
    h, w, l = dims
    xmin, ymin, xmax, ymax = box2d
    alpha = ry - math.atan2(float(loc_cam[0]), float(loc_cam[2]))
    return {'type': 'car', 'alpha': alpha, 'xmin': xmin, 'ymin': ymin, 'xmax': xmax, 'ymax': ymax, 'h': h, 'w': w, 'l': l, 'lx': float(loc_cam[0]), 'ly': float(loc_cam[1]), 'lz': float(loc_cam[2]), 'ry': ry, 'truncated': 0}


class FrameReader:
    """Read dataset frame numbers from videos or numbered image sequences."""

    def __init__(self) -> None:
        self._caps: dict[str, cv2.VideoCapture] = {}
        self._next: dict[str, int] = {}
        self._images: dict[str, dict[int, Path]] = {}

    def get(self, source: Path, timestamp: float, frame_index: int) -> np.ndarray | None:
        source = Path(source)
        key = str(source)
        if source.is_dir():
            if key not in self._images:
                images = {}
                for path in source.iterdir():
                    if not path.is_file() or not path.stem.isdigit() or path.suffix.lower() not in synth.RGB_EXTENSIONS:
                        continue
                    number = int(path.stem)
                    if number in images:
                        raise ValueError(f'Duplicate RGB frame {number}: {source}')
                    images[number] = path
                self._images[key] = images
            path = self._images[key].get(int(frame_index))
            return cv2.imread(str(path)) if path is not None else None
        cap = self._caps.get(key)
        if cap is None or not cap.isOpened():
            cap = cv2.VideoCapture(key)
            self._caps[key] = cap
            self._next[key] = -1
        if not cap.isOpened():
            return None
        want = max(int(frame_index) - 1, 0)
        nxt = self._next.get(key, -1)
        if want != nxt:
            cap.set(cv2.CAP_PROP_POS_FRAMES, want)
        ok, img = cap.read()
        if not ok:
            cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, timestamp * 1000.0))
            ok, img = cap.read()
            self._next[key] = -1
            return img if ok else None
        self._next[key] = want + 1
        return img

    def close(self) -> None:
        for cap in self._caps.values():
            cap.release()
        self._caps.clear()
        self._next.clear()
        self._images.clear()


def load_lumpi_calibs(spec):
    data_root = EXTERNAL / 'LUMPI'
    meta = lumpi.load_meta(data_root)
    out = {}
    for cam in spec.cameras:
        out[cam] = lumpi.load_camera_calib(meta, spec.measurement, int(cam[1:]), data_root, z_ground=spec.z_ground)
    return out


class LumpiTimeIndex:

    def __init__(self, labels_by_t: dict) -> None:
        items = sorted(labels_by_t.items(), key=lambda kv: kv[0])
        self.times = np.array([t for t, _ in items], dtype=float)
        self.objs = [o for _, o in items]

    def at_time(self, t: float, max_gap: float=0.15) -> list[dict] | None:
        if len(self.times) == 0:
            return None
        i = int(np.searchsorted(self.times, t))
        cands = []
        if i < len(self.times):
            cands.append(i)
        if i > 0:
            cands.append(i - 1)
        j = min(cands, key=lambda k: abs(self.times[k] - t))
        if abs(self.times[j] - t) > max_gap:
            return None
        return self.objs[j]


def synth_kitti_T(T_w2c_carla: np.ndarray) -> np.ndarray:
    C = np.asarray(CARLA_TO_KITTI, dtype=np.float64)
    return C @ T_w2c_carla


def connect_ro(path: Path) -> sqlite3.Connection:
    return sqlite3.connect(f'{path.resolve().as_uri()}?mode=ro', uri=True)


def load_split_frames(site: str) -> dict[str, dict[tuple[str, int], dict]]:
    path = PRIOR / site / 'dataset_split_manifest.csv'
    if not path.is_file():
        raise SystemExit(f'missing split manifest: {path}')
    out = {'train': {}, 'val': {}, 'test': {}}
    with path.open(encoding='utf-8', newline='') as f:
        for row in csv.DictReader(f):
            split = row.get('split') or ''
            if split not in out:
                continue
            key = (row['camera_id'], int(row['frame_index']))
            if key in out[split]:
                continue
            out[split][key] = {'timestamp': float(row['timestamp']), 'camera_id': row['camera_id'], 'frame_index': int(row['frame_index']), 'split': split}
    return out


def load_time_maps(site: str) -> dict[str, tuple[float, float]]:
    path = PRIOR / site / 'det_gt_match_report.json'
    if not path.is_file():
        raise SystemExit(f'missing match report: {path}')
    blob = json.loads(path.read_text(encoding='utf-8'))
    tm = {}
    for cam, rec in blob.get('cameras', {}).items():
        if not isinstance(rec, dict) or 'error' in rec:
            continue
        tm[cam] = (float(rec.get('dt_applied_sec', 0.0)) + float(rec.get('drift_const_ms', 0.0)) / 1000.0, float(rec.get('drift_slope_ms_per_min', 0.0)) / 60000.0)
    return tm


def released_import(site: str) -> tuple[list[float], float]:
    db = PRIOR / site / 'origin.db'
    conn = connect_ro(db)
    row = conn.execute('SELECT metadata_json FROM trajectory_batches WHERE scene_id=? AND batch_id=?', (site, GT_BATCH)).fetchone()
    conn.close()
    if row is None or not row[0]:
        raise SystemExit(f'{site} has no {GT_BATCH} import metadata in {db}')
    meta = json.loads(row[0])
    origin = meta.get('origin_world', meta.get('origin_carla_world'))
    if origin is None or 'z_ground' not in meta:
        raise SystemExit(f'{site} metadata missing origin or z_ground')
    return ([float(origin[0]), float(origin[1])], float(meta['z_ground']))


def load_gt(site: str) -> tuple[dict[tuple[str, int], set[int]], dict[tuple[str, int, int], tuple]]:
    """Frozen GT identities and tight image boxes, keyed by label frame."""
    db = PRIOR / site / 'origin.db'
    conn = connect_ro(db)
    rows = conn.execute('SELECT camera_name, frame_index, global_id, bbox_x, bbox_y, bbox_w, bbox_h\n           FROM trajectory_observations\n           WHERE scene_id=? AND batch_id=? AND outside_reference_x IS NOT NULL', (site, GT_BATCH))
    ids: dict[tuple[str, int], set[int]] = defaultdict(set)
    boxes: dict[tuple[str, int, int], tuple] = {}
    for cam, fr, gid, x, y, w, h in rows:
        key = (cam, int(fr))
        ids[key].add(int(gid))
        if None not in (x, y, w, h) and float(w) > 0 and (float(h) > 0):
            boxes[cam, int(fr), int(gid)] = (float(x), float(y), float(x) + float(w), float(y) + float(h))
    conn.close()
    return (ids, boxes)


def label_frame(t_label: float) -> int:
    return int(round(float(t_label) * LABEL_FPS)) + 1


def _apply_gt_box(rec: dict, xyxy: tuple, frame_wh: tuple[int, int]) -> None:
    x1, y1, x2, y2 = xyxy
    fw, fh = frame_wh
    rec['xmin'], rec['ymin'] = (max(0.0, x1), max(0.0, y1))
    rec['xmax'], rec['ymax'] = (min(float(fw), x2), min(float(fh), y2))
    rec['truncated'] = int(rec['xmin'] <= 2 or rec['ymin'] <= 2 or rec['xmax'] >= fw - 2 or (rec['ymax'] >= fh - 2))


def lumpi_boxes(index, calib, t_label: float, frame_wh, gt_ids, gt_boxes, cam: str):
    fr = label_frame(t_label)
    ts = (fr - 1) / LABEL_FPS
    keep = gt_ids.get((cam, fr), set())
    if abs(t_label - ts) > 0.5 / LABEL_FPS or not keep:
        return []
    objs = index.at_time(ts, max_gap=0.001)
    if not objs:
        return []
    boxes = []
    for o in objs:
        if int(o['object_id']) not in keep:
            continue
        xyxy = gt_boxes.get((cam, fr, int(o['object_id'])))
        if xyxy is None:
            continue
        bottom = np.array([o['cx'], o['cy'], o['cz'] - o['height'] / 2.0, 1.0])
        loc = calib.T_world_to_cam @ bottom
        direction = np.array([math.cos(o['heading']), math.sin(o['heading']), 0.0])
        dcam = calib.T_world_to_cam[:3, :3] @ direction
        ry = math.atan2(float(dcam[0]), float(dcam[2]))
        rec = kitti_box(loc[:3], (o['height'], o['width'], o['length']), ry, xyxy)
        if rec:
            _apply_gt_box(rec, xyxy, frame_wh)
            rec['gid'] = int(o['object_id'])
            boxes.append(rec)
    return boxes


def synth_boxes(bbox_path: Path, T_w2c, frame_wh, gt_ids, gt_boxes, cam: str, frame_index: int):
    keep = gt_ids.get((cam, frame_index), set())
    if not keep or not bbox_path.is_file():
        return []
    data = json.loads(bbox_path.read_text(encoding='utf-8'))
    boxes = []
    n = len(data.get('vehicle_id', []))
    for i in range(n):
        gid = int(data['vehicle_id'][i])
        if gid not in keep:
            continue
        xyxy = gt_boxes.get((cam, frame_index, gid))
        if xyxy is None:
            continue
        wc = np.asarray(data['world_coords'][i], dtype=np.float64)
        xyz = np.stack([wc[0], wc[1], wc[2]], axis=1)
        center = xyz[:4].mean(axis=0)
        loc = T_w2c @ np.append(center, 1.0)
        dx = xyz[0] - xyz[3]
        heading = math.atan2(float(dx[1]), float(dx[0]))
        direction = np.array([math.cos(heading), math.sin(heading), 0.0])
        dcam = T_w2c[:3, :3] @ direction
        ry = math.atan2(float(dcam[0]), float(dcam[2]))
        length = float(np.linalg.norm(xyz[0, :2] - xyz[3, :2]))
        width = float(np.linalg.norm(xyz[0, :2] - xyz[1, :2]))
        height = float(abs(xyz[4, 2] - xyz[0, 2])) if len(xyz) >= 5 else 1.5
        rec = kitti_box(loc[:3], (height, width, length), ry, xyxy)
        if rec:
            _apply_gt_box(rec, xyxy, frame_wh)
            rec['gid'] = gid
            boxes.append(rec)
    return boxes


def label_alignment(rec: dict, tm: dict, kind: str):
    """Return ((camera, label_frame), abs time error), or None when off the 10 Hz tick."""
    cam = rec['camera_id']
    t = float(rec['timestamp'])
    if kind == 'lumpi':
        a, b = tm.get(cam, (0.0, 0.0))
        t_label = t + a + b * t
    else:
        t_label = t
    fr = label_frame(t_label)
    ts = (fr - 1) / LABEL_FPS
    if abs(t_label - ts) > 0.5 / LABEL_FPS:
        return None
    return ((cam, fr), abs(t_label - ts))


def nearest_train_tokens(frame_map: dict, tm: dict, kind: str) -> set[str]:
    """One train/val image per (camera, 10 Hz label frame): the closest timestamp."""
    groups: dict[tuple, list[tuple[float, str]]] = defaultdict(list)
    for token, rec in frame_map.items():
        if rec.get('split') == 'test':
            continue
        hit = label_alignment(rec, tm, kind)
        if hit is None:
            continue
        key, err = hit
        groups[key].append((err, token))
    return {min(items)[1] for items in groups.values()}


def boxes_for_frame(site, spec, rec, tm, gt_ids, gt_boxes, calibs, lidx, T_kitti):
    cam = rec['camera_id']
    wh = tuple((int(v) for v in rec['image_wh']))
    if spec.kind == 'lumpi':
        t_lab = label_time(float(rec['timestamp']), tm.get(cam, (0.0, 0.0)))
        return lumpi_boxes(lidx, calibs[cam], t_lab, wh, gt_ids, gt_boxes, cam)
    gt_fr = label_frame(float(rec['timestamp']))
    bbox_path = EXTERNAL / spec.data_rel / cam / 'out_bbox' / f'{gt_fr:06d}.txt'
    return synth_boxes(bbox_path, np.asarray(T_kitti[cam], dtype=np.float64), wh, gt_ids, gt_boxes, cam, gt_fr)


def pack_site(site: str, max_frames_per_cam: int | None) -> dict:
    """Pack images and calibrated inputs, then generate the published supervision."""
    if site not in SITES:
        raise SystemExit(f'{site} is not in the BEVHeight subset {SITES}')
    spec = SITE_SPECS[site]
    sources = {camera: frame_source(spec, camera) for camera in spec.cameras}
    work = _assert_write(PACK_WORK / site)
    for sub in ('images', 'calib', 'denorm', 'label_2', 'ImageSets'):
        (work / sub).mkdir(parents=True, exist_ok=True)
    splits = load_split_frames(site)
    _, z_ground = released_import(site)
    if spec.kind == 'lumpi':
        calibs = load_lumpi_calibs(spec)
    else:
        calibs = {cam: synth.load_camera_calib(EXTERNAL / spec.calib_rel, int(cam[1:]), z_ground=z_ground)
                  for cam in spec.cameras}
    frame_map = {}
    split_lists = {name: [] for name in ('train', 'val', 'test')}
    per_cam_count = defaultdict(int)
    items = sorted((rec for frames in splits.values() for rec in frames.values()),
                   key=lambda rec: (rec['camera_id'], rec['frame_index']))
    missing = 0
    reader = FrameReader()
    try:
        for rec in items:
            cam, split = rec['camera_id'], rec['split']
            if cam not in spec.cameras:
                continue
            if max_frames_per_cam is not None and per_cam_count[split, cam] >= max_frames_per_cam:
                continue
            token = token_of(cam, rec['frame_index'])
            image = reader.get(sources[cam], rec['timestamp'], rec['frame_index'])
            if image is None:
                missing += 1
                print(f'  missing image {site} {token}', flush=True)
                continue
            dimensions = (int(image.shape[1]), int(image.shape[0]))
            cv2.imwrite(str(work / 'images' / f'{token}.jpg'), image, [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY])
            intrinsic = calibs[cam].K
            (work / 'calib' / f'{token}.txt').write_text(_kitti_P2(intrinsic), encoding='utf-8')
            frame_map[token] = {'site': site, 'camera_id': cam, 'frame_index': rec['frame_index'],
                                'timestamp': rec['timestamp'], 'split': split, 'image_wh': list(dimensions),
                                'K': np.asarray(intrinsic).tolist()}
            split_lists[split].append(token)
            per_cam_count[split, cam] += 1
            if len(frame_map) % 500 == 0:
                print(f'  {site} packed {len(frame_map)} frames...', flush=True)
    finally:
        reader.close()
    if missing:
        raise SystemExit(f'{site}: {missing} frames had no image')
    for name, tokens in split_lists.items():
        (work / 'ImageSets' / f'{name}.txt').write_text('\n'.join(tokens) + ('\n' if tokens else ''), encoding='utf-8')
    (work / 'frame_map.json').write_text(json.dumps(frame_map), encoding='utf-8')
    return write_supervision(site)


def write_supervision(site: str) -> dict:
    """Generate calibrated transforms and labels with nearest-10-Hz train/validation images."""
    spec = SITE_SPECS[site]
    work = _assert_write(PACK_WORK / site)
    fmap_path = work / 'frame_map.json'
    if not fmap_path.is_file():
        raise SystemExit(f'missing {fmap_path}; run --action pack to create calibrated inputs')
    origin, z_ground = released_import(site)
    gt_ids, gt_boxes = load_gt(site)
    tm = load_time_maps(site)
    frame_map = json.loads(fmap_path.read_text(encoding='utf-8'))
    if spec.kind == 'lumpi':
        calibs = load_lumpi_calibs(spec)
        data_root = EXTERNAL / 'LUMPI'
        labels = lumpi.parse_label_csv(lumpi.label_path_for_measurement(data_root, spec.measurement))
        lidx = LumpiTimeIndex(labels)
        T_kitti = {cam: calibs[cam].T_world_to_cam for cam in spec.cameras}
    else:
        calibs, lidx = ({}, None)
        calib_dir = EXTERNAL / spec.calib_rel
        T_kitti = {}
        for cam in spec.cameras:
            raw = synth.load_camera_calib(calib_dir, int(cam[1:]), z_ground=z_ground)
            T_kitti[cam] = synth_kitti_T(raw.T_world_to_cam)
    audit = {'site': site, 'mode': 'supervision', 'gt_batch': GT_BATCH, 'origin_xy': origin, 'z_ground': z_ground, 'label_rule': 'GT identity; train/val keeps the image nearest each 10 Hz label frame', 'in_range': 0, 'out_range': 0, 'no_box': 0, 'train_val_boxes': 0, 'train_val_images_kept': 0, 'train_val_images_total': 0, 'by_cam': {}, 'by_split': {}}
    kept = nearest_train_tokens(frame_map, tm, spec.kind)
    audit['train_val_images_kept'] = len(kept)
    audit['train_val_images_total'] = sum((1 for rec in frame_map.values() if rec.get('split') != 'test'))
    for name in ('train', 'val'):
        path = work / 'ImageSets' / f'{name}.txt'
        if not path.is_file():
            continue
        lines = [ln.strip() for ln in path.read_text(encoding='utf-8').splitlines() if ln.strip()]
        chosen = [ln for ln in lines if ln in kept]
        path.write_text('\n'.join(chosen) + ('\n' if chosen else ''), encoding='utf-8')
    n = 0
    for token, rec in frame_map.items():
        cam = rec['camera_id']
        split = rec['split']
        wh = tuple((int(v) for v in rec['image_wh']))
        T = np.asarray(T_kitti[cam], dtype=np.float64)
        den = _denorm_from_w2c(T, z_ground)
        (work / 'denorm' / f'{token}.txt').write_text(' '.join((f'{x:.8f}' for x in den)) + '\n', encoding='utf-8')
        T_c2l, t_c2l = get_cam2lidar(den)
        T_l2w = np.linalg.inv(T) @ np.linalg.inv(T_c2l)
        rec['T_world_to_kitti_cam'] = T.tolist()
        rec['T_kitti_cam_to_world'] = np.linalg.inv(T).tolist()
        rec['T_cam2lidar'] = T_c2l.tolist()
        rec['T_lidar_to_world'] = T_l2w.tolist()
        rec['denorm'] = den.tolist()
        rec['cam2lidar_translation'] = t_c2l.tolist()
        boxes = boxes_for_frame(site, spec, rec, tm, gt_ids, gt_boxes, calibs, lidx, T_kitti)
        label_boxes = boxes if token in kept else []
        write_kitti_label(work / 'label_2' / f'{token}.txt', label_boxes)
        audit['train_val_boxes'] += len(label_boxes)
        n_in = 0
        for b in boxes:
            loc = np.array([b['lx'], b['ly'], b['lz'], 1.0])
            lid = T_c2l @ loc
            if in_official_bev(lid[:3]):
                n_in += 1
                audit['in_range'] += 1
            else:
                audit['out_range'] += 1
        if not boxes:
            audit['no_box'] += 1
        cam_rec = audit['by_cam'].setdefault(cam, {'in_range': 0, 'out_range': 0, 'frames': 0})
        cam_rec['in_range'] += n_in
        cam_rec['out_range'] += max(0, len(boxes) - n_in)
        cam_rec['frames'] += 1
        audit['by_split'][split] = audit['by_split'].get(split, 0) + 1
        n += 1
        if n % 2000 == 0:
            print(f'  {site} labeled {n} frames...', flush=True)
    total = audit['in_range'] + audit['out_range']
    audit['in_range_frac'] = audit['in_range'] / total if total else None
    audit['n_frames'] = n
    text = json.dumps(audit, indent=2)
    (work / 'range_audit.json').write_text(text, encoding='utf-8')
    out_dir = _assert_write(PACK_OUT / site)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / 'range_audit.json').write_text(text, encoding='utf-8')
    fmap_path.write_text(json.dumps(frame_map), encoding='utf-8')
    print(f"{site}: frames={n} train_val_boxes={audit['train_val_boxes']} in_range={audit['in_range']} out_range={audit['out_range']} z_ground={z_ground}", flush=True)
    return audit

NAME2NUSC = {'car': 'vehicle.car'}


MIN_BOX_H_PX = 40.0


EDGE_PX = 2.0


def filter_training_box(box2d, W: int, H: int) -> str | None:
    xmin, ymin, xmax, ymax = box2d
    if ymax - ymin < MIN_BOX_H_PX:
        return 'tiny'
    if xmin <= EDGE_PX or ymin <= EDGE_PX or xmax >= W - EDGE_PX or (ymax >= H - EDGE_PX):
        return 'edge'
    return None


def info_load_calib(path: Path) -> np.ndarray:
    for row in path.read_text(encoding='utf-8').splitlines():
        if row.startswith('P2:'):
            vals = [float(x) for x in row.split()[1:]]
            return np.array(vals, dtype=np.float32).reshape(3, 4)[:3, :3]
    raise ValueError(path)


def info_load_denorm(path: Path) -> np.ndarray:
    return np.array([float(x) for x in path.read_text().split()], dtype=np.float64)


def info_get_cam2lidar(denorm):
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])
    Rz = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    origin = np.array([0.0, 1.0, 0.0])
    target = -np.array(denorm[:3])
    target = target / (np.linalg.norm(target) + 1e-12)
    sita = math.acos(float(np.clip(np.inner(target, origin), -1.0, 1.0)))
    n_vec = np.cross(target, origin)
    n_n = np.linalg.norm(n_vec)
    if n_n < 1e-08:
        rot = np.eye(3, dtype=np.float32)
    else:
        rot, _ = cv2.Rodrigues((n_vec / n_n).astype(np.float32) * sita)
    cam2lidar = (Rz @ Rx @ rot).astype(np.float32)
    d = abs(float(denorm[3])) / (np.linalg.norm(denorm[:3]) + 1e-12)
    T = np.eye(4, dtype=np.float32)
    T[:3, :3] = cam2lidar
    T[:3, 3] = [0.0, 0.0, d]
    return (cam2lidar, [0.0, 0.0, float(d)], T, denorm)


def info_get_annos(label_path: Path, Tr_cam2lidar: np.ndarray) -> list:
    if not label_path.exists() or label_path.stat().st_size == 0:
        return []
    fields = ['type', 'truncated', 'occluded', 'alpha', 'xmin', 'ymin', 'xmax', 'ymax', 'dh', 'dw', 'dl', 'lx', 'ly', 'lz', 'ry']
    annos = []
    with label_path.open(encoding='utf-8') as f:
        reader = csv.DictReader(f, delimiter=' ', fieldnames=fields)
        for row in reader:
            if row['type'] not in NAME2NUSC:
                continue
            dim = [float(row['dl']), float(row['dw']), float(row['dh'])]
            if sum(dim) == 0:
                continue
            loc_cam = np.array([float(row['lx']), float(row['ly']), float(row['lz']), 1.0]).reshape(4, 1)
            loc_lidar = (Tr_cam2lidar @ loc_cam).squeeze(-1)[:3]
            loc_lidar[2] += 0.5 * float(row['dh'])
            ry = float(row['ry'])
            rotation = 0.5 * math.pi - ry
            annos.append({'dim': dim, 'loc': loc_lidar.tolist(), 'rotation': rotation, 'name': NAME2NUSC[row['type']], 'box2d': [float(row['xmin']), float(row['ymin']), float(row['xmax']), float(row['ymax'])], 'truncated_state': int(float(row['truncated'])), 'occluded_state': int(float(row['occluded']))})
    return annos


def info_dump(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    import pickle
    with path.open('wb') as handle:
        pickle.dump(obj, handle)


def info_build_split(site_root: Path, split: str):
    idx_list = [x.strip() for x in (site_root / 'ImageSets' / f'{split}.txt').read_text().splitlines() if x.strip()]
    fmap = json.loads((site_root / 'frame_map.json').read_text(encoding='utf-8'))
    infos = []
    dropped = {'tiny': 0, 'edge': 0, 'kept': 0}
    for index in idx_list:
        rec = fmap.get(index, {})
        img_rel = f'images/{index}.jpg'
        if not (site_root / img_rel).is_file():
            continue
        H, W = DEFAULT_HW
        if rec.get('image_wh'):
            W, H = (int(rec['image_wh'][0]), int(rec['image_wh'][1]))
        K = info_load_calib(site_root / 'calib' / f'{index}.txt')
        denorm = info_load_denorm(site_root / 'denorm' / f'{index}.txt')
        cam2lidar, translation, Tr, den = info_get_cam2lidar(denorm)
        info = {'sample_token': index, 'timestamp': 1000000, 'scene_token': index, 'cam_infos': {'CAM_FRONT': {'sample_token': index, 'timestamp': 1000000, 'is_key_frame': True, 'height': H, 'width': W, 'filename': img_rel, 'ego_pose': {'translation': [0.0, 0.0, 0.0], 'rotation': [1.0, 0.0, 0.0, 0.0], 'token': index, 'timestamp': 1000000}, 'calibrated_sensor': {'token': index, 'sensor_token': index, 'translation': translation, 'rotation_matrix': cam2lidar.tolist(), 'camera_intrinsic': K.tolist()}, 'denorm': den.tolist()}}, 'lidar_infos': {'LIDAR_TOP': {}}, 'sweeps': []}
        ann_infos = []
        for anno in info_get_annos(site_root / 'label_2' / f'{index}.txt', Tr):
            if split != 'test':
                why = filter_training_box(anno['box2d'], W, H)
                if why:
                    dropped[why] += 1
                    continue
            dropped['kept'] += 1
            yaw = anno['rotation']
            rot_mat = np.array([[math.cos(yaw), -math.sin(yaw), 0], [math.sin(yaw), math.cos(yaw), 0], [0, 0, 1]])
            ann_infos.append({'category_name': anno['name'], 'translation': anno['loc'], 'rotation': Quaternion(matrix=rot_mat), 'size': anno['dim'], 'prev': '', 'next': '', 'sample_token': index, 'instance_token': index, 'token': index, 'visibility_token': str(anno['occluded_state']), 'num_lidar_pts': 3, 'num_radar_pts': 0, 'velocity': np.zeros(3)})
        info['ann_infos'] = ann_infos
        infos.append(info)
    return (infos, dropped)

def main():
    global PRIOR, EXTERNAL, PACK_WORK, PACK_OUT, Quaternion
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--site', nargs='+', choices=SITES, default=list(SITES))
    parser.add_argument('--action', choices=('pack', 'infos'), default='pack')
    parser.add_argument('--data-root', type=Path, default=PRIOR)
    parser.add_argument('--external-root', type=Path, default=EXTERNAL)
    parser.add_argument('--pack-root', type=Path, default=PACK_WORK)
    parser.add_argument('--max-frames-per-camera', type=int)
    args = parser.parse_args()
    PRIOR, EXTERNAL, PACK_WORK = args.data_root, args.external_root, args.pack_root
    PACK_OUT = PACK_WORK.parent / 'audits'
    for site in args.site:
        if args.action == 'infos':
            from pyquaternion import Quaternion
            for split in ('train', 'val', 'test'):
                infos, dropped = info_build_split(PACK_WORK / site, split)
                info_dump(infos, PACK_WORK / site / f'infos_{split}.pkl')
                print(site, split, len(infos), dropped, flush=True)
        else:
            pack_site(site, args.max_frames_per_camera)

if __name__ == '__main__':
    main()
