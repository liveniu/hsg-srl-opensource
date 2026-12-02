"""LUMPI calibration/annotation reader. Downloads and layout: docs/data.md#lumpi."""
from __future__ import annotations
import json
import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any
import cv2
import numpy as np
from method.geometry import hsg_anchor, image_point_to_world, is_bbox_clipped, DEFAULT_ANCHOR_SHAPE_ETA
LABEL_FPS = 10.0
DEFAULT_Z_GROUND = -2.0
DEFAULT_SCALE = 4.0
DEFAULT_S0_M = 60.0
MIN_DEPTH = 0.5
LUMPI_CLASS_MAP: dict[int, tuple[int, str]] = {0: (0, 'pedestrian'), 1: (2, 'car'), 2: (1, 'bicycle'), 3: (3, 'motorcycle'), 4: (7, 'truck'), 5: (2, 'van'), 6: (5, 'bus')}
DEFAULT_CLASS = (2, 'vehicle')
MEASUREMENT_CAMERAS: dict[int, list[int]] = {0: [8, 9, 10], 1: [8, 9, 10], 2: [8, 9, 10], 3: [8, 9, 10], 4: [5, 6, 7], 5: [5, 6, 7], 6: [5, 6, 7]}
LABEL_DIR_NAMES: dict[int, str] = {0: 'Measurment0', **{i: f'Measurement{i}' for i in range(1, 7)}}
MEASUREMENT_TO_EXPERIMENT: dict[int, int] = {i: i for i in range(7)}

@dataclass
class CameraCalib:
    name: str
    device_id: int
    K: np.ndarray
    dist: np.ndarray
    rvec: np.ndarray
    tvec: np.ndarray
    T_world_to_cam: np.ndarray
    T_cam_to_world: np.ndarray
    fps: float
    frame_wh: tuple[int, int]
    homography: np.ndarray
    reproj_rms: float

@dataclass
class ObservationDraft:
    global_id: int
    camera_name: str
    frame_index: int
    timestamp_sec: float
    image_x: float
    image_y: float
    world_x: float
    world_y: float
    outside_reference_x: float | None
    outside_reference_y: float | None
    outside_reference_image_x: float | None
    outside_reference_image_y: float | None
    bbox_x: float
    bbox_y: float
    bbox_w: float
    bbox_h: float
    confidence: float
    class_id: int
    class_name: str

def load_meta(data_root: Path) -> dict[str, Any]:
    """Read one LUMPI measurement's meta.json."""
    for candidate in [data_root / 'Label' / 'meta.json', data_root / 'meta.json']:
        if candidate.is_file():
            return json.loads(candidate.read_text(encoding='utf-8'))
    raise FileNotFoundError(f' meta.json: {data_root}')

def _detect_frame_wh(video_path: Path | None, K: np.ndarray) -> tuple[int, int]:
    """Infer frame size from the largest stored principal point, using twice cx and cy."""
    if video_path is not None and video_path.is_file():
        cap = cv2.VideoCapture(str(video_path))
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()
        if w > 0 and h > 0:
            return (w, h)
    cx, cy = (float(K[0, 2]), float(K[1, 2]))
    w = int(round(2 * cx / 2)) * 2
    h = int(round(2 * cy / 2)) * 2
    return (max(w, 640), max(h, 480))

def load_camera_calib(meta: dict[str, Any], measurement_idx: int, device_id: int, data_root: Path, *, z_ground: float=DEFAULT_Z_GROUND) -> CameraCalib:
    """Load one LUMPI camera homography from meta.json."""
    experiment_id = MEASUREMENT_TO_EXPERIMENT[measurement_idx]
    exp_map: dict[str, Any] = meta['experiment'][str(experiment_id)]
    session_id = exp_map[str(device_id)]
    sess: dict[str, Any] = meta['session'][str(session_id)]
    K = np.array(sess['intrinsic'], dtype=np.float64)
    dist = np.array(sess['distortion'], dtype=np.float64).flatten()
    rvec = np.array(sess['rvec'], dtype=np.float64).reshape(3, 1)
    tvec = np.array(sess['tvec'], dtype=np.float64).reshape(3, 1)
    T_cam_to_world = np.array(sess['extrinsic'], dtype=np.float64)
    R, _ = cv2.Rodrigues(rvec)
    T_world_to_cam = np.eye(4, dtype=np.float64)
    T_world_to_cam[:3, :3] = R
    T_world_to_cam[:3, 3] = tvec.ravel()
    fps = float(sess['fps'])
    cam_name = f'C{device_id:02d}'
    meas_folder = f'Measurement{measurement_idx}'
    video_path = data_root / meas_folder / 'cam' / str(device_id) / 'video.mp4'
    frame_wh = _detect_frame_wh(video_path, K)
    h_mat, reproj = fit_ground_homography(T_cam_to_world, K, dist, rvec, tvec, frame_wh[0], frame_wh[1], z_ground=z_ground)
    return CameraCalib(name=cam_name, device_id=device_id, K=K, dist=dist, rvec=rvec, tvec=tvec, T_world_to_cam=T_world_to_cam, T_cam_to_world=T_cam_to_world, fps=fps, frame_wh=frame_wh, homography=h_mat, reproj_rms=reproj)

def load_all_calibs(meta: dict[str, Any], measurement_idx: int, data_root: Path, *, z_ground: float=DEFAULT_Z_GROUND) -> dict[str, CameraCalib]:
    """Load every camera calibration in one LUMPI measurement."""
    device_ids = MEASUREMENT_CAMERAS[measurement_idx]
    calibs: dict[str, CameraCalib] = {}
    for dev_id in device_ids:
        c = load_camera_calib(meta, measurement_idx, dev_id, data_root, z_ground=z_ground)
        calibs[c.name] = c
    return calibs

def fit_ground_homography(T_cam_to_world: np.ndarray, K: np.ndarray, dist: np.ndarray, rvec: np.ndarray, tvec: np.ndarray, width: int, height: int, *, z_ground: float=DEFAULT_Z_GROUND, grid: int=9) -> tuple[np.ndarray, float]:
    """Fit an image-to-ground homography on the measurement ground plane."""
    R = T_cam_to_world[:3, :3]
    o_world = T_cam_to_world[:3, 3]
    img_pts: list[list[float]] = []
    world_pts: list[list[float]] = []
    for v in np.linspace(0.08 * height, 0.92 * height, grid):
        for u in np.linspace(0.08 * width, 0.92 * width, grid):
            ray_cam = np.array([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], 1.0], dtype=np.float64)
            d_world = R @ ray_cam
            norm = np.linalg.norm(d_world)
            if norm < 1e-09:
                continue
            d_world /= norm
            if abs(d_world[2]) < 1e-09:
                continue
            s = (z_ground - o_world[2]) / d_world[2]
            if s <= 0:
                continue
            p = o_world + s * d_world
            img_pts.append([u, v])
            world_pts.append([p[0], p[1]])
    if len(img_pts) < 4:
        raise ValueError('homography')
    src = np.array(img_pts, dtype=np.float32)
    dst = np.array(world_pts, dtype=np.float32)
    h_mat, _ = cv2.findHomography(src, dst, method=0)
    if h_mat is None:
        raise ValueError('findHomography')
    proj = cv2.perspectiveTransform(src.reshape(-1, 1, 2), h_mat).reshape(-1, 2)
    reproj = float(np.sqrt(np.mean(np.linalg.norm(proj - dst, axis=1) ** 2)))
    return (h_mat.astype(np.float64), reproj)

def localize_homographies(h_base_by_cam: dict[str, np.ndarray], sample_world_xy: list[tuple[float, float]]) -> tuple[dict[str, np.ndarray], np.ndarray, float]:
    """Express calibrated homographies in the common local world frame and pixel scale."""
    if sample_world_xy:
        origin = np.median(np.array(sample_world_xy, dtype=np.float64), axis=0)
    else:
        origin = np.zeros(2, dtype=np.float64)
    T_trans = np.array([[1.0, 0.0, -origin[0]], [0.0, 1.0, -origin[1]], [0.0, 0.0, 1.0]], dtype=np.float64)
    T_scale = np.array([[DEFAULT_SCALE, 0.0, 0.0], [0.0, DEFAULT_SCALE, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    h_local = {name: T_scale @ T_trans @ h for name, h in h_base_by_cam.items()}
    return (h_local, origin, DEFAULT_SCALE)

def _point_depth_in_cam(E: np.ndarray, world_xyz: np.ndarray) -> float:
    """Camera-frame depth of one world point."""
    p_cam = E @ np.append(world_xyz, 1.0)
    return float(p_cam[2])

def project_world_to_image(rvec: np.ndarray, tvec: np.ndarray, K: np.ndarray, dist: np.ndarray, world_xyz: np.ndarray, frame_wh: tuple[int, int], *, E: np.ndarray | None=None) -> tuple[float, float] | None:
    """Project a world point into the image. Returns None when it falls behind the camera."""
    if E is not None and _point_depth_in_cam(E, world_xyz) < MIN_DEPTH:
        return None
    pts_img, _ = cv2.projectPoints(world_xyz.reshape(1, 1, 3).astype(np.float64), rvec, tvec, K, dist)
    u, v = (float(pts_img[0, 0, 0]), float(pts_img[0, 0, 1]))
    w, h = frame_wh
    if 0 <= u < w and 0 <= v < h:
        return (u, v)
    return None

def compute_pixel_bbox_from_3d(rvec: np.ndarray, tvec: np.ndarray, K: np.ndarray, dist: np.ndarray, E: np.ndarray, cx: float, cy: float, cz: float, length: float, width: float, height: float, heading: float, frame_wh: tuple[int, int]) -> tuple[float, float, float, float] | None:
    """Pixel xywh of a 3D box. Returns None when the projection is not usable."""
    cos_h, sin_h = (math.cos(heading), math.sin(heading))
    hl, hw, hh = (length / 2, width / 2, height / 2)
    lx = np.array([hl, hl, -hl, -hl, hl, hl, -hl, -hl])
    ly = np.array([hw, -hw, -hw, hw, hw, -hw, -hw, hw])
    lz = np.array([hh, hh, hh, hh, -hh, -hh, -hh, -hh])
    rx = lx * cos_h - ly * sin_h + cx
    ry = lx * sin_h + ly * cos_h + cy
    rz = lz + cz
    corners_world = np.stack([rx, ry, rz], axis=1).astype(np.float64)
    z_cam = (E[:3, :3] @ corners_world.T + E[:3, 3:4]).T[:, 2]
    visible_mask = z_cam > MIN_DEPTH
    if not np.any(visible_mask):
        return None
    corners_vis = corners_world[visible_mask]
    pts_img, _ = cv2.projectPoints(corners_vis.reshape(-1, 1, 3), rvec, tvec, K, dist)
    pts_2d = pts_img.reshape(-1, 2)
    fw, fh = frame_wh
    x1 = max(0.0, float(pts_2d[:, 0].min()))
    y1 = max(0.0, float(pts_2d[:, 1].min()))
    x2 = min(float(fw), float(pts_2d[:, 0].max()))
    y2 = min(float(fh), float(pts_2d[:, 1].max()))
    if x2 <= x1 or y2 <= y1:
        return None
    return (x1, y1, x2 - x1, y2 - y1)

def parse_label_csv(label_path: Path) -> dict[float, list[dict[str, Any]]]:
    """Parse Label.csv into timestamped observations, including center, size, and heading."""
    result: dict[float, list[dict[str, Any]]] = defaultdict(list)
    with label_path.open(encoding='utf-8') as f:
        for line_no, line in enumerate(f):
            line = line.strip()
            if not line or line.startswith('time'):
                continue
            cols = line.split(',')
            if len(cols) < 16:
                continue
            try:
                ts = float(cols[0])
                obj_id = int(cols[1])
                class_id = int(cols[7])
                score = float(cols[6])
                visibility = float(cols[8])
                cx = float(cols[9])
                cy = float(cols[10])
                cz = float(cols[11])
                length = float(cols[12])
                width = float(cols[13])
                height = float(cols[14])
                heading = float(cols[15])
            except (ValueError, IndexError):
                continue
            result[ts].append({'object_id': obj_id, 'class_id': class_id, 'score': score, 'visibility': visibility, 'cx': cx, 'cy': cy, 'cz': cz, 'length': length, 'width': width, 'height': height, 'heading': heading})
    return dict(result)

def label_path_for_measurement(data_root: Path, measurement_idx: int) -> Path:
    """Path of Label.csv for one LUMPI measurement directory."""
    dir_name = LABEL_DIR_NAMES[measurement_idx]
    return data_root / 'Label' / dir_name / 'Label.csv'

def read_recording(measurement_idx: int, data_root: Path, meta: dict[str, Any], *, z_ground: float, anchor_shape_eta: float=DEFAULT_ANCHOR_SHAPE_ETA, max_bbox_clip_px: int=3, max_bbox_clip_ratio: float=0.01) -> dict[str, Any]:
    """Read one LUMPI measurement with the supplied calibration and 3D footprint references."""
    calibs = load_all_calibs(meta, measurement_idx, data_root, z_ground=z_ground)
    label_path = label_path_for_measurement(data_root, measurement_idx)
    if not label_path.is_file():
        raise FileNotFoundError(f'Label.csv : {label_path}')
    labels_by_time = parse_label_csv(label_path)
    sorted_times = sorted(labels_by_time.keys())
    drafts: list[ObservationDraft] = []
    stats: Counter = Counter()
    for ts in sorted_times:
        frame_index = int(round(ts * LABEL_FPS)) + 1
        objs = labels_by_time[ts]
        for obj in objs:
            if obj['visibility'] < 0.0:
                stats['skip_low_visibility'] += 1
                continue
            gid = obj['object_id']
            cx, cy_w, cz = (obj['cx'], obj['cy'], obj['cz'])
            ln, wid, ht = (obj['length'], obj['width'], obj['height'])
            heading = obj['heading']
            class_lumpi = obj['class_id']
            coco_class_id, class_name = LUMPI_CLASS_MAP.get(class_lumpi, DEFAULT_CLASS)
            bottom_z = cz - ht / 2.0
            bottom_xyz = np.array([cx, cy_w, bottom_z], dtype=np.float64)
            for cam_name, calib in calibs.items():
                ref_img = project_world_to_image(calib.rvec, calib.tvec, calib.K, calib.dist, bottom_xyz, calib.frame_wh, E=calib.T_world_to_cam)
                if ref_img is None:
                    stats['skip_not_visible'] += 1
                    continue
                bbox_xywh = compute_pixel_bbox_from_3d(calib.rvec, calib.tvec, calib.K, calib.dist, calib.T_world_to_cam, cx, cy_w, cz, ln, wid, ht, heading, calib.frame_wh)
                if bbox_xywh is None:
                    stats['skip_no_bbox'] += 1
                    continue
                bx, by, bw, bh = bbox_xywh
                xyxy_arr = np.array([bx, by, bx + bw, by + bh], dtype=np.float64)
                if is_bbox_clipped(xyxy_arr, calib.frame_wh, max_bbox_clip_px, max_bbox_clip_ratio):
                    stats['skip_clipped'] += 1
                    continue
                drafts.append(ObservationDraft(global_id=gid, camera_name=cam_name, frame_index=frame_index, timestamp_sec=ts, image_x=0.0, image_y=0.0, world_x=0.0, world_y=0.0, outside_reference_x=cx, outside_reference_y=cy_w, outside_reference_image_x=float(ref_img[0]), outside_reference_image_y=float(ref_img[1]), bbox_x=bx, bbox_y=by, bbox_w=bw, bbox_h=bh, confidence=float(obj['score']) if obj['score'] > 0 else 1.0, class_id=coco_class_id, class_name=class_name))
                stats['obs'] += 1
    if not drafts:
        raise RuntimeError(f'Measurement {measurement_idx}   stats={dict(stats)}')
    sample_world_xy = [(d.outside_reference_x, d.outside_reference_y) for d in drafts if d.outside_reference_x is not None]
    h_base = {name: calib.homography for name, calib in calibs.items()}
    h_local, origin, scale = localize_homographies(h_base, sample_world_xy)
    for d in drafts:
        if d.outside_reference_x is not None:
            d.outside_reference_x -= float(origin[0])
            d.outside_reference_y -= float(origin[1])
    for d in drafts:
        calib = calibs[d.camera_name]
        xyxy = np.array([d.bbox_x, d.bbox_y, d.bbox_x + d.bbox_w, d.bbox_y + d.bbox_h], dtype=np.float64)
        ax, ay = hsg_anchor(xyxy, homography=h_local[d.camera_name], frame_wh=calib.frame_wh, scale=scale, s0_m=DEFAULT_S0_M, shape_eta=anchor_shape_eta)
        d.image_x, d.image_y = (ax, ay)
        p_geo = image_point_to_world(h_local[d.camera_name], (ax, ay), scale)
        d.world_x, d.world_y = (float(p_geo[0]), float(p_geo[1]))
    return {'drafts': drafts, 'calibrations': calibs, 'homographies': h_local, 'scale': scale, 'metadata': {'origin_world': origin.tolist(), 'z_ground': float(z_ground), 'scale': float(scale)}}
