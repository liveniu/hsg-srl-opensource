"""Ko-PER calibration/annotation reader. Downloads and layout: docs/data.md#ko-per."""
from __future__ import annotations
import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any
import cv2
import numpy as np
import scipy.io as sio
from method.geometry import hsg_anchor, image_point_to_world, is_bbox_clipped
DEFAULT_SCALE = 4.0
DEFAULT_S0_M = 60.0
MIN_DEPTH = 0.5
DEFAULT_FRAME_WH = (656, 494)
FRONT_BOTTOM_REFERENCE_POINT = 4.0
KO_PER_TO_YOLO: dict[int, tuple[int, str]] = {3: (2, 'car'), 5: (7, 'truck')}
CAMERAS: tuple[tuple[str, str, str], ...] = (('SK1', 'KAB_SK_1_undist', 'CALIB_UNDIST_SK_1'), ('SK4', 'KAB_SK_4_undist', 'CALIB_UNDIST_SK_4'))
_FEAT_NAMES = ('FEAT_X_POS', 'FEAT_Y_POS', 'FEAT_Z_POS', 'FEAT_WIDTH', 'FEAT_LENGTH', 'FEAT_HEIGHT', 'FEAT_ORIENTATION_ANGLE', 'FEAT_REFERENCEPOINT', 'FEAT_ID', 'FEAT_CLASSIFICATION')

@dataclass
class CameraCalib:
    name: str
    folder: str
    K: np.ndarray
    dist: np.ndarray
    rvec: np.ndarray
    tvec: np.ndarray
    T_world_to_cam: np.ndarray
    T_cam_to_world: np.ndarray
    frame_wh: tuple[int, int]
    homography: np.ndarray
    reproj_rms: float
    camera_xyz: np.ndarray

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
    outside_reference_x: float
    outside_reference_y: float
    outside_reference_image_x: float
    outside_reference_image_y: float
    bbox_x: float
    bbox_y: float
    bbox_w: float
    bbox_h: float
    confidence: float
    class_id: int
    class_name: str

@dataclass
class LabelFrame:
    time_us: float
    features: np.ndarray

def list_sequences(data_root: Path) -> list[str]:
    names: list[str] = []
    for path in sorted(data_root.glob('Sequence*')):
        if path.is_dir() and any(path.glob('1_*.mat')) and any(path.glob('3_*.mat')):
            names.append(path.name)
    if not names:
        raise FileNotFoundError(f' Ko-PER : {data_root}')
    return names

def _only_mat(seq_dir: Path, prefix: str) -> Path:
    matches = sorted(seq_dir.glob(f'{prefix}_*.mat'))
    if len(matches) != 1:
        raise FileNotFoundError(f'{seq_dir}  {prefix}_*.mat  {len(matches)}')
    return matches[0]

def _as_feature_matrix(features: Any) -> np.ndarray:
    arr = np.asarray(features, dtype=np.float64)
    if arr.size == 0:
        return np.zeros((0, len(_FEAT_NAMES)), dtype=np.float64)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.shape[1] != len(_FEAT_NAMES):
        raise ValueError(f' {arr.shape[1]} {len(_FEAT_NAMES)}')
    return arr

def load_labels(seq_dir: Path) -> list[LabelFrame]:
    mat = sio.loadmat(_only_mat(seq_dir, '3'), squeeze_me=True, struct_as_record=False)
    ref = mat['result'].BoxfittingLabels_REF
    names = [str(x) for x in np.asarray(ref.availableFeatures).ravel()]
    if tuple(names) != _FEAT_NAMES:
        raise ValueError(f' viewer : {names}')
    times = np.asarray(ref.time, dtype=np.float64).ravel()
    frames: list[LabelFrame] = []
    for time_us, item in zip(times, np.asarray(ref.data, dtype=object).ravel()):
        item_names = [str(x) for x in np.asarray(item.availableFeatures).ravel()]
        if tuple(item_names) != _FEAT_NAMES:
            raise ValueError(f': {item_names}')
        frames.append(LabelFrame(float(time_us), _as_feature_matrix(item.features)))
    return frames

def load_camera_times(seq_dir: Path) -> dict[str, np.ndarray]:
    mat = sio.loadmat(_only_mat(seq_dir, '1'), squeeze_me=True, struct_as_record=False)
    result = mat['result']
    times: dict[str, np.ndarray] = {}
    for cam_name, folder, _calib_key in CAMERAS:
        stream = getattr(result, folder)
        arr = np.asarray(stream.time, dtype=np.float64).ravel()
        if arr.size < 2 or np.any(np.diff(arr) < 0):
            raise ValueError(f'{cam_name} ')
        times[cam_name] = arr
    return times

def match_frame_index(times_us: np.ndarray, time_us: float, max_sync_us: float) -> int | None:
    """ 0-based  viewer """
    pos = int(np.searchsorted(times_us, time_us))
    candidates = [i for i in (pos - 1, pos) if 0 <= i < len(times_us)]
    if not candidates:
        return None
    best = min(candidates, key=lambda i: abs(float(times_us[i]) - time_us))
    if abs(float(times_us[best]) - time_us) > max_sync_us:
        return None
    return best

def _k_from_fc_cc(fc: np.ndarray, cc: np.ndarray) -> np.ndarray:
    return np.array([[float(fc[0]), 0.0, float(cc[0])], [0.0, float(fc[1]), float(cc[1])], [0.0, 0.0, 1.0]], dtype=np.float64)

def _detect_frame_wh(seq_dir: Path, folder: str) -> tuple[int, int]:
    image_dir = seq_dir / folder
    sample = next(image_dir.glob('*.bmp'), None) if image_dir.is_dir() else None
    if sample is not None:
        image = cv2.imread(str(sample), cv2.IMREAD_UNCHANGED)
        if image is not None and image.ndim >= 2:
            height, width = image.shape[:2]
            return (int(width), int(height))
    return DEFAULT_FRAME_WH

def fit_ground_homography(T_cam_to_world: np.ndarray, K: np.ndarray, width: int, height: int, *, z_ground: float, grid: int=9) -> tuple[np.ndarray, float]:
    """ z=z_ground image→world"""
    rotation = T_cam_to_world[:3, :3]
    origin = T_cam_to_world[:3, 3]
    image_pts: list[list[float]] = []
    world_pts: list[list[float]] = []
    for v in np.linspace(0.08 * height, 0.92 * height, grid):
        for u in np.linspace(0.08 * width, 0.92 * width, grid):
            ray_cam = np.array([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], 1.0], dtype=np.float64)
            direction = rotation @ ray_cam
            norm = float(np.linalg.norm(direction))
            if norm < 1e-09 or abs(float(direction[2])) < 1e-09:
                continue
            direction /= norm
            scale = (z_ground - float(origin[2])) / float(direction[2])
            if scale <= 0:
                continue
            point = origin + scale * direction
            image_pts.append([float(u), float(v)])
            world_pts.append([float(point[0]), float(point[1])])
    if len(image_pts) < 4:
        raise ValueError(' homography ')
    src = np.asarray(image_pts, dtype=np.float32)
    dst = np.asarray(world_pts, dtype=np.float32)
    homography, _mask = cv2.findHomography(src, dst, method=0)
    if homography is None:
        raise ValueError(' findHomography ')
    projected = cv2.perspectiveTransform(src.reshape(-1, 1, 2), homography).reshape(-1, 2)
    rms = float(np.sqrt(np.mean(np.sum((projected - dst) ** 2, axis=1))))
    return (homography.astype(np.float64), rms)

def load_calibrations(data_root: Path, seq_dir: Path, *, z_ground: float) -> dict[str, CameraCalib]:
    calib_path = data_root / 'DataSetViewer' / 'calib' / 'Calib_undist.mat'
    if not calib_path.is_file():
        raise FileNotFoundError(f': {calib_path}')
    mat = sio.loadmat(calib_path, squeeze_me=True, struct_as_record=False)
    calibs: dict[str, CameraCalib] = {}
    for cam_name, folder, key in CAMERAS:
        raw = mat[key]
        if str(raw.DEVICE) != folder.replace('_undist', ''):
            raise ValueError(f'{key}  {raw.DEVICE}  {folder} ')
        kc = np.asarray(raw.kc, dtype=np.float64).ravel()
        if kc.shape != (5,) or float(np.max(np.abs(kc))) != 0.0:
            raise ValueError(f'{cam_name}  *_undist ')
        T_world_to_cam = np.asarray(raw.Tc_homo, dtype=np.float64)
        if T_world_to_cam.shape != (4, 4):
            raise ValueError(f'{cam_name} Tc_homo  {T_world_to_cam.shape}')
        T_cam_to_world = np.linalg.inv(T_world_to_cam)
        K = _k_from_fc_cc(np.asarray(raw.fc, dtype=np.float64), np.asarray(raw.cc, dtype=np.float64))
        rvec, _ = cv2.Rodrigues(T_world_to_cam[:3, :3])
        tvec = T_world_to_cam[:3, 3].reshape(3, 1).astype(np.float64)
        _check_projection_convention(K, rvec, tvec, T_world_to_cam, cam_name)
        frame_wh = _detect_frame_wh(seq_dir, folder)
        homography, rms = fit_ground_homography(T_cam_to_world, K, frame_wh[0], frame_wh[1], z_ground=z_ground)
        calibs[cam_name] = CameraCalib(name=cam_name, folder=folder, K=K, dist=np.zeros(5, dtype=np.float64), rvec=rvec, tvec=tvec, T_world_to_cam=T_world_to_cam, T_cam_to_world=T_cam_to_world, frame_wh=frame_wh, homography=homography, reproj_rms=rms, camera_xyz=T_cam_to_world[:3, 3].copy())
    return calibs

def _check_projection_convention(K: np.ndarray, rvec: np.ndarray, tvec: np.ndarray, T_world_to_cam: np.ndarray, cam_name: str) -> None:
    """cv2.projectPoints  viewer  world2Image/cam2Image kc=0"""
    world = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    cam = T_world_to_cam @ world
    if abs(float(cam[2])) < 1e-06:
        return
    manual_u = float(K[0, 0] * cam[0] / cam[2] + K[0, 2])
    manual_v = float(K[1, 1] * cam[1] / cam[2] + K[1, 2])
    projected, _ = cv2.projectPoints(world[:3].reshape(1, 1, 3), rvec, tvec, K, np.zeros(5, dtype=np.float64))
    err = math.hypot(float(projected[0, 0, 0]) - manual_u, float(projected[0, 0, 1]) - manual_v)
    if err > 0.001:
        raise RuntimeError(f'{cam_name} OpenCV  viewer  {err:.4f} px')

def bottom_center(x: float, y: float, z: float, length: float, yaw: float) -> np.ndarray:
    """"""
    return np.array([x - 0.5 * length * math.cos(yaw), y - 0.5 * length * math.sin(yaw), z], dtype=np.float64)

def box_corners(x: float, y: float, z: float, width: float, length: float, height: float, yaw: float) -> np.ndarray:
    """ Box3DViewer.calcBoxpoints  (8, 3)"""
    ex = np.array([math.cos(yaw), math.sin(yaw), 0.0], dtype=np.float64)
    ey = np.array([-math.sin(yaw), math.cos(yaw), 0.0], dtype=np.float64)
    front = np.array([x, y, z], dtype=np.float64)
    bottom = np.stack([front + ey * (0.5 * width), front - ex * length + ey * (0.5 * width), front - ex * length - ey * (0.5 * width), front - ey * (0.5 * width)])
    top = bottom + np.array([0.0, 0.0, height], dtype=np.float64)
    return np.vstack([bottom, top])

def _depths(T_world_to_cam: np.ndarray, points_xyz: np.ndarray) -> np.ndarray:
    cam = (T_world_to_cam[:3, :3] @ points_xyz.T + T_world_to_cam[:3, 3:4]).T
    return cam[:, 2]

def project_world_to_image(calib: CameraCalib, world_xyz: np.ndarray) -> tuple[float, float] | None:
    if float(_depths(calib.T_world_to_cam, world_xyz.reshape(1, 3))[0]) < MIN_DEPTH:
        return None
    projected, _ = cv2.projectPoints(world_xyz.reshape(1, 1, 3).astype(np.float64), calib.rvec, calib.tvec, calib.K, calib.dist)
    u, v = (float(projected[0, 0, 0]), float(projected[0, 0, 1]))
    width, height = calib.frame_wh
    if 0.0 <= u < width and 0.0 <= v < height:
        return (u, v)
    return None

def pixel_bbox_from_box(calib: CameraCalib, x: float, y: float, z: float, width: float, length: float, height: float, yaw: float) -> tuple[float, float, float, float] | None:
    corners = box_corners(x, y, z, width, length, height, yaw)
    visible = _depths(calib.T_world_to_cam, corners) > MIN_DEPTH
    if not np.any(visible):
        return None
    projected, _ = cv2.projectPoints(corners[visible].reshape(-1, 1, 3), calib.rvec, calib.tvec, calib.K, calib.dist)
    pixels = projected.reshape(-1, 2)
    frame_w, frame_h = calib.frame_wh
    x1 = max(0.0, float(pixels[:, 0].min()))
    y1 = max(0.0, float(pixels[:, 1].min()))
    x2 = min(float(frame_w), float(pixels[:, 0].max()))
    y2 = min(float(frame_h), float(pixels[:, 1].max()))
    if x2 <= x1 or y2 <= y1:
        return None
    return (x1, y1, x2 - x1, y2 - y1)

def localize_homographies(homographies: dict[str, np.ndarray], sample_world_xy: list[tuple[float, float]]) -> tuple[dict[str, np.ndarray], np.ndarray, float]:
    if sample_world_xy:
        origin = np.median(np.asarray(sample_world_xy, dtype=np.float64), axis=0)
    else:
        origin = np.zeros(2, dtype=np.float64)
    translate = np.array([[1.0, 0.0, -origin[0]], [0.0, 1.0, -origin[1]], [0.0, 0.0, 1.0]], dtype=np.float64)
    scale_m = np.array([[DEFAULT_SCALE, 0.0, 0.0], [0.0, DEFAULT_SCALE, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    local = {name: scale_m @ translate @ homography for name, homography in homographies.items()}
    return (local, origin, DEFAULT_SCALE)

def join_annotation_segments(drafts: list[ObservationDraft], *, id_stride: int=100000) -> int:
    """Join the same vehicle across Sequence1a–1d file cuts.

    Each label file restarts object ids. A successor is the same vehicle when
    it is the unique nearest bottom center on the same camera, the gap is the
    short file boundary, and the separation is at most 2 m.
    """
    tracks: dict[tuple[str, int], list[float]] = {}
    for draft in drafts:
        key = (draft.camera_name, draft.global_id)
        slot = tracks.get(key)
        if slot is None:
            tracks[key] = [draft.timestamp_sec, draft.timestamp_sec, draft.outside_reference_x, draft.outside_reference_y, draft.outside_reference_x, draft.outside_reference_y]
            continue
        if draft.timestamp_sec < slot[0]:
            slot[0] = draft.timestamp_sec
            slot[4] = draft.outside_reference_x
            slot[5] = draft.outside_reference_y
        if draft.timestamp_sec >= slot[1]:
            slot[1] = draft.timestamp_sec
            slot[2] = draft.outside_reference_x
            slot[3] = draft.outside_reference_y
    by_part: dict[tuple[str, int], list[tuple[int, list[float]]]] = defaultdict(list)
    for (camera, gid), slot in tracks.items():
        by_part[camera, gid // id_stride].append((gid, slot))
    parent = {gid: gid for _cam, gid in tracks}

    def find(gid: int) -> int:
        while parent[gid] != gid:
            parent[gid] = parent[parent[gid]]
            gid = parent[gid]
        return gid
    links = 0
    cameras = sorted({cam for cam, _gid in tracks})
    parts = sorted({gid // id_stride for _cam, gid in tracks})
    for camera in cameras:
        for part in parts[:-1]:
            ends = by_part.get((camera, part), [])
            starts = by_part.get((camera, part + 1), [])
            if not ends or not starts:
                continue
            end_cut = max((slot[1] for _gid, slot in ends))
            start_cut = min((slot[0] for _gid, slot in starts))
            end_set = [(gid, slot) for gid, slot in ends if end_cut - slot[1] <= 0.4]
            start_set = [(gid, slot) for gid, slot in starts if slot[0] - start_cut <= 0.4]
            used: set[int] = set()
            for gid, slot in end_set:
                ranked = []
                for gid2, slot2 in start_set:
                    if gid2 in used:
                        continue
                    gap = slot2[0] - slot[1]
                    if gap < 0.0 or gap > 0.5:
                        continue
                    dist = math.hypot(slot[2] - slot2[4], slot[3] - slot2[5])
                    ranked.append((dist, gid2))
                ranked.sort()
                if not ranked or ranked[0][0] > 2.0:
                    continue
                if len(ranked) > 1 and ranked[1][0] - ranked[0][0] < 0.5 and (ranked[1][0] <= 2.0):
                    continue
                parent[find(ranked[0][1])] = find(gid)
                used.add(ranked[0][1])
                links += 1
    if links:
        for draft in drafts:
            draft.global_id = find(draft.global_id)
    return links

def read_recording(data_root: Path, *, z_ground: float, anchor_shape_eta: float, max_bbox_clip_px: int, max_bbox_clip_ratio: float, max_sync_us: float) -> dict[str, Any]:
    """Concatenate Sequence1a–1d into one recording and one world origin."""
    sequences = list_sequences(data_root)
    clocks = {name: load_camera_times(data_root / name) for name in sequences}
    epoch_us = min((float(times[0]) for clock in clocks.values() for times in clock.values()))
    calibs = load_calibrations(data_root, data_root / sequences[0], z_ground=z_ground)
    drafts: list[ObservationDraft] = []
    stats: Counter = Counter()
    frame_base = {cam_name: 0 for cam_name, _folder, _key in CAMERAS}
    for part, sequence_name in enumerate(sequences):
        labels = load_labels(data_root / sequence_name)
        camera_times = clocks[sequence_name]
        id_offset = part * 100000
        for label in labels:
            for row in label.features:
                stats['label_rows'] += 1
                class_id = int(row[9])
                mapped = KO_PER_TO_YOLO.get(class_id)
                if mapped is None:
                    stats['skip_not_vehicle'] += 1
                    if class_id == 0:
                        stats['skip_pedestrian'] += 1
                    elif class_id == 1:
                        stats['skip_bicycle'] += 1
                    else:
                        stats['skip_unknown_class'] += 1
                    continue
                if float(row[7]) != FRONT_BOTTOM_REFERENCE_POINT:
                    stats['skip_reference_point'] += 1
                    continue
                x, y, z = (float(row[0]), float(row[1]), float(row[2]))
                width, length, height = (float(row[3]), float(row[4]), float(row[5]))
                yaw = float(row[6])
                global_id = int(row[8]) + id_offset
                if length <= 0.05 or width <= 0.05 or height <= 0.05:
                    stats['skip_degenerate_box'] += 1
                    continue
                center = bottom_center(x, y, z, length, yaw)
                for cam_name, calib in calibs.items():
                    frame_i = match_frame_index(camera_times[cam_name], label.time_us, max_sync_us)
                    if frame_i is None:
                        stats['skip_sync'] += 1
                        continue
                    ref_img = project_world_to_image(calib, center)
                    if ref_img is None:
                        stats['skip_not_visible'] += 1
                        continue
                    bbox = pixel_bbox_from_box(calib, x, y, z, width, length, height, yaw)
                    if bbox is None:
                        stats['skip_no_bbox'] += 1
                        continue
                    bx, by, bw, bh = bbox
                    xyxy = np.array([bx, by, bx + bw, by + bh], dtype=np.float64)
                    if is_bbox_clipped(xyxy, calib.frame_wh, max_bbox_clip_px, max_bbox_clip_ratio):
                        stats['skip_clipped'] += 1
                        continue
                    yolo_id, class_name = mapped
                    drafts.append(ObservationDraft(global_id=global_id, camera_name=cam_name, frame_index=frame_base[cam_name] + frame_i + 1, timestamp_sec=(label.time_us - epoch_us) * 1e-06, image_x=0.0, image_y=0.0, world_x=0.0, world_y=0.0, outside_reference_x=float(center[0]), outside_reference_y=float(center[1]), outside_reference_image_x=float(ref_img[0]), outside_reference_image_y=float(ref_img[1]), bbox_x=bx, bbox_y=by, bbox_w=bw, bbox_h=bh, confidence=1.0, class_id=yolo_id, class_name=class_name))
                    stats['obs'] += 1
        for cam_name in frame_base:
            frame_base[cam_name] += int(camera_times[cam_name].shape[0])
    linked = join_annotation_segments(drafts)
    stats['boundary_links'] = linked
    print(f'Joined {linked} annotation segments at file boundaries', flush=True)
    if not drafts:
        raise RuntimeError(f' stats={dict(stats)}')
    sample_world = [(draft.outside_reference_x, draft.outside_reference_y) for draft in drafts]
    h_base = {name: calib.homography for name, calib in calibs.items()}
    h_local, origin, scale = localize_homographies(h_base, sample_world)
    for draft in drafts:
        draft.outside_reference_x -= float(origin[0])
        draft.outside_reference_y -= float(origin[1])
    for draft in drafts:
        calib = calibs[draft.camera_name]
        xyxy = np.array([draft.bbox_x, draft.bbox_y, draft.bbox_x + draft.bbox_w, draft.bbox_y + draft.bbox_h], dtype=np.float64)
        ax, ay = hsg_anchor(xyxy, homography=h_local[draft.camera_name], frame_wh=calib.frame_wh, scale=scale, s0_m=DEFAULT_S0_M, shape_eta=anchor_shape_eta)
        draft.image_x, draft.image_y = (ax, ay)
        world = image_point_to_world(h_local[draft.camera_name], (ax, ay), scale)
        draft.world_x, draft.world_y = (float(world[0]), float(world[1]))
    return {'drafts': drafts, 'calibrations': calibs, 'homographies': h_local, 'scale': scale, 'metadata': {'origin_world': origin.tolist(), 'z_ground': float(z_ground), 'scale': float(scale), 'epoch_us': epoch_us, 'sequences': sequences}}
