"""Synthehicle calibration/annotation reader. Downloads and layout: docs/data.md#synthehicle."""
from __future__ import annotations
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any
import cv2
import numpy as np
FRAME_W, FRAME_H = (1920, 1080)
from method.geometry import hsg_anchor, image_point_to_world, is_bbox_clipped, DEFAULT_ANCHOR_SHAPE_ETA
FRAME_RATE = 10.0
DEFAULT_Z_GROUND = 0.0
DEFAULT_SCALE = 4.0
DEFAULT_S0_M = 60.0
SYNTH_CLASS_MAP: dict[int, tuple[int, str]] = {0: (2, 'car'), 1: (7, 'truck'), 2: (2, 'van'), 3: (5, 'bus'), 4: (3, 'motorcycle'), 5: (2, 'vehicle'), 6: (2, 'vehicle'), 7: (2, 'vehicle'), 8: (2, 'vehicle'), 9: (2, 'vehicle')}
DEFAULT_CLASS = (2, 'vehicle')
RGB_EXTENSIONS = ('.jpg', '.jpeg', '.png')


def rgb_source(camera_dir: Path) -> Path:
    """Locate released MP4, numbered RGB images, or recorder AVI output."""
    camera_dir = Path(camera_dir)
    rgb = camera_dir / 'out_rgb'
    if (rgb / 'video.mp4').is_file():
        return rgb / 'video.mp4'
    if rgb.is_dir() and any(p.is_file() and p.stem.isdigit() and p.suffix.lower() in RGB_EXTENSIONS for p in rgb.iterdir()):
        return rgb
    if (camera_dir / 'video.avi').is_file():
        return camera_dir / 'video.avi'
    raise FileNotFoundError(f'Missing RGB input: {rgb}/video.mp4, numbered images in {rgb}, or {camera_dir}/video.avi')

@dataclass
class CameraCalib:
    name: str
    K: np.ndarray
    T_world_to_cam: np.ndarray
    T_cam_to_world: np.ndarray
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

def load_camera_calib(calib_dir: Path, camera_idx: int, *, z_ground: float=DEFAULT_Z_GROUND) -> CameraCalib:
    """Load one Synthehicle camera calibration from its text file."""
    cam_file = calib_dir / 'camera_info' / f'camera_{camera_idx}.txt'
    if not cam_file.is_file():
        raise FileNotFoundError(f': {cam_file}')
    data = json.loads(cam_file.read_text(encoding='utf-8'))
    K = np.array(data['intrinsic_matrix'], dtype=np.float64)
    E = np.array(data['extrinsic_matrix'], dtype=np.float64)
    T_cam_to_world = np.linalg.inv(E)
    name = f'C{camera_idx:02d}'
    h_mat, reproj = fit_ground_homography(T_cam_to_world, K, FRAME_W, FRAME_H, z_ground=z_ground)
    return CameraCalib(name=name, K=K, T_world_to_cam=E, T_cam_to_world=T_cam_to_world, frame_wh=(FRAME_W, FRAME_H), homography=h_mat, reproj_rms=reproj)

def discover_scene_cameras(scene_dir: Path) -> list[str]:
    """Camera names present in one scene, ordered C01, C02, and so on."""
    cams = sorted((p.name for p in scene_dir.iterdir() if p.is_dir() and p.name.startswith('C') and p.name[1:].isdigit()))
    if not cams:
        raise FileNotFoundError(f' Cxx : {scene_dir}')
    return cams

def discover_town_camera_indices(calib_root: Path, town: str) -> list[int]:
    """Camera indices listed under calibration/overlapping for one town."""
    info_dir = calib_root / 'overlapping' / town / 'camera_info'
    if not info_dir.is_dir():
        raise FileNotFoundError(f': {info_dir}')
    indices: list[int] = []
    for p in info_dir.glob('camera_*.txt'):
        try:
            indices.append(int(p.stem.split('_', 1)[1]))
        except (IndexError, ValueError):
            continue
    if not indices:
        raise FileNotFoundError(f' camera_*.txt: {info_dir}')
    return sorted(indices)

def load_all_calibs(calib_root: Path, town: str, *, camera_names: list[str], z_ground: float=DEFAULT_Z_GROUND) -> dict[str, CameraCalib]:
    """Load the annotated scene's requested overlapping cameras."""
    calib_dir = calib_root / 'overlapping' / town
    available = discover_town_camera_indices(calib_root, town)
    wanted = []
    for name in camera_names:
        idx = int(name[1:])
        if idx not in available:
            raise FileNotFoundError(f" {name}  {town}  (available={[f'C{i:02d}' for i in available]})")
        wanted.append(idx)
    indices = sorted(wanted)
    calibs: dict[str, CameraCalib] = {}
    for idx in indices:
        c = load_camera_calib(calib_dir, idx, z_ground=z_ground)
        calibs[c.name] = c
    return calibs

def _carla_ray_cam(K: np.ndarray, u: float, v: float) -> np.ndarray:
    """Unit ray in the CARLA camera frame for one image pixel."""
    fx, fy, cx, cy = (K[0, 0], K[1, 1], K[0, 2], K[1, 2])
    return np.array([1.0, (u - cx) / fx, -(v - cy) / fy], dtype=np.float64)

def fit_ground_homography(T_cam_to_world: np.ndarray, K: np.ndarray, width: int, height: int, *, z_ground: float=DEFAULT_Z_GROUND, grid: int=9) -> tuple[np.ndarray, float]:
    """Fit an image-to-ground homography from the CARLA pinhole model at the road plane."""
    o_world = (T_cam_to_world @ np.array([0.0, 0.0, 0.0, 1.0]))[:3]
    img_pts: list[list[float]] = []
    world_pts: list[list[float]] = []
    for v in np.linspace(0.08 * height, 0.92 * height, grid):
        for u in np.linspace(0.08 * width, 0.92 * width, grid):
            ray_cam = _carla_ray_cam(K, u, v)
            d_world = (T_cam_to_world @ np.append(ray_cam, 0.0))[:3]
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

def bottom_z_from_world_coords(wc: Any) -> float:
    """Road-plane z from the lower corners of a CARLA 3D box."""
    z = np.asarray(wc[2][:8], dtype=np.float64)
    return float(np.mean(np.sort(z)[:4]))

def estimate_road_z_from_out_bbox(scene_dir: Path, camera_names: list[str]) -> tuple[float, dict[str, Any]]:
    """Estimate the road z used by one scene from its out_bbox world coordinates."""
    zs: list[float] = []
    for cam in camera_names:
        bbox_dir = scene_dir / cam / 'out_bbox'
        if not bbox_dir.is_dir():
            continue
        for fp in bbox_dir.glob('*.txt'):
            data = json.loads(fp.read_text(encoding='utf-8'))
            for wc in data.get('world_coords') or []:
                zs.append(bottom_z_from_world_coords(wc))
    if not zs:
        raise ValueError(f'No annotated 3D road-plane points in {scene_dir}')
    arr = np.asarray(zs, dtype=np.float64)
    z = float(np.median(arr))
    return (z, {'source': 'median_3d_bottom_corners', 'n': int(len(arr)), 'median': z, 'p10': float(np.percentile(arr, 10)), 'p90': float(np.percentile(arr, 90))})

def parse_bbox_file(path: Path) -> dict[str, Any]:
    """Parse annotated footprint centers, vehicle identities, and classes."""
    data = json.loads(path.read_text(encoding='utf-8'))
    world_coords: list[tuple[float, float]] = []
    vehicle_ids: list[int] = []
    class_ids: list[int] = []
    n = len(data['vehicle_id'])
    for i in range(n):
        wc = data['world_coords'][i]
        bx = float(np.mean(wc[0][:4]))
        by = float(np.mean(wc[1][:4]))
        world_coords.append((bx, by))
        vehicle_ids.append(int(data['vehicle_id'][i]))
        class_ids.append(int(data['vehicle_class'][i]))
    return {'world_coords': world_coords, 'vehicle_ids': vehicle_ids, 'class_ids': class_ids}

def parse_gt_file(path: Path) -> dict[int, list[dict[str, Any]]]:
    """Parse gt.txt MOT rows into per-frame id, xyxy box, and class."""
    result: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for line in path.read_text(encoding='utf-8').splitlines():
        line = line.strip()
        if not line or line.startswith('#'):
            continue
        cols = line.split(',')
        if len(cols) < 6:
            continue
        frame = int(cols[0])
        obj_id = int(cols[1])
        x = float(cols[2])
        y = float(cols[3])
        w = float(cols[4])
        h = float(cols[5])
        class_id = int(cols[7]) if len(cols) > 7 else 0
        result[frame].append({'id': obj_id, 'bbox_xyxy': [x, y, x + w, y + h], 'class_id': class_id})
    return dict(result)

def project_world_to_image(T_world_to_cam: np.ndarray, K: np.ndarray, world_xyz: np.ndarray, frame_wh: tuple[int, int]) -> tuple[float, float] | None:
    """Project a CARLA world point to pixels. Returns None when it is behind the camera."""
    p_cam = T_world_to_cam @ np.append(world_xyz, 1.0)
    if p_cam[0] <= 0.5:
        return None
    fx, fy, cx, cy = (K[0, 0], K[1, 1], K[0, 2], K[1, 2])
    u = fx * p_cam[1] / p_cam[0] + cx
    v = fy * -p_cam[2] / p_cam[0] + cy
    w, h = frame_wh
    if 0 <= u < w and 0 <= v < h:
        return (float(u), float(v))
    return None

def scene_to_town(scene_name: str) -> str:
    """Town name from a scene directory such as Town01_O_day."""
    return scene_name.split('-')[0]

def read_recording(scene_dir: Path, calib_root: Path, *, anchor_shape_eta: float=DEFAULT_ANCHOR_SHAPE_ETA, max_bbox_clip_px: int=3, max_bbox_clip_ratio: float=0.01) -> dict[str, Any]:
    """Read an annotated overlapping training scene using tight gt.txt boxes and calibration."""
    scene_name = scene_dir.name
    town = scene_to_town(scene_name)
    camera_names = discover_scene_cameras(scene_dir)
    z_ground, z_ground_stats = estimate_road_z_from_out_bbox(scene_dir, camera_names)
    print(f"  z_ground={z_ground:.4f} m  source={z_ground_stats.get('source')} n={z_ground_stats.get('n', 0)}")
    calibs = load_all_calibs(calib_root, town, camera_names=camera_names, z_ground=z_ground)
    camera_names = sorted(calibs.keys())
    drafts: list[ObservationDraft] = []
    stats = Counter()
    ref_cam = next((c for c in camera_names if (scene_dir / c / 'out_bbox').is_dir()), None)
    if ref_cam is None:
        raise FileNotFoundError(f' out_bbox : {scene_dir}')
    bbox_frames = sorted((scene_dir / ref_cam / 'out_bbox').glob('*.txt'))
    if not bbox_frames:
        raise FileNotFoundError(f' out_bbox : {scene_dir / ref_cam}')
    tight_boxes: dict[str, dict[int, dict[int, list[float]]]] = {}
    for cam_name in camera_names:
        gt_path = scene_dir / cam_name / 'gt' / 'gt.txt'
        if not gt_path.is_file():
            raise FileNotFoundError(f'Missing tight annotation boxes: {gt_path}')
        tight_boxes[cam_name] = {frame: {o['id']: o['bbox_xyxy'] for o in objs} for frame, objs in parse_gt_file(gt_path).items()}
    for frame_path in bbox_frames:
        frame_idx = int(frame_path.stem)
        ts = (frame_idx - 1) / FRAME_RATE
        cam_data: dict[str, dict[str, Any]] = {}
        for cam_name in camera_names:
            fp = scene_dir / cam_name / 'out_bbox' / frame_path.name
            if not fp.is_file():
                continue
            parsed = parse_bbox_file(fp)
            cam_data[cam_name] = parsed
        all_vids: set[int] = set()
        for pd in cam_data.values():
            all_vids.update(pd['vehicle_ids'])
        for vid in all_vids:
            per_cam_obs: list[tuple[str, list[float], tuple[float, float], tuple[float, float] | None, int, int]] = []
            for cam_name, pd in cam_data.items():
                if vid not in pd['vehicle_ids']:
                    continue
                i = pd['vehicle_ids'].index(vid)
                wxy = pd['world_coords'][i]
                cls = pd['class_ids'][i]
                tb = tight_boxes[cam_name].get(frame_idx, {}).get(vid)
                if tb is None:
                    stats['skip_no_tight_box'] += 1
                    continue
                bbox_xyxy = tb
                xyxy_arr = np.array(bbox_xyxy, dtype=np.float64)
                if is_bbox_clipped(xyxy_arr, calibs[cam_name].frame_wh, max_bbox_clip_px, max_bbox_clip_ratio):
                    stats['skip_clipped'] += 1
                    continue
                calib = calibs[cam_name]
                bottom_xyz = np.array([wxy[0], wxy[1], z_ground])
                ref_img = project_world_to_image(calib.T_world_to_cam, calib.K, bottom_xyz, calib.frame_wh)
                per_cam_obs.append((cam_name, bbox_xyxy, wxy, ref_img, cls, i))
            if not per_cam_obs:
                continue
            for cam_name, bbox_xyxy, wxy, ref_img, cls, _ in per_cam_obs:
                class_id, class_name = SYNTH_CLASS_MAP.get(cls, DEFAULT_CLASS)
                xyxy_arr = np.array(bbox_xyxy, dtype=np.float64)
                drafts.append(ObservationDraft(global_id=vid, camera_name=cam_name, frame_index=frame_idx, timestamp_sec=ts, image_x=0.0, image_y=0.0, world_x=0.0, world_y=0.0, outside_reference_x=wxy[0], outside_reference_y=wxy[1], outside_reference_image_x=ref_img[0] if ref_img else None, outside_reference_image_y=ref_img[1] if ref_img else None, bbox_x=xyxy_arr[0], bbox_y=xyxy_arr[1], bbox_w=xyxy_arr[2] - xyxy_arr[0], bbox_h=xyxy_arr[3] - xyxy_arr[1], confidence=1.0, class_id=class_id, class_name=class_name))
                stats['obs'] += 1
    if not drafts:
        raise RuntimeError(f': {scene_dir}  stats={dict(stats)}')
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
