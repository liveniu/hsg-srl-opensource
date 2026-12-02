"""HSG geometry, seven input features, and static calibrated overlap polygons.

Scalar projection retains the float32 OpenCV convention of the frozen experiment.
The vectorized camera-frame path below is the separately profiled Orin implementation.
"""
from __future__ import annotations
from dataclasses import dataclass
import math
import cv2 as cv
import cv2
import numpy as np

DEFAULT_ANCHOR_ASPECT_RATIO_MIN = 0.5
DEFAULT_ANCHOR_ASPECT_RATIO_MAX = 3.0
DEFAULT_ANCHOR_SHAPE_ETA = 0.75
POLYGON_TOL_M = -1e-6
GRID_N = 25
MAX_WORLD_M = 250.0

def image_point_to_world(homography: np.ndarray, image_xy: tuple[float, float], scale: float) -> tuple[float, float]:
    pt = np.asarray([[[image_xy[0], image_xy[1]]]], dtype=np.float32)
    bev = cv.perspectiveTransform(pt, homography.astype(np.float64)).reshape(2)
    return (float(bev[0] / scale), float(bev[1] / scale))


@dataclass(frozen=True)
class ProjectionSensitivity:
    """Projection sensitivity. alpha is in [0, 1] and kappa is 1 - alpha."""
    alpha: float
    kappa: float
    sensitivity_m: float
    valid_ground_side: bool
    valid_projection: bool


def homography_metric_jacobian(homography: np.ndarray, u: float, v: float, scale_px_per_meter: float) -> np.ndarray:
    """2x2 Jacobian from image pixels to ground meters. Nonfinite points return a nonfinite matrix."""
    H = homography.astype(np.float64)
    nx = H[0, 0] * u + H[0, 1] * v + H[0, 2]
    ny = H[1, 0] * u + H[1, 1] * v + H[1, 2]
    nw = H[2, 0] * u + H[2, 1] * v + H[2, 2]
    if abs(nw) < 1e-09:
        return np.full((2, 2), np.inf, dtype=np.float64)
    inv_nw2 = 1.0 / (nw * nw)
    dXdu = (H[0, 0] * nw - nx * H[2, 0]) * inv_nw2
    dXdv = (H[0, 1] * nw - nx * H[2, 1]) * inv_nw2
    dYdu = (H[1, 0] * nw - ny * H[2, 0]) * inv_nw2
    dYdv = (H[1, 1] * nw - ny * H[2, 1]) * inv_nw2
    scale = max(float(scale_px_per_meter), 1e-09)
    return np.array([[dXdu, dXdv], [dYdu, dYdv]], dtype=np.float64) / scale


def _on_ground_side(homography: np.ndarray, cx: float, cy: float, frame_wh: tuple[int, int]) -> bool:
    """Check the ground half-plane using the full image's bottom-center probe."""
    h20, h21, h22 = (float(homography[2, 0]), float(homography[2, 1]), float(homography[2, 2]))
    norm = math.hypot(h20, h21)
    if norm < 1e-09:
        return True
    signed = (h20 * cx + h21 * cy + h22) / norm
    fw, fh = frame_wh
    ground_probe_x = max(float(fw), 1.0) * 0.5
    ground_probe_y = max(float(fh) - 1.0, 0.0)
    ground_probe = (h20 * ground_probe_x + h21 * ground_probe_y + h22) / norm
    ground_sign = 1.0 if ground_probe >= 0.0 else -1.0
    oriented = ground_sign * signed
    return oriented > 0.0


def metric_sensitivity_from_homography(homography: np.ndarray, cx: float, cy: float, scale_px_per_meter: float, frame_wh: tuple[int, int], *, s0_m: float) -> ProjectionSensitivity:
    """Normalized projection sensitivity alpha = s / (s + s0) and kappa = 1 - alpha."""
    fw, fh = frame_wh
    valid_ground_side = _on_ground_side(homography, cx, cy, frame_wh)
    J = homography_metric_jacobian(homography, cx, cy, scale_px_per_meter)
    valid_projection = bool(np.all(np.isfinite(J)))
    if not valid_projection or not valid_ground_side:
        return ProjectionSensitivity(alpha=1.0, kappa=0.0, sensitivity_m=float('inf'), valid_ground_side=valid_ground_side, valid_projection=valid_projection)
    J_norm = J @ np.diag([float(fw), float(fh)])
    sensitivity = float(np.linalg.norm(J_norm, ord='fro'))
    s0 = max(float(s0_m), 1e-06)
    alpha = sensitivity / (sensitivity + s0)
    kappa = s0 / (sensitivity + s0)
    return ProjectionSensitivity(alpha=float(alpha), kappa=float(kappa), sensitivity_m=sensitivity, valid_ground_side=True, valid_projection=True)


def _clamp_anchor_aspect_ratio(rho: float) -> float:
    """Clamp ``rho=h/w`` before it is used as a shape prior."""
    return float(np.clip(float(rho), DEFAULT_ANCHOR_ASPECT_RATIO_MIN, DEFAULT_ANCHOR_ASPECT_RATIO_MAX))


def inverse_box_aspect_ratio(xyxy: np.ndarray) -> float:
    """Return 1/rho with rho=clip(h/w,0.5,3), as used by the residual input."""
    x1, y1, x2, y2 = [float(v) for v in xyxy]
    w = max(x2 - x1, 1e-06)
    h = max(y2 - y1, 1e-06)
    rho = _clamp_anchor_aspect_ratio(h / w)
    return float(1.0 / max(rho, 1e-06))


def shape_prior(xyxy: np.ndarray) -> float:
    """Shape prior phi(rho) from the clipped height-to-width ratio."""
    x1, y1, x2, y2 = [float(v) for v in xyxy]
    w = max(x2 - x1, 1e-06)
    h = max(y2 - y1, 1e-06)
    rho = _clamp_anchor_aspect_ratio(h / w)
    rho_squared = rho ** 2
    return float(rho_squared / (rho_squared + 1.0))


def hsg_anchor_coefficient(xyxy: np.ndarray, risk: ProjectionSensitivity, *, shape_eta: float=DEFAULT_ANCHOR_SHAPE_ETA) -> tuple[float, float]:
    """Published HSG blend beta = alpha + eta * gate * (phi(rho) - alpha), and its gate value."""
    if not 0.0 <= float(shape_eta) <= 1.0:
        raise ValueError('shape_eta [0, 1]')
    risk_alpha = risk.alpha
    gate = 4.0 * risk_alpha * (1.0 - risk_alpha)
    shape_alpha = shape_prior(xyxy)
    return (float(risk_alpha + float(shape_eta) * gate * (shape_alpha - risk_alpha)), gate)


def local_box_extent_meters(xyxy: np.ndarray, homography: np.ndarray, scale_px_per_meter: float, *, anchor_xy: tuple[float, float]) -> tuple[float, float]:
    """Box width and height in meters from the metric Jacobian at the HSG anchor."""
    x1, y1, x2, y2 = [float(v) for v in xyxy]
    w_px = max(x2 - x1, 1e-06)
    h_px = max(y2 - y1, 1e-06)
    eu, ev = (float(anchor_xy[0]), float(anchor_xy[1]))
    J = homography_metric_jacobian(homography, eu, ev, scale_px_per_meter)
    if not np.all(np.isfinite(J)):
        meters_per_px_u = meters_per_px_v = float('inf')
    else:
        meters_per_px_u = float(np.hypot(J[0, 0], J[1, 0]))
        meters_per_px_v = float(np.hypot(J[0, 1], J[1, 1]))
    w_m = w_px * meters_per_px_u
    h_m = h_px * meters_per_px_v
    return (float(w_m), float(h_m))


def is_bbox_clipped(xyxy: np.ndarray, frame_wh: tuple[int, int], margin_px: int=3, margin_ratio: float=0.01) -> bool:
    """True when the box touches the frame border within the clip margin."""
    x1, y1, x2, y2 = [float(v) for v in xyxy]
    w, h = frame_wh
    mx = max(float(margin_px), float(w) * margin_ratio)
    my = max(float(margin_px), float(h) * margin_ratio)
    return y1 <= my or x1 <= mx or x2 >= w - mx or (y2 >= h - my)


def adapt_homography_to_resolution(H: np.ndarray, calib_wh: tuple[int, int], infer_wh: tuple[int, int]) -> np.ndarray:
    """Map a homography from the calibration image size to the inference image size."""
    if calib_wh == infer_wh:
        return H.copy()
    sx = infer_wh[0] / calib_wh[0]
    sy = infer_wh[1] / calib_wh[1]
    S_inv = np.array([[1.0 / sx, 0.0, 0.0], [0.0, 1.0 / sy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return H.astype(np.float64) @ S_inv


def xywh_to_xyxy(bbox_xywh: tuple[float, float, float, float]) -> np.ndarray:
    x, y, w, h = bbox_xywh
    return np.array([x, y, x + w, y + h], dtype=np.float64)


def build_feature_vector(xyxy: np.ndarray, homography: np.ndarray, frame_wh: tuple[int, int], *, scale: float, risk: ProjectionSensitivity, anchor_xy: tuple[float, float], feature_l0_m: float=10.0) -> np.ndarray:
    """Seven-dimensional feature: normalized center, metric size, clipped aspect, sensitivity, and gate."""
    fw, fh = frame_wh
    x1, y1, x2, y2 = [float(v) for v in xyxy]
    cx = (x1 + x2) * 0.5
    cy = (y1 + y2) * 0.5
    w_m, h_m = local_box_extent_meters(xyxy, homography, scale, anchor_xy=anchor_xy)
    l0 = max(float(feature_l0_m), 1e-06)
    gate = 4.0 * risk.alpha * (1.0 - risk.alpha)
    inverse_aspect = inverse_box_aspect_ratio(xyxy)
    feat = np.array([cx / fw, cy / fh, w_m / l0, h_m / l0, inverse_aspect, risk.alpha, gate], dtype=np.float32)
    return feat


def _project_pts(H: np.ndarray, uv: np.ndarray, scale: float) -> np.ndarray:
    n = len(uv)
    pts = np.concatenate([uv, np.ones((n, 1))], axis=1)
    p = pts @ H.T
    w = p[:, 2]
    ok = np.abs(w) > 1e-08
    xy = np.full((n, 2), np.nan, dtype=np.float64)
    xy[ok] = p[ok, :2] / w[ok, None]
    xy /= float(scale)
    finite = np.isfinite(xy).all(axis=1)
    near = np.linalg.norm(xy, axis=1) < MAX_WORLD_M
    xy[~(ok & finite & near)] = np.nan
    return xy


def valid_fov_hull(H: np.ndarray, scale: float, wh: tuple[int, int], n: int=GRID_N) -> tuple[np.ndarray | None, int]:
    w, h = wh
    xs = np.linspace(0.0, w - 1.0, n)
    ys = np.linspace(0.0, h - 1.0, n)
    grid = np.stack(np.meshgrid(xs, ys), axis=-1).reshape(-1, 2)
    bottom = np.stack([np.linspace(0.0, w - 1.0, 2 * n), np.full(2 * n, h - 1.0)], axis=1)
    xy = _project_pts(H, np.vstack([grid, bottom]), scale)
    good = xy[np.isfinite(xy).all(axis=1)]
    if len(good) < 3:
        return (None, int(len(good)))
    hull = cv.convexHull(good.astype(np.float32)).reshape(-1, 2)
    return (hull, int(len(good)))


def polygons_from_hulls(hulls: dict[str, np.ndarray | None], edges: list[tuple[str, str]]) -> dict[str, list[np.ndarray]]:
    """Intersect frozen-edge footprints. Empty when a hull is missing."""
    polygons = {camera: [] for camera in hulls}
    for left, right in edges:
        hull_left = hulls.get(left)
        hull_right = hulls.get(right)
        if hull_left is None or hull_right is None:
            continue
        if len(hull_left) < 3 or len(hull_right) < 3:
            continue
        _area, poly = cv2.intersectConvexConvex(np.asarray(hull_left, dtype=np.float32), np.asarray(hull_right, dtype=np.float32))
        if poly is None or len(poly) < 3:
            continue
        shape = np.asarray(poly, dtype=np.float64).reshape(-1, 2)
        polygons.setdefault(left, []).append(shape)
        polygons.setdefault(right, []).append(shape)
    return polygons


def signed_depth(points: np.ndarray, polygons: list[np.ndarray]) -> np.ndarray:
    """Maximum signed distance in meters. Empty polygon list is outside."""
    depth = np.full(len(points), -np.inf, dtype=np.float64)
    if len(points) == 0 or not polygons:
        return depth
    for polygon in polygons:
        contour = np.asarray(polygon, dtype=np.float32).reshape(-1, 1, 2)
        for index, point in enumerate(points):
            distance = cv2.pointPolygonTest(contour, (float(point[0]), float(point[1])), True)
            if distance > depth[index]:
                depth[index] = distance
    return depth


def inside_mask(points: np.ndarray, polygons: list[np.ndarray]) -> np.ndarray:
    if len(points) == 0:
        return np.zeros(0, dtype=bool)
    return signed_depth(points, polygons) >= POLYGON_TOL_M


def hsg_box(xyxy, homography, scale, frame_wh, *, s0_m=60.0, eta=0.75, feature_scale_m=10.0):
    """One box: image anchor, metric position, float32 features, sensitivity.

    This is the scalar convention used to freeze training inputs and evaluate
    checkpoints. No image features, camera ID, or GT enter the feature vector.
    """
    x1, y1, x2, y2 = map(float, xyxy)
    cx, cy = (x1 + x2) * 0.5, (y1 + y2) * 0.5
    risk = metric_sensitivity_from_homography(homography, cx, cy, scale, frame_wh, s0_m=s0_m)
    beta, _ = hsg_anchor_coefficient(xyxy, risk, shape_eta=eta)
    anchor = (cx, cy + beta * (y2 - cy))
    position = image_point_to_world(homography, anchor, scale)
    feature = build_feature_vector(xyxy, homography, frame_wh, scale=scale, risk=risk,
                                   anchor_xy=anchor, feature_l0_m=feature_scale_m)
    return anchor, position, feature, risk


def hsg_anchor(xyxy, *, homography, frame_wh, scale, s0_m=60.0, shape_eta=0.75):
    return hsg_box(xyxy, homography, scale, frame_wh, s0_m=s0_m, eta=shape_eta)[0]


def project_jacobian(metric_h, points):
    """Vectorized metric projection and pixel-coordinate Jacobians."""
    points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    hom = np.column_stack([points, np.ones(len(points))]) @ metric_h.T
    den = hom[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        xy = hom[:, :2] / den[:, None]
        jac = (metric_h[:2, :2][None] - xy[:, :, None] * metric_h[2, :2][None, None]) / den[:, None, None]
    return xy, jac


def project_fixed(box_xywh, homography, scale, beta):
    """beta=0 center, 0.5 interior midpoint, 0.7 STMC, 1 bottom center."""
    box = np.asarray(box_xywh, dtype=np.float64).reshape(-1, 4)
    uv = np.column_stack((box[:, 0] + box[:, 2] / 2,
                          box[:, 1] + (1 + np.asarray(beta)) * box[:, 3] / 2))
    metric = np.diag([1 / scale, 1 / scale, 1.0]) @ homography
    return project_jacobian(metric, uv)[0]


def hsg_frame(box_xywh, metric_h, wh, *, s0_m=60.0, eta=0.75, feature_scale_m=10.0):
    """Vectorized camera-frame path used for the embedded CPU measurements.

    Returns HSG positions, features, and anchor terms for diagnostic controls.
    The scalar path retains the archived projection's float32 rounding; this
    path evaluates the same equations in float64 before feature conversion.
    """
    box = np.asarray(box_xywh, dtype=np.float64).reshape(-1, 4)
    width = np.maximum(box[:, 2], 1e-6)
    height = np.maximum(box[:, 3], 1e-6)
    center = box[:, :2] + box[:, 2:] / 2
    _, jac = project_jacobian(metric_h, center)
    sensitivity = np.linalg.norm(jac * np.asarray(wh)[None, None], axis=(1, 2))
    finite = np.isfinite(jac).all(axis=(1, 2))
    ground = np.ones(len(box), dtype=bool)
    if np.linalg.norm(metric_h[2, :2]) >= 1e-9:
        probe = metric_h[2] @ np.array([wh[0] / 2, wh[1] - 1, 1.0])
        ground = (np.column_stack([center, np.ones(len(center))]) @ metric_h[2]) * (1 if probe >= 0 else -1) > 0
    with np.errstate(invalid="ignore"):
        alpha = sensitivity / (sensitivity + s0_m)
    alpha[~(finite & ground)] = 1.0
    rho = np.clip(height / width, 0.5, 3.0)
    phi = rho ** 2 / (1 + rho ** 2)
    gate = 4 * alpha * (1 - alpha)
    beta = alpha + eta * gate * (phi - alpha)
    anchor = center.copy()
    anchor[:, 1] += beta * height / 2
    xy, anchor_jac = project_jacobian(metric_h, anchor)
    wm = width * np.linalg.norm(anchor_jac[:, :, 0], axis=1)
    hm = height * np.linalg.norm(anchor_jac[:, :, 1], axis=1)
    features = np.column_stack([center[:, 0] / wh[0], center[:, 1] / wh[1],
                                wm / feature_scale_m, hm / feature_scale_m, 1 / rho, alpha, gate]).astype(np.float32)
    return xy, features, {"alpha": alpha, "phi": phi, "beta": beta, "valid": finite & ground,
                           "kappa": np.where(finite & ground, s0_m / (sensitivity + s0_m), 0.0)}
