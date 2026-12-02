"""Frozen track-to-GT assignment and evaluation-clock numerical kernels.

These functions are evaluation only. Pair mining and training do not import
this module or read annotation identities/positions.
"""
from __future__ import annotations
from collections import defaultdict
from pathlib import Path
from typing import Any
import math
import sqlite3
import numpy as np

class GtTable:
    """GT samples of one camera, interpolatable at arbitrary times."""

    def __init__(self, rows: list[tuple[float, int, float, float, float | None, float | None]]) -> None:
        by_id: dict[int, list[tuple[float, float, float, float, float]]] = defaultdict(list)
        for t, gid, x, y, iu, iv in rows:
            by_id[gid].append((t, x, y, float('nan') if iu is None else float(iu), float('nan') if iv is None else float(iv)))
        self.ids: list[int] = []
        self.t: dict[int, np.ndarray] = {}
        self.x: dict[int, np.ndarray] = {}
        self.y: dict[int, np.ndarray] = {}
        self.iu: dict[int, np.ndarray] = {}
        self.iv: dict[int, np.ndarray] = {}
        for gid, samples in by_id.items():
            samples.sort()
            arr = np.asarray(samples, dtype=float)
            keep = np.concatenate(([True], np.diff(arr[:, 0]) > 1e-09))
            arr = arr[keep]
            if len(arr) < 2:
                continue
            self.ids.append(gid)
            self.t[gid] = arr[:, 0]
            self.x[gid] = arr[:, 1]
            self.y[gid] = arr[:, 2]
            self.iu[gid] = arr[:, 3]
            self.iv[gid] = arr[:, 4]
        self.ids.sort()
        self._span_ids = np.asarray(self.ids, dtype=np.int64)
        self._span_lo = np.asarray([self.t[g][0] for g in self.ids], dtype=float)
        self._span_hi = np.asarray([self.t[g][-1] for g in self.ids], dtype=float)
        self._box = np.asarray([[self.x[g].min(), self.x[g].max(), self.y[g].min(), self.y[g].max()] for g in self.ids], dtype=float) if self.ids else np.empty((0, 4))

    def at(self, gid: int, times: np.ndarray, max_gap: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Interpolate GT id ``gid`` at ``times``; invalid where GT is too far away in time.

        Returns ``(x, y, ok, image_u, image_v)``. Image channels are NaN where the
        source GT row had no pinhole projection (``watch`` falls back to H then).
        """
        tt = self.t[gid]
        idx = np.searchsorted(tt, times)
        prev = np.clip(idx - 1, 0, len(tt) - 1)
        nxt = np.clip(idx, 0, len(tt) - 1)
        gap = np.minimum(np.abs(times - tt[prev]), np.abs(tt[nxt] - times))
        ok = (times >= tt[0] - max_gap) & (times <= tt[-1] + max_gap) & (gap <= max_gap)
        return (np.interp(times, tt, self.x[gid]), np.interp(times, tt, self.y[gid]), ok, np.interp(times, tt, self.iu[gid]), np.interp(times, tt, self.iv[gid]))

    def overlapping(self, lo: float, hi: float, box: tuple[float, float, float, float] | None=None, pad_m: float=0.0) -> list[int]:
        mask = (self._span_hi >= lo) & (self._span_lo <= hi)
        if box is not None and len(self._box):
            x0, x1, y0, y1 = box
            mask &= (self._box[:, 1] >= x0 - pad_m) & (self._box[:, 0] <= x1 + pad_m) & (self._box[:, 3] >= y0 - pad_m) & (self._box[:, 2] <= y1 + pad_m)
        return self._span_ids[mask].tolist()


class TimeMap:
    """Video-to-label clock map: label_time = video_time + dt(video_time).

    The constant part handles a start-time offset; the linear part handles fps
    metadata error (e.g. a nominal 25 fps stream that actually runs at 25.012),
    which accumulates over the session and cannot be absorbed by any constant.
    """

    def __init__(self, dt0: float, a: float=0.0, b: float=0.0) -> None:
        self.dt0 = float(dt0)
        self.a = float(a)
        self.b = float(b)

    @classmethod
    def from_report(cls, record):
        if "time_map" in record:
            return cls(**record["time_map"])
        # Legacy reports contain rounded display values, not lossless clock maps.
        return cls(float(record.get("dt_applied_sec", 0)),
                   float(record.get("drift_const_ms", 0)) / 1000,
                   float(record.get("drift_slope_ms_per_min", 0)) / 60000)

    def offsets(self, times: np.ndarray) -> np.ndarray:
        return self.dt0 + self.a + self.b * np.asarray(times, dtype=float)

    def label_times(self, times: np.ndarray) -> np.ndarray:
        return np.asarray(times, dtype=float) + self.offsets(times)


def _candidate_gt_ids(gt: GtTable, track: dict[str, np.ndarray], tm: TimeMap, pad: float, gate: float) -> list[int]:
    box = (float(track['x'].min()), float(track['x'].max()), float(track['y'].min()), float(track['y'].max()))
    lt = tm.label_times(track['t'])
    return gt.overlapping(float(lt.min()) - pad, float(lt.max()) + pad, box=box, pad_m=gate)


def _track_residuals(track: dict[str, np.ndarray], gt: GtTable, gid: int, tm: TimeMap, max_gap: float) -> np.ndarray:
    times = tm.label_times(track['t'])
    gx, gy, ok, _iu, _iv = gt.at(gid, times, max_gap)
    if not np.any(ok):
        return np.empty(0)
    return np.hypot(track['x'][ok] - gx[ok], track['y'][ok] - gy[ok])


def _fit_time_drift(det: dict[int, dict[str, np.ndarray]], gt: GtTable, assigned: dict[int, tuple[int, float, int]], tm: TimeMap, *, max_gap: float, min_speed: float=2.0, vel_half_step: float=0.2) -> tuple[float, float, int]:
    """Fit residual drift tau(t) = a + b*t from moving vehicles.

    For a clock error tau, the residual satisfies r ~= v_gt * tau + bias, where
    the (anchor) bias is roughly velocity-independent. Projecting r onto v_gt
    and solving a weighted least squares in t therefore isolates the temporal
    part; parked vehicles carry no time information and are excluded.
    """
    ts: list[np.ndarray] = []
    num: list[np.ndarray] = []
    den: list[np.ndarray] = []
    for tid, (gid, _med, _n) in assigned.items():
        track = det[tid]
        times = tm.label_times(track['t'])
        gx, gy, ok, _, _ = gt.at(gid, times, max_gap)
        gx2, gy2, ok2, _, _ = gt.at(gid, times + vel_half_step, max_gap)
        gx1, gy1, ok1, _, _ = gt.at(gid, times - vel_half_step, max_gap)
        vx = (gx2 - gx1) / (2.0 * vel_half_step)
        vy = (gy2 - gy1) / (2.0 * vel_half_step)
        sp2 = vx ** 2 + vy ** 2
        mask = ok & ok1 & ok2 & (sp2 >= min_speed ** 2)
        if not np.any(mask):
            continue
        rx = track['x'] - gx
        ry = track['y'] - gy
        ts.append(track['t'][mask])
        num.append((rx * vx + ry * vy)[mask])
        den.append(sp2[mask])
    if not ts:
        return (0.0, 0.0, 0)
    t = np.concatenate(ts)
    w = np.concatenate(den)
    tau = np.concatenate(num) / w
    if len(t) < 500:
        return (float(np.average(tau, weights=w)), 0.0, len(t))
    W = w.sum()
    Wt = (w * t).sum()
    Wtt = (w * t * t).sum()
    Wy = (w * tau).sum()
    Wty = (w * t * tau).sum()
    d = W * Wtt - Wt * Wt
    if abs(d) < 1e-09:
        return (float(Wy / W), 0.0, len(t))
    a = (Wtt * Wy - Wt * Wty) / d
    b = (W * Wty - Wt * Wy) / d
    return (float(a), float(b), len(t))


def _estimate_dt(det: dict[int, dict[str, np.ndarray]], gt: GtTable, *, dt_min: float, dt_max: float, dt_step: float, max_gap: float, gate: float, min_overlap: int, sample_tracks: int) -> tuple[float, list[dict[str, Any]]]:
    """Pick the offset minimising the median best-match residual over sampled tracks."""
    tracks = [t for t in det.values() if len(t['t']) >= min_overlap]
    tracks.sort(key=lambda t: -len(t['t']))
    tracks = tracks[:sample_tracks]
    grid = np.arange(dt_min, dt_max + 0.5 * dt_step, dt_step)
    curve: list[dict[str, Any]] = []
    for dt in grid:
        tm = TimeMap(float(dt))
        per_track: list[float] = []
        for track in tracks:
            cands = _candidate_gt_ids(gt, track, tm, max_gap, gate)
            best = math.inf
            for gid in cands:
                res = _track_residuals(track, gt, gid, tm, max_gap)
                if len(res) >= min_overlap:
                    best = min(best, float(np.median(res)))
            if best <= gate:
                per_track.append(best)
        med = float(np.median(per_track)) if per_track else math.inf
        curve.append({'dt_sec': round(float(dt), 4), 'matched_tracks': len(per_track), 'median_residual_m': None if math.isinf(med) else round(med, 4)})
    max_matched = max((c['matched_tracks'] for c in curve), default=0)
    if not max_matched:
        return (0.0, curve)
    eligible = [c for c in curve if c['matched_tracks'] >= 0.8 * max_matched and c['median_residual_m'] is not None]
    if not eligible:
        return (0.0, curve)
    return (float(min(eligible, key=lambda c: c['median_residual_m'])['dt_sec']), curve)


def _assign_tracks(det: dict[int, dict[str, np.ndarray]], gt: GtTable, tm: TimeMap, *, max_gap: float, gate: float, min_overlap: int, margin_m: float) -> dict[int, tuple[int, float, int]]:
    """Map detector track -> (gt id, median residual, overlap), many-to-one."""
    assigned: dict[int, tuple[int, float, int]] = {}
    for tid, track in det.items():
        if len(track['t']) < min_overlap:
            continue
        scored: list[tuple[float, int, int]] = []
        for gid in _candidate_gt_ids(gt, track, tm, max_gap, gate):
            res = _track_residuals(track, gt, gid, tm, max_gap)
            if len(res) >= min_overlap:
                scored.append((float(np.median(res)), gid, len(res)))
        if not scored:
            continue
        scored.sort()
        best_med, best_gid, best_n = scored[0]
        if best_med > gate:
            continue
        if len(scored) > 1 and scored[1][0] - best_med < margin_m:
            continue
        assigned[tid] = (best_gid, best_med, best_n)
    return assigned


def load_camera_tracks(site, camera, folder, config):
    from dataio import connect_ro
    with connect_ro(Path(folder) / "origin.db") as conn:
        rows = conn.execute("""SELECT timestamp_sec,global_id,outside_reference_x,outside_reference_y,
            outside_reference_image_x,outside_reference_image_y,class_id FROM trajectory_observations
            WHERE scene_id=? AND batch_id=? AND camera_name=? AND outside_reference_x IS NOT NULL AND outside_reference_y IS NOT NULL""",
            (site, config["detector"]["gt_batch"], camera)).fetchall()
    gt = GtTable([r[:6] for r in rows if r[6] is None or int(r[6]) in (2, 5, 7)])
    with connect_ro(Path(folder) / "geometry.db") as conn:
        rows = conn.execute("""SELECT local_track_id,frame_index,timestamp_sec,world_x,world_y
            FROM trajectory_observations WHERE scene_id=? AND batch_id=? AND camera_name=?
            AND world_x IS NOT NULL AND world_y IS NOT NULL ORDER BY local_track_id,timestamp_sec""",
            (site, config["detector"]["batch"], camera)).fetchall()
    grouped = defaultdict(list)
    for tid, frame, stamp, x, y in rows:
        grouped[int(tid)].append((stamp, frame, x, y))
    det = {}
    for tid, values in grouped.items():
        arr = np.asarray(values, dtype=np.float64)
        det[tid] = {"t": arr[:, 0], "frame": arr[:, 1].astype(int), "x": arr[:, 2], "y": arr[:, 3]}
    return gt, det


def assign_tracks(det, gt, clock, config):
    cfg = config["matching"]
    return _assign_tracks(det, gt, clock, max_gap=cfg["max_gap_s"], gate=cfg["gate_m"],
                          min_overlap=cfg["min_overlap"], margin_m=cfg["margin_m"])


def fit_clock(det, gt, config, *, affine=True):
    cfg = config["matching"]
    offset, curve = _estimate_dt(det, gt, dt_min=cfg["dt_min"], dt_max=cfg["dt_max"], dt_step=cfg["dt_step"],
        max_gap=cfg["max_gap_s"], gate=cfg["dt_gate_m"], min_overlap=cfg["min_overlap"], sample_tracks=cfg["dt_sample_tracks"])
    tm = TimeMap(offset)
    assigned = assign_tracks(det, gt, tm, config)
    if affine:
        for _ in range(2):
            a, b, _ = _fit_time_drift(det, gt, assigned, tm, max_gap=cfg["max_gap_s"])
            tm = TimeMap(offset, tm.a + a, tm.b + b)
            assigned = assign_tracks(det, gt, tm, config)
    return tm, assigned, curve


def retained_matches(det, gt, assigned, clock, config):
    """key -> (GT identity, footprint center), with the fixed per-frame gates."""
    cfg = config["matching"]
    kept = {}
    for tid, (gid, _, _) in assigned.items():
        track = det[tid]
        x, y, valid, _, _ = gt.at(gid, clock.label_times(track["t"]), cfg["max_gap_s"])
        valid &= np.hypot(track["x"] - x, track["y"] - y) <= cfg["sanity_m"]
        for i in np.flatnonzero(valid):
            kept[(int(tid), int(track["frame"][i]))] = (int(gid), float(x[i]), float(y[i]))
    return kept


def attach_ground_truth(site, folder, config):
    """Attach evaluation references only to a newly generated detector DB."""
    from protocol import SITES, write_json
    report = {"cameras": {}}
    with sqlite3.connect(Path(folder) / "geometry.db") as conn:
        for camera in SITES[site]["cameras"]:
            gt, det = load_camera_tracks(site, camera, folder, config)
            clock, assigned, curve = fit_clock(det, gt, config)
            kept = retained_matches(det, gt, assigned, clock, config)
            updates = [(row[1], row[2], site, config["detector"]["batch"], camera, tid, frame) for (tid, frame), row in kept.items()]
            conn.executemany("""UPDATE trajectory_observations SET outside_reference_x=?,outside_reference_y=?
                WHERE scene_id=? AND batch_id=? AND camera_name=? AND local_track_id=? AND frame_index=?""", updates)
            report["cameras"][camera] = {"dt_applied_sec": round(clock.dt0, 4), "drift_const_ms": round(clock.a * 1000, 1),
                "drift_slope_ms_per_min": round(clock.b * 60000, 3), "dt_curve": curve, "dt_mode": "affine",
                "time_map": {"dt0": clock.dt0, "a": clock.a, "b": clock.b},
                "det_tracks": len(det), "det_tracks_assigned": len(assigned), "matched_rows": len(kept),
                "det_rows": sum(len(t["t"]) for t in det.values())}
            print(f"[GT attachment] {site} {camera}: {len(kept)} frames", flush=True)
    conn.close()
    write_json(Path(folder) / "det_gt_match_report.json", report)
