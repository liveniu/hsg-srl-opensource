"""Fixed forward association used by the paper.

Only positive-area camera edges gate candidate views. The per-box residual overlap
mask is applied before calling this backend.
"""
from __future__ import annotations
from collections import defaultdict, deque
from dataclasses import dataclass, field
import math
import numpy as np

@dataclass
class CameraGraph:
    overlap_pairs: set[tuple[str, str]]

    def allows_pair(self, a, b):
        return tuple(sorted((a, b))) in self.overlap_pairs

@dataclass
class TrackSample:
    timestamp_sec: float
    world_xy: tuple[float, float]


@dataclass
class LocalTrack:
    camera_name: str
    local_track_id: int
    global_id: int
    max_history: int
    samples: deque[TrackSample] = field(init=False)
    last_seen_time: float = 0.0

    def __post_init__(self) -> None:
        self.samples = deque(maxlen=self.max_history)

    def add_sample(self, sample: TrackSample) -> None:
        self.samples.append(sample)
        self.last_seen_time = sample.timestamp_sec


@dataclass
class MatchScores:
    score: float
    time_score: float
    distance_score: float
    shape_score: float
    mean_distance_m: float
    time_gap_sec: float


@dataclass
class MergeEvent:
    kept_global_id: int
    merged_global_id: int
    track_a: LocalTrack
    track_b: LocalTrack
    scores: MatchScores
    comparison_count: int


@dataclass
class MatchConfig:
    score_threshold: float = 0.7
    max_time_gap_sec: float = 1.2
    max_distance_m: float = 2.5
    min_samples: int = 5
    sample_count: int = 12
    active_timeout_sec: float = 2.0
    time_sigma: float = 0.6
    distance_sigma: float = 0.75
    shape_sigma: float = 0.35
    time_weight: float = 0.25
    distance_weight: float = 0.45
    shape_weight: float = 0.3
    default_sample_period_sec: float = 0.1
    guard_sync_period_factor: float = 1.5
    guard_position_sigma_floor_m: float = 0.5
    guard_position_sigma_cap_m: float = 0.75
    guard_max_normalized_separation: float = 3.0
    guard_min_conflicting_samples: int = 2


def _track_sample_period_sec(track: LocalTrack, cfg: MatchConfig) -> float:
    times = np.array(sorted({s.timestamp_sec for s in track.samples}), dtype=np.float64)
    if len(times) < 2:
        return cfg.default_sample_period_sec
    diffs = np.diff(times)
    diffs = diffs[diffs > 1e-06]
    if len(diffs) == 0:
        return cfg.default_sample_period_sec
    period = float(np.quantile(diffs, 0.25))
    return min(1.0, max(1.0 / 120.0, period))


def _track_position_sigma_m(track: LocalTrack, cfg: MatchConfig) -> float:
    samples = list(track.samples)[-8:]
    if len(samples) < 3:
        return cfg.guard_position_sigma_floor_m
    times = np.array([s.timestamp_sec for s in samples], dtype=np.float64)
    points = np.array([s.world_xy for s in samples], dtype=np.float64)
    dt = times - float(np.mean(times))
    design = np.column_stack((dt, np.ones_like(dt)))
    fitted = design @ np.linalg.lstsq(design, points, rcond=None)[0]
    residual = float(np.sqrt(np.mean(np.sum((points - fitted) ** 2, axis=1))))
    return min(cfg.guard_position_sigma_cap_m, max(cfg.guard_position_sigma_floor_m, residual))


def _same_camera_tracks_conflict(track_a: LocalTrack, track_b: LocalTrack, cfg: MatchConfig) -> bool:
    """Detect spatially conflicting simultaneous samples from one camera."""
    if track_a.camera_name != track_b.camera_name:
        return False
    samples_a = list(track_a.samples)
    samples_b = list(track_b.samples)
    sync_tolerance = min(0.5, cfg.guard_sync_period_factor * max(_track_sample_period_sec(track_a, cfg), _track_sample_period_sec(track_b, cfg)))
    sigma = math.hypot(_track_position_sigma_m(track_a, cfg), _track_position_sigma_m(track_b, cfg))
    i = 0
    j = 0
    conflicts = 0
    while i < len(samples_a) and j < len(samples_b):
        sa = samples_a[i]
        sb = samples_b[j]
        dt = sa.timestamp_sec - sb.timestamp_sec
        if abs(dt) <= sync_tolerance:
            distance = math.dist(sa.world_xy, sb.world_xy)
            is_conflict = distance / max(sigma, 1e-06) > cfg.guard_max_normalized_separation
            if is_conflict:
                conflicts += 1
                if conflicts >= cfg.guard_min_conflicting_samples:
                    return True
            i += 1
            j += 1
        elif dt < 0:
            i += 1
        else:
            j += 1
    return False


class UnionFind:

    def __init__(self) -> None:
        self.parent: dict[int, int] = {}

    def make(self, item: int) -> None:
        self.parent.setdefault(item, item)

    def find(self, item: int) -> int:
        self.make(item)
        root = item
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[item] != item:
            parent = self.parent[item]
            self.parent[item] = root
            item = parent
        return root

    def union_keep_smallest(self, a: int, b: int) -> tuple[int, int] | None:
        ra = self.find(a)
        rb = self.find(b)
        if ra == rb:
            return None
        kept, merged = (ra, rb) if ra < rb else (rb, ra)
        self.parent[merged] = kept
        return (kept, merged)


def unique_times_and_points(samples: list[TrackSample]) -> tuple[np.ndarray, np.ndarray]:
    """Collapse duplicate timestamps, keeping the later point."""
    times: list[float] = []
    points: list[tuple[float, float]] = []
    last_t: float | None = None
    for sample in sorted(samples, key=lambda s: s.timestamp_sec):
        t = float(sample.timestamp_sec)
        if last_t is not None and abs(t - last_t) < 1e-06:
            points[-1] = sample.world_xy
            continue
        times.append(t)
        points.append(sample.world_xy)
        last_t = t
    return (np.asarray(times, dtype=np.float64), np.asarray(points, dtype=np.float64))


def interpolate_points(samples: list[TrackSample], times: np.ndarray) -> np.ndarray | None:
    source_t, source_p = unique_times_and_points(samples)
    if len(source_t) < 2:
        return None
    xs = np.interp(times, source_t, source_p[:, 0])
    ys = np.interp(times, source_t, source_p[:, 1])
    return np.stack([xs, ys], axis=1)


def resample_by_index(points: np.ndarray, count: int) -> np.ndarray:
    if len(points) == count:
        return points.astype(np.float64)
    if len(points) == 1:
        return np.repeat(points.astype(np.float64), count, axis=0)
    idx = np.linspace(0.0, float(len(points) - 1), count)
    base = np.arange(len(points), dtype=np.float64)
    xs = np.interp(idx, base, points[:, 0])
    ys = np.interp(idx, base, points[:, 1])
    return np.stack([xs, ys], axis=1)


def normalize_shape(points: np.ndarray) -> np.ndarray:
    centered = points - points.mean(axis=0, keepdims=True)
    path_len = float(np.sum(np.linalg.norm(np.diff(points, axis=0), axis=1)))
    scale = max(path_len, float(np.linalg.norm(np.ptp(points, axis=0))), 1e-06)
    return centered / scale


def direction_similarity(points_a: np.ndarray, points_b: np.ndarray) -> float:
    va = points_a[-1] - points_a[0]
    vb = points_b[-1] - points_b[0]
    na = float(np.linalg.norm(va))
    nb = float(np.linalg.norm(vb))
    if na < 1e-06 or nb < 1e-06:
        return 1.0
    cos = float(np.clip(np.dot(va, vb) / (na * nb), -1.0, 1.0))
    return (cos + 1.0) * 0.5


def trajectory_similarity(track_a: LocalTrack, track_b: LocalTrack, cfg: MatchConfig) -> MatchScores | None:
    samples_a = list(track_a.samples)
    samples_b = list(track_b.samples)
    if len(samples_a) < cfg.min_samples or len(samples_b) < cfg.min_samples:
        return None
    last_a = samples_a[-1]
    last_b = samples_b[-1]
    time_gap = abs(last_a.timestamp_sec - last_b.timestamp_sec)
    if time_gap > cfg.max_time_gap_sec:
        return None
    start = max(samples_a[0].timestamp_sec, samples_b[0].timestamp_sec)
    end = min(samples_a[-1].timestamp_sec, samples_b[-1].timestamp_sec)
    use_time_overlap = end > start and end - start >= 0.15
    if use_time_overlap:
        times = np.linspace(start, end, cfg.sample_count)
        points_a = interpolate_points(samples_a, times)
        points_b = interpolate_points(samples_b, times)
        if points_a is None or points_b is None:
            return None
    else:
        pts_a = np.asarray([s.world_xy for s in samples_a[-cfg.sample_count:]], dtype=np.float64)
        pts_b = np.asarray([s.world_xy for s in samples_b[-cfg.sample_count:]], dtype=np.float64)
        points_a = resample_by_index(pts_a, cfg.sample_count)
        points_b = resample_by_index(pts_b, cfg.sample_count)
    distances = np.linalg.norm(points_a - points_b, axis=1)
    mean_distance = float(np.mean(distances))
    latest_distance = math.dist(last_a.world_xy, last_b.world_xy)
    gated_distance = max(mean_distance, latest_distance)
    if gated_distance > cfg.max_distance_m:
        return None
    shape_rms = float(np.sqrt(np.mean(np.sum((normalize_shape(points_a) - normalize_shape(points_b)) ** 2, axis=1))))
    time_score = math.exp(-time_gap / max(cfg.time_sigma, 1e-06))
    distance_score = math.exp(-gated_distance / max(cfg.distance_sigma, 1e-06))
    shape_score = math.exp(-shape_rms / max(cfg.shape_sigma, 1e-06))
    shape_score *= direction_similarity(points_a, points_b)
    total_weight = cfg.time_weight + cfg.distance_weight + cfg.shape_weight
    score = (cfg.time_weight * time_score + cfg.distance_weight * distance_score + cfg.shape_weight * shape_score) / max(total_weight, 1e-06)
    return MatchScores(score=float(score), time_score=float(time_score), distance_score=float(distance_score), shape_score=float(shape_score), mean_distance_m=float(mean_distance), time_gap_sec=float(time_gap))


class TrajectoryFusion:

    def __init__(self, edges, match_cfg=None, max_history=60):
        self.geometry = CameraGraph(set(edges))
        self.match_cfg = match_cfg or MatchConfig()
        self.max_history = max_history
        self.uf = UnionFind()
        self.local_tracks = {}
        self.group_members = {}
        self.next_global_id = 1

    def add_sample(self, camera_name: str, local_track_id: int, sample: TrackSample) -> int:
        key = (camera_name, local_track_id)
        if key not in self.local_tracks:
            global_id = self.next_global_id
            self.next_global_id += 1
            self.uf.make(global_id)
            self.local_tracks[key] = LocalTrack(camera_name=camera_name, local_track_id=local_track_id, global_id=global_id, max_history=self.max_history)
            self.group_members[global_id] = {key}
        track = self.local_tracks[key]
        track.add_sample(sample)
        return self.uf.find(track.global_id)

    def active_tracks(self, now_sec: float) -> list[LocalTrack]:
        timeout = self.match_cfg.active_timeout_sec
        return [t for t in self.local_tracks.values() if t.samples and now_sec - t.last_seen_time <= timeout]

    def merge_active(self, now_sec: float) -> tuple[int, list[MergeEvent]]:
        active_by_camera: dict[str, list[LocalTrack]] = defaultdict(list)
        for track in self.active_tracks(now_sec):
            if len(track.samples) >= self.match_cfg.min_samples:
                active_by_camera[track.camera_name].append(track)
        comparisons = 0
        events: list[MergeEvent] = []
        for camera_a, camera_b in sorted(self.geometry.overlap_pairs):
            tracks_a = active_by_camera.get(camera_a, [])
            tracks_b = active_by_camera.get(camera_b, [])
            for track_a in tracks_a:
                for track_b in tracks_b:
                    if self.uf.find(track_a.global_id) == self.uf.find(track_b.global_id):
                        continue
                    if not self._overlap_gate(track_a, track_b):
                        continue
                    comparisons += 1
                    scores = trajectory_similarity(track_a, track_b, self.match_cfg)
                    if scores is None:
                        continue
                    if scores.score < self.match_cfg.score_threshold:
                        continue
                    if not self._union_allowed(track_a, track_b):
                        continue
                    result = self.uf.union_keep_smallest(track_a.global_id, track_b.global_id)
                    if result is None:
                        continue
                    kept, merged = result
                    self._merge_member_groups(kept, merged)
                    event = MergeEvent(kept_global_id=kept, merged_global_id=merged, track_a=track_a, track_b=track_b, scores=scores, comparison_count=comparisons)
                    events.append(event)
        return (comparisons, events)

    def _merge_member_groups(self, kept: int, merged: int) -> None:
        kept_members = self.group_members.setdefault(kept, set())
        kept_members.update(self.group_members.pop(merged, set()))

    def _union_allowed(self, track_a: LocalTrack, track_b: LocalTrack) -> bool:
        """True when merging these global ids would not join conflicting same-camera tracks."""
        root_a = self.uf.find(track_a.global_id)
        root_b = self.uf.find(track_b.global_id)
        members_a: dict[str, list[LocalTrack]] = defaultdict(list)
        members_b: list[LocalTrack] = []
        for key in self.group_members.get(root_a, ()):
            track = self.local_tracks[key]
            members_a[track.camera_name].append(track)
        for key in self.group_members.get(root_b, ()):
            members_b.append(self.local_tracks[key])
        for tb in members_b:
            for ta in members_a.get(tb.camera_name, ()):
                if _same_camera_tracks_conflict(ta, tb, self.match_cfg):
                    return False
        return True

    def _overlap_gate(self, track_a: LocalTrack, track_b: LocalTrack) -> bool:
        """Require a positive-area camera edge and the latest-position distance gate."""
        cam_a = track_a.camera_name
        cam_b = track_b.camera_name
        if not self.geometry.allows_pair(cam_a, cam_b):
            return False
        latest_dist = math.dist(track_a.samples[-1].world_xy, track_b.samples[-1].world_xy)
        return latest_dist <= self.match_cfg.max_distance_m
