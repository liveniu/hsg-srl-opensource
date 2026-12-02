"""Rerun the common association backend and score full-input 10 Hz trajectories."""
from __future__ import annotations
from collections import defaultdict
from pathlib import Path
import time
import numpy as np
from protocol import SITES, edges_for
from dataio import connect_ro, time_maps
from method.association import MatchConfig, TrackSample, TrajectoryFusion
from evaluation.metrics import hota_trackeval


def match_config(config, *, kind=None):
    values = {k: v for k, v in config["association"].items() if k in MatchConfig.__dataclass_fields__}
    if kind is not None:
        values.update(config["pseudo_identity"][kind])
    return MatchConfig(**values)


def association_pass(obs, coordinates, edges, config, *, boundaries=None, pseudo=False, profile=False):
    """One forward pass; split boundaries flush batches before roots are copied.

    Coordinates for all retained observations enter association. Only scoring
    reads the test split. No GT or frozen GT assignment enters this function.
    """
    fusion = TrajectoryFusion(edges, match_config(config, kind=SITES[obs.site]["kind"] if pseudo else None),
                              max_history=config["pseudo_identity"]["max_history"] if pseudo else config["association"]["max_history"])
    order = np.lexsort((obs.cameras, obs.frames, obs.times))
    snapshots, timings = [], []
    segments = [order]
    if boundaries is not None:
        train_end, test_start = boundaries
        segments = [order[obs.times[order] <= train_end], order[(obs.times[order] > train_end) & (obs.times[order] < test_start)]]
    gap = config["association"]["sync_gap_sec"]
    for segment in segments:
        start = 0
        batch_index = 0
        while start < len(segment):
            stop = start + 1
            anchor = obs.times[segment[start]]
            while stop < len(segment) and obs.times[segment[stop]] - anchor <= gap:
                stop += 1
            batch = segment[start:stop]
            begun = time.perf_counter() if profile else 0
            for i in batch:
                fusion.add_sample(str(obs.cameras[i]), int(obs.tracks[i]),
                                  TrackSample(float(obs.times[i]), tuple(coordinates[i])))
            comparisons, events = 0, []
            if pseudo or batch_index % config["association"]["merge_every_batches"] == 0:
                comparisons, events = fusion.merge_active(float(obs.times[batch].max()))
            if profile:
                timings.append({"elapsed_ms": (time.perf_counter() - begun) * 1000, "observations": len(batch),
                                "comparisons": comparisons, "merges": len(events)})
            start = stop
            batch_index += 1
        snapshots.append({key: int(fusion.uf.find(t.global_id)) for key, t in fusion.local_tracks.items()})
    return snapshots, timings


def prediction_bins(obs, coordinates, identities, folder, config):
    tm = time_maps(folder)
    mask = obs.split_mask(folder)
    accum = defaultdict(list)
    minimum = float("inf")
    hz = config["evaluation"]["bins_hz"]
    for i in np.flatnonzero(mask):
        camera, tid = str(obs.cameras[i]), int(obs.tracks[i])
        a, b = tm.get(camera, (0.0, 0.0))
        label_time = float(obs.times[i] + a + b * obs.times[i])
        minimum = min(minimum, label_time)
        accum[(int(round(label_time * hz)), identities[(camera, tid)])].append(coordinates[i])
    bins = defaultdict(dict)
    for (stamp, identity), points in accum.items():
        xy = np.asarray(points).mean(0)
        bins[stamp][identity] = (float(xy[0]), float(xy[1]))
    return bins, 0.0 if minimum == float("inf") else minimum


def ground_truth_bins(site, folder, minimum, config):
    cameras = set(SITES[site]["cameras"])
    with connect_ro(Path(folder) / "origin.db") as conn:
        sql = """SELECT global_id,timestamp_sec,outside_reference_x,outside_reference_y
                 FROM trajectory_observations WHERE scene_id=? AND batch_id=?
                 AND class_name IN ('car','bus','truck','van') AND outside_reference_x IS NOT NULL
                 AND camera_name IN (""" + ",".join("?" * len(cameras)) + ")"
        rows = conn.execute(sql, [site, config["detector"]["gt_batch"], *sorted(cameras)]).fetchall()
        if not rows:
            rows = conn.execute("""SELECT global_id,timestamp_sec,outside_reference_x,outside_reference_y
                FROM trajectory_observations WHERE scene_id=? AND batch_id=? AND outside_reference_x IS NOT NULL
                AND camera_name IN (""" + ",".join("?" * len(cameras)) + ")", [site, config["detector"]["gt_batch"], *sorted(cameras)]).fetchall()
    out = defaultdict(dict)
    limit = SITES[site]["max_t"]
    for gid, stamp, x, y in rows:
        if stamp >= minimum and (limit is None or stamp <= limit):
            out[int(round(stamp * config["evaluation"]["bins_hz"]))][gid] = (x, y)
    return out


def evaluate_tracking(obs, coordinates, folder, config, *, save_bins=None):
    maps, _ = association_pass(obs, coordinates, edges_for(obs.site), config)
    pred, minimum = prediction_bins(obs, coordinates, maps[-1], folder, config)
    gt = ground_truth_bins(obs.site, folder, minimum, config)
    rows = hota_trackeval(gt, pred)
    if save_bins is not None:
        path = Path(save_bins)
        path.parent.mkdir(parents=True, exist_ok=True)
        def packed(bins):
            return np.asarray([(t, gid, *xy) for t in sorted(bins) for gid, xy in sorted(bins[t].items())], dtype=np.float64).reshape(-1, 4)
        np.savez_compressed(path, gt=packed(gt), pred=packed(pred))
    return {"thresholds": rows, "bev_hota": float(np.mean([r["hota"] for r in rows])),
            "camera_pair_gate": True}
