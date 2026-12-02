"""Two causal identity snapshots and immutable cross-view training inputs."""
from __future__ import annotations
from bisect import bisect_left
from collections import defaultdict, deque
from dataclasses import dataclass, replace
import hashlib
from pathlib import Path
import numpy as np
from protocol import CHECKPOINT_ROOT, edges_for, write_json
from dataio import connect_ro, load_observations, load_keys, split_bounds
from method.geometry import hsg_box, xywh_to_xyxy, is_bbox_clipped
from method.residual import eligible_cameras
from evaluation.tracking import association_pass

# Archived CSV timestamps are rounded; newly written manifests use six decimals.
# This is only a validation tolerance, never an extension of a sampling window.
MANIFEST_TIME_ATOL_S = 0.5e-6


def validate_pair_chronology(meta, bounds):
    for name in ("train_latest_sec", "temporal_latest_sec"):
        latest = meta[name]
        if latest is not None and (not np.isfinite(latest) or latest > bounds["train"][1] + MANIFEST_TIME_ATOL_S):
            raise ValueError(f"{meta['site']}: {name}={latest} exceeds the training boundary {bounds['train'][1]} (CSV rounding tolerance {MANIFEST_TIME_ATOL_S} s)")
    latest = meta["val_latest_sec"]
    if latest is not None and (not np.isfinite(latest) or latest >= bounds["test"][0]):
        raise ValueError(f"{meta['site']}: validation pairs reach the test boundary")


@dataclass
class PairObservation:
    camera: str
    track: int
    identity: int
    timestamp: float
    box: np.ndarray
    xy: np.ndarray
    feature: np.ndarray
    kappa: float
    valid: bool


def interpolate(before, after, timestamp, calibration, settings):
    if after.timestamp <= before.timestamp:
        return None
    fraction = max(0.0, min(1.0, (timestamp - before.timestamp) / (after.timestamp - before.timestamp)))
    box = before.box + fraction * (after.box - before.box)
    h, scale, wh = calibration
    _, xy, features, risk = hsg_box(box, h, scale, wh, s0_m=settings["s0_m"], eta=settings["eta"], feature_scale_m=settings["feature_scale_m"])
    return replace(before, timestamp=timestamp, box=box, xy=np.asarray(xy), feature=features,
                   kappa=risk.kappa, valid=risk.valid_ground_side and risk.valid_projection)


def bracket(items, times, stamp, maximum_gap):
    # Preserve the experiment's strict endpoint rule and first bracket on ties.
    if len(items) < 2 or stamp <= times[0] or stamp >= times[-1]:
        return None
    position = bisect_left(times, stamp)
    before, after = items[position - 1], items[position]
    if after.timestamp - before.timestamp > maximum_gap:
        return None
    return before, after


def mine_pairs(observations, edges, calibrations, config):
    groups = defaultdict(list)
    for observation in observations:
        if observation.valid:
            groups[observation.identity].append(observation)
    selected = []
    cfg = config["pairs"]
    for group in groups.values():
        if len({o.camera for o in group}) < 2:
            continue
        for ca, cb in edges:
            aa = sorted((o for o in group if o.camera == ca), key=lambda o: o.timestamp)
            bb = sorted((o for o in group if o.camera == cb), key=lambda o: o.timestamp)
            if not aa or not bb:
                continue
            ta, tb = [o.timestamp for o in aa], [o.timestamp for o in bb]
            for a in aa:
                pos = bisect_left(tb, a.timestamp)
                candidates = []
                if pos < len(bb):
                    candidates.append(pos)
                if pos:
                    candidates.append(bisect_left(tb, tb[pos - 1]))
                nearest = min(candidates, key=lambda i: (abs(a.timestamp - tb[i]), i))
                b = bb[nearest]
                if abs(a.timestamp - b.timestamp) > cfg["time_window_s"]:
                    continue
                stamp = 0.5 * (a.timestamp + b.timestamp)
                ba = bracket(aa, ta, stamp, cfg["bracket_gap_s"])
                bc = bracket(bb, tb, stamp, cfg["bracket_gap_s"])
                if ba is None or bc is None:
                    continue
                ia = interpolate(*ba, stamp, calibrations[ca], config["hsg"])
                ib = interpolate(*bc, stamp, calibrations[cb], config["hsg"])
                if ia is None or ib is None or not ia.valid or not ib.valid:
                    continue
                if np.linalg.norm(ia.xy - ib.xy) > cfg["separation_m"]:
                    continue
                if max(ia.kappa, ib.kappa) < cfg["min_kappa"] or abs(ia.kappa - ib.kappa) < cfg["min_kappa_gap"]:
                    continue
                selected.append((ia, ib))
    return selected


def pack_pairs(pairs, camera_index):
    n = len(pairs)
    out = {k: np.zeros((n, 7), np.float32) for k in ("fa", "fb")}
    out.update({k: np.zeros((n, 2), np.float64) for k in ("xa", "xb")})
    out.update({k: np.zeros(n, np.float32) for k in ("ka", "kb")})
    out.update({k: np.zeros(n, np.int16) for k in ("ca", "cb")})
    out.update({k: np.zeros((n, 4), np.float64) for k in ("boxa", "boxb")})
    out.update({k: np.zeros(n, np.float64) for k in ("ta", "tb")})
    out.update({k: np.zeros(n, np.int64) for k in ("tida", "tidb")})
    for i, pair in enumerate(pairs):
        for side, o in zip(("a", "b"), pair):
            out["f" + side][i], out["x" + side][i] = o.feature, o.xy
            out["k" + side][i], out["c" + side][i] = o.kappa, camera_index[o.camera]
            out["box" + side][i], out["t" + side][i], out["tid" + side][i] = o.box, o.timestamp, o.track
    return out


def restore_pair_order(pack, recipe, split):
    names = ("ca", "cb", "ta", "tb", "tida", "tidb")
    current = defaultdict(deque)
    for i, row in enumerate(zip(*(pack[k] for k in names))):
        current[tuple(row)].append(i)
    order = []
    for row in zip(*(recipe[f"{split}_{k}"] for k in names)):
        candidates = current.get(tuple(row))
        if not candidates:
            raise ValueError(f"{split}: regenerated pairs differ from the released sample-order recipe; use --fresh-order for new detections/configuration")
        order.append(candidates.popleft())
    if len(order) != len(pack["fa"]):
        raise ValueError(f"{split}: regenerated pair count differs from release")
    return {k: v[np.asarray(order, dtype=np.int64)] for k, v in pack.items()}


def temporal_pairs(observations, maximum_gap):
    grouped = defaultdict(list)
    for o in observations:
        if o.valid:
            grouped[(o.camera, o.track)].append(o)
    pairs = []
    for items in grouped.values():
        items.sort(key=lambda o: o.timestamp)
        pairs.extend((a, b) for a, b in zip(items, items[1:]) if b.timestamp - a.timestamp <= maximum_gap)
    return pairs


def freeze_pairs(site, data_root, output, config, *, fresh_order=False):
    folder = Path(data_root) / site
    obs = load_observations(site, data_root, config, include_gt=False)
    bounds = split_bounds(folder)
    edges = edges_for(site)
    maps, _ = association_pass(obs, obs.xy, edges, config,
                               boundaries=(bounds["train"][1], bounds["test"][0]), pseudo=True)
    destination = Path(output) / "prepared" / site
    destination.mkdir(parents=True, exist_ok=True)
    for name, identities in zip(("train", "validation"), maps):
        write_json(destination / f"identities_{name}.json", [[c, t, gid] for (c, t), gid in sorted(identities.items())])
    # The original feature iterator orders only by timestamp. Match that stable
    # tie order here; the association pass has its own explicit sorting above.
    with connect_ro(folder / "geometry.db") as conn:
        cameras = list(obs.calibrations)
        placeholders = ",".join("?" * len(cameras))
        ids = [r[0] for r in conn.execute("SELECT id FROM trajectory_observations WHERE scene_id=? AND batch_id=? AND camera_name IN (" + placeholders + ") ORDER BY timestamp_sec",
                                          [site, config["detector"]["batch"], *cameras])]
    indices = {int(oid): i for i, oid in enumerate(obs.ids)}
    allowed = {split: load_keys(folder, split) for split in ("train", "val")}
    pools = {"train": [], "val": []}
    clip = config["detector"]
    for oid in ids:
        i = indices[oid]
        if obs.times[i] >= bounds["test"][0]:
            continue
        cam, track, frame = str(obs.cameras[i]), int(obs.tracks[i]), int(obs.frames[i])
        key = cam, track, frame
        split = "train" if key in allowed["train"] else "val" if key in allowed["val"] else None
        if split is None:
            continue
        identities = maps[0 if split == "train" else 1]
        if (cam, track) not in identities:
            continue
        h, scale, wh = obs.calibrations[cam]
        box = xywh_to_xyxy(obs.boxes[i])
        if is_bbox_clipped(box, wh, clip["clip_margin_px"], clip["clip_margin_ratio"]):
            continue
        _, _, feature, risk = hsg_box(box, h, scale, wh, s0_m=config["hsg"]["s0_m"], eta=config["hsg"]["eta"], feature_scale_m=config["hsg"]["feature_scale_m"])
        pools[split].append(PairObservation(cam, track, identities[(cam, track)], float(obs.times[i]), box,
            obs.xy[i], feature, risk.kappa, risk.valid_ground_side and risk.valid_projection))
    packed = {}
    names = list(obs.calibrations)
    index = {c: i for i, c in enumerate(names)}
    recipe_path = CHECKPOINT_ROOT / site / "pair_order.npz"
    recipe = np.load(recipe_path) if not fresh_order else None
    for split in ("train", "val"):
        pairs = mine_pairs(pools[split], edges, obs.calibrations, config)
        pack = pack_pairs(pairs, index)
        if recipe is not None:
            pack = restore_pair_order(pack, recipe, split)
        packed.update({f"{split}_{k}": v for k, v in pack.items()})
        print(f"[pairs] {site} {split}: {len(pairs)}", flush=True)
    temporal = temporal_pairs(pools["train"], config["pairs"]["temporal_gap_s"])
    for suffix, getter in (("f0", lambda p: p[0].feature), ("f1", lambda p: p[1].feature),
                           ("t0", lambda p: p[0].timestamp), ("t1", lambda p: p[1].timestamp)):
        dtype = np.float32 if suffix.startswith("f") else np.float64
        shape = (-1, 7) if suffix.startswith("f") else (-1,)
        packed[f"temp_{suffix}"] = np.asarray([getter(p) for p in temporal], dtype=dtype).reshape(shape)
    if recipe is not None and "temporal_first_hashes" in recipe.files:
        lookup = defaultdict(deque)
        def signature(i):
            return hashlib.sha256(b"".join(np.ascontiguousarray(packed[k][i]).tobytes() for k in ("temp_f0", "temp_f1", "temp_t0", "temp_t1"))).digest()[:16]
        for i in range(len(temporal)):
            lookup[signature(i)].append(i)
        first = []
        for key in recipe["temporal_first_hashes"]:
            found = lookup.get(bytes(key))
            if not found:
                raise ValueError(f"{site}: temporal training inputs differ from the release")
            first.append(found.popleft())
        reused = set(first)
        remainder = [i for i in range(len(temporal)) if i not in reused]
        order = first + remainder
        for key in list(packed):
            if key.startswith("temp_"):
                packed[key] = packed[key][order]
    if recipe is not None:
        recipe.close()
    supported = eligible_cameras(names, packed["train_ca"], packed["train_cb"], packed["val_ca"], packed["val_cb"])
    meta = {"site": site, "cameras": names, "eligible_cameras": supported, "split_bounds": bounds,
            "n_train_pairs": len(packed["train_fa"]), "n_val_pairs": len(packed["val_fa"]), "n_temporal": len(temporal),
            "train_latest_sec": float(packed["train_ta"].max()) if len(packed["train_ta"]) else None,
            "val_latest_sec": float(packed["val_ta"].max()) if len(packed["val_ta"]) else None,
            "temporal_latest_sec": float(packed["temp_t1"].max()) if len(temporal) else None,
            "uses_gt": False, "order_recipe": not fresh_order,
            "manifest_time_tolerance_sec": MANIFEST_TIME_ATOL_S}
    validate_pair_chronology(meta, bounds)
    np.savez_compressed(destination / "pairs.npz", **packed)
    write_json(destination / "pairs.json", meta)
    return meta
