"""Sensitivity grid, overlap regions, cluster intervals, and setup sensitivity."""
from __future__ import annotations
import csv
from pathlib import Path
import numpy as np
from protocol import SITES, edges_for, write_json, read_json
from dataio import load_observations, load_keys, split_bounds
from method.geometry import hsg_frame, project_fixed
from evaluation.localization import CoordinateRules, stats
from evaluation.metrics import paired_bootstrap


def clusters(cameras, tracks):
    out = {}
    for i, key in enumerate(zip(cameras.tolist(), tracks.tolist())):
        out.setdefault(key, []).append(i)
    return out


def interval(cameras, tracks, baseline, refined, config):
    cfg = config["evaluation"]
    return paired_bootstrap(clusters(cameras, tracks), baseline, refined,
        seed=cfg["bootstrap_seed"], draws=cfg["bootstrap_draws"], metrics=("median",))["median"]


def geometric_arrays(obs, config):
    alpha = np.empty(len(obs.ids))
    grid = {}
    for s0 in config["evaluation"]["s0_grid_m"]:
        for eta in config["evaluation"]["eta_grid"]:
            prediction = np.empty_like(obs.xy)
            for camera, (h, scale, wh) in obs.calibrations.items():
                mask = obs.cameras == camera
                metric_h = np.diag([1 / scale, 1 / scale, 1.0]) @ h
                xy, _, terms = hsg_frame(obs.boxes[mask], metric_h, wh, s0_m=s0, eta=eta)
                prediction[mask] = xy
                if s0 == config["hsg"]["s0_m"] and eta == config["hsg"]["eta"]:
                    alpha[mask] = terms["alpha"]
            grid[f"sensitivity_{s0:g}_blend_{eta:g}"] = np.linalg.norm(prediction - obs.gt, axis=1)
    return alpha, grid


def training_sensitivity(obs, folder, config):
    train = obs.take(obs.split_mask(folder, "train"))
    result = []
    for camera, (h, scale, wh) in train.calibrations.items():
        mask = train.cameras == camera
        _, _, terms = hsg_frame(train.boxes[mask], np.diag([1 / scale, 1 / scale, 1.0]) @ h, wh,
                                s0_m=config["hsg"]["s0_m"], eta=config["hsg"]["eta"])
        result.append(terms["alpha"])
    return np.concatenate(result)


def verify_frozen_assignment(obs, test_keys, replayed, gt_ids):
    frozen = {key: point for key, point in zip(obs.keys(), obs.gt)
              if key in test_keys and np.isfinite(point).all()}
    missing, extra = set(frozen) - set(replayed), set(replayed) - set(frozen)
    changed = [key for key in frozen.keys() & replayed.keys() & gt_ids.keys()
               if replayed[key][0] != gt_ids[key]]
    common = sorted(frozen.keys() & replayed.keys())
    shift = max((float(np.linalg.norm(np.asarray(replayed[key][1:]) - frozen[key])) for key in common), default=0.)
    if missing or extra or changed or shift > 1e-6:
        raise ValueError(f"{obs.site}: HSG reassignment differs from the frozen reference: "
                         f"missing={len(missing)}, extra={len(extra)}, identities={len(changed)}, max_shift_m={shift:.9g}")
    return {"matched": len(frozen), "identity_checked": len(frozen.keys() & gt_ids.keys()),
            "identity_changes": 0, "max_reference_difference_m": shift}


def matching_checks(site, obs, folder, config):
    from evaluation.matching import GtTable, TimeMap, load_camera_tracks, assign_tracks, fit_clock, _fit_time_drift, retained_matches
    test_keys = load_keys(folder)
    bounds = split_bounds(folder)
    cut = bounds["test"][0]
    gt_ids = {}
    with (Path(folder) / "dataset_split_manifest.csv").open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            key = row.get("camera_id") or row.get("camera_name"), int(row["local_track_id"]), int(row["frame_index"])
            if key in test_keys and row.get("gt_global_id"):
                gt_ids[key] = int(row["gt_global_id"])
    clock_inputs = {}
    reassigned = {"hsg": {}, "interior_midpoint": {}}
    full_results = {name: {"hsg": [], "interior_midpoint": [], "cameras": [], "tracks": []} for name in ("hsg_constant", "hsg_affine", "midpoint_constant", "midpoint_affine")}
    clocks_out = {}
    for camera in SITES[site]["cameras"]:
        gt, hsg = load_camera_tracks(site, camera, folder, config)
        h, scale, _ = obs.calibrations[camera]
        lookup = {(int(t), int(f)): i for i, (c, t, f) in enumerate(zip(obs.cameras, obs.tracks, obs.frames)) if c == camera}
        midpoint = {}
        for tid, track in hsg.items():
            indices = [lookup[(tid, int(f))] for f in track["frame"]]
            xy = project_fixed(obs.boxes[indices], h, scale, 0.5)
            midpoint[tid] = {**track, "x": xy[:, 0], "y": xy[:, 1]}
        fixed_clock, hsg_assigned, _ = fit_clock(hsg, gt, config)
        clock_inputs[camera] = {"dt0": fixed_clock.dt0, "a": fixed_clock.a, "b": fixed_clock.b}
        for name, tracks in (("hsg", hsg), ("interior_midpoint", midpoint)):
            assigned = hsg_assigned if name == "hsg" else assign_tracks(tracks, gt, fixed_clock, config)
            retained = retained_matches(tracks, gt, assigned, fixed_clock, config)
            reassigned[name].update({(camera, tid, frame): value for (tid, frame), value in retained.items() if (camera, tid, frame) in test_keys})
        if site not in ("lumpi_M2", "lumpi_M6", "ko_per"):
            continue
        before_rows = []
        for gid in gt.ids:
            for i in np.flatnonzero(gt.t[gid] < cut):
                before_rows.append((gt.t[gid][i], gid, gt.x[gid][i], gt.y[gid][i], gt.iu[gid][i], gt.iv[gid][i]))
        pre_gt = GtTable(before_rows)
        arms, clocks = {}, {}
        for source_name, tracks in (("hsg", hsg), ("midpoint", midpoint)):
            pre = {tid: {k: v[track["t"] < cut] for k, v in track.items()} for tid, track in tracks.items() if np.any(track["t"] < cut)}
            constant, assigned, _ = fit_clock(pre, pre_gt, config, affine=False)
            corrected = TimeMap(constant.dt0)
            for _ in range(2):
                step_a, step_b, count = _fit_time_drift(pre, pre_gt, assigned, corrected, max_gap=config["matching"]["max_gap_s"])
                if count < config["matching"]["min_affine_samples"]:
                    raise ValueError(f"{site}/{camera}: insufficient pre-test affine clock samples")
                corrected = TimeMap(corrected.dt0, corrected.a + step_a, corrected.b + step_b)
                assigned = assign_tracks(pre, pre_gt, corrected, config)
            for suffix, clock in (("constant", constant), ("affine", corrected)):
                name = f"{source_name}_{suffix}"
                assigned_test = assign_tracks(tracks, gt, clock, config)
                arms[name] = {k: v for k, v in retained_matches(tracks, gt, assigned_test, clock, config).items() if (camera, *k) in test_keys}
                clocks[name] = clock
                clocks_out[f"{camera}:{name}"] = {"dt0": clock.dt0, "a": clock.a, "b": clock.b}
        published_all = set()
        for tid, track in hsg.items():
            for frame in track["frame"]:
                key = tid, int(frame)
                if np.isfinite(obs.gt[lookup[key]]).all():
                    published_all.add(key)
        published = {key for key in published_all if (camera, *key) in test_keys}
        arm_order = ("midpoint_constant", "midpoint_affine", "hsg_constant", "hsg_affine")
        common = set.intersection(*(set(arms[name]) for name in arm_order), published)
        common = [key for key in common if len({arm[key][0] for arm in arms.values()}) == 1
                  and ((camera, *key) not in reassigned["hsg"] or reassigned["hsg"][(camera, *key)][0] == next(iter(arms.values()))[key][0])]
        for name, clock in clocks.items():
            for tid, frame in common:
                i = lookup[(tid, frame)]
                gid = arms[name][(tid, frame)][0]
                gx, gy, valid, _, _ = gt.at(gid, np.array([obs.times[i] + clock.offsets(np.array([obs.times[i]]))[0]]), config["matching"]["max_gap_s"])
                if not valid[0]:
                    continue
                reference = np.array([gx[0], gy[0]])
                mid = project_fixed(obs.boxes[i:i + 1], h, scale, 0.5)[0]
                full_results[name]["hsg"].append(float(np.linalg.norm(obs.xy[i] - reference)))
                full_results[name]["interior_midpoint"].append(float(np.linalg.norm(mid - reference)))
                full_results[name]["cameras"].append(camera)
                full_results[name]["tracks"].append(tid)
    frozen_check = verify_frozen_assignment(obs, test_keys, reassigned["hsg"], gt_ids)
    assignment_report = {}
    for name, values in reassigned.items():
        keys = sorted(values)
        indices = {key: i for i, key in enumerate(obs.keys())}
        selection = np.asarray([indices[key] for key in keys])
        references = np.asarray([values[key][1:] for key in keys])
        hsg_errors = np.linalg.norm(obs.xy[selection] - references, axis=1)
        midpoint_errors = np.empty(len(keys))
        for camera, (h, scale, _) in obs.calibrations.items():
            mask = obs.cameras[selection] == camera
            midpoint_errors[mask] = np.linalg.norm(project_fixed(obs.boxes[selection[mask]], h, scale, 0.5) - references[mask], axis=1)
        assignment_report[name] = {"n": len(keys), "hsg": stats(hsg_errors), "interior_midpoint": stats(midpoint_errors),
            "difference": interval(obs.cameras[selection], obs.tracks[selection], midpoint_errors, hsg_errors, config)}
    common = set(reassigned["hsg"]) & set(reassigned["interior_midpoint"])
    assignment_report["common_detections"] = len(common)
    assignment_report["identity_changes"] = sum(reassigned["hsg"][key][0] != reassigned["interior_midpoint"][key][0] for key in common)
    clock_report = {}
    for name, values in full_results.items():
        if values["hsg"]:
            clock_report[name] = {"n": len(values["hsg"]), "hsg": stats(values["hsg"]), "interior_midpoint": stats(values["interior_midpoint"]),
                "difference": interval(np.asarray(values["cameras"]), np.asarray(values["tracks"]), np.asarray(values["interior_midpoint"]), np.asarray(values["hsg"]), config)}
    frozen = {key for key, point in zip(obs.keys(), obs.gt) if key in test_keys and np.isfinite(point).all()}
    replayed = set(reassigned["hsg"])
    return {"assignment": assignment_report, "pretest_clocks": clocks_out, "clock_source": clock_report,
            "assignment_inputs": {"hsg_clocks": clock_inputs, "frozen_check": frozen_check,
                "frozen_hsg_matched": len(frozen),
                "replayed_hsg_matched": len(replayed), "frozen_only": sorted(frozen - replayed),
                "replayed_only": sorted(replayed - frozen)}}


def evaluate_diagnostics(site, config, data_root, checkpoint_root, output, *, include_matching=True):
    folder = Path(data_root) / site
    all_obs = load_observations(site, data_root, config)
    test = all_obs.take(all_obs.split_mask(folder) & np.isfinite(all_obs.gt).all(axis=1))
    rules = CoordinateRules(test, config, checkpoint_root)
    features = test.features(config)
    rules.features = features
    _, grid = geometric_arrays(test, config)
    # Test alpha retains the scalar float32 feature convention of the experiment.
    alpha = features[:, 5].astype(np.float64)
    inside, _ = test.overlap_mask()
    rules.inside = inside
    e_hsg = np.linalg.norm(test.xy - test.gt, axis=1)
    regions, bootstrap = {}, {}
    seed_errors = {}
    for method in ("hsg_srl", "no_spatial", "constant"):
        for seed in config["training"]["seeds"]:
            xy, _ = rules.predict(method, seed)
            seed_errors[f"{method}_seed{seed}"] = np.linalg.norm(xy - test.gt, axis=1)
    for name, mask in (("inside", inside), ("outside", ~inside)):
        regions[name] = {"n": int(mask.sum()), "fraction": float(mask.mean()), "hsg": stats(e_hsg[mask]),
            **{tag: stats(errors[mask]) for tag, errors in seed_errors.items()}}
    for name, left, right in (("hsg_srl_minus_hsg", e_hsg, seed_errors["hsg_srl_seed0"]),
                               ("constant_minus_hsg", e_hsg, seed_errors["constant_seed0"]),
                               ("hsg_srl_minus_constant", seed_errors["constant_seed0"], seed_errors["hsg_srl_seed0"])):
        bootstrap[name] = interval(test.cameras, test.tracks, left, right, config)
    counts = {}
    report = read_json(folder / "det_gt_match_report.json")
    for camera in all_obs.calibrations:
        mask = all_obs.cameras == camera
        counts[camera] = {"detector_tracks": int(len(set(all_obs.tracks[mask].tolist()))),
            "detector_observations": int(mask.sum()), "matched_observations": int(np.isfinite(all_obs.gt[mask]).all(axis=1).sum()),
            "assigned_tracks": int(report["cameras"][camera].get("det_tracks_assigned", 0))}
        counts[camera]["assigned_track_fraction"] = counts[camera]["assigned_tracks"] / max(counts[camera]["detector_tracks"], 1)
        counts[camera]["matched_observation_fraction"] = counts[camera]["matched_observations"] / max(counts[camera]["detector_observations"], 1)
    destination = Path(output) / "diagnostics" / site
    destination.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(destination / "geometry.npz", alpha_train=training_sensitivity(all_obs, folder, config), alpha_test=alpha,
        cameras=test.cameras, tracks=test.tracks, frames=test.frames, inside=inside, hsg=e_hsg,
        interior_midpoint=np.linalg.norm(rules.geometric("interior_midpoint") - test.gt, axis=1), **grid, **seed_errors)
    pair_meta = Path(output) / "prepared" / site / "pairs.json"
    support = read_json(pair_meta) if pair_meta.is_file() else rules.support
    support_source = "regenerated_pairs" if pair_meta.is_file() else "bundled_checkpoint"
    metadata = {"site": site, "regions": regions, "bootstrap_seed0": bootstrap, "camera_counts": counts,
                "grid": {k: stats(v) for k, v in grid.items()}, "split_bounds": split_bounds(folder),
                "edges": edges_for(site), "support": support, "support_source": support_source}
    write_json(destination / "summary.json", metadata)
    if include_matching and site in ("lumpi_M1", "lumpi_M2", "lumpi_M6", "ko_per"):
        write_json(destination / "matching_checks.json", matching_checks(site, all_obs, folder, config))
    print(f"[diagnostics] {site}: geometry, regions, counts and paired intervals", flush=True)
