"""Numerical and isolation contracts for the extracted scientific artifact."""
from __future__ import annotations
import hashlib
import contextlib
import io
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from protocol import SITES, CHECKPOINT_ROOT, load_config, read_json, write_json
from dataio import Observations, load_observations
from method.geometry import homography_metric_jacobian, hsg_box, inside_mask, adapt_homography_to_resolution
from method.residual import ResidualMLP, consistency_loss, eligible_cameras
from method.association import MatchConfig, TrackSample, TrajectoryFusion
from evaluation.metrics import _self_check, paired_bootstrap
from evaluation.matching import GtTable, TimeMap
from evaluation.tracking import association_pass, evaluate_tracking
from evaluation.reporting import IncompleteReportError, BEVHEIGHT_SITES, ORIN_SITES, MATCHING_SITES, build_report
from evaluation.localization import ALL_METHODS, MAIN_METHODS, TRACKING_METHODS, LEARNED
from evaluation.diagnostics import verify_frozen_assignment
from preprocessing.frontend import SCHEMA
from preprocessing.pairs import validate_pair_chronology
from preprocessing.synthehicle import rgb_source
from reference.bevheight.prepare import FrameReader


class GeometryContracts(unittest.TestCase):
    def test_jacobian_matches_finite_differences(self):
        h = np.array([[.03, .002, -2], [.001, .04, -1], [.0002, -.0005, 1.0]])
        point = np.array([250., 400.])
        def project(p):
            q = h @ np.r_[p, 1.0]
            return q[:2] / q[2]
        delta = 1e-3
        numerical = np.column_stack([(project(point + np.eye(2)[i] * delta) - project(point - np.eye(2)[i] * delta)) / (2 * delta) for i in range(2)])
        np.testing.assert_allclose(homography_metric_jacobian(h, *point, 1.0), numerical, rtol=1e-8, atol=1e-9)

    def test_resolution_normalization_and_parameter_count(self):
        h = np.array([[.03, .002, -2], [.001, .04, -1], [.0002, -.0005, 1.0]])
        box = np.array([200., 300., 350., 440.])
        resized = adapt_homography_to_resolution(h, (1000, 800), (500, 400))
        _, xy, feat, risk = hsg_box(box, h, 1.0, (1000, 800))
        _, xy2, feat2, risk2 = hsg_box(box / 2, resized, 1.0, (500, 400))
        np.testing.assert_allclose(xy, xy2, atol=1e-5)
        np.testing.assert_allclose(feat, feat2, atol=1e-6)
        self.assertAlmostEqual(risk.alpha, risk2.alpha, places=12)
        self.assertEqual(sum(p.numel() for p in ResidualMLP().parameters()), 4802)

    def test_invalid_ground_side_and_polygon_boundary(self):
        h = np.array([[1., 0, 0], [0, 1., 0], [0, .01, -5.]])
        _, _, _, risk = hsg_box(np.array([30., 30., 50., 80.]), h, 1.0, (200, 1000))
        self.assertFalse(risk.valid_ground_side)
        self.assertEqual((risk.alpha, risk.kappa), (1.0, 0.0))
        polygon = np.array([[0., 0.], [1., 0.], [1., 1.], [0., 1.]])
        np.testing.assert_array_equal(inside_mask(np.array([[0., .5], [.5, .5], [2., .5]]), [polygon]), [True, True, False])


class LearningContracts(unittest.TestCase):
    def test_pair_chronology_accepts_csv_rounding_but_rejects_later_splits(self):
        bounds = {"train": [0., 264.9128418], "test": [309.06, 441.5]}
        meta = {"site": "lumpi_M0", "train_latest_sec": 154.483, "val_latest_sec": None,
                "temporal_latest_sec": 264.91284183591875}
        validate_pair_chronology(meta, bounds)
        for name in ("train_latest_sec", "temporal_latest_sec"):
            with self.assertRaises(ValueError):
                validate_pair_chronology({**meta, name: bounds["train"][1] + 1e-4}, bounds)
        with self.assertRaises(ValueError):
            validate_pair_chronology({**meta, "val_latest_sec": bounds["test"][0]}, bounds)

    def test_zero_initialization_and_per_coordinate_bound(self):
        model = ResidualMLP()
        x = torch.randn(32, 7)
        self.assertEqual(float(model(x).abs().max()), 0.0)
        with torch.no_grad():
            model.net[-1].bias.fill_(100)
        np.testing.assert_array_equal(model(x).detach().numpy(), np.ones((32, 2)))

    def test_stopped_consensus_preserves_asymmetric_gradient(self):
        a = torch.tensor([[1., 0]], requires_grad=True)
        b = torch.tensor([[3., 0]], requires_grad=True)
        loss = consistency_loss(a, b, torch.tensor([.8]), torch.tensor([.2]))
        loss.backward()
        self.assertLess(float(a.grad[0, 0]), 0)
        self.assertGreater(float(b.grad[0, 0]), 0)
        self.assertGreater(float(b.grad[0, 0]), 10 * abs(float(a.grad[0, 0])))

    def test_eligibility_requires_both_pools_without_count_threshold(self):
        self.assertEqual(eligible_cameras(["a", "b", "c"], [0], [1], [1], [2]), ["b"])
        self.assertEqual(eligible_cameras(["a", "b"], [0], [1], [], []), [])

    def test_all_shipped_assets_match_manifest(self):
        manifest = read_json(CHECKPOINT_ROOT / "manifest.json")
        self.assertEqual(set(manifest), set(SITES))
        for site, files in manifest.items():
            for name, metadata in files.items():
                content = (CHECKPOINT_ROOT / site / name).read_bytes()
                self.assertEqual(hashlib.sha256(content).hexdigest(), metadata["sha256"], f"{site}/{name}")
            support = read_json(CHECKPOINT_ROOT / site / "support.json")
            if support["eligible_cameras"]:
                for seed in (0, 1, 2):
                    self.assertIn(f"hsg_srl_seed{seed}.pt", files)
            else:
                self.assertFalse(any(name.endswith(".pt") for name in files))


class EvaluationContracts(unittest.TestCase):
    def test_synthehicle_jpeg_frames_keep_dataset_numbers_and_missing_frames(self):
        with tempfile.TemporaryDirectory() as temp:
            camera = Path(temp) / "C01"
            rgb = camera / "out_rgb"
            rgb.mkdir(parents=True)
            for frame, value in ((1, 20), (3, 180)):
                self.assertTrue(cv2.imwrite(str(rgb / f"{frame:06d}.jpg"), np.full((24, 32, 3), value, np.uint8)))
            self.assertEqual(rgb_source(camera), rgb)
            reader = FrameReader()
            try:
                np.testing.assert_array_equal(reader.get(rgb, .2, 3), cv2.imread(str(rgb / "000003.jpg")))
                self.assertIsNone(reader.get(rgb, .1, 2))
                np.testing.assert_array_equal(reader.get(rgb, 0., 1), cv2.imread(str(rgb / "000001.jpg")))
            finally:
                reader.close()
            with self.assertRaises(FileNotFoundError):
                rgb_source(Path(temp) / "C02")

    def test_synthehicle_recorder_avi_uses_one_based_frame_selection(self):
        with tempfile.TemporaryDirectory() as temp:
            camera = Path(temp) / "C01"
            camera.mkdir()
            video = camera / "video.avi"
            writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 10., (32, 24))
            self.assertTrue(writer.isOpened())
            try:
                for value in (20, 90, 180):
                    writer.write(np.full((24, 32, 3), value, np.uint8))
            finally:
                writer.release()
            self.assertEqual(rgb_source(camera), video)
            reader = FrameReader()
            try:
                for frame, expected in ((1, 20), (3, 180), (2, 90)):
                    image = reader.get(video, (frame - 1) / 10, frame)
                    self.assertIsNotNone(image)
                    self.assertLess(abs(float(image.mean()) - expected), 3.)
            finally:
                reader.close()

    def test_reassignment_checks_keys_identities_and_coordinates(self):
        obs = Observations("ko_per", np.array([1, 2]), np.array(["SK1", "SK4"]),
            np.array([7, 8]), np.array([10, 11]), np.array([1., 1.]), np.zeros((2, 4)),
            np.zeros((2, 2)), np.array([[1., 2.], [3., 4.]]), np.zeros((2, 2)), {})
        first, second = list(obs.keys())
        ids = {first: 100, second: 101}
        matching = {first: (100, 1., 2.), second: (101, 3., 4.)}
        self.assertEqual(verify_frozen_assignment(obs, set(ids), matching, ids)["matched"], 2)
        for invalid in ({first: matching[first], ("SK4", 9, 11): matching[second]},
                        {**matching, second: (100, 3., 4.)},
                        {**matching, second: (101, 3.01, 4.)}):
            with self.assertRaises(ValueError):
                verify_frozen_assignment(obs, set(ids), invalid, ids)

    def test_lossless_clock_report_preserves_a_gt_time_gate_boundary(self):
        # M6/C05, track 11718, frame 7669: rounding moves this query past 0.12 s.
        timestamp = np.array([255.63333333333333])
        full = {"dt0": 0., "a": -0.04124905400272555, "b": 0.0008915678197440935}
        report = {"dt_applied_sec": 0., "drift_const_ms": -41.2, "drift_slope_ms_per_min": 53.49}
        gt = GtTable([(255.6, 375, 0., 0., None, None), (255.7, 375, 0., 0., None, None)])
        self.assertFalse(gt.at(375, TimeMap.from_report(report).label_times(timestamp), .12)[2][0])
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "clock.json"
            write_json(path, {**report, "time_map": full})
            clock = TimeMap.from_report(read_json(path))
        self.assertTrue(gt.at(375, clock.label_times(timestamp), .12)[2][0])
        np.testing.assert_array_equal(clock.label_times(timestamp), TimeMap(**full).label_times(timestamp))

    def test_trackeval_thresholds_identity_switches_and_unmatched_objects(self):
        _self_check()

    def test_paired_bootstrap_preserves_a_constant_difference(self):
        result = paired_bootstrap({("a", 1): [0, 1], ("b", 2): [2, 3]}, np.arange(4.), np.arange(4.) + 1,
                                  metrics=("median",), draws=50)["median"]
        self.assertEqual(result, {"d": 1.0, "lo": 1.0, "hi": 1.0})

    def test_edge_gate_does_not_impose_a_point_roi(self):
        fusion = TrajectoryFusion({("a", "b")})
        for i in range(6):
            for camera in ("a", "b"):
                fusion.add_sample(camera, 1, TrackSample(i / 10, (1000. + i, 1000.)))
            fusion.merge_active(i / 10)
        roots = [fusion.uf.find(t.global_id) for t in fusion.local_tracks.values()]
        self.assertEqual(len(set(roots)), 1)

    def test_cross_camera_merge_preserves_same_camera_conflict_guard(self):
        fusion = TrajectoryFusion({("a", "b")}, MatchConfig(score_threshold=.1, max_distance_m=3.0))
        for i in range(6):
            for camera, track, separation in (("a", 1, 0.), ("b", 1, 1.), ("a", 2, 2.5)):
                fusion.add_sample(camera, track, TrackSample(i / 10, (i * .1 + separation, 0.)))
        fusion.merge_active(.5)
        root = lambda camera, track: fusion.uf.find(fusion.local_tracks[camera, track].global_id)
        self.assertEqual(root("a", 1), root("b", 1))
        self.assertNotEqual(root("a", 1), root("a", 2))

    def test_frozen_database_to_full_input_tracking(self):
        cfg = load_config()
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp) / "ko_per"
            folder.mkdir()
            for name, batch in (("geometry.db", cfg["detector"]["batch"]), ("origin.db", cfg["detector"]["gt_batch"])):
                with sqlite3.connect(folder / name) as conn:
                    conn.executescript(SCHEMA)
                    for camera in ("SK1", "SK4"):
                        conn.execute("INSERT INTO camera_calibrations(scene_id,camera_name,homography,scale_px_per_meter) VALUES(?,?,?,?)", ("ko_per", camera, np.eye(3).tobytes(), 1.0))
                        conn.execute("INSERT INTO trajectory_camera_config VALUES(?,?,?,?,?,?,?)", ("ko_per", cfg["detector"]["batch"], camera, 100, 100, 100, 100))
                        for i in range(10):
                            conn.execute("""INSERT INTO trajectory_observations(scene_id,batch_id,camera_name,local_track_id,global_id,
                                frame_index,timestamp_sec,image_x,image_y,world_x,world_y,outside_reference_x,outside_reference_y,
                                bbox_x,bbox_y,bbox_w,bbox_h,class_name) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                                ("ko_per", batch, camera, 1, 42, i, i / 10, 10., 10., i * .1, 0., i * .1, 0., 8., 8., 4., 4., "car"))
                conn.close()
            (folder / "test_keys.csv").write_text("camera_id,local_track_id,frame_index\n" + "".join(f"{c},1,{i}\n" for c in ("SK1", "SK4") for i in range(7, 10)))
            write_json(folder / "det_gt_match_report.json", {"cameras": {c: {"dt_applied_sec": 0.0} for c in ("SK1", "SK4")}})
            obs = load_observations("ko_per", Path(temp), cfg)
            frozen, _ = association_pass(obs, obs.xy, {("SK1", "SK4")}, cfg, boundaries=(0.4, 0.7), pseudo=True)
            changed = obs.xy.copy()
            changed[obs.times > 0.4] += 100
            altered, _ = association_pass(obs, changed, {("SK1", "SK4")}, cfg, boundaries=(0.4, 0.7), pseudo=True)
            self.assertEqual(frozen[0], altered[0], "later observations must not alter the training identity snapshot")
            score = evaluate_tracking(obs, obs.xy, folder, cfg)
            self.assertAlmostEqual(score["bev_hota"], 1.0)
            self.assertTrue(all(r["fp"] == 0 and r["fn"] == 0 for r in score["thresholds"]))
            with sqlite3.connect(folder / "geometry.db") as conn:
                conn.execute("UPDATE trajectory_observations SET bbox_x=world_x-2, bbox_y=-3")
            conn.close()
            manifest = ["camera_id,local_track_id,frame_index,timestamp,split,gt_global_id"]
            manifest += [f"{camera},1,{i},{i / 10},{'train' if i < 6 else 'val' if i == 6 else 'test'},42"
                         for camera in ("SK1", "SK4") for i in range(10)]
            (folder / "dataset_split_manifest.csv").write_text("\n".join(manifest) + "\n")
            write_json(folder / "det_gt_match_report.json", {"cameras": {c: {"dt_applied_sec": 5.0} for c in ("SK1", "SK4")}})
            cfg["matching"]["min_affine_samples"] = 0
            config_path = Path(temp) / "config.yaml"
            write_json(config_path, cfg)
            before = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in folder.iterdir()}
            output = Path(temp) / "output"
            result = subprocess.run([sys.executable, str(ROOT / "eval.py"), "--task", "matching", "--site", "ko_per",
                "--data-root", temp, "--output", str(output), "--config", str(config_path)], cwd=ROOT, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            record = read_json(output / "diagnostics/ko_per/matching_checks.json")
            self.assertEqual(record["assignment_inputs"]["frozen_check"]["matched"], 6)
            self.assertEqual(record["assignment_inputs"]["frozen_check"]["identity_checked"], 6)
            self.assertEqual(before, {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in folder.iterdir()})

    def test_detection_pooling_and_recording_macro_seed_sd(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            sites = ("lumpi_M0", "lumpi_M1")
            for site, errors, scores in ((sites[0], [1.0], [.2, .4, .6]), (sites[1], [3.0] * 9, [.8, .7, .6])):
                folder = output / "localization" / site
                folder.mkdir(parents=True)
                np.savez_compressed(folder / "errors.npz", hsg=errors, **{f"hsg_srl_seed{seed}": errors for seed in range(3)})
                for seed, value in enumerate(scores):
                    report = {"bev_hota": value, "thresholds": [{"gate": gate, "hota": value, "deta": value, "assa": value,
                        "loca": value, "tp": 1, "fp": 0, "fn": 0} for gate in (.5, 1., 1.5, 2.)]}
                    write_json(output / "tracking" / site / f"hsg_srl_seed{seed}.json", report)
                write_json(output / "tracking" / site / "hsg.json", report)
            build_report(output, sites, [0, 1, 2], methods=["hsg", "hsg_srl"], components=["localization", "tracking"])
            localization = read_json(output / "tables/localization.json")
            self.assertEqual(localization["pooled"]["LUMPI-pole"]["hsg"]["median"], 3.0)
            tracking = read_json(output / "tables/tracking.json")
            summary = next(r for r in tracking["seed_summaries"] if r["pool"] == "LUMPI-pole" and r["gate_m"] == "mean")
            self.assertAlmostEqual(summary["mean"], 55.0)
            self.assertAlmostEqual(summary["sd"], 5.0)


class ReportingCompletenessContracts(unittest.TestCase):
    @staticmethod
    def localization(output, site="ko_per", tags=("hsg",)):
        folder = output / "localization" / site
        folder.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(folder / "errors.npz", **{tag: np.array([.1, .2, .3]) for tag in tags})

    @staticmethod
    def track_record():
        return {"bev_hota": .5, "thresholds": [{"gate": gate, "hota": .5, "deta": .5, "assa": .5,
            "loca": .5, "tp": 1, "fp": 1, "fn": 1} for gate in (.5, 1., 1.5, 2.)]}

    def full_fixture(self, output):
        def statistics():
            return {"n": 3, "median": .2, "rmse": .22, "p90": .28}
        cfg = load_config()
        grid = [f"sensitivity_{s0:g}_blend_{eta:g}" for s0 in cfg["evaluation"]["s0_grid_m"] for eta in cfg["evaluation"]["eta_grid"]]
        tags = [f"{m}_seed{s}" if m in LEARNED else m for m in ALL_METHODS for s in (range(3) if m in LEARNED else [None])]
        for site, spec in SITES.items():
            self.localization(output, site, tags)
            for method in TRACKING_METHODS:
                for seed in range(3) if method in LEARNED else [None]:
                    tag = f"{method}_seed{seed}" if seed is not None else method
                    write_json(output / "tracking" / site / f"{tag}.json", self.track_record())
            folder = output / "diagnostics" / site
            folder.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(folder / "geometry.npz", alpha_train=[.1, .5, .9], alpha_test=[.1, .5, .9],
                                hsg=[.1, .2, .3], interior_midpoint=[.2, .3, .4], **{key: [.1, .2, .3] for key in grid})
            region = {"n": 3, "fraction": .5, "hsg": statistics(), **{f"{m}_seed{s}": statistics() for m in ("hsg_srl", "no_spatial", "constant") for s in range(3)}}
            write_json(folder / "summary.json", {"edges": [], "support": {"n_train_pairs": 1, "n_val_pairs": 1, "eligible_cameras": list(spec["cameras"])},
                "split_bounds": {"train": [0, .5], "test": [.7, 1.]}, "regions": {"inside": region, "outside": region},
                "bootstrap_seed0": {name: {"d": 0, "lo": 0, "hi": 0} for name in ("hsg_srl_minus_hsg", "constant_minus_hsg", "hsg_srl_minus_constant")},
                "camera_counts": {cam: {"detector_tracks": 1, "assigned_tracks": 1, "detector_observations": 3, "matched_observations": 3} for cam in spec["cameras"]},
                "grid": {key: statistics() for key in grid}})
            if site in MATCHING_SITES:
                arm = {"n": 3, "hsg": statistics(), "interior_midpoint": statistics(), "difference": {"d": 0, "lo": 0, "hi": 0}}
                write_json(folder / "matching_checks.json", {"assignment": {"hsg": arm, "interior_midpoint": arm, "common_detections": 3, "identity_changes": 0},
                    "clock_source": {} if site == "lumpi_M1" else {name: arm for name in ("hsg_constant", "hsg_affine", "midpoint_constant", "midpoint_affine")},
                    "assignment_inputs": {"hsg_clocks": {camera: {"dt0": 0., "a": 0., "b": 0.} for camera in spec["cameras"]},
                        "frozen_check": {"matched": 3, "identity_checked": 3, "identity_changes": 0, "max_reference_difference_m": 0.}}})
            if site in BEVHEIGHT_SITES:
                match = {"n": 3, **{m: {**statistics(), "above5_count": 0} for m in ("hsg", "hsg_srl_seed0", "bevheight")}}
                write_json(output / "bevheight" / f"{site}.json", {"greedy": match, "unique": match,
                    "tracking": self.track_record(), "tracking_replaced_observations": 3})
        timing = {"p50": 1., "p95": 2., "n": 3}
        write_json(output / "orin/runtime.json", {"board": {"run_kind": "jetson_orin"}, "recordings": [
            {"site": site, "localization_ms": {name: timing for name in ("path", "hsg", "overlap", "residual")},
             "fusion_ms_per_sync_batch": timing, **({"detector_ms_per_frame": timing} if site != "ko_per" else {})} for site in ORIN_SITES]})

    def test_empty_strict_report_fails_and_invalidates_old_outputs(self):
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp)
            folder = output / "tables"
            folder.mkdir()
            for name in ("localization.csv", "tracking.json", "summary.md"):
                (folder / name).write_text("old complete run")
            (folder / "notes.csv").write_text("user notes")
            with self.assertRaises(IncompleteReportError):
                build_report(output, list(SITES), [0, 1, 2])
            manifest = read_json(folder / "completeness.json")
            self.assertEqual(manifest["status"], "incomplete")
            self.assertFalse(manifest["tables_written"])
            self.assertIn("INCOMPLETE", (folder / "summary.md").read_text())
            self.assertFalse((folder / "localization.csv").exists())
            self.assertFalse((folder / "tracking.json").exists())
            self.assertEqual((folder / "notes.csv").read_text(), "user notes")

    def test_default_scope_rejects_main_methods_and_missing_domains(self):
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp)
            self.localization(output, tags=("center", "bottom_center", "stmc_anchor", "interior_midpoint", "hsg", "hsg_srl_seed0", "hsg_srl_seed1", "hsg_srl_seed2"))
            with self.assertRaises(IncompleteReportError):
                build_report(output, list(SITES), [0, 1, 2])
            issues = read_json(output / "tables/completeness.json")["issues"]
            self.assertTrue(any("affine_seed0" in row["detail"] for row in issues))
            self.assertTrue(any(row["site"] == "lumpi_M0" for row in issues))

    def test_missing_seed_requires_explicit_partial_mode(self):
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp)
            self.localization(output, tags=("hsg_srl_seed0", "affine_seed0"))
            write_json(output / "tracking/ko_per/hsg_srl_seed0.json", self.track_record())
            scope = {"methods": ["hsg_srl"], "components": ["localization", "tracking"]}
            with self.assertRaises(IncompleteReportError):
                build_report(output, ["ko_per"], [0, 1, 2], **scope)
            with contextlib.redirect_stderr(io.StringIO()):
                manifest = build_report(output, ["ko_per"], [0, 1, 2], allow_partial=True, **scope)
            self.assertEqual(manifest["status"], "partial")
            self.assertFalse(manifest["complete_for_requested_scope"])
            self.assertFalse(manifest["full_paper_complete"])
            self.assertEqual(len(manifest["issues"]), 4)
            self.assertIn("PARTIAL", (output / "tables/summary.md").read_text())
            report = read_json(output / "tables/localization.json")
            self.assertEqual(list(report["pooled"]["ko_per"]), ["hsg_srl_seed0"])
            self.assertEqual(report["seed_summaries"], [])
            self.assertFalse((output / "tables/localization_seeds.csv").exists())
            tracking = read_json(output / "tables/tracking.json")
            self.assertEqual(tracking["seed_summaries"], [])
            self.assertEqual({row["method"] for row in tracking["macro"]}, {"hsg_srl_seed0"})
            self.assertFalse((output / "tables/tracking_seeds.csv").exists())

    def test_tracking_gates_and_diagnostic_companion_files_are_required(self):
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp)
            record = self.track_record()
            record["thresholds"].pop()
            write_json(output / "tracking/ko_per/hsg.json", record)
            write_json(output / "diagnostics/ko_per/summary.json", {})
            with self.assertRaises(IncompleteReportError):
                build_report(output, ["ko_per"], [0], methods=["hsg"], components=["tracking", "diagnostics"])
            issues = read_json(output / "tables/completeness.json")["issues"]
            self.assertTrue(any("four gates" in row["detail"] for row in issues))
            self.assertTrue(any(row["path"].endswith("geometry.npz") for row in issues))
            self.assertTrue(any(row["path"].endswith("matching_checks.json") for row in issues))

    def test_legacy_matching_report_is_not_accepted_as_current_results(self):
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp)
            self.full_fixture(output)
            path = output / "diagnostics/ko_per/matching_checks.json"
            record = read_json(path)
            record.pop("assignment_inputs")
            write_json(path, record)
            with self.assertRaises(IncompleteReportError):
                build_report(output, ["ko_per"], [0], methods=["hsg"], components=["diagnostics"])
            issues = read_json(output / "tables/completeness.json")["issues"]
            self.assertTrue(any("assignment_inputs" in row["detail"] for row in issues))

    def test_complete_explicit_subset_filters_cached_methods_and_old_components(self):
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp)
            self.localization(output, tags=("hsg", "affine_seed0"))
            self.localization(output, site="lumpi_M6", tags=("hsg", "affine_seed0"))
            write_json(output / "tracking/ko_per/stale.json", {"old": True})
            folder = output / "tables"
            folder.mkdir()
            (folder / "tracking_recordings.csv").write_text("old tracking")
            manifest = build_report(output, ["ko_per", "lumpi_M6"], [0], methods=["hsg"], components=["localization"])
            self.assertEqual(manifest["status"], "complete")
            self.assertTrue(manifest["complete_for_requested_scope"])
            self.assertFalse(manifest["full_paper_complete"])
            self.assertEqual(list(read_json(folder / "localization.json")["pooled"]["ko_per"]), ["hsg"])
            self.assertFalse((folder / "tracking_recordings.csv").exists())
            self.assertFalse((folder / "tracking.json").exists())
            self.assertIn("selected subset", (folder / "summary.md").read_text())
            self.assertIn("| lumpi_M6 | hsg |", (folder / "summary.md").read_text())

    def test_full_paper_requires_reference_and_board_results(self):
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp)
            self.full_fixture(output)
            manifest = build_report(output, list(SITES), [0, 1, 2])
            self.assertTrue(manifest["full_paper_complete"])
            self.assertEqual(manifest["issues"], [])
            (output / "bevheight/lumpi_M6.json").unlink()
            (output / "diagnostics/ko_per/matching_checks.json").unlink()
            runtime = read_json(output / "orin/runtime.json")
            runtime["board"]["run_kind"] = "host_smoke"
            write_json(output / "orin/runtime.json", runtime)
            with self.assertRaises(IncompleteReportError):
                build_report(output, list(SITES), [0, 1, 2])
            issues = read_json(output / "tables/completeness.json")["issues"]
            self.assertEqual({row["component"] for row in issues}, {"bevheight", "diagnostics", "runtime"})
            self.assertFalse((output / "tables/bevheight_localization.csv").exists())

    def test_runtime_requires_recording_coverage_and_valid_separate_passes(self):
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp)
            timing = {"p50": 1., "p95": 2., "n": 3}
            local = {name: timing for name in ("path", "hsg", "overlap", "residual")}
            write_json(output / "orin/runtime.json", {"board": {"run_kind": "jetson_orin"}, "recordings": [
                {"site": "lumpi_M6", "localization_ms": local, "detector_ms_per_frame": {}},
                {"site": "ko_per", "localization_ms": local, "fusion_ms_per_sync_batch": {**timing, "n": 0}}]})
            with self.assertRaises(IncompleteReportError):
                build_report(output, list(ORIN_SITES), [0], methods=["hsg"], components=["runtime"])
            issues = read_json(output / "tables/completeness.json")["issues"]
            self.assertTrue(any(row["site"] == "synth_Town05_O_day" and row["detail"] == "missing recording" for row in issues))
            self.assertTrue(any("missing separate pass" in row["detail"] for row in issues))
            self.assertEqual(sum(row["kind"] == "invalid" for row in issues), 2)
            with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
                manifest = build_report(output, list(ORIN_SITES), [0], methods=["hsg"], components=["runtime"], allow_partial=True)
            self.assertEqual(manifest["status"], "partial")
            self.assertFalse(manifest["full_paper_complete"])

    def test_cli_exit_codes_and_requested_scope(self):
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp)
            command = [sys.executable, str(ROOT / "eval.py"), "--task", "tables", "--output", str(output)]
            failed = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
            self.assertEqual(failed.returncode, 2)
            self.assertIn("Incomplete reproduction results", failed.stderr)
            self.assertNotIn("Traceback", failed.stderr)
            partial = subprocess.run([*command, "--allow-partial"], cwd=ROOT, capture_output=True, text=True)
            self.assertEqual(partial.returncode, 0)
            self.assertIn("[tables partial]", partial.stdout)
            self.assertIn("Incomplete reproduction results", partial.stderr)
            self.localization(output)
            complete = subprocess.run([*command, "--site", "ko_per", "--methods", "hsg", "--seeds", "0", "--table-components", "localization"],
                                      cwd=ROOT, capture_output=True, text=True)
            self.assertEqual(complete.returncode, 0, complete.stderr)
            manifest = read_json(output / "tables/completeness.json")
            self.assertEqual(manifest["requested"]["methods"], ["hsg"])
            self.assertEqual(manifest["requested"]["seeds"], [0])
            self.assertFalse(manifest["full_paper_complete"])
            tags = [f"{method}_seed0" if method in LEARNED else method for method in (*MAIN_METHODS, "affine")]
            self.localization(output, tags=tags)
            combined = subprocess.run([*command, "--site", "ko_per", "--methods", "main", "affine", "--seeds", "0", "--table-components", "localization"],
                                      cwd=ROOT, capture_output=True, text=True)
            self.assertEqual(combined.returncode, 0, combined.stderr)
            manifest = read_json(output / "tables/completeness.json")
            self.assertEqual(manifest["requested"]["methods"], [*MAIN_METHODS, "affine"])


if __name__ == "__main__":
    unittest.main()
