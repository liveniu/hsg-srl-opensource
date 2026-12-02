"""Detection-pooled localization and equal-recording-weight tracking reports."""
from __future__ import annotations
import csv
import sys
from zipfile import BadZipFile
from pathlib import Path
import numpy as np
from protocol import GROUPS, SITES, load_config, read_json, write_json
from evaluation.localization import ALL_METHODS, TRACKING_METHODS, LEARNED, resolve_methods, stats, seed_summary

REPORT_COMPONENTS = ("localization", "tracking", "diagnostics", "bevheight", "runtime")
BEVHEIGHT_SITES = ("lumpi_M6", "lumpi_M3", "synth_Town05_O_day")
ORIN_SITES = ("lumpi_M6", "synth_Town05_O_day", "ko_per")
MATCHING_SITES = ("lumpi_M1", "lumpi_M2", "lumpi_M6", "ko_per")
REPORT_FILES = (
    "localization.csv", "localization_seeds.csv", "localization.json",
    "tracking_recordings.csv", "tracking_macro.csv", "tracking_seeds.csv", "tracking.json",
    "protocol.csv", "regions.csv", "bootstrap.csv", "camera_counts.csv",
    "sensitivity_bins.csv", "sensitivity_grid.csv", "matching_checks.csv",
    "bevheight_localization.csv", "bevheight_tracking.csv", "runtime.csv",
    "summary.md", "completeness.json",
)


class IncompleteReportError(RuntimeError):
    """Required results are missing or invalid; no metric tables were generated."""


def _tags(methods, seeds):
    return [f"{method}_seed{seed}" if method in LEARNED else method
            for method in methods for seed in (seeds if method in LEARNED else [None])]


def _require_fields(record, names):
    if not isinstance(record, dict):
        raise ValueError("expected a JSON object")
    missing = [name for name in names if name not in record]
    if missing:
        raise ValueError("missing fields: " + ", ".join(missing))


def _error_vector(values):
    if values.ndim != 1 or not len(values) or values.dtype.kind not in "fiu" or not np.isfinite(values).all():
        raise ValueError("expected a nonempty finite one-dimensional error array")


def _tracking_record(record):
    _require_fields(record, ("thresholds", "bev_hota"))
    rows = record["thresholds"]
    gates = [row["gate"] for row in rows]
    if len(gates) != 4 or set(gates) != {0.5, 1.0, 1.5, 2.0}:
        raise ValueError("tracking requires exactly the four gates 0.5/1/1.5/2 m")
    for row in rows:
        _require_fields(row, ("hota", "deta", "assa", "loca", "tp", "fp", "fn"))
        if not all(np.isfinite(float(row[key])) for key in ("hota", "deta", "assa", "loca", "tp", "fp", "fn")):
            raise ValueError("nonfinite tracking statistic")
    if not np.isfinite(float(record["bev_hota"])):
        raise ValueError("nonfinite BEV-HOTA4")


def _latency_record(record):
    _require_fields(record, ("p50", "p95", "n"))
    if record["n"] <= 0 or not np.isfinite([record["p50"], record["p95"]]).all():
        raise ValueError("runtime percentiles need nonempty finite measurements")


def _inventory(output, sites, seeds, methods, components, config):
    """Load only requested inputs and record every missing file/method/seed."""
    inputs = {name: {} for name in ("localization", "tracking", "diagnostics", "geometry", "matching", "bevheight")}
    inputs["runtime"] = None
    issues = []
    required_files = []

    def issue(component, site, path, detail, kind="missing"):
        issues.append({"component": component, "site": site,
                       "path": path.relative_to(output).as_posix(), "kind": kind, "detail": detail})

    def load(path, component, site, *, archive=False, validate=None):
        required_files.append(path.relative_to(output).as_posix())
        if not path.is_file():
            issue(component, site, path, "required file is missing")
            return None
        try:
            if archive:
                with np.load(path, allow_pickle=False) as stored:
                    record = {key: stored[key] for key in stored.files}
            else:
                record = read_json(path)
            if validate is not None:
                validate(record)
            return record
        except (OSError, ValueError, TypeError, KeyError, IndexError, AttributeError, EOFError, BadZipFile) as error:
            issue(component, site, path, str(error), "invalid")
            return None

    grid = [f"sensitivity_{s0:g}_blend_{eta:g}" for s0 in config["evaluation"]["s0_grid_m"]
            for eta in config["evaluation"]["eta_grid"]]
    for site in sites:
        if "localization" in components:
            path = output / "localization" / site / "errors.npz"
            stored = load(path, "localization", site, archive=True)
            if stored is not None:
                selected = {}
                for tag in _tags(methods, seeds):
                    if tag not in stored:
                        issue("localization", site, path, f"missing method/seed: {tag}")
                        continue
                    try:
                        _error_vector(stored[tag])
                        selected[tag] = stored[tag]
                    except ValueError as error:
                        issue("localization", site, path, f"{tag}: {error}", "invalid")
                if len({len(values) for values in selected.values()}) > 1:
                    issue("localization", site, path, "methods have different observation counts", "invalid")
                elif selected:
                    inputs["localization"][site] = selected
        if "tracking" in components:
            inputs["tracking"][site] = {}
            for tag in _tags([method for method in methods if method in TRACKING_METHODS], seeds):
                path = output / "tracking" / site / f"{tag}.json"
                record = load(path, "tracking", site, validate=_tracking_record)
                if record is not None:
                    inputs["tracking"][site][tag] = record
        if "diagnostics" in components:
            folder = output / "diagnostics" / site

            def check_summary(record):
                _require_fields(record, ("edges", "support", "split_bounds", "regions", "bootstrap_seed0", "camera_counts", "grid"))
                _require_fields(record["support"], ("n_train_pairs", "n_val_pairs", "eligible_cameras"))
                _require_fields(record["split_bounds"], ("train", "test"))
                if any(len(record["split_bounds"][name]) != 2 for name in ("train", "test")):
                    raise ValueError("split bounds need start/end pairs")
                _require_fields(record["regions"], ("inside", "outside"))
                for region in record["regions"].values():
                    tags = ("hsg", *[f"{name}_seed{seed}" for name in ("hsg_srl", "no_spatial", "constant") for seed in seeds])
                    _require_fields(region, ("n", "fraction", *tags))
                    for tag in tags:
                        _require_fields(region[tag], ("n", "median", "rmse", "p90"))
                _require_fields(record["bootstrap_seed0"], ("hsg_srl_minus_hsg", "constant_minus_hsg", "hsg_srl_minus_constant"))
                for values in record["bootstrap_seed0"].values():
                    _require_fields(values, ("d", "lo", "hi"))
                _require_fields(record["camera_counts"], SITES[site]["cameras"])
                for camera in SITES[site]["cameras"]:
                    _require_fields(record["camera_counts"][camera], ("detector_tracks", "assigned_tracks", "detector_observations", "matched_observations"))
                _require_fields(record["grid"], grid)

            def check_geometry(record):
                _require_fields(record, ("alpha_train", "alpha_test", "hsg", "interior_midpoint", *grid))
                for key in ("alpha_train", "alpha_test", "hsg", "interior_midpoint", *grid):
                    _error_vector(record[key])
                count = len(record["alpha_test"])
                if any(len(record[key]) != count for key in ("hsg", "interior_midpoint", *grid)):
                    raise ValueError("diagnostic test arrays have different lengths")

            summary = load(folder / "summary.json", "diagnostics", site, validate=check_summary)
            arrays = load(folder / "geometry.npz", "diagnostics", site, archive=True, validate=check_geometry)
            if summary is not None and arrays is not None:
                inputs["diagnostics"][site], inputs["geometry"][site] = summary, arrays
            if site in MATCHING_SITES:
                def check_matching(record):
                    _require_fields(record, ("assignment", "clock_source", "assignment_inputs"))
                    inputs = record["assignment_inputs"]
                    _require_fields(inputs, ("hsg_clocks", "frozen_check"))
                    _require_fields(inputs["hsg_clocks"], SITES[site]["cameras"])
                    for clock in inputs["hsg_clocks"].values():
                        _require_fields(clock, ("dt0", "a", "b"))
                        if not np.isfinite([clock["dt0"], clock["a"], clock["b"]]).all():
                            raise ValueError("nonfinite HSG assignment clock")
                    check = inputs["frozen_check"]
                    _require_fields(check, ("matched", "identity_checked", "identity_changes", "max_reference_difference_m"))
                    if check["identity_changes"] or not 0 <= check["max_reference_difference_m"] <= 1e-6:
                        raise ValueError("HSG reassignment does not reproduce the frozen reference")
                    if record["assignment"]["hsg"]["n"] != check["matched"]:
                        raise ValueError("HSG reassignment count differs from the verified frozen reference")
                    _require_fields(record["assignment"], ("hsg", "interior_midpoint", "common_detections", "identity_changes"))
                    if site != "lumpi_M1":
                        _require_fields(record["clock_source"], ("hsg_constant", "hsg_affine", "midpoint_constant", "midpoint_affine"))
                    for arms in (record["assignment"], record["clock_source"]):
                        for values in arms.values():
                            if isinstance(values, dict):
                                _require_fields(values, ("n", "hsg", "interior_midpoint", "difference"))
                                _require_fields(values["difference"], ("d", "lo", "hi"))
                record = load(folder / "matching_checks.json", "diagnostics", site, validate=check_matching)
                if record is not None:
                    inputs["matching"][site] = record
        if "bevheight" in components and site in BEVHEIGHT_SITES:
            path = output / "bevheight" / f"{site}.json"

            def check_reference(record):
                _require_fields(record, ("greedy", "unique"))
                for name in ("greedy", "unique"):
                    _require_fields(record[name], ("n", "hsg", "hsg_srl_seed0", "bevheight"))
                    for method in ("hsg", "hsg_srl_seed0", "bevheight"):
                        _require_fields(record[name][method], ("n", "median", "rmse", "p90", "above5_count"))

            record = load(path, "bevheight", site, validate=check_reference)
            if record is not None:
                try:
                    _require_fields(record, ("tracking", "tracking_replaced_observations"))
                    _tracking_record(record["tracking"])
                except (ValueError, TypeError, KeyError) as error:
                    issue("bevheight", site, path, str(error), "invalid")
                    record.pop("tracking", None)
                inputs["bevheight"][site] = record
    runtime_sites = [site for site in ORIN_SITES if site in sites]
    if "runtime" in components and runtime_sites:
        path = output / "orin/runtime.json"

        def check_board(record):
            _require_fields(record, ("board", "recordings"))
            _require_fields(record["board"], ("run_kind",))
            if record["board"].get("run_kind") != "jetson_orin":
                raise ValueError("host_smoke measurements do not satisfy the paper's Jetson runtime results")
            if not isinstance(record["recordings"], list):
                raise ValueError("runtime recordings must be a list")
            for row in record["recordings"]:
                _require_fields(row, ("site",))
            if len({row["site"] for row in record["recordings"]}) != len(record["recordings"]):
                raise ValueError("duplicate runtime recordings")

        record = load(path, "runtime", None, validate=check_board)
        if record is not None:
            selected = []
            by_site = {row["site"]: row for row in record["recordings"]}
            for site in runtime_sites:
                row = by_site.get(site)
                if row is None:
                    issue("runtime", site, path, "missing recording")
                    continue
                try:
                    _require_fields(row, ("localization_ms",))
                    _require_fields(row["localization_ms"], ("path", "hsg", "overlap", "residual"))
                    for values in row["localization_ms"].values():
                        _latency_record(values)
                except (ValueError, TypeError, KeyError) as error:
                    issue("runtime", site, path, str(error), "invalid")
                    continue
                for field in ("fusion_ms_per_sync_batch", *(["detector_ms_per_frame"] if site != "ko_per" else [])):
                    if field not in row:
                        issue("runtime", site, path, f"missing separate pass: {field}")
                    else:
                        try:
                            _latency_record(row[field])
                        except (ValueError, TypeError, KeyError) as error:
                            issue("runtime", site, path, f"{field}: {error}", "invalid")
                            row.pop(field)
                selected.append(row)
            inputs["runtime"] = {"board": record["board"], "recordings": selected}
    return inputs, issues, required_files


def _issue_message(manifest, path):
    lines = [f"Incomplete reproduction results: {len(manifest['issues'])} missing/invalid inputs."]
    lines.extend(f"  {item['path']}: {item['detail']}" for item in manifest["issues"][:20])
    if len(manifest["issues"]) > 20:
        lines.append(f"  ... {len(manifest['issues']) - 20} more issues")
    lines.append(f"Full missing-result inventory: {path}")
    return "\n".join(lines)


def _summary_header(manifest):
    if not manifest["tables_written"]:
        title = "# INCOMPLETE: metric tables were not generated"
    elif not manifest["complete_for_requested_scope"]:
        title = "# PARTIAL: incomplete result tables"
    else:
        title = "# Complete result tables for the requested scope"
    scope = manifest["requested"]
    lines = [title, "", f"Status: **{manifest['status']}**. Full-paper coverage: **{manifest['full_paper_complete']}**.", "",
             f"Domains: {', '.join(scope['sites'])}", f"Methods: {', '.join(scope['methods'])}",
             f"Seeds: {', '.join(map(str, scope['seeds']))}", f"Components: {', '.join(scope['components'])}", ""]
    if not manifest["full_paper_requested"]:
        lines.extend(["This is an explicitly selected subset; it does not establish full-paper reproduction.", ""])
    if manifest["issues"]:
        lines.extend([f"Missing/invalid inputs: **{len(manifest['issues'])}**. See [completeness.json](completeness.json).", ""])
        lines.extend(f"- `{item['path']}`: {item['detail']}" for item in manifest["issues"])
        lines.append("")
    return lines


def write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.unlink(missing_ok=True)
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)


def build_report(output, sites, seeds, *, methods=None, components=None, allow_partial=False, config=None):
    output = Path(output)
    sites, seeds = list(dict.fromkeys(sites)), list(dict.fromkeys(seeds))
    methods = resolve_methods(ALL_METHODS if methods is None else methods)
    components = list(REPORT_COMPONENTS if components is None or "all" in components else dict.fromkeys(components))
    if not sites or not seeds or not methods or not components:
        raise ValueError("table scope requires nonempty domains, methods, seeds and components")
    if set(sites) - set(SITES) or set(methods) - set(ALL_METHODS) or set(components) - set(REPORT_COMPONENTS):
        raise ValueError("unknown domain, method or table component")
    inputs, issues, required_files = _inventory(output, sites, seeds, methods, components, config or load_config())
    if not required_files:
        raise ValueError("no applicable results for the requested table scope")
    destination = output / "tables"
    destination.mkdir(parents=True, exist_ok=True)
    # Replace only this reporter's known outputs, including stale files from a
    # previous complete or differently scoped run. Never delete input results.
    for name in REPORT_FILES:
        (destination / name).unlink(missing_ok=True)
    full_scope = set(sites) == set(SITES) and set(methods) == set(ALL_METHODS) and set(seeds) == {0, 1, 2} and set(components) == set(REPORT_COMPONENTS)
    manifest = {"status": "incomplete" if issues else "validated", "tables_written": False,
                "complete_for_requested_scope": not bool(issues), "full_paper_requested": full_scope,
                "full_paper_complete": False, "allow_partial": allow_partial,
                "requested": {"sites": sites, "methods": methods, "seeds": seeds, "components": components},
                "required_files": required_files, "issues": issues}
    manifest_path = destination / "completeness.json"
    write_json(manifest_path, manifest)
    (destination / "summary.md").write_text("\n".join(_summary_header(manifest)) + "\n", encoding="utf-8")
    if issues and not allow_partial:
        raise IncompleteReportError(_issue_message(manifest, manifest_path) + "\nNo metric tables generated. Use --allow-partial only for an explicitly incomplete report.")
    if issues:
        print(_issue_message(manifest, manifest_path), file=sys.stderr)
    localization = inputs["localization"]
    pools = {site: (site,) for site in localization}
    pools.update({group: members for group, members in GROUPS.items() if all(s in localization for s in members)})
    loc_rows, seed_rows, loc_pools = [], [], {}
    for pool, members in pools.items():
        tags = sorted(set.intersection(*(set(localization[s]) for s in members)))
        pooled = {tag: stats(np.concatenate([localization[s][tag] for s in members])) for tag in tags}
        loc_pools[pool] = pooled
        for tag, values in pooled.items():
            loc_rows.append({"pool": pool, "method": tag, **values})
        names = sorted({tag.rsplit("_seed", 1)[0] for tag in tags if "_seed" in tag})
        for name in names:
            if all(f"{name}_seed{s}" in pooled for s in seeds):
                row = {"pool": pool, "method": name, "n": pooled[f"{name}_seed{seeds[0]}"]["n"]}
                for metric in ("median", "rmse", "p90"):
                    summary = seed_summary([pooled[f"{name}_seed{s}"][metric] for s in seeds])
                    row[metric + "_mean"], row[metric + "_sd"] = summary["mean"], summary["sd"]
                seed_rows.append(row)
    write_csv(destination / "localization.csv", loc_rows)
    write_csv(destination / "localization_seeds.csv", seed_rows)
    if "localization" in components:
        write_json(destination / "localization.json", {"pooled": loc_pools, "seed_summaries": seed_rows})

    tracking = inputs["tracking"]
    tracking_rows = []
    for site, records in tracking.items():
        for tag, score in records.items():
            for row in score["thresholds"]:
                tracking_rows.append({"pool": site, "method": tag, **{k: 100 * row[k] for k in ("hota", "deta", "assa", "loca")},
                                      "gate_m": row["gate"], "tp": row["tp"], "fp": row["fp"], "fn": row["fn"]})
    track_macro, track_seeds = [], []
    for pool, members in {**{s: (s,) for s in sites}, **GROUPS}.items():
        if not all(s in tracking and tracking[s] for s in members):
            continue
        tags = sorted(set.intersection(*(set(tracking[s]) for s in members)))
        for tag in tags:
            for gate in (0.5, 1.0, 1.5, 2.0):
                by_recording = [next(r for r in tracking[s][tag]["thresholds"] if r["gate"] == gate) for s in members]
                track_macro.append({"pool": pool, "method": tag, "gate_m": gate,
                    **{metric: float(100 * np.mean([r[metric] for r in by_recording])) for metric in ("hota", "deta", "assa", "loca")}})
            track_macro.append({"pool": pool, "method": tag, "gate_m": "mean", "hota": float(100 * np.mean([tracking[s][tag]["bev_hota"] for s in members]))})
        for method in sorted({t.rsplit("_seed", 1)[0] for t in tags if "_seed" in t}):
            if not all(f"{method}_seed{seed}" in tags for seed in seeds):
                continue
            for gate in (0.5, 1.0, 1.5, 2.0, "mean"):
                for metric in ("hota",) if gate == "mean" else ("hota", "deta", "assa", "loca"):
                    values = []
                    for seed in seeds:
                        if gate == "mean":
                            value = np.mean([tracking[s][f"{method}_seed{seed}"]["bev_hota"] for s in members])
                        else:
                            rows = [next(r for r in tracking[s][f"{method}_seed{seed}"]["thresholds"] if r["gate"] == gate) for s in members]
                            value = np.mean([row[metric] for row in rows])
                        values.append(float(100 * value))
                    track_seeds.append({"pool": pool, "method": method, "gate_m": gate, "metric": metric, **seed_summary(values)})
    write_csv(destination / "tracking_recordings.csv", tracking_rows)
    write_csv(destination / "tracking_macro.csv", track_macro)
    write_csv(destination / "tracking_seeds.csv", [{**r, "seeds": ",".join(map(str, r["seeds"]))} for r in track_seeds])
    if "tracking" in components:
        write_json(destination / "tracking.json", {"macro": track_macro, "seed_summaries": track_seeds})

    diagnostics = inputs["geometry"]
    protocol, regions, intervals, counts, matching_rows = [], [], [], [], []
    for site, summary in inputs["diagnostics"].items():
        protocol.append({"site": site, "edges": len(summary["edges"]),
            "support_source": summary.get("support_source", "bundled_checkpoint"),
            "train_pairs": summary["support"]["n_train_pairs"], "validation_pairs": summary["support"]["n_val_pairs"],
            "eligible_cameras": ",".join(summary["support"]["eligible_cameras"]),
            "train_end": summary["split_bounds"]["train"][1], "test_start": summary["split_bounds"]["test"][0],
            **{name: summary["support"].get(name) for name in ("train_latest_sec", "val_latest_sec", "temporal_latest_sec")}})
        for region, values in summary["regions"].items():
            for tag, values_method in values.items():
                if isinstance(values_method, dict):
                    regions.append({"site": site, "region": region, "fraction": values["fraction"], "method": tag, **values_method})
        for name, values in summary["bootstrap_seed0"].items():
            intervals.append({"site": site, "comparison": name, **values})
        for camera, values in summary["camera_counts"].items():
            counts.append({"site": site, "camera": camera, **values})
    for site, setup in inputs["matching"].items():
        for check, arms in (("assignment", setup["assignment"]), ("pretest_clock", setup["clock_source"])):
            for arm, record in arms.items():
                if isinstance(record, dict) and "difference" in record:
                    matching_rows.append({"site": site, "check": check, "arm": arm, "n": record["n"],
                        **({name: setup["assignment"][name] for name in ("common_detections", "identity_changes")} if check == "assignment" else {}),
                        "hsg_median": record["hsg"]["median"], "interior_midpoint_median": record["interior_midpoint"]["median"],
                        **record["difference"]})
    sensitivity, grid_rows = [], []
    for pool in ("LUMPI", "Ko-PER", "Synthehicle"):
        members = GROUPS[pool]
        if not all(site in diagnostics for site in members):
            continue
        train = np.concatenate([diagnostics[s]["alpha_train"] for s in members])
        edges = np.quantile(train, [1 / 3, 2 / 3])
        alpha = np.concatenate([diagnostics[s]["alpha_test"] for s in members])
        mid = np.concatenate([diagnostics[s]["interior_midpoint"] for s in members])
        hsg = np.concatenate([diagnostics[s]["hsg"] for s in members])
        bins = np.digitize(alpha, edges)
        gain = mid ** 2 - hsg ** 2
        for index in range(3):
            mask = bins == index
            if not mask.any():
                sensitivity.append({"dataset": pool, "bin": ("low", "middle", "high")[index], "n": 0})
                continue
            sensitivity.append({"dataset": pool, "bin": ("low", "middle", "high")[index], "n": int(mask.sum()),
                "training_cut_low": float(edges[0]), "training_cut_high": float(edges[1]),
                "alpha_min": float(alpha[mask].min()), "alpha_max": float(alpha[mask].max()),
                "midpoint_median": stats(mid[mask])["median"], "midpoint_rmse": stats(mid[mask])["rmse"],
                "hsg_median": stats(hsg[mask])["median"], "hsg_rmse": stats(hsg[mask])["rmse"],
                "midpoint_above2_fraction": float(np.mean(mid[mask] > 2)), "hsg_above2_fraction": float(np.mean(hsg[mask] > 2)),
                "mse_reduction_share": float(gain[mask].sum() / gain.sum()) if gain.sum() else None})
        for tag in diagnostics[members[0]]:
            if tag.startswith("sensitivity_"):
                grid_rows.append({"dataset": pool, "configuration": tag, **stats(np.concatenate([diagnostics[s][tag] for s in members]))})
    for name, rows in (("protocol", protocol), ("regions", regions), ("bootstrap", intervals), ("camera_counts", counts),
                        ("sensitivity_bins", sensitivity), ("sensitivity_grid", grid_rows), ("matching_checks", matching_rows)):
        write_csv(destination / f"{name}.csv", rows)
    reference_localization, reference_tracking, runtime = [], [], []
    for site, record in inputs["bevheight"].items():
        for matching in ("greedy", "unique"):
            for method, values in record[matching].items():
                if isinstance(values, dict):
                    reference_localization.append({"site": site, "matching": matching, "method": method, **values})
        if "tracking" in record:
            reference_tracking.append({"site": site, "bev_hota": 100 * record["tracking"]["bev_hota"],
                "replaced_observations": record["tracking_replaced_observations"]})
    if inputs["runtime"] is not None:
        record = inputs["runtime"]
        for row in record["recordings"]:
            for component, values in row["localization_ms"].items():
                runtime.append({"site": row["site"], "run_kind": record["board"]["run_kind"], "component": component,
                                "unit": "ms/camera-frame", **values})
            for component, values in (("fusion", row.get("fusion_ms_per_sync_batch")), ("detector", row.get("detector_ms_per_frame"))):
                if values is not None:
                    runtime.append({"site": row["site"], "run_kind": record["board"]["run_kind"], "component": component,
                                    "unit": "ms/sync-batch" if component == "fusion" else "ms/camera-frame", **values})
    write_csv(destination / "bevheight_localization.csv", reference_localization)
    write_csv(destination / "bevheight_tracking.csv", reference_tracking)
    write_csv(destination / "runtime.csv", runtime)
    manifest.update(status="partial" if issues else "complete", tables_written=True,
                    full_paper_complete=full_scope and not bool(issues))
    lines = _summary_header(manifest) + ["Localization pools detections before each statistic. Tracking weights recordings equally. Seed SD uses ddof=1.", "",
             "| Pool | Method | Median (m) | RMSE (m) | p90 (m) |", "| --- | --- | ---: | ---: | ---: |"]
    display_pools = {name for name in GROUPS if name in loc_pools}
    covered_sites = {site for name in display_pools for site in GROUPS[name]}
    display_pools.update(set(localization) - covered_sites)
    summarized = {(row["pool"], row["method"]) for row in seed_rows}
    for row in loc_rows:
        base = row["method"].rsplit("_seed", 1)[0]
        if row["pool"] in display_pools and (row["pool"], base) not in summarized:
            lines.append(f"| {row['pool']} | {row['method']} | {row['median']:.3f} | {row['rmse']:.3f} | {row['p90']:.3f} |")
    for row in seed_rows:
        if row["pool"] in display_pools:
            lines.append(f"| {row['pool']} | {row['method']} | {row['median_mean']:.3f} ± {row['median_sd']:.3f} | {row['rmse_mean']:.3f} ± {row['rmse_sd']:.3f} | {row['p90_mean']:.3f} ± {row['p90_sd']:.3f} |")
    (destination / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    manifest["generated_files"] = [name for name in REPORT_FILES if name != "completeness.json" and (destination / name).is_file()]
    write_json(manifest_path, manifest)
    print(f"[tables {manifest['status']}] {destination}; full-paper complete={manifest['full_paper_complete']}", flush=True)
    return manifest
