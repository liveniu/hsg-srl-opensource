#!/usr/bin/env python3
"""Evaluate pretrained coordinate rules on the frozen Zenodo inputs."""
from __future__ import annotations
import argparse
import sys
from pathlib import Path
import numpy as np
import torch
from protocol import CHECKPOINT_ROOT, common_arguments, selected_sites, load_config, write_json, read_json
from dataio import load_observations
from evaluation.localization import ALL_METHODS, TRACKING_METHODS, LEARNED, CoordinateRules, evaluate_localization, resolve_methods
from evaluation.tracking import evaluate_tracking


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    common_arguments(parser)
    parser.add_argument("--task", choices=("localization", "tracking", "matching", "diagnostics", "tables", "all"), default="localization")
    parser.add_argument("--methods", nargs="+", choices=("main", "all", *ALL_METHODS),
                        help="default: all methods for tables/all, main methods for evaluation stages")
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--checkpoint-root", type=Path, default=CHECKPOINT_ROOT)
    parser.add_argument("--save-bins", action="store_true", help="save raw GT/prediction bins for an independent TrackEval replay")
    parser.add_argument("--table-components", nargs="+", choices=("all", "localization", "tracking", "diagnostics", "bevheight", "runtime"),
                        default=["all"], help="table coverage to validate; default: the full paper, including external references")
    parser.add_argument("--allow-partial", action="store_true", help="explicitly allow incomplete tables and report every missing result")
    args = parser.parse_args()
    if args.allow_partial and args.task not in ("tables", "all"):
        parser.error("--allow-partial applies only to --task tables or --task all")
    config = load_config(args.config)
    torch.set_num_threads(config["training"]["threads"])
    sites = selected_sites(args)
    if args.task == "matching" and "all" in args.site:
        from evaluation.reporting import MATCHING_SITES
        sites = [site for site in sites if site in MATCHING_SITES]
    requested_methods = args.methods or (["all"] if args.task in ("tables", "all") else ["main"])
    methods = resolve_methods(requested_methods)
    for site in sites:
        if args.task in ("localization", "all"):
            obs, errors, report = evaluate_localization(site, methods, args.seeds, config, args.data_root, args.checkpoint_root, args.output)
            destination = args.output / "localization" / site
            destination.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(destination / "errors.npz", **errors, cameras=obs.cameras, tracks=obs.tracks, frames=obs.frames)
            write_json(destination / "scores.json", report)
            print(f"[localization] {site}: n={len(obs.ids)}", flush=True)
            for tag, row in report.items():
                print(f"  {tag}: median={row['median']:.6f} RMSE={row['rmse']:.6f} p90={row['p90']:.6f}", flush=True)
        if args.task in ("tracking", "all"):
            obs = load_observations(site, args.data_root, config)
            betas_path = args.output / "prepared" / site / "anchors.json"
            betas = read_json(betas_path) if betas_path.exists() else None
            rules = CoordinateRules(obs, config, args.checkpoint_root, betas=betas)
            for method in methods:
                # The affine and constraint controls have localization-only paper rows.
                if method not in TRACKING_METHODS:
                    continue
                for seed in args.seeds if method in LEARNED else [0]:
                    tag = f"{method}_seed{seed}" if method in LEARNED else method
                    coords, _ = rules.predict(method, seed)
                    bins = args.output / "tracking" / site / f"{tag}_bins.npz" if args.save_bins else None
                    score = evaluate_tracking(obs, coords, args.data_root / site, config, save_bins=bins)
                    write_json(args.output / "tracking" / site / f"{tag}.json", score)
                    print(f"[tracking] {site} {tag}: BEV-HOTA4={100 * score['bev_hota']:.6f}", flush=True)
        if args.task == "matching":
            from evaluation.diagnostics import matching_checks
            obs = load_observations(site, args.data_root, config)
            write_json(args.output / "diagnostics" / site / "matching_checks.json",
                       matching_checks(site, obs, args.data_root / site, config))
            print(f"[matching] {site}", flush=True)
        if args.task in ("diagnostics", "all"):
            from evaluation.diagnostics import evaluate_diagnostics
            evaluate_diagnostics(site, config, args.data_root, args.checkpoint_root, args.output)
    if args.task in ("tables", "all"):
        from evaluation.reporting import IncompleteReportError, build_report
        try:
            build_report(args.output, sites, args.seeds, methods=methods,
                         components=args.table_components, allow_partial=args.allow_partial, config=config)
        except IncompleteReportError as error:
            print(str(error), file=sys.stderr)
            raise SystemExit(2) from None


if __name__ == "__main__":
    main()
