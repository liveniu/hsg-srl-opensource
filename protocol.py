"""Shared configuration and paths for the standalone reproduction."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parent
DATA_ROOT = ROOT / "data/work/sites"
RESULT_ROOT = ROOT / "results"
CHECKPOINT_ROOT = ROOT / "checkpoints"
CONFIG_PATH = ROOT / "configs/paper.yaml"


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_config(path=CONFIG_PATH):
    with Path(path).open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    # These define the released feature/metric contracts. Reject a silent
    # reinterpretation while allowing the training and HSG hyperparameters to vary.
    if config["hsg"]["aspect_ratio"] != [0.5, 3.0]:
        raise ValueError("Released feature contract requires aspect_ratio=[0.5,3.0]")
    scoring = config["evaluation"]
    if scoring["bins_hz"] != 10 or scoring["similarity_range_m"] != 2.5 or scoring["distance_thresholds_m"] != [0.5, 1.0, 1.5, 2.0]:
        raise ValueError("Released BEV-HOTA contract uses 10 Hz, range 2.5 m, and distance gates 0.5/1/1.5/2 m")
    return config


SITES = {}
for _path in sorted(CHECKPOINT_ROOT.glob("*/support.json")):
    _site = _path.parent.name
    _support = read_json(_path)
    _kind = "koper" if _site == "ko_per" else "lumpi" if _site.startswith("lumpi_") else "synth"
    SITES[_site] = {"kind": _kind, "cameras": tuple(_support["cameras"]),
                    "max_t": 360.0 if _site == "lumpi_M6" else 441.5 if _kind == "lumpi" else None}
GROUPS = {"LUMPI": tuple(s for s in SITES if s.startswith("lumpi_")),
          "Ko-PER": ("ko_per",),
          "Synthehicle": tuple(s for s in SITES if s.startswith("synth_")),
          "LUMPI-pole": ("lumpi_M0", "lumpi_M1"),
          "LUMPI-A": ("lumpi_M2", "lumpi_M3"),
          "LUMPI-B": ("lumpi_M4", "lumpi_M5", "lumpi_M6")}


def edges_for(site):
    graph = read_json(ROOT / "configs/overlap" / f"{site}.json")
    if graph.get("predicate") != "area > 0":
        raise ValueError(f"{site}: graph must use strictly positive intersection area")
    return sorted({tuple(sorted((str(e["a"]), str(e["b"])))) for e in graph["edges"]})


def common_arguments(parser: argparse.ArgumentParser):
    parser.add_argument("--site", nargs="+", choices=["all", *SITES], default=["all"])
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT, help="directory containing the 13 domain folders")
    parser.add_argument("--output", type=Path, default=RESULT_ROOT)
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)


def selected_sites(args):
    return list(SITES) if "all" in args.site else list(dict.fromkeys(args.site))
