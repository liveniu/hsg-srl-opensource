# Reproduction

Run commands from the repository root. Install `requirements.txt` and extract the [frozen inputs](https://doi.org/10.5281/zenodo.24342141) into `data/work/`. See [data preparation](data.md) for the directory layout.

## Main methods with pretrained weights

```bash
python eval.py --task localization
python eval.py --task tracking --save-bins
python eval.py --task tables --methods main --table-components localization tracking
```

Defaults: thirteen domains, seeds 0/1/2, four preset anchors, HSG, and HSG-SRL. This table command covers the main-method localization/tracking subset.

## All core methods and diagnostics

```bash
python preprocessing/prepare.py --action all
python eval.py --methods all
python eval.py --task tracking --methods all --save-bins
python eval.py --task diagnostics
python eval.py --task tables --table-components localization tracking diagnostics
```

Preparation verifies splits, rebuilds causal pairs, and selects the unlabeled/training-GT fixed anchors. Use the same `--output` directory for all stages. Run diagnostics after preparation to include regenerated pair statistics.

To rerun only the assignment and clock checks:

```bash
python eval.py --task matching --site lumpi_M1 lumpi_M2 lumpi_M6 ko_per
```

| Output | Contents |
| --- | --- |
| `results/prepared/<domain>/` | Split checks, identity snapshots, pairs, selected anchors |
| `results/localization/<domain>/` | Per-detection errors and localization scores |
| `results/tracking/<domain>/` | Four-gate tracking scores; optional replay bins |
| `results/diagnostics/<domain>/` | Geometry, regions, counts, bootstrap and matching checks |
| `results/tables/` | Aggregated CSV/JSON tables, `summary.md`, `completeness.json` |

## Train new checkpoints

Prepare pairs first, then run:

```bash
python train.py --models all
python eval.py --methods all --checkpoint-root results/trained
python eval.py --task tracking --methods all --checkpoint-root results/trained
```

Pass `--checkpoint-root results/trained` to subsequent diagnostic commands as well. Defaults in `configs/paper.yaml`: 80 epochs, batch size 256, Adam at 0.001, seeds 0/1/2, final-epoch weights. M0/M1 use HSG because neither has validation-pair support.

## External comparisons and full report

Follow the separate [BEVHeight](../reference/bevheight/README.md) and [Jetson Orin](../reference/orin/README.md) instructions, then run:

```bash
python eval.py --task tables
```

This requires all methods and seeds across thirteen domains, plus:

| Component | Required coverage |
| --- | --- |
| Diagnostics | Every domain; matching/clock checks on M1, M2, M6 and Ko-PER |
| BEVHeight | M6, M3 and Town05 |
| Jetson runtime | M6, Town05 and Ko-PER; separate fusion passes and M6/Town05 detector passes |

Host smoke tests do not satisfy the Jetson runtime requirement.

## Scope and completion status

Use `--site`, `--methods`, `--seeds`, and `--table-components` to select a subset:

```bash
python eval.py --task tables --site ko_per --methods hsg hsg_srl --seeds 0 1 2 --table-components localization tracking
```

| Status | Exit code | Meaning |
| --- | ---: | --- |
| `complete` | 0 | All inputs for the requested scope are present |
| `incomplete` | 2 | Missing/invalid inputs; no metric tables generated |
| `partial` | 0 | Incomplete inputs explicitly accepted with `--allow-partial` |

`completeness.json` lists the scope and missing inputs. `full_paper_complete` is true only for complete full-paper coverage. Each table run replaces previously generated tables. Seed mean/SD requires every requested seed.

```bash
# Inspect available results before all runs have finished.
python eval.py --task tables --allow-partial
```

Additional options: `--data-root` selects the domain directory; `--output` selects the result directory; `--save-bins` exports tracking inputs. `--task all` runs all core stages and table validation; external results must already exist unless a core-only table scope is selected.

## Evaluation conventions

- Localization pools matched detections; tracking weights recordings equally. Seed SD uses `ddof=1`.
- BEV-HOTA4 averages HOTA at 0.5/1/1.5/2 m gates. Tracking includes unmatched predictions and missed GT vehicles.
- Reassignment fixes full-precision HSG-fitted clocks across coordinate rules; localization uses frozen GT matches.
- Pair chronology checks allow 0.5 microseconds of CSV rounding error. Split membership follows the archived keys.
- Pair-statistic sources are labeled `regenerated_pairs` or `bundled_checkpoint` in diagnostic summaries and `protocol.csv`.
- Compare CPU localization at manuscript precision; measure runtime on the target hardware.

## Independent TrackEval replay

Export bins with `--save-bins`, then:

```python
from collections import defaultdict
import numpy as np
from evaluation.metrics import hota_trackeval

with np.load("results/tracking/ko_per/hsg_bins.npz") as arrays:
    bins = {}
    for name in ("gt", "pred"):
        bins[name] = defaultdict(dict)
        for stamp, identity, x, y in arrays[name]:
            bins[name][int(stamp)][int(identity)] = (float(x), float(y))
print(hota_trackeval(bins["gt"], bins["pred"]))
```
