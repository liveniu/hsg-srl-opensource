# Manuscript coverage

`eval.py --task tables` requires full-paper coverage. Select a subset with `--methods`, `--site`, `--seeds` or `--table-components`. See [scope and completion status](reproduction.md#scope-and-completion-status).

| Manuscript item | Implementation / command | Generated evidence |
| --- | --- | --- |
| Main Sec. III-B: geometric anchor and normalization | `method/geometry.py`, `configs/paper.yaml` | Scalar HSG and vectorized camera-frame API |
| Main Sec. III-C: residual architecture and losses | `method/residual.py`, `train.py` | Three seeds, 4,802 parameters, final weights |
| Main Secs. III-C–D: eligibility and fixed association | `preprocessing/pairs.py`, `method/association.py` | Two causal identity maps, retained pair pools, per-camera support |
| Main Table II: data counts | `eval.py --task diagnostics` | `diagnostics/*/summary.json`, `tables/camera_counts.csv` |
| Main Tables III–IV: localization/tracking and layout groups | Default `eval.py`; `--task tracking`; `--task tables` | `tables/localization*.csv`, `tables/tracking*.csv` |
| Main Table V: geometric controls and fixed-anchor selection | `preprocessing/prepare.py --action anchors`; `eval.py --methods all` | `prepared/*/anchors.json`, pooled/recording localization |
| Main Table VI: constant/affine and constraint controls | `train.py --models all`; `eval.py --methods all` | All fitted controls and constraint-ablation error arrays |
| Main Table VII: BEVHeight comparison | `reference/bevheight/evaluate.py` | Common greedy/unique populations, >5 m counts, full-input tracking |
| Main Table VIII: embedded cost | `reference/orin/benchmark.py` | Board record, directly measured path percentiles |
| Supplement S1 / Table S1: formulations and settings | `method/`, `configs/paper.yaml`, `docs/implementation.md` | Published loss reductions and graph/association rules |
| Supplement Tables S2–S3: chronological limits and pair statistics | `preprocessing/prepare.py --action all` | `prepared/*/pairs.json`, split bounds, support |
| Supplement Table S4: assignment and clock-source checks | `eval.py --task matching --site lumpi_M1 lumpi_M2 lumpi_M6 ko_per` | `diagnostics/*/matching_checks.json`, `tables/matching_checks.csv` |
| Supplement Table S5: per-camera detection/GT counts | Same diagnostics | `tables/camera_counts.csv` |
| Supplement Tables S6–S7, S16: HOTA thresholds, recordings and DetA/AssA | `eval.py --task tracking --methods all`; `--task tables` | Four-gate recording, recording-macro, and seed mean/SD CSVs |
| Supplement Tables S8–S9: preset/single-cue and selected anchors | `preprocessing/prepare.py --action anchors`; `eval.py --methods all` | Per-recording errors, selected betas and pooled statistics |
| Supplement Table S10: neighboring sensitivity/blend settings | `eval.py --task diagnostics`; `--task tables` | `tables/sensitivity_grid.csv` |
| Supplement Table S11: pooled p90 | Default localization; `--task tables` | `tables/localization.csv`, `tables/localization_seeds.csv` |
| Supplement Table S12 / main Fig. 3: training-alpha tertiles and MSE shares | Diagnostics/table commands | `tables/sensitivity_bins.csv` |
| Supplement Table S13: constant/affine and seed-0 intervals | `eval.py --methods all`; `--task diagnostics` | Localization CSVs and `tables/bootstrap.csv` |
| Supplement Table S14: per-recording constraint ablations | `eval.py --methods all` | `penalties_only`, `bound_only`, `mvc_only` seeds 0/1/2 |
| Supplement Table S15 / main Fig. 4: localization and bootstrap | `eval.py --task diagnostics`; `--task tables` | Seed results and paired median intervals |
| Supplement Tables S17–S18 / main Fig. 5: spatial support and regions | `eval.py --methods all`; `--task tracking --methods all`; diagnostics | `tables/regions.csv`, no-spatial HOTA |
| Supplement Table S19: embedded component slices | `reference/orin/benchmark.py` | Same-call HSG/overlap/MLP slices; separate fusion/detector passes |

The literature-comparison table has no numerical reproduction command. STMC supplies a fixed projection anchor under the shared backend; BEVHeight uses the separate supervised reference workflow.
