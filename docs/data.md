# Data preparation

## Frozen inputs

Download the [Zenodo archive](https://doi.org/10.5281/zenodo.24342141) and extract its contents into `data/work/`. Each `data/work/sites/<domain>/` contains:

| File | Contents |
| --- | --- |
| `geometry.db` | Detector boxes, local tracklets, HSG coordinates and fixed GT attachment |
| `origin.db` | Calibration and annotated footprint centers |
| `dataset_split_manifest.csv` | Chronological split assignment |
| `train_keys.csv`, `val_keys.csv`, `test_keys.csv` | Observation keys for each split |
| `det_gt_match_report.json` | Video-to-annotation clock parameters |
| `overlap.json` | Archive metadata; active graphs are in `configs/overlap/` |

`--data-root` selects the directory containing domain folders, for example `data/work/sites`. Frozen databases are opened read-only; outputs go to `results/`.

Domains: LUMPI M0–M6; Ko-PER Sequence1a–1d as one recording with SK1/SK4; Synthehicle Town01–Town05 overlapping daytime scenes. Localization uses 935,566 fixed matched test detections. Tracking also includes unmatched observations.

## Public dataset downloads

The original datasets are needed for raw conversion and BEVHeight supervision packing. Pretrained evaluation uses the frozen inputs above.

| Dataset | Download source | Required material |
| --- | --- | --- |
| LUMPI | [Dataset page](https://data.uni-hannover.de/en/dataset/lumpi) · [Download directory](https://data.uni-hannover.de/vault/ikg/busch/LUMPI/) | Labels/metadata and camera videos for Measurements 0–6 |
| Ko-PER | [Official download page](https://www.uni-ulm.de/en/in/mrm/forschung/datensaetze/) | Sequence1a, Sequence1b, Sequence1c, Sequence1d, and DataSetViewer |
| Synthehicle | [Official download instructions](https://github.com/fubel/synthehicle/wiki/Download) · [Core archive](https://webdisk.ads.mwn.de/Handlers/AnonymousDownload.ashx?folder=18e2eac4&path=Datenbanken%5CSynthehicle%5Csynthehicle_core.tar.gz) · [Google Drive mirror](https://drive.google.com/file/d/1JkI1mhcQUmeQ6pudsvk7ADG0IEF3SVsv/view?usp=sharing) | `synthehicle_core.tar.gz`: calibration and the five overlapping daytime training scenes |

Retain the annotations included in the releases. LUMPI point clouds/maps and Synthehicle depth/segmentation archives are not required by these readers.

## Placement

Default locations, relative to the HSG-SRL repository root:

```text
data/
  external/
    LUMPI/
    ko_per/
    synthehicle_core/
  models/
    yolo26l.pt
  work/
    sites/                 frozen Zenodo inputs
```

Copy or link each extracted dataset folder under `data/external/`. Keep raw datasets separate from `data/work/`. Alternatively, leave them elsewhere and pass their common parent with `--external-root /path/to/datasets`; that parent must contain the three named folders above. The same option is used by the BEVHeight packer. All `data/` contents are excluded from Git.

### LUMPI

```text
LUMPI/
  Label/
    meta.json
    Measurment0/Label.csv
    Measurement1/Label.csv
    ...
    Measurement6/Label.csv
  Measurement0/cam/8/video.mp4
  Measurement0/cam/9/video.mp4
  Measurement0/cam/10/video.mp4
  ...
  Measurement6/cam/5/video.mp4
  Measurement6/cam/6/video.mp4
  Measurement6/cam/7/video.mp4
```

| Measurements | Camera device folders |
| --- | --- |
| 0–3 | `8`, `9`, `10` |
| 4–6 | `5`, `6`, `7` |

Keep the release's spelling `Label/Measurment0/`; the video folder is `Measurement0/`. Calibration comes from `Label/meta.json`, with `LUMPI/meta.json` accepted as a fallback.

### Ko-PER

```text
ko_per/
  DataSetViewer/
    calib/Calib_undist.mat
  Sequence1a/
    1_*.mat
    3_*.mat
    KAB_SK_1_undist/*.bmp
    KAB_SK_4_undist/*.bmp
  Sequence1b/               same contents as Sequence1a
  Sequence1c/               same contents as Sequence1a
  Sequence1d/               same contents as Sequence1a
```

Each sequence needs one `1_*.mat` timestamp/image-index file and one `3_*.mat` BoxfittingLabels file. Preserve the original MAT and BMP filenames. Calibration is read from the DataSetViewer archive's `calib/Calib_undist.mat`; `2_*.mat` laser data is not read. Sequence1a–1d are concatenated into one recording.

### Synthehicle

```text
synthehicle_core/
  calibration/
    overlapping/
      Town01/camera_info/camera_*.txt
      ...
      Town05/camera_info/camera_*.txt
  train/
    Town01-O-day/
      C01/
        out_rgb/video.mp4
        gt/gt.txt
        out_bbox/000001.txt
        ...
      C02/                 same layout; include all scene cameras
      ...
    Town02-O-day/
    Town03-O-day/
    Town04-O-day/
    Town05-O-day/
```

Use all cameras of `Town01-O-day` through `Town05-O-day` and their corresponding calibration files. The reader uses `gt/gt.txt` for tight boxes and `out_bbox/*.txt` for 3-D references. The core release supplies MP4 videos; numbered JPEG/PNG images in `out_rgb/` or `<camera>/video.avi` are also supported.

The paper creates chronological train/validation/test splits within these annotated scenes. The archive's `test/`, other weather conditions and non-overlapping scenes are not required.

## Run raw conversion

`lumpi.py`, `koper.py` and `synthehicle.py` are reader modules. Use the preparation entry point:

```bash
python -m pip install -r requirements-frontend.txt
python preprocessing/prepare.py --action raw --site lumpi_M6 --external-root data/external --model data/models/yolo26l.pt
python preprocessing/prepare.py --action all --site lumpi_M6 --data-root results/imported/sites --fresh-order
python train.py --site lumpi_M6
python eval.py --site lumpi_M6 --data-root results/imported/sites --checkpoint-root results/trained
```

Use `--site ko_per` or `--site synth_Town05_O_day` for the other readers; `--site all` processes all thirteen domains. Fresh detections require `--fresh-order`; use frozen inputs and bundled weights to compare with the paper.

## Conversion settings

- Detector/tracker: YOLO26l/BoT-SORT, 384×640, classes 2/5/7, confidence 0.25, IoU 0.70, stationary-camera GMC disabled.
- Border filter: three consecutive boxes clear the 3-pixel and 0.01 relative margin.
- LUMPI windows: 441.5 s; M6: 360 s.
- Ko-PER: concatenate four segments on the earliest camera epoch, offset frame indices and join adjacent annotation identities. Convert the front-bumper annotation to the footprint center using half the vehicle length and annotated heading.
- Synthehicle: use the release's tight boxes and road-plane calibration. 3-D annotations provide evaluation references.
- Synthehicle RGB input: `out_rgb/video.mp4`, numbered JPEG/PNG frames in `out_rgb/`, or `<camera>/video.avi`, in that priority order.

## Split and normalization

`prepare.py --action split` sorts unique detector timestamps. The first `round(0.60 N)` timestamps form training, the next through `round(0.70 N)` form validation, and the rest form test. All observations at one timestamp share a split. `--action verify` compares regenerated keys with the archive; split files are written to `results/prepared/`.

GT attachment is evaluation-only. Pair mining uses detector geometry and train/validation keys; training reads the generated pair arrays. Feature normalization is specified in [implementation reference](implementation.md#model-and-features).
