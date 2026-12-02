#!/usr/bin/env python3
"""Fine-tune or infer the isolated supervised 3-D reference."""
from __future__ import annotations
import argparse
import json
import os
import shutil
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]

def relax_mmcv_bound():
    """Explicit guard-only compatibility change for the recorded MMCV stack."""
    import importlib.util
    import re
    spec = importlib.util.find_spec("mmdet3d")
    if spec is None or spec.origin is None:
        raise RuntimeError("Install the isolated MMDetection3D environment first")
    path = Path(spec.origin)
    original = path.read_text(encoding="utf-8")
    updated, count = re.subn(r"mmcv_maximum_version\s*=\s*['\"][\d.]+['\"]", "mmcv_maximum_version = '1.8.0'", original, count=1)
    if count != 1:
        raise RuntimeError(f"Unrecognized MMDetection3D version guard: {path}")
    path.write_text(updated, encoding="utf-8")
    print(f"[compatibility] MMCV upper guard updated in {path}", flush=True)


def _boxes_to_list(result) -> list[dict]:
    """Official get_bboxes item: [boxes_tensor(N,9), scores, labels]."""
    boxes, scores, labels = (result[0], result[1], result[2])
    if hasattr(boxes, 'tensor'):
        boxes = boxes.tensor
    boxes = boxes.detach().cpu().numpy()
    scores = scores.detach().cpu().numpy()
    labels = labels.detach().cpu().numpy()
    out = []
    for i in range(len(scores)):
        if float(scores[i]) < SCORE_THRESHOLD:
            continue
        b = boxes[i]
        out.append({'x': float(b[0]), 'y': float(b[1]), 'z': float(b[2]), 'w': float(b[3]), 'l': float(b[4]), 'h': float(b[5]), 'yaw': float(b[6]) if b.shape[0] > 6 else 0.0, 'score': float(scores[i]), 'label': int(labels[i])})
    return out

def train_reference(args) -> None:
    site_root = str((Path(args.data_root) / args.site).resolve())
    out_dir = Path(args.out_root) / args.site
    out_dir.mkdir(parents=True, exist_ok=True)
    H, W = _load_hw(Path(site_root))
    hw = apply_4090_runtime(strict=not args.allow_other_gpu)
    pl.seed_everything(args.seed)
    model = SiteModel(site_root, args.gpus, args.batch_size, H, W)
    if Path(args.ckpt_in).is_file():
        load_pretrained(model.model, Path(args.ckpt_in))
    else:
        raise SystemExit(f'missing official weight {args.ckpt_in}')
    hparams = {'site': args.site, 'config': CONFIG_NAME, 'batch_size': args.batch_size, 'gpus': args.gpus, 'max_epochs': args.max_epochs, 'early_stop': True, 'patience': args.patience, 'rel_delta': args.rel_delta, 'min_epochs': args.min_epochs, 'lr': BASIC_LR_PER_IMG * args.batch_size * max(args.gpus, 1), 'H': H, 'W': W, 'ckpt_in': args.ckpt_in, 'flavor': '4090_sm89', 'hw': hw, 'stack': 'torch1.13.1+cu117 / mmcv-full1.7.1 / mmdet2.28.2 / mmdet3d1.0.0rc5', 'note': '4090 fine-tune R50_140; TF32 off; early-stop on val detection loss'}
    (out_dir / 'hparams.json').write_text(json.dumps(hparams, indent=2), encoding='utf-8')
    ckpt_cb = ModelCheckpoint(dirpath=str(out_dir / 'checkpoints'), filename='best', monitor='val_detection_loss', mode='min', save_top_k=1, save_last=True)
    stopper = ConvergeStop(patience=args.patience, rel_delta=args.rel_delta, min_epochs=min(args.min_epochs, args.max_epochs), out_path=out_dir / 'early_stop.json')
    trainer = pl.Trainer(gpus=args.gpus, max_epochs=args.max_epochs, gradient_clip_val=GRAD_CLIP, callbacks=[ckpt_cb, stopper], default_root_dir=str(out_dir), precision=32, num_sanity_val_steps=0, limit_val_batches=1.0, check_val_every_n_epoch=1)
    trainer.fit(model)
    best_src = ckpt_cb.best_model_path
    best_dst = out_dir / 'checkpoints' / 'best.ckpt'
    if best_src and Path(best_src).is_file():
        if Path(best_src).resolve() != best_dst.resolve():
            shutil.copy2(best_src, best_dst)
        print(f'best ckpt -> {best_dst} (from {best_src})')
    last_ckpt = out_dir / 'checkpoints' / 'last.ckpt'
    print(f'last ckpt  -> {last_ckpt}')
    print(f"early stop -> {out_dir / 'early_stop.json'} ({stopper.reason})")
    hparams['stopped_epoch'] = int(trainer.current_epoch) + 1
    hparams['best_epoch'] = stopper.best_epoch
    hparams['best_val_detection_loss'] = stopper.best
    hparams['stop_reason'] = stopper.reason
    (out_dir / 'hparams.json').write_text(json.dumps(hparams, indent=2), encoding='utf-8')


def infer_reference(args) -> None:
    apply_4090_runtime(strict=not args.allow_other_gpu)
    site_root = Path(args.data_root) / args.site
    H, W = _load_hw(site_root)
    ckpt = resolve_ckpt(Path(args.out_root) / args.site, args.ckpt)
    print(f'infer ckpt -> {ckpt}')
    model = SiteModel(str(site_root.resolve()), args.gpus, args.batch_size, H, W)
    load_pretrained(model.model, ckpt)
    model.eval()
    if torch.cuda.is_available():
        model.cuda()
        model.model.cuda()
    loader = model._loader(args.split, False)
    infos = loader.dataset.infos
    out_path = Path(args.out_root) / args.site / 'detections.jsonl'
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    cursor = 0
    with out_path.open('w', encoding='utf-8') as f:
        with torch.no_grad():
            for batch in loader:
                sweep_imgs, mats, _, img_metas = batch[:4]
                if torch.cuda.is_available():
                    sweep_imgs = sweep_imgs.cuda()
                    mats = {k: v.cuda() for k, v in mats.items()}
                preds = model.model(sweep_imgs, mats)
                results = model.model.get_bboxes(preds, img_metas)
                for i, res in enumerate(results):
                    token = infos[cursor]['sample_token'] if cursor < len(infos) else None
                    cursor += 1
                    rec = {'site': args.site, 'sample_token': token, 'boxes_lidar': _boxes_to_list(res)}
                    f.write(json.dumps(rec) + '\n')
                    n += 1
    print(f'wrote {n} samples -> {out_path}')

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--action', choices=('train', 'infer'), required=True)
    parser.add_argument('--site', choices=('lumpi_M6', 'lumpi_M3', 'synth_Town05_O_day'), required=True)
    parser.add_argument('--official-root', type=Path, default=Path(os.environ.get('BEVHEIGHT_ROOT', ROOT / 'results/bevheight/vendor/BEVHeight')))
    parser.add_argument('--data-root', type=Path, default=ROOT / 'results/bevheight/packs')
    parser.add_argument('--out-root', type=Path, default=ROOT / 'results/bevheight/predictions')
    parser.add_argument('--ckpt-in', default=str(ROOT / 'data/models/R50_140.pth'))
    parser.add_argument('--ckpt')
    parser.add_argument('--gpus', type=int, default=1)
    parser.add_argument('--batch-size', type=int, default=2)
    parser.add_argument('--max-epochs', type=int, default=20)
    parser.add_argument('--patience', type=int, default=3)
    parser.add_argument('--rel-delta', type=float, default=0.01)
    parser.add_argument('--min-epochs', type=int, default=3)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--split', choices=('test', 'val'), default='test')
    parser.add_argument('--allow-other-gpu', action='store_true', help='record a separate hardware variant of the RTX 4090 experiment')
    parser.add_argument('--relax-mmcv-bound', action='store_true', help='explicitly apply the old MMDetection3D guard-only patch for MMCV 1.7.1')
    args = parser.parse_args()
    if not (args.official_root / 'models/bev_height.py').is_file():
        parser.error('Set --official-root to the official BEVHeight checkout; see README.md')
    sys.path.insert(0, str(args.official_root.resolve()))
    if args.relax_mmcv_bound:
        relax_mmcv_bound()
    global torch, pl, ModelCheckpoint, SiteModel, _load_hw, load_pretrained, resolve_ckpt, apply_4090_runtime, ConvergeStop
    global CONFIG_NAME, BASIC_LR_PER_IMG, GRAD_CLIP, SCORE_THRESHOLD
    import torch
    import pytorch_lightning as pl
    from pytorch_lightning.callbacks import ModelCheckpoint
    from network import (SiteModel, _load_hw, load_pretrained, resolve_ckpt, apply_4090_runtime, ConvergeStop)
    from settings import CONFIG_NAME, BASIC_LR_PER_IMG, GRAD_CLIP, SCORE_THRESHOLD
    (train_reference if args.action == 'train' else infer_reference)(args)

if __name__ == '__main__':
    main()
