#!/usr/bin/env python3
"""Train the shared residual and paper controls from frozen causal pairs."""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import torch
from protocol import common_arguments, selected_sites, load_config, write_json, read_json
from method.residual import ResidualMLP, CameraCorrection, eligible_cameras, residual_loss

MODELS = ("hsg_srl", "constant", "affine", "penalties_only", "bound_only", "mvc_only")


def train_site(site, args, config):
    source = args.pairs_root / site
    arrays = np.load(source / "pairs.npz")
    meta = read_json(source / "pairs.json")
    cameras = meta["cameras"]
    supported = eligible_cameras(cameras, arrays["train_ca"], arrays["train_cb"], arrays["val_ca"], arrays["val_cb"])
    destination = args.output / "trained" / site
    support = {**meta, "eligible_cameras": supported, "config": config}
    write_json(destination / "support.json", support)
    if not supported:
        print(f"[train] {site}: HSG fallback, no camera in both retained pools", flush=True)
        return
    settings = config["training"]
    tensors = {k: torch.from_numpy(arrays[f"train_{k}"].astype(np.int64 if k in ("ca", "cb") else np.float32))
               for k in ("fa", "fb", "xa", "xb", "ka", "kb", "ca", "cb")}
    take = min(config["pairs"]["temporal_reuse"], len(arrays["temp_f0"]))
    t0, t1 = (torch.from_numpy(arrays[k][:take]) for k in ("temp_f0", "temp_f1"))
    count = len(tensors["fa"])
    for name in MODELS if "all" in args.models else args.models:
        control = name in ("constant", "affine")
        penalties = name not in ("bound_only", "mvc_only")
        for seed in args.seeds:
            np.random.seed(seed)
            torch.manual_seed(seed)
            model = CameraCorrection(cameras, affine=name == "affine", max_residual_m=settings["residual_bound_m"]) if control else ResidualMLP(
                bounded=name not in ("penalties_only", "mvc_only"), max_residual_m=settings["residual_bound_m"])
            optimizer = torch.optim.Adam(model.parameters(), lr=settings["learning_rate"])
            model.train()
            for epoch in range(settings["epochs"]):
                order = np.random.permutation(count)
                for start in range(0, count, settings["batch_size"]):
                    indices = torch.from_numpy(order[start:start + settings["batch_size"]].astype(np.int64))
                    a = model(tensors["fa"][indices], tensors["ca"][indices]) if control else model(tensors["fa"][indices])
                    b = model(tensors["fb"][indices], tensors["cb"][indices]) if control else model(tensors["fb"][indices])
                    loss = residual_loss(a, b, tensors["xa"][indices], tensors["xb"][indices], tensors["ka"][indices], tensors["kb"][indices], settings, penalties=penalties)
                    if not control and penalties and take:
                        loss = loss + settings["temporal_weight"] * torch.mean((model(t1) - model(t0)) ** 2)
                    if not torch.isfinite(loss):
                        raise FloatingPointError(f"{site} {name} seed {seed}: nonfinite loss at epoch {epoch + 1}")
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()
            model.eval()
            if control:
                payload = {"site": site, "seed": seed, "cameras": cameras, "S": supported, "trained": True}
                if name == "affine":
                    payload.update(A=model.matrix.detach().numpy().tolist(), b=model.bias.detach().numpy().tolist())
                else:
                    bias = settings["residual_bound_m"] * torch.tanh(model.bias.detach()).numpy()
                    payload["bias_m"] = {c: bias[i].astype(float).tolist() for i, c in enumerate(cameras)}
                write_json(destination / f"{name}_seed{seed}.json", payload)
            else:
                torch.save({"state_dict": model.state_dict(), "cameras": cameras, "in_dim": 7, "seed": seed,
                            "bounded": model.bounded, "max_residual_m": settings["residual_bound_m"]}, destination / f"{name}_seed{seed}.pt")
            print(f"[train] {site} {name} seed {seed}: {settings['epochs']} epochs, S={supported}", flush=True)
    arrays.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    common_arguments(parser)
    parser.add_argument("--pairs-root", type=Path, help="default: <output>/prepared")
    parser.add_argument("--models", nargs="+", choices=("all", *MODELS), default=["hsg_srl"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    args = parser.parse_args()
    args.pairs_root = args.pairs_root or args.output / "prepared"
    config = load_config(args.config)
    torch.set_num_threads(config["training"]["threads"])
    for site in selected_sites(args):
        train_site(site, args, config)


if __name__ == "__main__":
    main()
