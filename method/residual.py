"""Shared residual MLP, exact stopped-consensus loss, and camera controls."""
from __future__ import annotations
import numpy as np
import torch
from torch import nn


class ResidualMLP(nn.Module):
    """7 -> 64 -> 64 -> 2, 4,802 parameters, zero initial correction."""
    def __init__(self, bounded=True, max_residual_m=1.0):
        super().__init__()
        self.bounded = bounded
        self.max_residual_m = max_residual_m
        self.net = nn.Sequential(nn.Linear(7, 64), nn.ReLU(inplace=True),
                                 nn.Linear(64, 64), nn.ReLU(inplace=True), nn.Linear(64, 2))
        layers = [m for m in self.net if isinstance(m, nn.Linear)]
        for layer in layers[:-1]:
            nn.init.xavier_uniform_(layer.weight, gain=0.1)
            nn.init.zeros_(layer.bias)
        nn.init.zeros_(layers[-1].weight)
        nn.init.zeros_(layers[-1].bias)

    def forward(self, features):
        raw = self.net(features)
        return self.max_residual_m * torch.tanh(raw) if self.bounded else raw


class CameraCorrection(nn.Module):
    """Two-parameter constant or six-parameter bounded affine camera control."""
    def __init__(self, cameras, affine=False, max_residual_m=1.0):
        super().__init__()
        self.affine = affine
        self.max_residual_m = max_residual_m
        self.bias = nn.Parameter(torch.zeros(len(cameras), 2))
        if affine:
            self.matrix = nn.Parameter(torch.zeros(len(cameras), 2, 2))

    def forward(self, features, camera_indices):
        raw = self.bias[camera_indices]
        if self.affine:
            raw = raw + torch.einsum("nij,nj->ni", self.matrix[camera_indices], features[:, :2])
        return self.max_residual_m * torch.tanh(raw)


def eligible_cameras(cameras, train_ca, train_cb, val_ca, val_cb):
    training = {cameras[int(i)] for side in (train_ca, train_cb) for i in side}
    validation = {cameras[int(i)] for side in (val_ca, val_cb) for i in side}
    return [c for c in cameras if c in training and c in validation]


def consistency_loss(pred_a, pred_b, ka, kb, floor=0.05):
    ca, cb = ka.clamp(0, 1), kb.clamp(0, 1)
    teacher_confidence = torch.maximum(ca, cb)
    wa = teacher_confidence * (1 - ca + floor)
    wb = teacher_confidence * (1 - cb + floor)
    target = ((ca[:, None] * pred_a + cb[:, None] * pred_b) / (ca + cb + 1e-6)[:, None]).detach()
    la = ((pred_a - target) ** 2).sum(dim=1)
    lb = ((pred_b - target) ** 2).sum(dim=1)
    return (wa * la + wb * lb).sum() / (wa + wb).sum().clamp(min=1e-6)


def residual_loss(ra, rb, xa, xb, ka, kb, settings, *, penalties=True):
    """Exact MVC and spatial reductions; the temporal term is added by train.py."""
    mvc = consistency_loss(xa + ra, xb + rb, ka, kb, settings["disagreement_floor"])
    if not penalties:
        return mvc
    ca, cb = ka.clamp(0, 1), kb.clamp(0, 1)
    floor = settings["magnitude_floor"]
    mag = 0.5 * (((ra ** 2).sum(1) * (ca + floor)).sum() / (ca + floor).sum().clamp(min=1e-6)
                 + ((rb ** 2).sum(1) * (cb + floor)).sum() / (cb + floor).sum().clamp(min=1e-6))
    mean = (torch.cat([ra, rb], dim=0).mean(0) ** 2).sum()
    pair_weight = torch.minimum(ca, cb)
    pair = (((0.5 * (ra + rb)) ** 2).sum(1) * pair_weight).sum() / pair_weight.sum().clamp(min=1e-6)
    return mvc + settings["magnitude_weight"] * mag + settings["mean_weight"] * mean + settings["pair_mean_weight"] * pair


def load_mlp(path, *, bounded=True):
    # Shipped files contain tensors and basic metadata only.
    blob = torch.load(path, map_location="cpu", weights_only=True)
    model = ResidualMLP(bounded=bounded, max_residual_m=float(blob.get("max_residual_m", 1.0)))
    model.load_state_dict(blob["state_dict"])
    return model.eval()


def predict_residual(model, features, batch_size=65536):
    out = []
    with torch.inference_mode():
        for start in range(0, len(features), batch_size):
            out.append(model(torch.from_numpy(np.ascontiguousarray(features[start:start + batch_size], dtype=np.float32))).numpy())
    return np.vstack(out).astype(np.float64) if out else np.empty((0, 2))
