"""HM-MRI proxy encoder: a voxel MLP trained to tell cancer-ROI voxels from benign/gland voxels, used as a lesion descriptor.

voxel_inputs builds the patient-normalised voxel signal (15 log decay ratios of the b x TE signal, log S0 relative to
the gland, 3 compartment fractions v_ep/v_st/v_lu); fit_encoder trains the MLP (19 -> 32 -> 8 -> 1) on training-fold
patients only; lesion_descriptor summarises the 8 embedding dimensions and the cancer probability inside one ROI
(mean, std, p90 of each, plus the fraction of voxels with probability > 0.5: 28 numbers).
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

HIDDEN, EMB, EPOCHS, BATCH, LR, WD, PER_CLASS = 32, 8, 20, 512, 1e-3, 1e-4, 400
N_DESCRIPTOR = 28


def voxel_inputs(signal: np.ndarray, fits: np.ndarray, gland: np.ndarray) -> np.ndarray:
    """(n,16) raw signal + (n,>=3) fits -> (n,19) patient-normalised inputs."""
    s = np.maximum(signal.astype(np.float64), 1.0)
    ref = gland if gland.any() else np.ones(len(s), bool)
    ratios = np.log(s[:, 1:] / s[:, :1])
    s0 = np.log(s[:, :1] / np.median(s[ref, 0]))
    f = fits[:, :3].astype(np.float64)
    med = np.nanmedian(np.where(ref[:, None], f, np.nan), axis=0)
    x = np.hstack([ratios, s0, np.where(np.isnan(f), np.nan_to_num(med), f)])
    return (x - np.median(x[ref], axis=0)).astype(np.float32)


def proxy_labels(cancer: np.ndarray, benign: np.ndarray, gland: np.ndarray) -> np.ndarray:
    """1 = cancer ROI, 0 = benign ROI or gland-not-cancer, -1 = unused."""
    y = np.full(len(cancer), -1, np.int8)
    y[(benign | gland) & (cancer == 0)] = 0
    y[cancer > 0] = 1
    return y


class ProxyMLP(nn.Module):
    def __init__(self, n_in: int):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(n_in, HIDDEN), nn.ReLU(), nn.Linear(HIDDEN, EMB), nn.ReLU())
        self.head = nn.Linear(EMB, 1)

    def forward(self, x):
        z = self.enc(x)
        return z, self.head(z).squeeze(-1)


def sample_training(xs: list, ys: list, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """At most PER_CLASS voxels per class per patient."""
    rng = np.random.default_rng(seed)
    X, Y = [], []
    for x, y in zip(xs, ys):
        for c in (0, 1):
            idx = np.flatnonzero(y == c)
            idx = rng.choice(idx, min(PER_CLASS, len(idx)), replace=False) if len(idx) else idx
            X.append(x[idx])
            Y.append(np.full(len(idx), c, np.float32))
    return np.vstack(X), np.concatenate(Y)


def fit_encoder(xs: list, ys: list, seed: int, epochs: int = EPOCHS):
    """Returns (model, mean, std) trained on the proxy task."""
    X, Y = sample_training(xs, ys, seed)
    mu, sd = X.mean(0), X.std(0) + 1e-6
    torch.manual_seed(seed)
    model = ProxyMLP(X.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WD)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor((Y == 0).sum() / max((Y == 1).sum(), 1)))
    Xt, Yt = torch.from_numpy((X - mu) / sd), torch.from_numpy(Y)
    gen = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        for b in torch.randperm(len(Xt), generator=gen).split(BATCH):
            opt.zero_grad()
            loss_fn(model(Xt[b])[1], Yt[b]).backward()
            opt.step()
    return model.eval(), mu, sd


def encode(enc, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    model, mu, sd = enc
    with torch.no_grad():
        z, logit = model(torch.from_numpy((x - mu) / sd))
    return z.numpy(), torch.sigmoid(logit).numpy()


def lesion_descriptor(z: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Mean, std and p90 of the 8 embedding dims and the probability, plus frac(p > 0.5): 28 numbers."""
    a = np.column_stack([z, p])
    return np.concatenate([a.mean(0), a.std(0), np.quantile(a, 0.9, axis=0), [(p > 0.5).mean()]])
