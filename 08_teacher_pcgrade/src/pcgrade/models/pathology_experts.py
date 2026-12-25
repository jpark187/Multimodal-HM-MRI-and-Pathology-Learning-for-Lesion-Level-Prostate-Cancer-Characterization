"""Pathology experts of the teacher: two descriptions of a tumour's tile bag, each fitted on training tumours only.

TileSpace standardises the slide-normalised HistoEncoder tile features and reduces them by PCA fitted on a sample
of training tiles.
TissuePrototypes (unsupervised): the share of the tumour's tiles in each of 16 k-means tissue clusters, as centred
log ratios.
GleasonPatternMIL (supervised): a small tile network gives each tile a probability of Gleason pattern >= 4 and is
trained so that each tumour's mean falls in the interval its Gleason pair allows (3+3 below 5 %, 3+4 5 to 50 %,
4+3 50 to 95 %, >= 4+4 above 90 %). The tumour is described by the logits of its mean pattern-4 share and of its share
of tiles above 0.5. `cross_fitted` gives training tumours values from models fitted without their own patient.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from torch import nn

from pcgrade.features.pathology_tiles import TumourBags

N_PROTOTYPES, PROTOTYPE_DIM, PATTERN_DIM, PATTERN_HIDDEN = 16, 32, 64, 32
EPOCHS, LR, WD, TILES_PER_STEP = 300, 3e-3, 1e-3, 256
N_INNER = 4


def logit(p, eps=1e-4):
    p = np.clip(p, eps, 1 - eps)
    return np.log(p / (1 - p))


def sample_tiles(bags: TumourBags, rows, n: int, rng) -> list:
    out = []
    for t in rows:
        idx = bags.tile_index[t]
        out.append(idx if len(idx) <= n else rng.choice(idx, n, replace=False))
    return out


class TileSpace:
    """Standardise + PCA of tile features, fitted on up to 100,000 training tiles (at most 2,000 per tumour)."""

    def __init__(self, bags: TumourBags, rows, dim: int, seed: int):
        rng = np.random.default_rng(seed)
        idx = np.concatenate(sample_tiles(bags, rows, 2000, rng))
        if len(idx) > 100_000:
            idx = rng.choice(idx, 100_000, replace=False)
        self.scaler = StandardScaler().fit(bags.tiles[idx])
        self.pca = PCA(dim, svd_solver="randomized", random_state=seed).fit(self.scaler.transform(bags.tiles[idx]))

    def __call__(self, x: np.ndarray) -> np.ndarray:
        z = self.pca.transform(self.scaler.transform(x))
        return (z / np.sqrt(self.pca.explained_variance_[:1])).astype(np.float32)


class TissuePrototypes:
    supervised = False

    def fit(self, bags: TumourBags, tumours: pd.DataFrame, rows, seed: int):
        self.space = TileSpace(bags, rows, PROTOTYPE_DIM, seed)
        idx = np.concatenate(sample_tiles(bags, rows, 1000, np.random.default_rng(seed)))
        self.km = MiniBatchKMeans(N_PROTOTYPES, random_state=seed, n_init=3, batch_size=4096).fit(self.space(bags.tiles[idx]))
        return self

    def transform(self, bags: TumourBags, rows) -> np.ndarray:
        out = []
        for t in rows:
            h = np.bincount(self.km.predict(self.space(bags.tiles_of(t))), minlength=N_PROTOTYPES) + 0.5
            out.append(np.log(h / h.sum()) - np.log(h / h.sum()).mean())
        return np.vstack(out)


def pattern_bounds(primary: int, secondary: int) -> tuple[float, float]:
    """Share of Gleason pattern >= 4 tissue that a tumour's pattern pair allows."""
    if primary >= 4 and secondary >= 4:
        return 0.9, 1.0
    if primary >= 4:
        return 0.5, 0.95
    if secondary >= 4:
        return 0.05, 0.5
    return 0.0, 0.05


def interval_loss(share: torch.Tensor, lo: np.ndarray, hi: np.ndarray, weight: torch.Tensor) -> torch.Tensor:
    """Weighted squared distance, in logit units, of each tumour's pattern-4 share outside its allowed interval."""
    z = torch.log(share / (1 - share))
    lo_z, hi_z = torch.tensor(logit(lo)), torch.tensor(logit(hi))
    below = torch.relu(lo_z - z) ** 2 * torch.tensor(lo > 0)
    above = torch.relu(z - hi_z) ** 2 * torch.tensor(hi < 1)
    return (weight * (below + above)).sum()


def segment_mean(v: torch.Tensor, seg: torch.Tensor, n: int) -> torch.Tensor:
    s = torch.zeros(n).index_add_(0, seg, v)
    return s / torch.zeros(n).index_add_(0, seg, torch.ones(len(seg)))


class GleasonPatternMIL:
    supervised = True

    def fit(self, bags: TumourBags, tumours: pd.DataFrame, rows, seed: int):
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        self.space = TileSpace(bags, rows, PATTERN_DIM, seed)
        tm = tumours.iloc[rows]
        lo, hi = map(np.array, zip(*[pattern_bounds(int(p), int(s)) for p, s in zip(tm.gs_primary, tm.gs_secondary)]))
        cls = tm.gs_class.to_numpy(int)
        w = torch.tensor(1.0 / np.bincount(cls)[cls], dtype=torch.float32)
        w = w / w.sum()
        bag_x = [torch.tensor(self.space(bags.tiles_of(t))) for t in rows]
        self.head = nn.Sequential(nn.Linear(PATTERN_DIM, PATTERN_HIDDEN), nn.ReLU(), nn.Dropout(0.25),
                                  nn.Linear(PATTERN_HIDDEN, 1))
        opt = torch.optim.Adam(self.head.parameters(), lr=LR, weight_decay=WD)
        for _ in range(EPOCHS):
            picks = [b[torch.from_numpy(rng.choice(len(b), min(len(b), TILES_PER_STEP), replace=False))] for b in bag_x]
            seg = torch.cat([torch.full((len(p),), i) for i, p in enumerate(picks)])
            prob = torch.sigmoid(self.head(torch.cat(picks)).squeeze(-1))
            loss = interval_loss(segment_mean(prob, seg, len(bag_x)).clamp(1e-4, 1 - 1e-4), lo, hi, w)
            opt.zero_grad()
            loss.backward()
            opt.step()
        self.head.eval()
        return self

    def tile_pattern4(self, bags: TumourBags, t: int) -> np.ndarray:
        """P(pattern >= 4) of each tile of tumour t."""
        with torch.no_grad():
            return torch.sigmoid(self.head(torch.tensor(self.space(bags.tiles_of(t)))).squeeze(-1)).numpy()

    def transform(self, bags: TumourBags, rows) -> np.ndarray:
        out = []
        for t in rows:
            p = self.tile_pattern4(bags, t)
            out.append([logit(p.mean()), logit((p > 0.5).mean())])
        return np.array(out)


def inner_folds(groups: np.ndarray, n: int, seed: int) -> np.ndarray:
    """Inner fold of each row: patients shuffled with the seed and dealt round-robin into n folds."""
    pids = np.array(sorted(set(groups)))
    order = np.random.default_rng(seed).permutation(len(pids))
    fold_of = {p: i % n for i, p in zip(range(len(pids)), pids[order])}
    return np.array([fold_of[g] for g in groups])


def cross_fitted(expert_cls, bags: TumourBags, tumours: pd.DataFrame, train_rows, test_rows, seed: int):
    """Expert values for the training tumours (cross-fitted when the expert is supervised) and the test tumours."""
    full = expert_cls().fit(bags, tumours, train_rows, seed)
    z_test = full.transform(bags, test_rows)
    if not expert_cls.supervised:
        return full.transform(bags, train_rows), z_test
    fold = inner_folds(tumours.patient_id.iloc[train_rows].to_numpy(), N_INNER, seed)
    z_train = np.zeros((len(train_rows), z_test.shape[1]))
    for k in range(N_INNER):
        m = expert_cls().fit(bags, tumours, train_rows[fold != k], seed + 1000 * (k + 1))
        z_train[fold == k] = m.transform(bags, train_rows[fold == k])
    return z_train, z_test
