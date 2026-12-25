"""
cluster_check.py - sanity check that HistoEncoder features are meaningful.

Groups one slide's tiles into k clusters by their features, then saves:
  <out>_map.png      the slide, one square per tile, coloured by cluster
  <out>_tiles.jpg    one row per cluster with random example tiles

If the features work, each cluster should be one kind of tissue (stroma,
benign glands, tumour, edge/fat, ...) and clusters should form coherent
regions on the map rather than random speckle.

Usage:
  python cluster_check.py --features <slide>.npz --meta <slide>.json --out <prefix> [--k 8]
Needs only numpy + OpenCV (+ tfrecord_inspect.py in the same folder for tiles).
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tfrecord_inspect import parse_example, decode_image  # noqa: E402

COLORS = [(230, 25, 75), (60, 180, 75), (255, 225, 25), (0, 130, 200), (245, 130, 48),
          (145, 30, 180), (70, 240, 240), (240, 50, 230), (210, 245, 60), (250, 190, 212),
          (0, 128, 128), (170, 110, 40)]


def pca(x, dims):
    x = x - x.mean(0)
    _, _, vt = np.linalg.svd(x[np.random.default_rng(0).choice(len(x), min(len(x), 5000), False)],
                             full_matrices=False)
    return x @ vt[:dims].T


def kmeans(x, k, n_init=5, iters=50):
    """Best of n_init k-means++ runs (lowest within-cluster distance)."""
    best, best_cost = None, np.inf
    for seed in range(n_init):
        lab, cost = _kmeans_once(x, k, iters, seed)
        if cost < best_cost:
            best, best_cost = lab, cost
    return best


def _kmeans_once(x, k, iters, seed):
    rng = np.random.default_rng(seed)
    c = x[rng.choice(len(x), 1)]                      # k-means++ initialisation
    for _ in range(1, k):
        d = ((x[:, None, :] - c[None]) ** 2).sum(-1).min(1)
        c = np.vstack([c, x[rng.choice(len(x), p=d / d.sum())]])
    for _ in range(iters):
        lab = ((x[:, None, :] - c[None]) ** 2).sum(-1).argmin(1)
        new = np.array([x[lab == j].mean(0) if (lab == j).any() else c[j] for j in range(k)])
        if np.allclose(new, c):
            break
        c = new
    cost = ((x - c[lab]) ** 2).sum()
    return lab, cost


def tfrecord_offsets(path):
    import struct
    offs = []
    with open(path, "rb") as f:
        pos = 0
        while True:
            h = f.read(8)
            if not h:
                break
            (n,) = struct.unpack("<Q", h)
            offs.append((pos + 12, n))
            f.seek(n + 8, 1)
            pos += 8 + 4 + n + 4
    return offs


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--features", required=True)
    p.add_argument("--meta", required=True)
    p.add_argument("--out", required=True, help="output prefix")
    p.add_argument("--k", type=int, default=8)
    p.add_argument("--per_cluster", type=int, default=8)
    a = p.parse_args()

    d = np.load(a.features)
    m = json.loads(open(a.meta).read())
    feats = d["features"].astype(np.float32)
    x0, y0 = d["x0"], d["y0"]
    size0 = int(m["tile_size_level0_px"])
    print(f"{m['slide_name']}: {feats.shape[0]} tiles x {feats.shape[1]} features")
    print(f"  NaN/inf: {int((~np.isfinite(feats)).sum())} | feature std (mean over dims): "
          f"{feats.std(0).mean():.4f}")

    z = pca(feats, 50)
    lab = kmeans(z, a.k)
    counts = np.bincount(lab, minlength=a.k)
    print("  cluster sizes: " + ", ".join(f"{j}:{c}" for j, c in enumerate(counts)))

    # Map: one pixel-block per tile, coloured by cluster
    gx, gy = (x0 // size0).astype(int), (y0 // size0).astype(int)
    gx -= gx.min(); gy -= gy.min()
    cell = max(2, int(1600 / max(gx.max() + 1, gy.max() + 1)))
    img = np.full(((gy.max() + 1) * cell, (gx.max() + 1) * cell, 3), 255, np.uint8)
    for i in range(len(lab)):
        img[gy[i] * cell:(gy[i] + 1) * cell, gx[i] * cell:(gx[i] + 1) * cell] = COLORS[lab[i] % 12]
    legend_h = 30
    leg = np.full((legend_h, img.shape[1], 3), 255, np.uint8)
    for j in range(a.k):
        x = 10 + j * 110
        if x + 100 > leg.shape[1]:
            break
        cv2.rectangle(leg, (x, 8), (x + 18, 24), COLORS[j % 12], -1)
        cv2.putText(leg, f"{j} (n={counts[j]})", (x + 22, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                    (0, 0, 0), 1)
    cv2.imwrite(a.out + "_map.png", cv2.cvtColor(np.vstack([leg, img]), cv2.COLOR_RGB2BGR))

    # Example tiles per cluster
    offs = tfrecord_offsets(m["tfrecord"])
    rng = np.random.default_rng(0)
    S = 160
    rows = []
    with open(m["tfrecord"], "rb") as fh:
        for j in range(a.k):
            idx = np.where(lab == j)[0]
            pick = rng.choice(idx, min(a.per_cluster, len(idx)), replace=False) if len(idx) else []
            row = np.full((S + 8, a.per_cluster * (S + 4) + 70, 3), 255, np.uint8)
            cv2.rectangle(row, (4, 4), (60, S), COLORS[j % 12], -1)
            cv2.putText(row, str(j), (20, S // 2 + 10), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)
            for t, i in enumerate(pick):
                rec = int(d["record_index"][i])
                fh.seek(offs[rec][0])
                ex, _ = parse_example(fh.read(offs[rec][1]))
                tile = cv2.resize(decode_image(ex["image_raw"][0]), (S, S))
                xs = 70 + t * (S + 4)
                row[4:4 + S, xs:xs + S] = tile
            rows.append(row)
    cv2.imwrite(a.out + "_tiles.jpg", cv2.cvtColor(np.vstack(rows), cv2.COLOR_RGB2BGR),
                [cv2.IMWRITE_JPEG_QUALITY, 90])
    print(f"Saved {a.out}_map.png and {a.out}_tiles.jpg")


if __name__ == "__main__":
    main()
