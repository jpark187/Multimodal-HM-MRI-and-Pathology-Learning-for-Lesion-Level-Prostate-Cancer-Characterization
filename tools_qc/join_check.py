"""
join_check.py - join a slide's tile labels with its HistoEncoder features and see how
the labels relate to the feature clusters.

Uses the same PCA + k-means as cluster_check.py (same seeds), so cluster numbers match
that script's map and tile sheet for the same slide and k.

Prints, for each cluster, how many tiles carry each label and the share that are tumor.
Saves <out>_joined.npz (features + labels in one file) and <out>_map.png (left: clusters,
right: labels) for the slide.

Usage:
  python join_check.py --features <slide>.npz --labels <slide>.csv --out <prefix> [--k 8]
"""
import argparse
import csv
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cluster_check import COLORS, kmeans, pca  # noqa: E402

LABEL_COLORS = {"tumor": (220, 30, 60), "boundary": (255, 165, 0),
                "uncertain": (150, 150, 150), "outside": (200, 220, 240)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--features", required=True)
    p.add_argument("--labels", required=True, help="CSV from label_tiles.py (run with --features)")
    p.add_argument("--out", required=True)
    p.add_argument("--k", type=int, default=8)
    a = p.parse_args()

    d = np.load(a.features)
    feats = d["features"].astype(np.float32)
    rec = d["record_index"]
    rows = list(csv.DictReader(open(a.labels)))
    lab_rec = np.array([int(r["record_index"]) for r in rows])
    if len(rows) != len(rec) or not np.array_equal(lab_rec, rec):
        sys.exit("Labels and features are not aligned. Run label_tiles.py with --features pointing "
                 "at this same .npz, so both use the same tiles in the same order.")
    labels = np.array([r["label"] for r in rows])
    region = np.array([r["region_name"] for r in rows])
    x0, y0 = d["x0"], d["y0"]
    print(f"{len(rec)} tiles aligned | " +
          " | ".join(f"{k} {(labels == k).sum()}" for k in LABEL_COLORS))

    clus = kmeans(pca(feats, 50), a.k)
    print(f"\n{'cluster':>7} {'tiles':>7} {'tumor':>7} {'bound.':>7} {'uncert.':>7} {'outside':>8} {'% tumor':>8}")
    for j in range(a.k):
        m = clus == j
        t = (labels[m] == "tumor").sum()
        known = t + (labels[m] == "outside").sum()
        pct = 100 * t / known if known else float("nan")
        print(f"{j:>7} {m.sum():>7} {t:>7} {(labels[m] == 'boundary').sum():>7} "
              f"{(labels[m] == 'uncertain').sum():>7} {(labels[m] == 'outside').sum():>8} {pct:>7.0f}%")
    overall = 100 * (labels == "tumor").sum() / max(((labels == "tumor") | (labels == "outside")).sum(), 1)
    print(f"\nOverall tumor share (tumor vs outside tiles): {overall:.0f}%. Clusters well above this "
          f"lean tumor; clusters well below lean normal.")

    np.savez(a.out + "_joined.npz", features=feats, record_index=rec, x0=x0, y0=y0,
             label=labels, region_name=region, cluster=clus)

    size0 = int(np.median(np.diff(np.unique(x0)))) if len(np.unique(x0)) > 1 else 1
    gx, gy = (x0 - x0.min()) // size0, (y0 - y0.min()) // size0
    cell = max(2, int(900 / max(gx.max() + 1, gy.max() + 1)))
    H, W = (gy.max() + 1) * cell, (gx.max() + 1) * cell
    left = np.full((H, W, 3), 255, np.uint8)
    right = np.full((H, W, 3), 255, np.uint8)
    for i in range(len(rec)):
        ys, xs = slice(gy[i] * cell, (gy[i] + 1) * cell), slice(gx[i] * cell, (gx[i] + 1) * cell)
        left[ys, xs] = COLORS[clus[i] % len(COLORS)]
        right[ys, xs] = LABEL_COLORS.get(labels[i], (0, 0, 0))
    img = np.hstack([left, np.full((H, 20, 3), 255, np.uint8), right])
    bar = np.full((40, img.shape[1], 3), 255, np.uint8)
    cv2.putText(bar, "clusters", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
    cv2.putText(bar, "labels: tumor red, boundary orange, uncertain grey, outside pale blue",
                (W + 30, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)
    cv2.imwrite(a.out + "_map.png", cv2.cvtColor(np.vstack([bar, img]), cv2.COLOR_RGB2BGR))
    print(f"Saved {a.out}_joined.npz and {a.out}_map.png")


if __name__ == "__main__":
    main()
