"""
feature_preview.py - a picture of what HistoEncoder "sees" on a slide.

Each tile's 1,152 features are reduced to their 3 main directions of variation (PCA) and
shown as red/green/blue: tiles with similar features get similar colours. Saved next to the
slide thumbnail (and, if --labels is given, a tumour/outside label map), plus a 2-D scatter
of the tiles in the first two PCA directions coloured by label.

Colours are only comparable between slides if they share one PCA: pass several slides with
--features a.npz b.npz ... and they are fitted together; otherwise each slide gets its own.

Usage:
  python feature_preview.py --features <slide>.npz [<slide2>.npz ...] --thumb_dir <v7>/debug \
      [--labels_dir <shared>/labels/v7] --out_dir <shared>/diag/feature_previews
"""
import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np

LABEL_BGR = {"tumor": (60, 30, 220), "boundary": (0, 165, 255), "uncertain": (150, 150, 150),
             "outside": (235, 220, 200)}


def pca_fit(X, k=3, sample=20000, seed=0):
    rng = np.random.default_rng(seed)
    S = X[rng.choice(len(X), min(sample, len(X)), replace=False)]
    mu = S.mean(0)
    _, sv, vt = np.linalg.svd(S - mu, full_matrices=False)
    explained = (sv[:k] ** 2) / (sv ** 2).sum()
    return mu, vt[:k], explained


def to_rgb(Z, lo, hi):
    return np.clip((Z - lo) / np.maximum(hi - lo, 1e-9), 0, 1)


def grid(x0, y0, size0):
    return (x0 // size0).astype(int), (y0 // size0).astype(int)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--features", nargs="+", required=True, help="one or more slide .npz files")
    p.add_argument("--thumb_dir", required=True, help="tiling debug folder (<patient>/<slide>/lowres.jpg)")
    p.add_argument("--labels_dir", default=None, help="folder with <slide>.csv from label_tiles.py")
    p.add_argument("--out_dir", required=True)
    p.add_argument("--height", type=int, default=700, help="panel height in pixels")
    a = p.parse_args()

    slides = []
    for f in a.features:
        f = Path(f)
        meta = json.loads(f.with_suffix(".json").read_text())
        d = np.load(f)
        slides.append({"name": meta["slide_name"], "patient": f.parent.name, "X": d["features"].astype(np.float32),
                       "x0": d["x0"], "y0": d["y0"], "rec": d["record_index"],
                       "size0": int(meta["tile_size_level0_px"])})

    allX = np.concatenate([s["X"] for s in slides])
    mu, V, expl = pca_fit(allX)
    Zall = (allX - mu) @ V.T
    lo, hi = np.percentile(Zall, 2, axis=0), np.percentile(Zall, 98, axis=0)
    print(f"PCA fitted on {len(allX):,} tiles from {len(slides)} slide(s); "
          f"the 3 colour directions explain {expl.sum():.0%} of feature variation "
          f"({', '.join(f'{e:.0%}' for e in expl)})")

    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for s in slides:
        Z = (s["X"] - mu) @ V.T
        rgb = to_rgb(Z, lo, hi)
        gx, gy = grid(s["x0"], s["y0"], s["size0"])
        W, H = gx.max() + 1, gy.max() + 1
        fmap = np.full((H, W, 3), 255, np.uint8)
        fmap[gy, gx] = (rgb[:, ::-1] * 255).astype(np.uint8)          # RGB -> BGR

        labels = None
        if a.labels_dir:
            lf = Path(a.labels_dir) / f"{s['name']}.csv"
            if lf.exists():
                lab = {int(r["record_index"]): r["label"] for r in csv.DictReader(open(lf))}
                labels = np.array([lab.get(int(i), "") for i in s["rec"]])
        panels = []

        th = cv2.imread(str(Path(a.thumb_dir) / s["patient"] / s["name"] / "lowres.jpg"))
        if th is not None:
            panels.append(("slide", th))
        panels.append(("HistoEncoder features (PCA colours)", fmap))
        if labels is not None:
            lmap = np.full((H, W, 3), 255, np.uint8)
            for k, c in LABEL_BGR.items():
                m = labels == k
                lmap[gy[m], gx[m]] = c
            panels.append(("labels: tumour red, boundary orange, uncertain grey, outside pale", lmap))

        # match the slide thumbnail's framing: feature grid covers the full slide at tile resolution
        Hh = a.height
        row = []
        for title, img in panels:
            w = int(img.shape[1] * Hh / img.shape[0])
            interp = cv2.INTER_AREA if img is th else cv2.INTER_NEAREST
            im = cv2.resize(img, (w, Hh), interpolation=interp)
            bar = np.full((34, w, 3), 255, np.uint8)
            cv2.putText(bar, title, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
            row += [np.vstack([bar, im]), np.full((Hh + 34, 12, 3), 255, np.uint8)]
        cv2.imwrite(str(out / f"{s['name']}_features.jpg"), np.hstack(row[:-1]), [cv2.IMWRITE_JPEG_QUALITY, 90])

        # scatter of tiles in PCA directions 1-2, coloured by label (or by feature colour)
        S = 600
        sc = np.full((S, S, 3), 255, np.uint8)
        xy = to_rgb(Z[:, :2], lo[:2], hi[:2])
        px = (xy[:, 0] * (S - 20) + 10).astype(int)
        py = ((1 - xy[:, 1]) * (S - 20) + 10).astype(int)
        order = np.argsort(labels == "tumor") if labels is not None else np.arange(len(px))
        for i in order:
            col = LABEL_BGR.get(labels[i], (0, 0, 0)) if labels is not None else tuple(int(v) for v in fmap[gy[i], gx[i]])
            cv2.circle(sc, (px[i], py[i]), 2, col, -1)
        cv2.putText(sc, "tiles in PCA directions 1 (x) and 2 (y)", (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
        cv2.imwrite(str(out / f"{s['name']}_scatter.png"), sc)
        print(f"  {s['name']}: {len(Z):,} tiles -> {s['name']}_features.jpg, {s['name']}_scatter.png")


if __name__ == "__main__":
    main()
