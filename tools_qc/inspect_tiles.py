"""
inspect_tiles.py

Summarize one slide's tiles.csv (v5.2 layout) and build a contact sheet of
sample tiles, one row per category, so tile quality can be checked at a glance.

Expects:
  <slide_folder>/tiles.csv
  <slide_folder>/tiles/<tile_filename>

Usage:
  python inspect_tiles.py --slide_folder <.../<case_id>/SXX-XXXXX_C10-1_01> \
                          --out <contact_sheet.jpg> [--n 10] [--size 256] [--seed 0]
"""
import csv
import random
import argparse
from pathlib import Path

import cv2
import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--slide_folder", required=True)
p.add_argument("--out", required=True)
p.add_argument("--n", type=int, default=10, help="tiles per row")
p.add_argument("--size", type=int, default=256, help="display size per tile")
p.add_argument("--seed", type=int, default=0)
a = p.parse_args()

folder = Path(a.slide_folder)
rows = list(csv.DictReader(open(folder / "tiles.csv")))
random.seed(a.seed)


def f(r, k):
    return float(r[k])


def b(r, k):
    return str(r[k]).strip().lower() == "true"


# ── Statistics ────────────────────────────────────────────────────────────────
n = len(rows)
print(f"Slide: {folder.name}   tiles: {n}")
for k in ("tissue_fraction", "ink_fraction", "dark_fraction", "pen_fraction"):
    v = np.array([f(r, k) for r in rows])
    q = np.percentile(v, [0, 5, 25, 50, 75, 95, 100])
    print(f"  {k:16s} min/5/25/50/75/95/max: " + " ".join(f"{x:.3f}" for x in q))
for k in ("has_ink", "in_ink_region", "near_stroke"):
    c = sum(b(r, k) for r in rows)
    print(f"  {k:16s} True: {c} ({100 * c / max(n, 1):.1f}%)")
both = sum(b(r, "in_ink_region") and not b(r, "has_ink") for r in rows)
print(f"  in_ink_region but no ink on tile: {both}")

# ── Contact sheet ─────────────────────────────────────────────────────────────
k_ = a.n
groups = [
    ("random", random.sample(rows, min(k_, n))),
    ("inpainted (has_ink)",
     random.sample([r for r in rows if b(r, "has_ink")],
                   min(k_, sum(b(r, "has_ink") for r in rows)))),
    ("lowest tissue kept",
     sorted(rows, key=lambda r: f(r, "tissue_fraction"))[:k_]),
    ("darkest (dark_fraction)",
     sorted(rows, key=lambda r: -f(r, "dark_fraction"))[:k_]),
    ("in ink region, no ink",
     random.sample([r for r in rows if b(r, "in_ink_region") and not b(r, "has_ink")],
                   min(k_, both))),
]

S, pad, label_h = a.size, 4, 28
width = k_ * (S + pad) + pad
sheet_rows = []
for name, sel in groups:
    band = np.full((label_h + S + pad, width, 3), 255, np.uint8)
    cv2.putText(band, f"{name} ({len(sel)})", (pad, 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1, cv2.LINE_AA)
    for i, r in enumerate(sel):
        img = cv2.imread(str(folder / "tiles" / r["tile_filename"]))
        if img is None:
            continue
        img = cv2.resize(img, (S, S), interpolation=cv2.INTER_AREA)
        x = pad + i * (S + pad)
        band[label_h:label_h + S, x:x + S] = img
        txt = f"t{f(r, 'tissue_fraction'):.2f} i{f(r, 'ink_fraction'):.2f}"
        cv2.putText(band, txt, (x + 3, label_h + S - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1, cv2.LINE_AA)
    sheet_rows.append(band)

sheet = np.vstack(sheet_rows)
cv2.imwrite(a.out, sheet, [cv2.IMWRITE_JPEG_QUALITY, 90])
print(f"Contact sheet saved: {a.out}  ({sheet.shape[1]}x{sheet.shape[0]})")
