"""
blur_score.py - score every tile's sharpness so out-of-focus tiles can be left out.

Sharpness = variance of the Laplacian of the tile's greyscale image, measured on tissue
pixels only (near-white background is ignored). Out-of-focus tiles have little fine detail
and score low. Scores are per slide, so they are comparable within and across slides as
long as tiles share the same size and resolution (true for the v7 tiling).

Outputs (in --out_dir):
  <slide>.csv            record_index, loc_x, loc_y, sharpness, tissue_fraction
  done: skipped on rerun unless --overwrite
With --sheet: sharpness_sheet.jpg (random tiles from several sharpness percentiles, to choose
the cut-off by eye) and sharpness_summary.txt (percentiles over all scored tiles).

Usage:
  python blur_score.py --summaries <v7>/summaries --out_dir <shared>/labels/sharpness [--workers 8]
  python blur_score.py --summaries <v7>/summaries --out_dir <shared>/labels/sharpness --sheet
"""
import argparse
import csv
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from he_extract import index_tfrecord, read_image  # noqa: E402

BG = 220


def sharpness(rgb):
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    tissue = ~(rgb > BG).all(axis=2)
    frac = float(tissue.mean())
    if tissue.sum() < 500:
        return np.nan, frac
    lap = cv2.Laplacian(g, cv2.CV_64F, ksize=3)
    return float(lap[tissue].var()), frac


def score_slide(job):
    summ_path, out_dir, overwrite = job
    s = json.loads(Path(summ_path).read_text())
    out = Path(out_dir) / f"{s['slide_name']}.csv"
    if out.exists() and not overwrite:
        return s["slide_name"], "skipped"
    if s.get("status") != "OK" or s.get("mpp", 0) > 1:
        return s["slide_name"], "not scored (status or pixel size)"
    try:
        offs, lens, lx, ly, _ = index_tfrecord(s["tfrecord"])
        tmp = out.with_suffix(".csv.tmp")
        with open(s["tfrecord"], "rb") as fh, open(tmp, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["record_index", "loc_x", "loc_y", "sharpness", "tissue_fraction"])
            for i in range(len(offs)):
                v, frac = sharpness(read_image(s["tfrecord"], int(offs[i]), int(lens[i]), fh))
                w.writerow([i, int(lx[i]), int(ly[i]), round(v, 2) if np.isfinite(v) else "", round(frac, 3)])
        os.replace(tmp, out)
        return s["slide_name"], f"{len(offs)} tiles"
    except Exception as e:
        return s["slide_name"], f"ERROR {e}"


def make_sheet(a):
    import pandas as pd
    files = sorted(Path(a.out_dir).glob("*.csv"))
    summ = {json.loads(p.read_text())["slide_name"]: json.loads(p.read_text())
            for p in Path(a.summaries).glob("*/*.json")}
    d = pd.concat([pd.read_csv(f).assign(slide=f.stem) for f in files], ignore_index=True).dropna(subset=["sharpness"])
    q = [1, 2, 5, 10, 25, 50]
    cut = np.percentile(d.sharpness, q)
    lines = [f"Scored tiles: {len(d):,} from {d.slide.nunique()} slides",
             "Sharpness percentiles: " + ", ".join(f"{p}%: {c:.0f}" for p, c in zip(q, cut))]
    per = d.groupby("slide").sharpness.median().sort_values()
    lines.append("Slides with the lowest median sharpness: " +
                 ", ".join(f"{s} ({v:.0f})" for s, v in per.head(10).items()))
    cache = {}
    S, n, rows = 180, 10, []
    bands = [(0, 1), (1, 2), (2, 5), (5, 10), (10, 25), (45, 55)]
    for lo, hi in bands:
        a_, b_ = np.percentile(d.sharpness, [lo, hi])
        pick = d[(d.sharpness >= a_) & (d.sharpness <= b_)]
        pick = pick.sample(min(n, len(pick)), random_state=lo)
        row = np.full((S + 30, n * (S + 4) + 4, 3), 255, np.uint8)
        cv2.putText(row, f"percentile {lo}-{hi}: sharpness {a_:.0f}-{b_:.0f}", (6, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1, cv2.LINE_AA)
        for k, r in enumerate(pick.itertuples()):
            sm = summ.get(r.slide)
            if sm is None:
                continue
            if r.slide not in cache:
                cache[r.slide] = index_tfrecord(sm["tfrecord"])[:2]
            offs, lens = cache[r.slide]
            img = read_image(sm["tfrecord"], int(offs[r.record_index]), int(lens[r.record_index]))
            row[28:28 + S, 4 + k * (S + 4):4 + k * (S + 4) + S] = cv2.cvtColor(cv2.resize(img, (S, S)), cv2.COLOR_RGB2BGR)
        rows.append(row)
    cv2.imwrite(str(Path(a.out_dir) / "sharpness_sheet.jpg"), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 88])
    text = "\n".join(lines)
    (Path(a.out_dir) / "sharpness_summary.txt").write_text(text + "\n")
    print(text)
    print(f"-> {a.out_dir}/sharpness_sheet.jpg, sharpness_summary.txt")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--summaries", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--workers", type=int, default=max(1, int(os.environ.get("SLURM_CPUS_PER_TASK", 4))))
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--sheet", action="store_true", help="make the percentile sheet from existing scores")
    a = p.parse_args()
    Path(a.out_dir).mkdir(parents=True, exist_ok=True)
    if a.sheet:
        make_sheet(a)
        return
    jobs = [(str(f), a.out_dir, a.overwrite) for f in sorted(Path(a.summaries).glob("*/*.json"))]
    done = 0
    with ProcessPoolExecutor(a.workers) as ex:
        for slide, msg in ex.map(score_slide, jobs):
            done += 1
            if not msg.startswith("skipped"):
                print(f"[{done}/{len(jobs)}] {slide}: {msg}", flush=True)
    print(f"Done: {len(jobs)} slides checked -> {a.out_dir}")


if __name__ == "__main__":
    main()
