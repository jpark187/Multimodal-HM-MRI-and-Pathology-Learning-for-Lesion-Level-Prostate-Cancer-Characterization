"""
blur_filter.py - shared out-of-focus tile filter, so every analysis leaves out the same tiles.

Used by tumor_features.py, embed_eda.py and grade_probe.py. Reads the per-slide sharpness CSVs
written by blur_score.py and drops tiles whose sharpness is below the cut-off. Tiles without a
score (too little tissue to measure, or a slide that was not scored) are kept.

The cut-off used to build the tumour vectors is stored in tumor_features.npz (min_sharpness), and
check_cutoff() warns when another script is run with a different one.
"""
from pathlib import Path

import numpy as np
import pandas as pd


def add_sharpness(df, sharpness_dir):
    """df with slide, cx, cy -> same rows plus a sharpness column (NaN where not scored)."""
    sh, missing = [], 0
    for slide in df.slide.unique():
        f = Path(sharpness_dir) / f"{slide}.csv"
        if f.exists():
            sh.append(pd.read_csv(f, usecols=["loc_x", "loc_y", "sharpness"]).assign(slide=slide))
        else:
            missing += 1
    if not sh:
        return df.assign(sharpness=np.nan), missing
    sh = (pd.concat(sh, ignore_index=True).rename(columns={"loc_x": "cx", "loc_y": "cy"})
          .drop_duplicates(["slide", "cx", "cy"]))
    return df.merge(sh, on=["slide", "cx", "cy"], how="left"), missing


def drop_blurred(df, sharpness_dir, min_sharpness):
    """Returns (df without tiles below min_sharpness, stats). With no cut-off, returns df unchanged."""
    if not sharpness_dir or min_sharpness is None:
        return df, None
    m, missing = add_sharpness(df, sharpness_dir)
    blurred = (m.sharpness < min_sharpness).to_numpy()
    stats = {"tiles": len(m), "blurred": int(blurred.sum()), "unscored": int(m.sharpness.isna().sum()),
             "slides_without_scores": missing}
    return m[~blurred].drop(columns="sharpness"), stats


def add_stats(total, stats):
    """Sum per-slide stats into a running total."""
    if stats:
        for k, v in stats.items():
            total[k] = total.get(k, 0) + v
    return total


def describe(stats, min_sharpness, what="tiles"):
    if not stats:
        return "blur filter: off (all tiles used)"
    share = stats["blurred"] / max(stats["tiles"], 1)
    return (f"blur filter: sharpness < {min_sharpness:g} -> {stats['blurred']:,} {what} left out ({share:.1%}); "
            f"unscored tiles kept: {stats['unscored']:,}; slides without scores: {stats['slides_without_scores']}")


def check_cutoff(tumor_dir, min_sharpness):
    """Warn if the tumour vectors were built with a different cut-off than this run uses."""
    f = Path(tumor_dir) / "tumor_features.npz" if tumor_dir else None
    if f is None or not f.exists():
        return
    d = np.load(f)
    used = float(d["min_sharpness"]) if "min_sharpness" in d.files else None
    used = None if used is None or np.isnan(used) else used
    if used is None and "min_sharpness" not in d.files:
        print("WARNING: tumor_features.npz predates the blur-count update; rerun tumor_features.py "
              "so the cut-off it used is recorded")
    elif used != min_sharpness:
        print(f"WARNING: tumour vectors were built with min_sharpness={used}, but this run uses "
              f"{min_sharpness}. Use the same cut-off everywhere.")
