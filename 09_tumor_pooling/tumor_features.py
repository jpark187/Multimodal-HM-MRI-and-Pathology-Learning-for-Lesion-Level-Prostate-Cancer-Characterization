"""
tumor_features.py - one pathology feature vector per tumour, joined to the MRI lesions.

1. Reads the tile table (one row per tile: patient_id, slide, cx, cy, label, tumor_id, Gleason
   columns). Only label == 'tumor' rows with a tumor_id are used (boundary, unassigned and
   ungraded tiles are left out).
2. Joins each tumour tile to its HistoEncoder features by slide and tile centre
   (cx, cy == loc_x, loc_y in the feature .npz) and reports the join rate.
3. Averages the features of every tumour's tiles across all its slides (mean pooling), keeping
   tile and slide counts and the per-slide means (for later attention / multiple-instance models).
4. Joins the tumours to lesion_tumor_matches.csv on path_tumor_id: one row per MRI lesion in a
   labelled tier, with its pathology vector (if the tumour has tiles) and Gleason targets.

Outputs (in --out_dir):
  tumor_features.npz   tumor_ids, features (n_tumors x 1152, float32), n_tiles, n_tiles_blurred,
                       per-slide means, min_sharpness (cut-off used; NaN if no blur filter)
  tumor_features.csv   one row per tumour: counts, slides, Gleason, consistency checks
  lesion_table.csv     one row per MRI lesion (labelled tiers): lesion_id, path_tumor_id, tier,
                       Gleason targets, has_path_features, n_path_tiles, n_path_tiles_blurred,
                       feature_row
  blur_exclusions.csv  (with the blur filter) tiles before and after, per tumour

Tile counts:
  n_tiles / n_path_tiles                  every tumour tile in the tile table, blurred or not: the
                                          tumour's full extent, so use this for size.
  n_tiles_blurred / n_path_tiles_blurred  tiles left out by the blur filter (0 without it).
  The vector averages n_tiles - n_tiles_blurred tiles (the script stops if any tile lacks features,
  so that holds exactly). slide_n_tiles in the .npz counts the tiles averaged per slide.
Usage:
  python tumor_features.py --tiles <lesion_tiles.csv> --features_dir <shared>/features/256px_256um \
      --matches <shared>/labels/lesion_tumor_matches.csv --out_dir <shared>/labels/tumor_features
"""
import argparse
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from blur_filter import describe, drop_blurred  # noqa: E402

LABELLED = ["gold", "high", "likely"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tiles", required=True)
    p.add_argument("--features_dir", required=True)
    p.add_argument("--matches", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--labelled_tiers", nargs="+", default=LABELLED)
    p.add_argument("--sharpness_dir", default=None, help="per-slide CSVs from blur_score.py")
    p.add_argument("--min_sharpness", type=float, default=None,
                   help="leave out tumour tiles whose sharpness is below this (out of focus)")
    a = p.parse_args()

    t = pd.read_csv(a.tiles, dtype={"tumor_id": str, "outline_name": str}, low_memory=False)
    tum = t[(t.label == "tumor") & t.tumor_id.notna()].copy()
    print(f"tile table: {len(t):,} tiles | tumour tiles with an id: {len(tum):,} | tumours: {tum.tumor_id.nunique()}")

    before_all = tum.groupby("tumor_id").size()   # full tumour extent, before any filtering
    blurred_n = pd.Series(0, index=before_all.index)
    if a.sharpness_dir and a.min_sharpness is not None:
        tum, stats = drop_blurred(tum, a.sharpness_dir, a.min_sharpness)
        kept = tum.groupby("tumor_id").size().reindex(before_all.index, fill_value=0)
        lost = 1 - kept / before_all
        blurred_n = before_all - kept
        print(describe(stats, a.min_sharpness, "tumour tiles")
              + f"; tumours losing > 50% of tiles: {int((lost > 0.5).sum())}; losing all: {int((kept == 0).sum())}")
        Path(a.out_dir).mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"path_tumor_id": before_all.index, "tiles_before": before_all.values,
                      "tiles_kept": kept.values, "share_left_out": lost.round(3).values}
                     ).to_csv(Path(a.out_dir) / "blur_exclusions.csv", index=False)

    feat_files = {f.stem: f for f in Path(a.features_dir).glob("*/*.npz")}
    sums, counts = defaultdict(lambda: None), defaultdict(int)
    per_slide = {}                      # (tumor_id, slide) -> mean vector
    joined, missing_slides, missing_tiles = 0, [], 0
    for slide, g in tum.groupby("slide"):
        f = feat_files.get(slide)
        if f is None:
            missing_slides.append(slide)
            continue
        d = np.load(f)
        index = {(int(x), int(y)): i for i, (x, y) in enumerate(zip(d["loc_x"], d["loc_y"]))}
        feats = d["features"]
        rows = [index.get((int(x), int(y)), -1) for x, y in zip(g.cx, g.cy)]
        g = g.assign(row=rows)
        missing_tiles += int((g.row < 0).sum())
        g = g[g.row >= 0]
        joined += len(g)
        for tid, gg in g.groupby("tumor_id"):
            v = feats[gg.row.to_numpy()].astype(np.float64)
            s = v.sum(0)
            sums[tid] = s if sums[tid] is None else sums[tid] + s
            counts[tid] += len(v)
            per_slide[(tid, slide)] = (v.mean(0).astype(np.float32), len(v))

    print(f"joined to features: {joined:,} of {len(tum):,} tumour tiles ({joined / max(len(tum), 1):.1%})"
          f" | tiles without a feature row: {missing_tiles:,} | slides without a feature file: {len(missing_slides)}")
    for s in missing_slides[:10]:
        print("  no features for slide:", s)
    if missing_tiles or missing_slides:
        raise SystemExit("some tumour tiles have no features, so n_tiles - n_tiles_blurred would not be the "
                         "number of tiles averaged; fix the feature extraction first")

    ids = sorted(k for k in counts if counts[k] > 0)
    X = np.stack([(sums[k] / counts[k]).astype(np.float32) for k in ids]) if ids else np.zeros((0, 0), np.float32)

    gl_cols = [c for c in ("gleason_primary", "gleason_secondary", "grade_group") if c in tum]
    meta = []
    for k in ids:
        g = tum[tum.tumor_id == k]
        row = {"path_tumor_id": k, "patient_id": g.patient_id.iloc[0],
               "n_tiles": int(before_all[k]), "n_tiles_blurred": int(blurred_n[k]),
               "n_slides": g.slide.nunique(), "slides": "|".join(sorted(g.slide.unique()))}
        for c in gl_cols:
            vals = g[c].dropna().unique()
            row[c] = vals[0] if len(vals) == 1 else np.nan
            row[f"{c}_consistent"] = len(vals) <= 1
        meta.append(row)
    meta = pd.DataFrame(meta)

    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    ps_keys = sorted(per_slide)
    np.savez(out / "tumor_features.npz", tumor_ids=np.array(ids), features=X,
             n_tiles=np.array([int(before_all[k]) for k in ids]),
             n_tiles_blurred=np.array([int(blurred_n[k]) for k in ids]),
             min_sharpness=np.float64(a.min_sharpness if (a.sharpness_dir and a.min_sharpness is not None)
                                      else np.nan),
             slide_tumor_ids=np.array([k[0] for k in ps_keys]), slide_names=np.array([k[1] for k in ps_keys]),
             slide_features=np.stack([per_slide[k][0] for k in ps_keys]) if ps_keys else np.zeros((0, 0), np.float32),
             slide_n_tiles=np.array([per_slide[k][1] for k in ps_keys]))
    meta.to_csv(out / "tumor_features.csv", index=False)
    bad = meta[~meta[[f"{c}_consistent" for c in gl_cols]].all(axis=1)] if gl_cols else meta.iloc[0:0]
    print(f"tumours with features: {len(ids)} | vector length: {X.shape[1] if X.size else 0}"
          f" | tumours with inconsistent Gleason across tiles: {len(bad)}")

    m = pd.read_csv(a.matches)
    lab = m[m.match_tier.isin(a.labelled_tiers)].copy()
    row_of = {k: i for i, k in enumerate(ids)}
    lab["has_path_features"] = lab.path_tumor_id.isin(row_of)
    lab["feature_row"] = lab.path_tumor_id.map(row_of).astype("Int64")
    # from the tile table, so a tumour whose tiles were all blurred still gets its true size
    lab["n_path_tiles"] = lab.path_tumor_id.map(before_all).astype("Int64")
    lab["n_path_tiles_blurred"] = lab.path_tumor_id.map(blurred_n).astype("Int64")
    keep = ["lesion_id", "patient_id", "cancer_number", "path_tumor_id", "match_tier", "gs_pair", "gs_sum",
            "gs_class", "gs_ge7", "gs_ge4p3", "gg_derived", "has_path_features", "n_path_tiles",
            "n_path_tiles_blurred", "feature_row"]
    lab[[c for c in keep if c in lab]].to_csv(out / "lesion_table.csv", index=False)

    in_subset = lab.patient_id.isin(set(meta.patient_id))
    print(f"MRI lesions in labelled tiers: {len(lab)} | from patients in this batch: {int(in_subset.sum())}"
          f" | with pathology features: {int(lab.has_path_features.sum())}")
    miss = lab[in_subset & ~lab.has_path_features]
    if len(miss):
        print(f"  lesions in this batch whose tumour has no tiles: {len(miss)} "
              f"(e.g. {', '.join(miss.path_tumor_id.astype(str).head(5))})")
    print(f"-> {out}/tumor_features.npz, tumor_features.csv, lesion_table.csv")


if __name__ == "__main__":
    main()
