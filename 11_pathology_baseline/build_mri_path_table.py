"""
build_mri_path_table.py - pair each MRI lesion with its tumour's pathology tile features (IRB <protocol>).

Inputs
  --tiles     labels/lesion_tiles.csv          your tile labels (fixes.csv applied): slide, cx, cy, label,
                                               tumor_id. Only label == 'tumor' tiles are used
                                               (boundary / unassigned / uncertain / overlap excluded).
  --features  <SHARED_DIR>/features/256px_256um  <lab patient>/<slide>.npz with 'features' (N x 1152)
                                               and 'loc_x', 'loc_y' (tile centre, full-res px)
  --report    Tumor Matching Pathology Report.xlsx  sheet 'lesions': Gleason from the review forms
                                               (the ONLY Gleason source used)
  --matches   lesion_tumor_matches.csv         Lam's MRI lesion -> path_tumor_id + match_tier
                                               (his Gleason columns are kept only for comparison)

Joining
  tile (slide, cx, cy) == feature row (slide, loc_x, loc_y)  -> exact, checked per slide
  tumor_id == Lam's path_tumor_id                            -> MRI lesion

Outputs (--out_dir, default labels/mri_path)
  tumor_features.npz   tumor_ids, features (n_tumours x D, mean of the tumour's tiles over all its slides),
                       n_tiles; plus slide_tumor_ids, slide_names, slide_features, slide_n_tiles
                       (mean per tumour per slide)
  lesion_table.csv     one row per IRB <protocol> MRI lesion: match tier, Gleason targets from the report,
                       Lam's gs_pair and whether it agrees, pathology tiles/slides, feature_row,
                       use_for_training (labelled tier + pathology features + >= --min_tiles tiles)
  tumor_summary.csv    one row per pathology tumour: tiles, slides, Gleason, matched MRI lesion(s)
  join_report.txt      tiles matched to features per slide, problems, final counts
  bags/<tumor_id>.npy  (with --save_bags) every tile's feature vector, for MIL models
"""
import argparse
import glob
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

PREFIXES = {"<protocol>": "<cohort>", "<protocol>": "<cohort>"}
LABELLED = {"gold", "high", "likely"}


def patient_id_from_case_id(case_id):
    s = str(case_id).strip().replace("<case_prefix>_", "")
    head, _, num = s.rpartition("-")
    return f"{PREFIXES[head]}_<patient>{int(num):03d}"


def gleason_targets(p, s):
    if pd.isna(p) or pd.isna(s):
        return {}
    p, s = int(p), int(s)
    t = p + s
    gg = 1 if t <= 6 else (2 if (t == 7 and p == 3) else 3 if t == 7 else 4 if t == 8 else 5)
    cls = 0 if t <= 6 else 1 if (t == 7 and p == 3) else 2 if t == 7 else 3
    return {"gs_pair": f"{p}+{s}", "gleason_primary": p, "gleason_secondary": s, "gs_sum": t,
            "gs_class": cls, "gs_ge7": int(t >= 7), "gs_ge4p3": int(cls >= 2), "grade_group": gg}


def read_report(path, prefix):
    df = pd.read_excel(path, sheet_name="lesions").dropna(subset=["case_id", "ca_num"]).reset_index(drop=True)
    df = df[df.case_id.astype(str).str.replace("<case_prefix>_", "").str.startswith(prefix)].reset_index(drop=True)
    p = pd.to_numeric(df.get("gleason_primary", pd.Series(np.nan, index=df.index)), errors="coerce")
    s = pd.to_numeric(df.get("gleason_secondary", pd.Series(np.nan, index=df.index)), errors="coerce")
    if "GS Breakdown" in df.columns:          # fall back to the text column (e.g. "4+3")
        bd = df["GS Breakdown"].astype(str).str.extract(r"(\d)\s*\+\s*(\d)").astype(float)
        p, s = p.fillna(bd[0]), s.fillna(bd[1])
    ids = [f"{patient_id_from_case_id(c)}_t{int(n)}" for c, n in zip(df.case_id, df.ca_num)]
    t = pd.DataFrame([{"path_tumor_id": i, **gleason_targets(a, b)} for i, a, b in zip(ids, p, s)])
    return t.drop_duplicates("path_tumor_id")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tiles", required=True)
    ap.add_argument("--features", required=True)
    ap.add_argument("--report", required=True)
    ap.add_argument("--matches", required=True)
    ap.add_argument("--out_dir", default="labels/mri_path")
    ap.add_argument("--prefix", default="<protocol>", help="cohort to include (IRB <protocol> for now)")
    ap.add_argument("--min_tiles", type=int, default=50)
    ap.add_argument("--save_bags", action="store_true")
    a = ap.parse_args()
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    pid_prefix = PREFIXES[a.prefix]
    log = []

    # 1. tumour tiles (your labels)
    tl = pd.read_csv(a.tiles, usecols=["patient_id", "slide", "cx", "cy", "label", "tumor_id"], low_memory=False)
    tl = tl[(tl.label == "tumor") & tl.tumor_id.notna() & tl.patient_id.str.startswith(pid_prefix)]
    log.append(f"tumour tiles in labels: {len(tl):,} on {tl.slide.nunique()} slides, {tl.tumor_id.nunique()} tumours")

    # 2. features, joined per slide on tile centre
    feat_files = {Path(f).stem: f for f in glob.glob(f"{a.features}/**/*.npz", recursive=True)}
    sums, counts = defaultdict(lambda: 0), defaultdict(int)
    slide_rows, bags = [], defaultdict(list)
    dim = None
    for slide, g in tl.groupby("slide"):
        f = feat_files.get(slide)
        if f is None:
            log.append(f"MISSING feature file: {slide} ({len(g)} tumour tiles skipped)")
            continue
        z = np.load(f)
        X = z["features"]
        dim = X.shape[1]
        key = {(int(x), int(y)): i for i, (x, y) in enumerate(zip(z["loc_x"], z["loc_y"]))}
        idx = [key.get((int(x), int(y)), -1) for x, y in zip(g.cx, g.cy)]
        idx = np.asarray(idx)
        miss = int((idx < 0).sum())
        if miss:
            log.append(f"{slide}: {miss} of {len(g)} tumour tiles have no feature row")
        g = g.assign(row=idx)[idx >= 0]
        for tid, h in g.groupby("tumor_id"):
            v = X[h.row.to_numpy()]
            sums[tid] = sums[tid] + v.sum(0)
            counts[tid] += len(v)
            slide_rows.append((tid, slide, v.mean(0), len(v)))
            if a.save_bags:
                bags[tid].append(v.astype(np.float32))
    tids = sorted(counts)
    F = np.stack([sums[t] / counts[t] for t in tids]).astype(np.float32) if tids else np.zeros((0, 0))
    np.savez(out / "tumor_features.npz", tumor_ids=np.array(tids), features=F,
             n_tiles=np.array([counts[t] for t in tids]),
             slide_tumor_ids=np.array([r[0] for r in slide_rows]), slide_names=np.array([r[1] for r in slide_rows]),
             slide_features=np.stack([r[2] for r in slide_rows]).astype(np.float32) if slide_rows else np.zeros((0, 0)),
             slide_n_tiles=np.array([r[3] for r in slide_rows]))
    if a.save_bags:
        (out / "bags").mkdir(exist_ok=True)
        for t, parts in bags.items():
            np.save(out / "bags" / f"{t}.npy", np.concatenate(parts))
    log.append(f"tumours with features: {len(tids)}, feature dim {dim}, "
               f"tiles joined: {sum(counts.values()):,} of {len(tl):,}")

    # 3. Gleason from the report; MRI matches from Lam
    rep = read_report(a.report, a.prefix)
    m = pd.read_csv(a.matches)
    m = m[m.patient_id.str.startswith(pid_prefix)].copy()
    row_of = {t: i for i, t in enumerate(tids)}
    slides_of = defaultdict(set)
    for t, s, _, _ in slide_rows:
        slides_of[t].add(s)

    lt = m[["lesion_id", "patient_id", "cancer_number", "name", "path_tumor_id", "candidate_tumor",
            "match_tier", "margin"]].copy()
    lt["lam_gs_pair"] = m["gs_pair"]
    lt = lt.merge(rep, on="path_tumor_id", how="left")
    lt["gleason_agrees_with_lam"] = np.where(lt.lam_gs_pair.isna() | lt.gs_pair.isna(), "",
                                             (lt.lam_gs_pair == lt.gs_pair).map({True: "yes", False: "NO"}))
    lt["n_path_tiles"] = lt.path_tumor_id.map(counts).fillna(0).astype(int)
    lt["n_path_slides"] = lt.path_tumor_id.map(lambda t: len(slides_of.get(t, ()))).astype(int)
    lt["has_path_features"] = lt.n_path_tiles > 0
    lt["feature_row"] = lt.path_tumor_id.map(row_of).astype("Int64")
    lt["use_for_training"] = (lt.match_tier.isin(LABELLED) & lt.has_path_features
                              & (lt.n_path_tiles >= a.min_tiles) & lt.gs_pair.notna())
    lt.sort_values("lesion_id").to_csv(out / "lesion_table.csv", index=False)

    # 4. per pathology tumour
    ts = rep[rep.path_tumor_id.str.startswith(pid_prefix)].copy()
    ts["n_tiles"] = ts.path_tumor_id.map(counts).fillna(0).astype(int)
    ts["n_slides"] = ts.path_tumor_id.map(lambda t: len(slides_of.get(t, ()))).astype(int)
    lab = m[m.match_tier.isin(LABELLED)]
    ts["mri_lesions"] = ts.path_tumor_id.map(lab.groupby("path_tumor_id").lesion_id.apply(" ".join)).fillna("")
    ts["mri_tier"] = ts.path_tumor_id.map(lab.groupby("path_tumor_id").match_tier.first()).fillna("")
    amb = m[m.match_tier == "ambiguous"].candidate_set.fillna("").str.split("|").explode()
    ts["status"] = np.select(
        [ts.mri_lesions.ne("") & (ts.n_tiles >= a.min_tiles), ts.mri_lesions.ne("") & (ts.n_tiles > 0),
         ts.mri_lesions.ne("") & (ts.n_tiles == 0), ts.path_tumor_id.isin(set(amb)), ts.n_tiles > 0],
        ["MRI + pathology", f"MRI + pathology (< {a.min_tiles} tiles)", "MRI only (no tiles)",
         "pathology only (MRI match ambiguous)", "pathology only (no MRI lesion)"], "no tiles, no MRI")
    ts.sort_values("path_tumor_id").to_csv(out / "tumor_summary.csv", index=False)

    # 5. report
    use = lt[lt.use_for_training]
    log += ["", f"== MRI lesions ({a.prefix}) ==", lt.match_tier.value_counts().to_string(),
            f"used for training (labelled tier + >= {a.min_tiles} tiles): {len(use)} lesions, "
            f"{use.patient_id.nunique()} patients",
            "by Gleason: " + use.gs_pair.value_counts().sort_index().to_dict().__repr__(),
            f"primary endpoint >=4+3: {int(use.gs_ge4p3.sum())} vs <=3+4: {int((use.gs_ge4p3 == 0).sum())}",
            "Gleason differences vs Lam: " + ", ".join(lt[lt.gleason_agrees_with_lam == "NO"].path_tumor_id) or "none",
            "", "== pathology tumours ==", ts.status.value_counts().to_string()]
    (out / "join_report.txt").write_text("\n".join(log) + "\n")
    print("\n".join(log))


if __name__ == "__main__":
    main()
