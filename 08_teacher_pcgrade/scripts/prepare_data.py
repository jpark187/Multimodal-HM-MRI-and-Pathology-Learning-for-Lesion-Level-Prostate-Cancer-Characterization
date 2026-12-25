"""Prepare everything the models need: MRI case list and cache, pathology labels, lesion-to-tumor matches, model inputs.

Steps (run in this order; `--step all` runs every step after `cache`):
    inputs    PC only: reduced label inputs for another machine -> data/inputs/label_sheet.xlsx, gold_labels.csv
    cases     list the .mat files on the share             -> data/interim/inventory_<source>.csv
    cache     read each .mat once into a compact cache     -> data/cache/<patient_id>.npz/.json, data/interim/case_manifest.csv
    tumors    pathology tumor sheet + check vs gold labels -> data/labels/tumors.csv
    lesions   MRI lesion location and size from the cache  -> data/labels/lesions.csv
    matches   lesion-to-tumor matching (location + size)   -> data/labels/lesion_tumor_matches.csv
    features  mpMRI radiomics and HM-MRI voxel table       -> data/features/mpmri_radiomics.parquet, hmmri_voxels.npz
    pathology tumour tile bags from the team tile table and HistoEncoder features (the cluster only)
                                                         -> data/features/pathology_tiles.npz, data/labels/pathology_tumors.csv
    splits    frozen patient-grouped CV splits (only if the file does not exist yet) -> data/splits/cv5_r10.json
    student   the cluster only, last step of the teacher chain (randi/run_teacher.sh): everything the MRI-only student needs,
              so it can be trained without rerunning this pipeline -> outputs/student_inputs/

    python scripts/prepare_data.py --step cases
    python scripts/prepare_data.py --step cache [--source local] [--limit 5] [--ids <patient_id>] [--hash] [--overwrite]
    python scripts/prepare_data.py --step all
"""
import argparse
import gc
import json
import shutil
import time
import traceback
from datetime import datetime

import numpy as np
import pandas as pd
import psutil

from pcgrade.eval.splits import make_splits, save_splits
from pcgrade.features.hmmri_voxels import FITS, case_voxels
from pcgrade.features.mpmri_radiomics import mpmri_features
from pcgrade.features.pathology_tiles import build_tumor_bags, grade_disagreements
from pcgrade.io.case_cache import build_cache, load_cache, patient_id_from_name, sha256
from pcgrade.labels.lesion_geometry import describe_case, extent_case
from pcgrade.labels.lesion_matching import labelled_lesions, lesion_match_table, match_lesions
from pcgrade.labels.tumor_sheet import compare_with_gold, read_tumor_sheet
from pcgrade.utils.config import data_dir, load_config, outputs_dir, project_path
from pcgrade.utils.seed import set_determinism
from pcgrade.utils.share_guard import assert_within, list_allowed
from pcgrade.utils.sidecar import write_sidecar

STEPS = ["cases", "cache", "tumors", "lesions", "matches", "features", "pathology", "splits"]
ALL_FROM = STEPS.index("tumors")
paths = load_config("paths")
SEED = paths["runtime"]["seed"]


def pid_or_none(name: str):
    try:
        return patient_id_from_name(name)
    except ValueError:
        return None


def step_inputs(args):
    """The label-sheet columns the tumors step reads (no other sheet, so no accession numbers) and the
    hand-matched gold file, for copying to the cluster."""
    cfg = load_config("labels")
    out_dir = data_dir(paths, "inputs")
    raw = pd.read_excel(project_path(paths["label_sheet"]), sheet_name=cfg["sheet"], dtype=str)
    keep = [c for c in raw.columns if str(c).strip() in set(cfg["columns"].values())]
    out = out_dir / "label_sheet.xlsx"
    with pd.ExcelWriter(out) as xw:
        raw[keep].to_excel(xw, sheet_name=cfg["sheet"], index=False)
    gold = out_dir / "gold_labels.csv"
    gold.write_bytes(project_path(paths["gold_labels"]).read_bytes())
    write_sidecar(out, {"sheet": cfg["sheet"], "columns": keep}, [paths["label_sheet"]], SEED)
    print(f"{len(raw)} sheet rows x {len(keep)} columns -> {out}; gold labels -> {gold}")


def step_cases(args):
    root = paths["mri_root"] if args.source == "share" else paths["local_samples"]
    rows = []
    for f in list_allowed(root, paths["mri_glob"]):
        st, pid = f.stat(), pid_or_none(f.name)
        rows.append({"patient_id": pid, "irb": pid.split("_")[0] if pid else None, "file": f.name,
                     "size_mb": round(st.st_size / 1e6, 1),
                     "modified": datetime.fromtimestamp(st.st_mtime).isoformat(timespec="seconds"), "source": args.source})
    df = pd.DataFrame(rows)
    out = data_dir(paths, "interim") / f"inventory_{args.source}.csv"
    df.to_csv(out, index=False)
    print(df.groupby("irb", dropna=False).size().rename("n_cases").to_string())
    print(f"{len(df)} cases, {df.size_mb.sum() / 1e3:.1f} GB -> {out}")
    if df.patient_id.isna().any():
        print("Unparsed file names:", ", ".join(df[df.patient_id.isna()].file))


def step_cache(args):
    root = paths["mri_root"] if args.source == "share" else paths["local_samples"]
    cache = data_dir(paths, "cache")
    manifest_path = data_dir(paths, "interim") / "case_manifest.csv"
    old = pd.read_csv(manifest_path) if manifest_path.exists() else pd.DataFrame()
    files = [f for f in list_allowed(root, paths["mri_glob"]) if pid_or_none(f.name)]
    if args.ids:
        files = [f for f in files if pid_or_none(f.name) in set(args.ids)]
    if not args.overwrite:
        files = [f for f in files if not (cache / f"{pid_or_none(f.name)}.npz").exists()]
    files = files[: args.limit]
    print(f"{len(files)} case(s) to cache from {args.source}")
    rows = []
    for i, f in enumerate(files, 1):
        assert_within(f, root)
        t0 = time.time()
        try:
            row = build_cache(f, cache)
            if args.hash:
                row["sha256"] = sha256(f)
            row["source"] = args.source
            rows.append(row)
            rss = psutil.Process().memory_info().rss / 2**30
            print(f"[{i}/{len(files)}] {row['patient_id']}: {row['n_cancers']} cancer ROI(s), "
                  f"axis3_is_b={row['axis3_is_b']}, {row['cache_mb']} MB, {time.time() - t0:.0f}s, RSS {rss:.1f} GB")
        except Exception:
            print(f"[{i}/{len(files)}] {f.name}: FAILED\n{traceback.format_exc()}")
    if rows:
        new = pd.DataFrame(rows)
        merged = pd.concat([old[~old.patient_id.isin(new.patient_id)] if len(old) else old, new])
        merged.sort_values("patient_id").to_csv(manifest_path, index=False)
        print(f"manifest -> {manifest_path}")
        bad = new[~new.axis3_is_b]
        if len(bad):
            print("WARNING: b/TE axes looked swapped (auto-corrected) for:", ", ".join(bad.patient_id))


def step_tumors(args):
    cfg = load_config("labels")
    tumors = read_tumor_sheet(cfg, project_path(paths["label_sheet"]))
    out = data_dir(paths, "labels") / "tumors.csv"
    tumors.to_csv(out, index=False)
    write_sidecar(out, cfg, [paths["label_sheet"]], SEED)
    conflicts = compare_with_gold(tumors, pd.read_csv(project_path(paths["gold_labels"]), dtype=str))
    conflicts.to_csv(data_dir(paths, "labels") / "label_conflicts.csv", index=False)
    print(f"{len(tumors)} tumors, {tumors.patient_id.nunique()} patients -> {out}; gold conflicts: {len(conflicts)}")


def step_lesions(args):
    cache = data_dir(paths, "cache")
    jsons = sorted(cache.glob("*.json"))
    desc, ext = [], []
    for j in jsons:
        desc += describe_case(j.with_suffix(".npz"), j)
        ext += extent_case(j.with_suffix(".npz"), j)
    lesions = pd.DataFrame(desc).merge(pd.DataFrame(ext), on="lesion_id", how="left").sort_values("lesion_id")
    out = data_dir(paths, "labels") / "lesions.csv"
    lesions.to_csv(out, index=False)
    write_sidecar(out, {"descriptors": "pcgrade.labels.lesion_geometry"}, jsons, SEED)
    print(f"{len(lesions)} MRI lesions, {lesions.patient_id.nunique()} patients -> {out}")


def step_matches(args):
    cfg = load_config("matching")
    lab = data_dir(paths, "labels")
    lesions, tumors = pd.read_csv(lab / "lesions.csv"), pd.read_csv(lab / "tumors.csv")
    gold = pd.read_csv(project_path(paths["gold_labels"]), dtype=str)
    res, calibration = match_lesions(lesions, tumors, gold, cfg)
    table = lesion_match_table(lesions, res, tumors, cfg["labelled_tiers"])
    out = lab / "lesion_tumor_matches.csv"
    table.to_csv(out, index=False)
    write_sidecar(out, cfg | {"size_calibration_all_anchors": calibration},
                  [lab / "lesions.csv", lab / "tumors.csv", paths["gold_labels"]], SEED)
    used = labelled_lesions(table, cfg["labelled_tiers"])
    print(table.match_tier.value_counts().to_string())
    print(f"{len(used)} labelled lesions, {used.patient_id.nunique()} patients, {int((used.gs_class >= 2).sum())} >=4+3 -> {out}")


def step_features(args):
    cache = data_dir(paths, "cache")
    feat = data_dir(paths, "features")
    lesions = pd.read_csv(data_dir(paths, "labels") / "lesions.csv")
    rows = []
    for pid, group in lesions.groupby("patient_id", sort=True):
        case = load_cache(cache / f"{pid}.npz")
        rows += [{"lesion_id": r.lesion_id, **mpmri_features(case, int(r.cancer_number))}
                 for r in group.sort_values("cancer_number").itertuples()]
        del case
        gc.collect()
    df = pd.DataFrame(rows).set_index("lesion_id").sort_index()
    out = feat / "mpmri_radiomics.parquet"
    df.to_parquet(out)
    write_sidecar(out, {"features": "pcgrade.features.mpmri_radiomics"}, [cache / f"{p}.npz" for p in sorted(lesions.patient_id.unique())])
    print(f"mpMRI radiomics: {df.shape[0]} lesions x {df.shape[1]} features -> {out}")
    manifest = pd.read_csv(data_dir(paths, "interim") / "case_manifest.csv").sort_values("patient_id")
    vox = {}
    for pid in manifest.patient_id:
        vox.update({f"{pid}/{k}": v for k, v in case_voxels(cache / f"{pid}.npz").items()})
        gc.collect()
    out = feat / "hmmri_voxels.npz"
    np.savez_compressed(out, **vox)
    write_sidecar(out, {"fits": FITS}, [cache / f"{p}.npz" for p in manifest.patient_id])
    print(f"HM-MRI voxels: {len(manifest)} cases, {sum(v.shape[0] for k, v in vox.items() if k.endswith('/signal'))} voxels -> {out}")


def step_pathology(args):
    if not paths.get("pathology_tiles"):
        print("no pathology inputs on this machine (pathology_tiles in paths.yaml); skipped")
        return
    tumors = pd.read_csv(data_dir(paths, "labels") / "tumors.csv")
    arrays, summary = build_tumor_bags(paths["pathology_tiles"], paths["pathology_features"], paths.get("pathology_sharpness"), paths.get("pathology_min_sharpness"))
    out = data_dir(paths, "features") / "pathology_tiles.npz"
    np.savez(out, **arrays)
    write_sidecar(out, {"tiles": "label == tumor with a tumour id", "slide_ref": "benign-candidate tiles"},
                  [paths["pathology_tiles"], paths["pathology_features"]], SEED)
    summary.to_csv(data_dir(paths, "labels") / "pathology_tumors.csv", index=False)
    print(f"{len(arrays['features'])} tumour tiles, {len(arrays['tumor_ids'])} tumours, {summary.patient_id.nunique()} "
          f"patients, {len(arrays['slides'])} slides -> {out}")
    bad = grade_disagreements(summary, tumors)
    if len(bad):
        print(f"WARNING: tile-table Gleason differs from tumors.csv for {len(bad)} tumour(s):", ", ".join(bad.path_tumor_id))


def step_splits(args):
    ev = load_config("eval")["splits"]
    out = project_path(ev["file"])
    if out.exists():
        print(f"{out} exists; splits are frozen, not rebuilt")
        return
    cfg = load_config("matching")
    used = labelled_lesions(pd.read_csv(data_dir(paths, "labels") / "lesion_tumor_matches.csv"), cfg["labelled_tiers"])
    out.parent.mkdir(parents=True, exist_ok=True)
    save_splits(make_splits(used, ev["n_splits"], ev["n_repeats"], ev["seed0"], strat_col=ev["stratify_on"]), out)
    print(f"{len(used)} labelled lesions, {used.patient_id.nunique()} patients -> {out}")


LESION_COLUMNS = ["lesion_id", "patient_id", "cancer_number", "match_tier", "path_tumor_id", "gs_pair", "gs_class",
                  "gs_ge7", "gs_ge4p3"]
STUDENT_BASELINES = ["hmmri_proxy_encoder", "mpmri_radiomics", "lesion_size_only"]
KIT_CODE = ["src", "scripts", "randi", "configs", "requirements", "tests", "pyproject.toml", "STUDENT_HANDOFF.md",
            ".gitattributes"]
KIT_DATA = ["data/labels", "data/splits"]


def step_student(args):
    """Copy the HM-MRI inputs, labels, splits, merged teacher targets, MRI baseline predictions and a rerunnable copy of
    the pipeline into one folder that the student's authors can read (group read-only)."""
    out = outputs_dir(paths, "student_inputs")
    dist, feat, labels = outputs_dir(paths, "distillation"), data_dir(paths, "features"), data_dir(paths, "labels")
    ev, match_cfg = load_config("eval"), load_config("matching")
    lesions = labelled_lesions(pd.read_csv(labels / "lesion_tumor_matches.csv"), match_cfg["labelled_tiers"])
    tiled = set(np.load(feat / "pathology_tiles.npz")["tumor_ids"])
    lesions = lesions[LESION_COLUMNS].assign(has_pathology=lesions.path_tumor_id.isin(tiled),
                                             volume_ml=pd.read_parquet(feat / "mpmri_radiomics.parquet")["volume_ml"]
                                             .reindex(lesions.lesion_id).to_numpy())
    lesions.to_csv(out / "lesions.csv", index=False)
    for name in ["teacher_targets.csv", "hmmri_encoder_features.npz"]:
        shutil.copy2(dist / name, out / name)
    shutil.copy2(project_path(ev["splits"]["file"]), out / "cv5_r10.json")
    shutil.copy2(feat / "hmmri_voxels.npz", out / "hmmri_voxels.npz")
    cache = data_dir(paths, "cache")
    (out / "cache").mkdir(exist_ok=True)
    for pid in sorted(lesions.patient_id.unique()):
        if (cache / f"{pid}.npz").exists():
            shutil.copy2(cache / f"{pid}.npz", out / "cache" / f"{pid}.npz")
    (out / "baselines").mkdir(exist_ok=True)
    preds = outputs_dir(paths, "predictions")
    for m in STUDENT_BASELINES:
        shutil.copy2(preds / f"{m}.csv", out / "baselines" / f"{m}.csv")
    lines = (outputs_dir(paths, "results") / "results.md").read_text(encoding="utf-8").splitlines()
    kept = [x for x in lines if "pathology_mri_teacher" not in x]
    (out / "baselines" / "results.md").write_text("\n".join(kept) + "\n", encoding="utf-8")
    pipeline_kit(out / "pipeline")
    shutil.copy2(project_path("STUDENT_HANDOFF.md"), out / "README.md")
    print(f"{len(lesions)} lesions ({int(lesions.has_pathology.sum())} with pathology), {lesions.patient_id.nunique()} "
          f"patients -> {out}")


def pipeline_kit(dst):
    """The project code plus the MRI tables and MRI model predictions the teacher chain reads, so the chain can be rerun
    from a copy of this folder."""
    if dst.exists():
        shutil.rmtree(dst)
    for name in KIT_CODE:
        (shutil.copytree if project_path(name).is_dir() else shutil.copy2)(project_path(name), dst / name)
    for rel in KIT_DATA:
        src = project_path(rel)
        (dst / rel).parent.mkdir(parents=True, exist_ok=True)
        (shutil.copytree if src.is_dir() else shutil.copy2)(src, dst / rel)
    copies = [(data_dir(paths, "features"), "data/features", ("hmmri_voxels.npz", "mpmri_radiomics.parquet")),
              (outputs_dir(paths, "predictions"), "outputs/predictions", tuple(f"{m}.csv" for m in STUDENT_BASELINES))]
    for src_dir, rel, prefixes in copies:
        (dst / rel).mkdir(parents=True, exist_ok=True)
        for p in sorted(src_dir.glob("*")):
            if p.name.startswith(prefixes):
                shutil.copy2(p, dst / rel / p.name)


if __name__ == "__main__":
    set_determinism(SEED, paths["runtime"]["num_threads"])
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--step", nargs="+", choices=["inputs"] + STEPS + ["student", "all"], required=True)
    ap.add_argument("--source", choices=["share", "local"], default="share")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--ids", nargs="*", default=None)
    ap.add_argument("--hash", action="store_true", help="SHA-256 of each source file (reads it twice)")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    steps = STEPS[ALL_FROM:] if "all" in args.step else [s for s in ["inputs"] + STEPS + ["student"] if s in args.step]
    for s in steps:
        print(f"== {s}")
        globals()[f"step_{s}"](args)
