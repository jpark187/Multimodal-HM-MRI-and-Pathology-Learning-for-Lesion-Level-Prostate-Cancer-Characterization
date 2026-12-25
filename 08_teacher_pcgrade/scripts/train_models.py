"""Train and cross-validate the Gleason score models; write out-of-fold predictions per model.

Models (all use the same ordinal logistic model, `pcgrade.models.ordinal_logistic`, on the labelled lesions of
data/labels/lesion_tumor_matches.csv and the frozen patient-grouped splits data/splits/cv5_r10.json):
    mpmri_radiomics       mpMRI radiomics features of the lesion (ADC, high-b DWI, T2 first-order + GLCM, volume)
    hmmri_proxy_encoder   HM-MRI proxy encoder (trained on training-fold patients only) lesion descriptor + lesion volume
    lesion_size_only      lesion volume alone: control for how much of a result lesion size explains
    pathology_mri_teacher pathology + HM-MRI teacher (pcgrade.models.pathology_mri_teacher) on the lesions whose matched
                          tumour has pathology tiles; needs data/features/pathology_tiles.npz (the cluster). Run once per CV
                          repeat (--repeat R: nested distillation targets of that repeat), then once with --merge.

Writes outputs/predictions/<model>.csv: one row per lesion x CV repeat with P(gs_class > k), k = 0, 1, 2.
The teacher's --repeat R writes outputs/distillation/teacher_targets_r<R>.csv and hmmri_encoder_features_r<R>.npz
(outer folds' proxy-encoder lesion descriptors); --merge joins them into outputs/distillation/teacher_targets.csv and
hmmri_encoder_features.npz and writes the teacher's out-of-fold predictions (the targets' outer test rows) to
outputs/predictions/pathology_mri_teacher.csv.

    python scripts/train_models.py                       # the MRI models
    python scripts/train_models.py --model hmmri_proxy_encoder
    python scripts/train_models.py --model pathology_mri_teacher --repeat 0     # one Slurm array task per repeat
    python scripts/train_models.py --model pathology_mri_teacher --merge
"""
import argparse
import time

import numpy as np
import pandas as pd
import torch

from pcgrade.eval.cv import run_cv
from pcgrade.eval.splits import load_splits
from pcgrade.features.pathology_tiles import load_tumor_bags
from pcgrade.labels.gleason import NUM_SCORE_CLASSES as K
from pcgrade.labels.lesion_matching import labelled_lesions
from pcgrade.models import hmmri_proxy_encoder as enc
from pcgrade.models.ordinal_logistic import fit_ordinal, predict_ordinal
from pcgrade.models.pathology_mri_teacher import N_TARGET_FOLDS, PATHOLOGY_WEIGHT, nested_targets
from pcgrade.utils.config import data_dir, load_config, outputs_dir, project_path
from pcgrade.utils.seed import set_determinism
from pcgrade.utils.sidecar import write_sidecar

MRI_MODELS = ["mpmri_radiomics", "hmmri_proxy_encoder", "lesion_size_only"]
TEACHER = "pathology_mri_teacher"
SIZE_COL = "volume_ml"


def table_features(table: pd.DataFrame):
    """Feature function for a fixed per-lesion feature table."""
    return lambda train, ids, seed: table.reindex(list(ids)).to_numpy()


def proxy_encoder_features(voxels_path, lesions: pd.DataFrame, size: pd.Series):
    """Feature function: proxy-encoder descriptor of the lesion's voxels (encoder fitted on the training fold's
    patients, cached per fold) followed by the lesion volume."""
    vox, encoders = {}, {}
    with np.load(voxels_path) as z:
        for pid in sorted({k.split("/")[0] for k in z.files}):
            cancer = z[f"{pid}/cancer"]
            vox[pid] = {"x": enc.voxel_inputs(z[f"{pid}/signal"], z[f"{pid}/fits"], z[f"{pid}/gland"]),
                        "y": enc.proxy_labels(cancer, z[f"{pid}/benign"], z[f"{pid}/gland"]), "cancer": cancer}

    def encoder_for(train, seed):
        pids = tuple(sorted(train.patient_id.unique()))
        if (seed, pids) not in encoders:
            encoders[(seed, pids)] = enc.fit_encoder([vox[p]["x"] for p in pids], [vox[p]["y"] for p in pids], seed)
        return encoders[(seed, pids)]

    def features(train, ids, seed):
        e, out = encoder_for(train, seed), []
        for lid in ids:
            r = lesions.loc[lid]
            v = vox[r.patient_id]
            z, p = enc.encode(e, v["x"][v["cancer"] == int(r.cancer_number)])
            out.append(enc.lesion_descriptor(z, p) if len(p) else np.full(enc.N_DESCRIPTOR, np.nan))
        return np.column_stack([np.vstack(out), size.reindex(list(ids)).to_numpy()])
    return features


def teacher_inputs(feat_dir, labels_dir):
    """Tumour bags and the tumour labels aligned with them."""
    bags = load_tumor_bags(feat_dir / "pathology_tiles.npz")
    tumours = pd.read_csv(labels_dir / "tumors.csv").set_index("path_tumor_id").reindex(bags.tumor_ids)
    return bags, tumours.rename_axis("path_tumor_id").reset_index()


def ordinal_fold(features):
    """CV fold function: fit the ordinal logistic model on the training lesions, predict the test lesions."""
    def fold(train, test, seed):
        m = fit_ordinal(features(train, train.lesion_id, seed), train.gs_class.to_numpy(int),
                        train.patient_id.to_numpy(), K, seed)
        return predict_ordinal(m, features(train, test.lesion_id, seed))
    return fold


def encoder_descriptors(features, lesions: pd.DataFrame, rep: dict) -> dict:
    """Proxy-encoder descriptor + volume of every labelled lesion under each outer fold's encoder of one CV repeat."""
    ids = sorted(lesions.lesion_id)
    out = {"lesion_id": np.array(ids), "columns": np.array([f"enc_{i}" for i in range(enc.N_DESCRIPTOR)] + [SIZE_COL])}
    for f, fold in enumerate(rep["folds"]):
        train = lesions[lesions.patient_id.isin(fold["train_patients"])]
        out[f"fold{f}"] = features(train, ids, rep["seed"] * 100 + f).astype(np.float32)
    return out


def write_targets(r: int, splits, lesions, bags, tumours, features, inputs, paths) -> None:
    """Distillation inputs of CV repeat r (see the module docstring)."""
    rep, out_dir = splits["repeats"][r], outputs_dir(paths, "distillation")
    t0 = time.time()
    hmmri = ordinal_fold(features)
    targets = nested_targets(bags, tumours, lesions, rep, hmmri, r)
    out = out_dir / f"teacher_targets_r{r}.csv"
    targets.to_csv(out, index=False)
    write_sidecar(out, {"repeat": r, "inner_folds": N_TARGET_FOLDS, "pathology_weight": PATHOLOGY_WEIGHT}, inputs,
                  paths["runtime"]["seed"])
    desc = out_dir / f"hmmri_encoder_features_r{r}.npz"
    np.savez(desc, **encoder_descriptors(features, lesions, rep))
    write_sidecar(desc, {"repeat": r, "encoder": "outer-fold hmmri_proxy_encoder"}, inputs, paths["runtime"]["seed"])
    print(f"targets r{r}: {len(targets)} rows, {time.time() - t0:.0f}s -> {out}, {desc}", flush=True)


def merge_targets(n_repeats: int, paths) -> None:
    """Join the per-repeat distillation files; their outer test rows are the teacher's out-of-fold predictions."""
    d = outputs_dir(paths, "distillation")
    parts = [d / f"teacher_targets_r{r}.csv" for r in range(n_repeats)]
    targets = pd.concat([pd.read_csv(f) for f in parts], ignore_index=True)
    targets.to_csv(d / "teacher_targets.csv", index=False)
    write_sidecar(d / "teacher_targets.csv", {"repeats": n_repeats}, parts, paths["runtime"]["seed"])
    desc = {}
    for r in range(n_repeats):
        with np.load(d / f"hmmri_encoder_features_r{r}.npz") as z:
            desc.update({"lesion_id": z["lesion_id"], "columns": z["columns"]})
            desc.update({f"r{r}_{k}": z[k] for k in z.files if k.startswith("fold")})
    np.savez(d / "hmmri_encoder_features.npz", **desc)
    test = targets[(targets.role == "test") & targets.teacher_p_gt0.notna()]
    oof = test[["lesion_id", "patient_id", "gs_class", "repeat", "fold"]].copy()
    for k in range(K - 1):
        oof[f"p_gt{k}"] = test[f"teacher_p_gt{k}"]
    out = outputs_dir(paths, "predictions") / f"{TEACHER}.csv"
    oof.sort_values(["repeat", "fold", "lesion_id"]).to_csv(out, index=False)
    write_sidecar(out, {"model": TEACHER, "from": "outer test rows of teacher_targets.csv",
                        "experts": "tissue_prototypes + gleason_pattern_mil | hmmri_proxy_encoder",
                        "pathology_weight": PATHOLOGY_WEIGHT, "n_lesions": int(oof.lesion_id.nunique())},
                  parts, paths["runtime"]["seed"])
    print(f"merged {n_repeats} repeats: {len(targets)} target rows, teacher on {oof.lesion_id.nunique()} lesions -> {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", nargs="+", choices=MRI_MODELS + [TEACHER], default=MRI_MODELS)
    ap.add_argument("--repeat", type=int, default=None, help="teacher: nested distillation targets of this CV repeat")
    ap.add_argument("--merge", action="store_true", help="teacher: join the per-repeat targets")
    args = ap.parse_args()
    paths = load_config("paths")
    set_determinism(paths["runtime"]["seed"], paths["runtime"]["num_threads"])
    torch.set_num_threads(2)
    ev, match_cfg = load_config("eval"), load_config("matching")
    splits = load_splits(project_path(ev["splits"]["file"]))
    matches_csv = data_dir(paths, "labels") / "lesion_tumor_matches.csv"
    lesions = labelled_lesions(pd.read_csv(matches_csv), match_cfg["labelled_tiers"])
    feat_dir, pred_dir = data_dir(paths, "features"), outputs_dir(paths, "predictions")
    radiomics = pd.read_parquet(feat_dir / "mpmri_radiomics.parquet")
    print(f"{len(lesions)} labelled lesions, {lesions.patient_id.nunique()} patients, {int((lesions.gs_class >= 2).sum())} >=4+3")
    for model in args.model:
        inputs = [matches_csv, ev["splits"]["file"], feat_dir / "mpmri_radiomics.parquet"]
        if model == TEACHER:
            if args.merge:
                merge_targets(len(splits["repeats"]), paths)
                continue
            if args.repeat is None:
                ap.error(f"{TEACHER} needs --repeat R (one CV repeat) or --merge")
            bags, tumours = teacher_inputs(feat_dir, data_dir(paths, "labels"))
            features = proxy_encoder_features(feat_dir / "hmmri_voxels.npz", lesions.set_index("lesion_id"),
                                              radiomics[SIZE_COL])
            write_targets(args.repeat, splits, lesions, bags, tumours, features,
                          inputs + [feat_dir / "pathology_tiles.npz", feat_dir / "hmmri_voxels.npz",
                                    data_dir(paths, "labels") / "tumors.csv"], paths)
            continue
        if model == "mpmri_radiomics":
            features = table_features(radiomics)
        elif model == "lesion_size_only":
            features = table_features(radiomics[[SIZE_COL]])
        else:
            inputs.append(feat_dir / "hmmri_voxels.npz")
            features = proxy_encoder_features(feat_dir / "hmmri_voxels.npz", lesions.set_index("lesion_id"), radiomics[SIZE_COL])
        t0 = time.time()
        oof = run_cv(lesions, splits, ordinal_fold(features), K)
        out = pred_dir / f"{model}.csv"
        oof.to_csv(out, index=False)
        config = {"model": model, "head": "ordinal_logistic", "labelled_tiers": match_cfg["labelled_tiers"], "n_lesions": len(lesions)}
        if model == "hmmri_proxy_encoder":
            config["encoder"] = {"hidden": enc.HIDDEN, "emb": enc.EMB, "epochs": enc.EPOCHS, "batch": enc.BATCH,
                                 "lr": enc.LR, "wd": enc.WD, "per_class": enc.PER_CLASS, "size_feature": SIZE_COL}
        write_sidecar(out, config, inputs, paths["runtime"]["seed"])
        print(f"{model}: {time.time() - t0:.0f}s -> {out}", flush=True)


if __name__ == "__main__":
    main()
