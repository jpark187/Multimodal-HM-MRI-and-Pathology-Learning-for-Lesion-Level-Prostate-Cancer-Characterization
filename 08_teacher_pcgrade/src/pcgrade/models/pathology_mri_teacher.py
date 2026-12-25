"""Pathology + HM-MRI teacher: a product of a pathology expert and an HM-MRI expert, fitted inside each training fold.

Pathology expert: TissuePrototypes and GleasonPatternMIL (pcgrade.models.pathology_experts) each feed the project's
ordinal logistic head together with the log tumour tile count; it is trained on every graded tumour of the training
patients, including tumours without an MRI lesion. The two heads' ordinal logits are averaged.
HM-MRI expert: the step-1 hmmri_proxy_encoder model (proxy encoder and ordinal head), trained on every labelled lesion
of the training patients; passed in as a CV fold function so the encoder is fitted inside the same fold.
Teacher: the average of the pathology and HM-MRI ordinal logits for each lesion whose matched tumour has tiles.
`nested_targets` gives both experts' predictions for every lesion of one CV repeat: the outer test rows are the
teacher's out-of-fold predictions; the targets of an outer fold's training lesions (the MRI-only student's soft
targets) come from an inner CV over that fold's training patients only.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from pcgrade.features.pathology_tiles import TumourBags
from pcgrade.labels.gleason import NUM_SCORE_CLASSES as K
from pcgrade.models.ordinal_logistic import fit_ordinal, predict_ordinal
from pcgrade.models.pathology_experts import GleasonPatternMIL, TissuePrototypes, cross_fitted, inner_folds, logit

EXPERTS = (TissuePrototypes, GleasonPatternMIL)
PATHOLOGY_WEIGHT = 0.5
N_TARGET_FOLDS = 5


def ordinal(x_train, y_train, groups, x_test, seed):
    return predict_ordinal(fit_ordinal(x_train, y_train, groups, K, seed), x_test)


def product_of_experts(p_a: np.ndarray, p_b: np.ndarray, w_a: float) -> np.ndarray:
    """Weighted average of two ordinal predictions in logit space, kept monotone across thresholds."""
    z = w_a * logit(p_a) + (1 - w_a) * logit(p_b)
    return np.minimum.accumulate(1 / (1 + np.exp(-z)), axis=1)


def pathology_expert(bags: TumourBags, tumours: pd.DataFrame, train_rows, test_rows, seed: int):
    """P(gs_class > k) of the test tumours from the averaged logits of the two pathology heads, and the test tumours'
    estimated share of Gleason pattern >= 4 tissue (mean tile P(pattern >= 4) of GleasonPatternMIL)."""
    y = tumours.gs_class.iloc[train_rows].to_numpy(int)
    groups = tumours.patient_id.iloc[train_rows].to_numpy()
    size_tr, size_te = np.log(bags.n_tiles[train_rows]), np.log(bags.n_tiles[test_rows])
    z, share = [], None
    for expert in EXPERTS:
        v_tr, v_te = cross_fitted(expert, bags, tumours, train_rows, test_rows, seed)
        if expert is GleasonPatternMIL:
            share = 1 / (1 + np.exp(-v_te[:, 0]))
        z.append(logit(ordinal(np.column_stack([v_tr, size_tr]), y, groups, np.column_stack([v_te, size_te]), seed)))
    return np.minimum.accumulate(1 / (1 + np.exp(-np.mean(z, axis=0))), axis=1), share


def fold_experts(bags: TumourBags, tumours: pd.DataFrame, mri_fold, train: pd.DataFrame, test: pd.DataFrame,
                 excluded_patients, seed: int):
    """Both experts on the test lesions, fitted without the excluded patients' tumours and on the training lesions.
    Returns pathology P(gs_class > k) and pattern >= 4 share (NaN where the lesion's tumour has no tiles) and the
    HM-MRI expert's P(gs_class > k)."""
    row_of = {t: i for i, t in enumerate(bags.tumor_ids)}
    tr = np.flatnonzero((~tumours.patient_id.isin(set(excluded_patients)) & tumours.gs_class.notna()).to_numpy())
    has = test.path_tumor_id.isin(row_of).to_numpy()
    p_path, share = np.full((len(test), K - 1), np.nan), np.full(len(test), np.nan)
    if has.any():
        te = np.array([row_of[t] for t in test.path_tumor_id[has]])
        p_path[has], share[has] = pathology_expert(bags, tumours, tr, te, seed)
    return p_path, share, mri_fold(train, test, seed)


def target_rows(bags, tumours, mri_fold, train, test, excluded, seed, **ids) -> pd.DataFrame:
    """One row per test lesion with both experts' predictions and their equal-weight product."""
    p_path, share, p_mri = fold_experts(bags, tumours, mri_fold, train, test, excluded, seed)
    out = test[["lesion_id", "patient_id", "gs_class"]].reset_index(drop=True).assign(**ids)
    fused = np.where(np.isnan(p_path), np.nan, product_of_experts(np.nan_to_num(p_path, nan=0.5), p_mri, PATHOLOGY_WEIGHT))
    for k in range(K - 1):
        out[f"path_p_gt{k}"], out[f"hmmri_p_gt{k}"], out[f"teacher_p_gt{k}"] = p_path[:, k], p_mri[:, k], fused[:, k]
    out["path_pattern4_share"] = share
    return out


def nested_targets(bags: TumourBags, tumours: pd.DataFrame, lesions: pd.DataFrame, rep: dict, mri_fold,
                   repeat: int) -> pd.DataFrame:
    """Teacher targets for the student over one CV repeat `rep` of the frozen splits, one row per (fold, lesion).
    role 'test': the outer fold's test lesions, experts fitted on all its training patients (the teacher's usual
    out-of-fold prediction). role 'train': the outer fold's training lesions, each predicted by experts fitted on the
    other inner folds of that fold's training patients, so no target ever saw the outer test patients or the lesion's
    own patient. Fold seeds are those of pcgrade.eval.cv.run_cv."""
    lesions = lesions.sort_values("lesion_id").reset_index(drop=True)
    rows = []
    for f, fold in enumerate(rep["folds"]):
        seed = rep["seed"] * 100 + f
        train = lesions[lesions.patient_id.isin(fold["train_patients"])]
        test = lesions[lesions.patient_id.isin(fold["test_patients"])]
        if test.empty:
            continue
        outer_test = set(test.patient_id)
        rows.append(target_rows(bags, tumours, mri_fold, train, test, outer_test, seed,
                                repeat=repeat, fold=f, role="test", inner_fold=-1))
        inner = inner_folds(train.patient_id.to_numpy(), N_TARGET_FOLDS, seed)
        for j in range(N_TARGET_FOLDS):
            itr, ite = train[inner != j], train[inner == j]
            rows.append(target_rows(bags, tumours, mri_fold, itr, ite, outer_test | set(ite.patient_id),
                                    seed + 100000 * (j + 1), repeat=repeat, fold=f, role="train", inner_fold=j))
    return pd.concat(rows, ignore_index=True)
