"""Endpoint metrics with patient-level bootstrap confidence intervals."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score, confusion_matrix, roc_auc_score

MIN_PER_CLASS = 5


def point_metrics(df: pd.DataFrame, n_classes: int) -> dict[str, float]:
    """df: gs_class, p_gt0, p_gt1, ... -> AUCs for GS>=7 and >=4+3, QWK and MAE of the predicted class.
    An AUC is NaN (not estimable) when either class has fewer than MIN_PER_CLASS lesions."""
    y = df.gs_class.to_numpy(int)
    pred = (df[[f"p_gt{k}" for k in range(n_classes - 1)]].to_numpy() > 0.5).sum(1)
    out = {}
    for name, k in (("auc_gs_ge7", 0), ("auc_gs_ge4p3", 1)):
        t = (y > k).astype(int)
        enough = min(t.sum(), len(t) - t.sum()) >= MIN_PER_CLASS
        out[name] = roc_auc_score(t, df[f"p_gt{k}"]) if enough else np.nan
    out["qwk_gs_class"] = cohen_kappa_score(y, pred, weights="quadratic", labels=list(range(n_classes)))
    out["mae_gs_class"] = float(np.abs(y - pred).mean())
    return out


def bootstrap_ci(df: pd.DataFrame, n_classes: int, n: int = 2000, seed: int = 0) -> pd.DataFrame:
    """Point estimate and 95 % percentile CI, resampling patients with replacement."""
    rng = np.random.default_rng(seed)
    by_patient = {p: g for p, g in df.groupby("patient_id", sort=True)}
    pids = np.array(sorted(by_patient))
    draws = []
    for _ in range(n):
        sample = pd.concat([by_patient[p] for p in rng.choice(pids, size=len(pids), replace=True)])
        draws.append(point_metrics(sample, n_classes))
    draws = pd.DataFrame(draws)
    point = point_metrics(df, n_classes)
    return pd.DataFrame({"estimate": point, "ci_low": draws.quantile(0.025), "ci_high": draws.quantile(0.975)})


def confusion(df: pd.DataFrame, n_classes: int, names: list[str]) -> pd.DataFrame:
    pred = (df[[f"p_gt{k}" for k in range(n_classes - 1)]].to_numpy() > 0.5).sum(1)
    m = confusion_matrix(df.gs_class.to_numpy(int), pred, labels=list(range(n_classes)))
    return pd.DataFrame(m, index=[f"true {n}" for n in names], columns=[f"pred {n}" for n in names])


def paired_auc_difference(a: pd.DataFrame, b: pd.DataFrame, k: int = 1, n: int = 2000, seed: int = 0) -> dict:
    """AUC(a) - AUC(b) for threshold k on the same lesions (repeat-averaged OOF frames), with a patient-level
    paired bootstrap 95 % CI and the one-sided bootstrap p-value for a <= b."""
    m = a.merge(b[["lesion_id", f"p_gt{k}"]], on="lesion_id", suffixes=("_a", "_b"))
    y = (m.gs_class.to_numpy(int) > k).astype(int)
    pa, pb, pid = m[f"p_gt{k}_a"].to_numpy(), m[f"p_gt{k}_b"].to_numpy(), m.patient_id.to_numpy()
    rng = np.random.default_rng(seed)
    pids = np.unique(pid)
    idx = {p: np.where(pid == p)[0] for p in pids}
    diffs = []
    for _ in range(n):
        s = np.concatenate([idx[p] for p in rng.choice(pids, len(pids), replace=True)])
        if 0 < y[s].sum() < len(s):
            diffs.append(roc_auc_score(y[s], pa[s]) - roc_auc_score(y[s], pb[s]))
    diffs = np.array(diffs)
    return {"auc_a": roc_auc_score(y, pa), "auc_b": roc_auc_score(y, pb),
            "diff": roc_auc_score(y, pa) - roc_auc_score(y, pb),
            "ci_low": float(np.quantile(diffs, 0.025)), "ci_high": float(np.quantile(diffs, 0.975)),
            "p_one_sided": float((diffs <= 0).mean())}


def paired_qwk_difference(a: pd.DataFrame, b: pd.DataFrame, n_classes: int, n: int = 2000, seed: int = 0) -> dict:
    """QWK(a) - QWK(b) of the predicted 4-class gs_class on the same lesions (repeat-averaged OOF frames), with a
    patient-level paired bootstrap 95 % CI (same resampling scheme as bootstrap_ci) and the one-sided p for a <= b."""
    cols = [f"p_gt{k}" for k in range(n_classes - 1)]
    m = a.merge(b[["lesion_id", *cols]], on="lesion_id", suffixes=("_a", "_b"))
    y, pid = m.gs_class.to_numpy(int), m.patient_id.to_numpy()
    pred = {s: (m[[f"{c}_{s}" for c in cols]].to_numpy() > 0.5).sum(1) for s in ("a", "b")}
    labels = list(range(n_classes))

    def qwk(s, idx):
        return cohen_kappa_score(y[idx], pred[s][idx], weights="quadratic", labels=labels)

    rng = np.random.default_rng(seed)
    pids = np.array(sorted(np.unique(pid)))
    rows = {p: np.where(pid == p)[0] for p in pids}
    diffs = []
    for _ in range(n):
        s = np.concatenate([rows[p] for p in rng.choice(pids, len(pids), replace=True)])
        diffs.append(qwk("a", s) - qwk("b", s))
    diffs = np.array(diffs)
    full = np.arange(len(m))
    return {"qwk_a": qwk("a", full), "qwk_b": qwk("b", full), "diff": qwk("a", full) - qwk("b", full),
            "ci_low": float(np.nanquantile(diffs, 0.025)), "ci_high": float(np.nanquantile(diffs, 0.975)),
            "p_one_sided": float(np.nanmean(diffs <= 0))}
