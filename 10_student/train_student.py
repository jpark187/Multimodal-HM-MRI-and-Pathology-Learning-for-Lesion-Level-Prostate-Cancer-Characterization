#!/usr/bin/env python
"""HM-MRI-only student distilled from the pathology + HM-MRI teacher, built on the pipeline's own code.

The student is the pipeline's ordinal logistic model (pcgrade.models.ordinal_logistic) trained on soft targets:
    y_soft[i, k] = (1 - lam) * 1[gs_class_i > k] + lam * q[i, k]     (training lesions with teacher targets)
    y_soft[i, k] = 1[gs_class_i > k]                                 (training lesions without pathology)
    q[i, k] = cummin_k sigmoid(logit(teacher_k) / tau),  logit(teacher_k) = w logit(path_k) + (1 - w) logit(hmmri_k)
Everything else follows _fit_threshold exactly: median imputation and standardisation fitted on the training rows,
C from C_GRID chosen per threshold by GroupKFold(3) over patients on log loss against the true labels, the
MIN_PER_CLASS fallback, monotone probabilities. Soft targets are fitted exactly by giving each fractional row two
copies (label 1 with weight y_soft, label 0 with weight 1 - y_soft). With lam = 0 the student is fit_ordinal, so it
reproduces baselines/hmmri_proxy_encoder.csv; run with --lam 0 to check this.

lam and tau are chosen per outer fold by a patient-grouped inner CV on the outer training patients (primary AUC on
true labels). Only role == "train" teacher rows of the outer fold are used. Folds are run by pcgrade.eval.cv.run_cv
and scored with pcgrade.eval.metrics, as in results.md.

  PYTHONPATH=$T/src $T/.venv/bin/python train_student.py --inputs $T/outputs/student_inputs --out <dir>
Prints only aggregates.
"""
import argparse
import itertools
import json
import os
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from pcgrade.eval import metrics
from pcgrade.eval.cv import average_repeats, run_cv
from pcgrade.models.ordinal_logistic import C_GRID, MIN_PER_CLASS, predict_ordinal

N_CLASSES = 4
K = N_CLASSES - 1
EPS = 1e-6
PCOLS = [f"p_gt{k}" for k in range(K)]


def logit(p):
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


# ------------------------------------------------------------------------------------- soft ordinal model
class SoftLogistic:
    """Imputer + scaler + L2 logistic regression on soft targets; with 0/1 targets it is the pipeline's model."""

    def __init__(self, C, seed):
        self.C, self.seed = C, seed

    def fit(self, X, t):
        self.imp = SimpleImputer(strategy="median").fit(X)
        self.sc = StandardScaler().fit(self.imp.transform(X))
        Xs = self.sc.transform(self.imp.transform(X))
        frac = (t > 0) & (t < 1)
        self.lr = LogisticRegression(C=self.C, max_iter=5000, random_state=self.seed)
        if frac.any():
            Xe = np.vstack([Xs, Xs[frac]])
            ye = np.r_[np.where(frac, 1, t), np.zeros(frac.sum())].astype(int)
            we = np.r_[np.where(frac, t, 1.0), 1 - t[frac]]
            self.lr.fit(Xe, ye, sample_weight=we)
        else:
            self.lr.fit(Xs, t.astype(int))
        return self

    def predict_proba(self, X):
        return self.lr.predict_proba(self.sc.transform(self.imp.transform(X)))


def fit_threshold(X, t, y, groups, seed):
    """Mirror of ordinal_logistic._fit_threshold with soft targets t; C is scored on the true labels y."""
    if min(y.sum(), (1 - y).sum()) < MIN_PER_CLASS:
        return float(t.mean())
    folds = list(GroupKFold(min(3, len(np.unique(groups)))).split(X, y, groups))
    means = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", (ConvergenceWarning, UserWarning, RuntimeWarning))
        for C in C_GRID:
            s = []
            for tr, va in folds:
                try:  # a failed fit or single-class validation fold scores NaN, like error_score=np.nan
                    s.append(-log_loss(y[va], SoftLogistic(C, seed).fit(X[tr], t[tr]).predict_proba(X[va])))
                except ValueError:
                    s.append(np.nan)
            means.append(np.mean(s))
        means = np.where(np.isnan(means), -np.inf, means)
        return SoftLogistic(C_GRID[int(np.argmax(means))], seed).fit(X, t)


def fit_soft_ordinal(X, Y, gs_class, groups, seed):
    return [fit_threshold(X, Y[:, k], (gs_class > k).astype(int), groups, seed) for k in range(K)]


# ------------------------------------------------------------------------------------------- targets
def teacher_logits(rows, source, w):
    path = logit(rows[[f"path_p_gt{k}" for k in range(K)]].to_numpy(float))
    if source == "path":
        return path
    hm = logit(rows[[f"hmmri_p_gt{k}" for k in range(K)]].to_numpy(float))
    return w * path + (1 - w) * hm


def soft_targets(gs_class, z, lam, tau):
    Y = (np.asarray(gs_class)[:, None] > np.arange(K)).astype(float)
    has = ~np.isnan(z).any(axis=1)
    if lam > 0 and has.any():
        Y[has] = (1 - lam) * Y[has] + lam * np.minimum.accumulate(sigmoid(z[has] / tau), axis=1)
    return Y


def primary_auc(gs_class, P):
    y = np.asarray(gs_class) >= 2
    return roc_auc_score(y, P[:, 1]) if 0 < y.sum() < len(y) else np.nan


def score_config(X, gs, pid, z, lam, tau, seed, n_inner):
    Y = soft_targets(gs, z, lam, tau)
    P = np.full((len(X), K), np.nan)
    for tr, va in GroupKFold(n_inner).split(X, gs, pid):
        P[va] = predict_ordinal(fit_soft_ordinal(X[tr], Y[tr], gs[tr], pid[tr], seed), X[va])
    return primary_auc(gs, P)


# ------------------------------------------------------------------------------------------ fold function
def make_fold(splits, targets, enc, args, log):
    folds = [(r, f, set(fo["train_patients"]), set(fo["test_patients"]), rep["seed"] * 100 + f)
             for r, rep in enumerate(splits["repeats"]) for f, fo in enumerate(rep["folds"])]
    tgt = {key: g.set_index("lesion_id") for key, g in targets[targets.role == "train"].groupby(["repeat", "fold"])}
    grid = [(0.0, args.tau[0])] * (0.0 in args.lam) + \
           [(l, t) for l, t in itertools.product(sorted(args.lam), args.tau) if l > 0]

    def fold(train, test, seed):
        tr_p, te_p = set(train.patient_id), set(test.patient_id)
        cand = [(r, f) for r, f, a, b, s in folds if tr_p <= a and te_p <= b and s == seed] or \
               [(r, f) for r, f, a, b, s in folds if tr_p <= a and te_p <= b]
        if len(cand) != 1:
            raise RuntimeError(f"could not identify the outer fold (seed {seed}): {cand}")
        r, f = cand[0]
        X = pd.DataFrame(enc[f"r{r}_fold{f}"], index=enc["lesion_id"].astype(str))
        Xtr, Xte = X.loc[train.lesion_id.astype(str)].to_numpy(float), X.loc[test.lesion_id.astype(str)].to_numpy(float)
        gs, pid = train.gs_class.to_numpy(int), train.patient_id.to_numpy()
        rows = tgt[(r, f)].reindex(train.lesion_id) if (r, f) in tgt else pd.DataFrame(index=train.lesion_id)
        z = teacher_logits(rows, args.source, args.w) if len(rows.columns) else np.full((len(train), K), np.nan)

        if len(grid) > 1:
            scores = Parallel(n_jobs=args.jobs)(delayed(score_config)(Xtr, gs, pid, z, l, t, seed, args.n_inner)
                                                for l, t in grid)
            lam, tau = grid[int(np.nanargmax(scores))]  # ties go to the first config (smallest lam)
        else:
            (lam, tau), scores = grid[0], [np.nan]
        models = fit_soft_ordinal(Xtr, soft_targets(gs, z, lam, tau), gs, pid, seed)
        info = dict(repeat=r, fold=f, lam=lam, tau=tau, inner_auc=float(np.nanmax(scores)) if len(grid) > 1 else np.nan,
                    n_train=len(train), n_train_teacher=int((~np.isnan(z).any(axis=1)).sum()))
        for k, m in enumerate(models):  # standardised coefficient of the last column (volume_ml)
            info[f"coef_volume_k{k}"] = np.nan if isinstance(m, float) else float(m.lr.coef_[0, -1])
            info[f"C_k{k}"] = np.nan if isinstance(m, float) else float(m.lr.C)
        log.append(info)
        print(f"r{r} f{f}: lam {lam:g}, tau {tau:g}", flush=True)
        return predict_ordinal(models, Xte)
    return fold


# --------------------------------------------------------------------------------------------- reporting
def report(S, lesions, student, args):
    preds = {"student": student}
    for name in ["hmmri_proxy_encoder", "mpmri_radiomics", "lesion_size_only"]:
        path = f"{S}/baselines/{name}.csv"
        if os.path.exists(path):
            df = pd.read_csv(path)
            miss = [c for c in ["patient_id", "gs_class"] if c not in df.columns]
            preds[name] = df.merge(lesions[["lesion_id"] + miss], on="lesion_id") if miss else df
    avg = {k: average_repeats(v) for k, v in preds.items()}
    ref = "hmmri_proxy_encoder"
    has = set(lesions.lesion_id[lesions.has_pathology.astype(bool)])
    subsets = {"All lesions": set(lesions.lesion_id), "Lesions with pathology": has,
               "Lesions without pathology": set(lesions.lesion_id) - has}
    out = [f"# Student: source {args.source}, w {args.w}, lam grid {args.lam}, tau grid {args.tau}", ""]
    for sname, ids in subsets.items():
        sub = {k: v[v.lesion_id.isin(ids)].reset_index(drop=True) for k, v in avg.items()}
        g = sub["student"].gs_class
        out += [f"## {sname}: {len(g)} lesions, {int((g >= 2).sum())} at 4+3 or higher", ""]
        if not 0 < (g >= 2).sum() < len(g):
            out += ["(one class only; not scored)", ""]
            continue
        for name, df in sub.items():
            out += [f"### {name}", "", "```", str(metrics.bootstrap_ci(df, N_CLASSES)), "```", ""]
        if ref in sub:
            for label, d in [("AUC 4+3 or higher", metrics.paired_auc_difference(sub["student"], sub[ref], k=1)),
                             ("AUC 7 or higher", metrics.paired_auc_difference(sub["student"], sub[ref], k=0)),
                             ("QWK", metrics.paired_qwk_difference(sub["student"], sub[ref], N_CLASSES))]:
                out.append(f"- student vs {ref}, {label}: {d}")
            out.append("")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--inputs", required=True, help="student_inputs folder of the teacher run")
    ap.add_argument("--out", required=True)
    ap.add_argument("--source", choices=["teacher", "path"], default="teacher")
    ap.add_argument("--w", type=float, default=0.5, help="pathology weight in the teacher logit mix")
    ap.add_argument("--lam", type=float, nargs="+", default=[0, 0.25, 0.5, 0.75, 1.0])
    ap.add_argument("--tau", type=float, nargs="+", default=[1, 2, 4])
    ap.add_argument("--n-inner", type=int, default=5, help="inner folds for choosing lam and tau")
    ap.add_argument("--jobs", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 1)))
    args = ap.parse_args()

    S = args.inputs
    os.makedirs(args.out, exist_ok=True)
    lesions = pd.read_csv(f"{S}/lesions.csv")
    splits = json.load(open(f"{S}/cv5_r10.json"))
    targets = pd.read_csv(f"{S}/teacher_targets.csv")
    with np.load(f"{S}/hmmri_encoder_features.npz", allow_pickle=True) as z:
        enc = {k: z[k] for k in z.files}

    log = []
    oof = run_cv(lesions, splits, make_fold(splits, targets, enc, args, log), N_CLASSES)
    oof.to_csv(f"{args.out}/student.csv", index=False)
    info = pd.DataFrame(log)
    info.to_csv(f"{args.out}/fold_choices.csv", index=False)

    text = report(S, lesions, oof, args)
    if args.lam == [0.0]:
        base = pd.read_csv(f"{S}/baselines/hmmri_proxy_encoder.csv")
        keys = [c for c in ["lesion_id", "repeat"] if c in base.columns and c in oof.columns]
        m = oof.merge(base, on=keys, suffixes=("", "_base"))
        diff = max(float(np.abs(m[c] - m[f"{c}_base"]).max()) for c in PCOLS)
        text = f"lam = 0 check: {len(m)} of {len(base)} baseline rows matched; max |student - baseline| = {diff:.2e}\n\n" + text
    text += "\n## Chosen (lam, tau) across the outer folds\n\n" + \
            info.groupby(["lam", "tau"]).size().rename("folds").reset_index().to_string(index=False) + "\n"
    vol = [c for c in info.columns if c.startswith("coef_volume")]
    text += "\n## Mean standardised volume coefficient per threshold\n\n" + info[vol].mean().round(3).to_string() + "\n"
    open(f"{args.out}/results.md", "w").write(text)
    print(text)


if __name__ == "__main__":
    main()
