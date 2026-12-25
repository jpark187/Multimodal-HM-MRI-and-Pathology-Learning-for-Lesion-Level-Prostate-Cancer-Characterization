"""
Pathology-only baseline models (IRB <protocol>, tumour level).

Question: do HistoEncoder tumour features predict Gleason grade beyond tumour size?

Run from the project root (the folder that contains labels/):
    python path_baseline.py
Options:
    python path_baseline.py --summary labels/mri_path/tumor_summary.csv \
        --features labels/mri_path/tumor_features.npz --out labels/path_model

Outputs (in --out):
    folds.csv            patient_id -> fold  (share with the MRI team)
    oof_predictions.csv  out-of-fold predictions for every task x model
    results.csv          AUC, 95% CI, repeated-CV mean/sd for every task x model
    delta_vs_size.csv    AUC gain of (features + size) over size only, with CI
    handoff_oof.csv      one row per tumour for the teacher model
"""
import argparse
import os
import warnings

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

p = argparse.ArgumentParser()
p.add_argument("--summary", default="labels/mri_path/tumor_summary.csv")
p.add_argument("--features", default="labels/mri_path/tumor_features.npz")
p.add_argument("--out", default="labels/path_model")
p.add_argument("--n_folds", type=int, default=5)
p.add_argument("--pca", type=int, default=5, help="PCA components for feature models")
p.add_argument("--C", type=float, default=1.0, help="inverse L2 strength for logistic regression")
p.add_argument("--n_repeats", type=int, default=20, help="repeated-CV seeds for stability")
p.add_argument("--n_boot", type=int, default=2000)
p.add_argument("--seed", type=int, default=0)
args = p.parse_args()
os.makedirs(args.out, exist_ok=True)
rng = np.random.default_rng(args.seed)

# ----------------------------------------------------------------------------
# 1. Load and align
# ----------------------------------------------------------------------------
summ = pd.read_csv(args.summary)
npz = np.load(args.features, allow_pickle=True)
tid = npz["tumor_ids"].astype(str)
X_tum = npz["features"].astype(np.float64)
s_tid = npz["slide_tumor_ids"].astype(str)
X_sl = npz["slide_features"].astype(np.float64)
n_sl = npz["slide_n_tiles"].astype(float)

summ = summ[summ["n_tiles"] > 0].set_index("path_tumor_id")
missing = set(tid) - set(summ.index)
assert not missing, f"tumour ids in npz but not in summary: {missing}"
df = summ.loc[tid].reset_index()
assert (df["n_tiles"].values == npz["n_tiles"]).all(), "n_tiles mismatch between csv and npz"
df["patient_id"] = df["path_tumor_id"].str.rsplit("_", n=1).str[0]
df["log_tiles"] = np.log(df["n_tiles"])
assert np.isfinite(X_tum).all() and np.isfinite(X_sl).all(), "non-finite features"

print(f"{len(df)} tumours, {df.patient_id.nunique()} patients, {len(s_tid)} tumour-slide rows")
print(df["gs_pair"].value_counts().to_string(), "\n")

# ----------------------------------------------------------------------------
# 2. Patient-grouped folds (stratified on the rare endpoint), saved for sharing
# ----------------------------------------------------------------------------
def make_folds(seed):
    sgkf = StratifiedGroupKFold(n_splits=args.n_folds, shuffle=True, random_state=seed)
    fold = np.empty(len(df), int)
    for k, (_, te) in enumerate(sgkf.split(df, df["gs_ge4p3"], df["patient_id"])):
        fold[te] = k
    return fold

df["fold"] = make_folds(args.seed)
folds = df.groupby("patient_id")["fold"].first().reset_index()
folds.to_csv(f"{args.out}/folds.csv", index=False)
print("Fold sizes (tumours / 4+3+ tumours / 3+3 tumours):")
print(df.groupby("fold").agg(n=("fold", "size"), ge4p3=("gs_ge4p3", "sum"),
                             gg1=("gs_ge7", lambda s: (s == 0).sum())).to_string(), "\n")

# ----------------------------------------------------------------------------
# 3. Tasks and models
# ----------------------------------------------------------------------------
TASKS = {
    # name: (row mask, label column, description)
    "csPCa": (np.ones(len(df), bool), "gs_ge7", "3+4 or worse vs 3+3 (all tumours)"),
    "4+3_vs_3+4": (df["gs_ge7"].values == 1, "gs_ge4p3", "4+3 or worse vs 3+4 (csPCa tumours only)"),
    "ge4+3_all": (np.ones(len(df), bool), "gs_ge4p3", "4+3 or worse vs rest (all tumours)"),
}


def lr():
    return LogisticRegression(C=args.C, max_iter=5000, class_weight="balanced")


def feat_pipe(k):
    return make_pipeline(StandardScaler(), PCA(n_components=k, random_state=0))


def fit_predict(model, tr, te, y):
    """tr/te are integer indices into df. Returns probabilities for te."""
    if model == "size":
        m = make_pipeline(StandardScaler(), lr())
        m.fit(df.loc[tr, ["log_tiles"]], y[tr])
        return m.predict_proba(df.loc[te, ["log_tiles"]])[:, 1]

    k = min(args.pca, len(tr) - 1)
    if model in ("features", "features+size"):
        fp = feat_pipe(k).fit(X_tum[tr])
        Ztr, Zte = fp.transform(X_tum[tr]), fp.transform(X_tum[te])
        if model == "features+size":
            Ztr = np.c_[Ztr, df.loc[tr, "log_tiles"]]
            Zte = np.c_[Zte, df.loc[te, "log_tiles"]]
        m = make_pipeline(StandardScaler(), lr()).fit(Ztr, y[tr])
        return m.predict_proba(Zte)[:, 1]

    if model == "slide_features":
        # train on tumour-slide rows, predict per slide, tile-weighted mean per tumour
        lab = dict(zip(df["path_tumor_id"], y))
        tr_ids, te_ids = set(df.loc[tr, "path_tumor_id"]), df.loc[te, "path_tumor_id"].values
        rtr = np.isin(s_tid, list(tr_ids))
        rte = np.isin(s_tid, te_ids)
        ytr = np.array([lab[t] for t in s_tid[rtr]])
        fp = feat_pipe(k).fit(X_sl[rtr])
        m = make_pipeline(StandardScaler(), lr()).fit(fp.transform(X_sl[rtr]), ytr)
        ps = m.predict_proba(fp.transform(X_sl[rte]))[:, 1]
        tmp = pd.DataFrame({"t": s_tid[rte], "p": ps, "w": n_sl[rte]})
        agg = tmp.groupby("t").apply(lambda g: np.average(g.p, weights=g.w))
        return agg.loc[te_ids].values
    raise ValueError(model)


MODELS = ["size", "features", "features+size", "slide_features"]


def run_cv(fold, task):
    mask, ycol, _ = TASKS[task]
    y = df[ycol].values.astype(int)
    idx = np.where(mask)[0]
    oof = {m: np.full(len(df), np.nan) for m in MODELS}
    for k in range(args.n_folds):
        te = idx[fold[idx] == k]
        tr = idx[fold[idx] != k]
        if len(te) == 0 or len(np.unique(y[tr])) < 2:
            continue
        for m in MODELS:
            oof[m][te] = fit_predict(m, tr, te, y)
    return y, idx, oof


def safe_auc(y, s):
    return roc_auc_score(y, s) if len(np.unique(y)) == 2 else np.nan


def patient_boot(y, scores, groups, n_boot):
    """Cluster bootstrap over patients. scores: dict name -> array. Returns dict of AUC samples."""
    pats = np.unique(groups)
    pos = {g: np.where(groups == g)[0] for g in pats}
    out = {k: [] for k in scores}
    for _ in range(n_boot):
        b = np.concatenate([pos[g] for g in rng.choice(pats, len(pats), replace=True)])
        if len(np.unique(y[b])) < 2:
            continue
        for k, s in scores.items():
            out[k].append(roc_auc_score(y[b], s[b]))
    return {k: np.array(v) for k, v in out.items()}


# ----------------------------------------------------------------------------
# 4. Main CV (seed 0 folds) + bootstrap CIs + repeated CV for stability
# ----------------------------------------------------------------------------
rows, delta_rows = [], []
oof_out = df[["path_tumor_id", "patient_id", "fold", "gs_pair", "n_tiles", "gs_ge7", "gs_ge4p3"]].copy()

for task, (mask, ycol, desc) in TASKS.items():
    y, idx, oof = run_cv(df["fold"].values, task)
    yy, gg = y[idx], df["patient_id"].values[idx]
    sc = {m: oof[m][idx] for m in MODELS}
    ok = np.all([np.isfinite(v) for v in sc.values()], axis=0)
    yy, gg = yy[ok], gg[ok]
    sc = {m: v[ok] for m, v in sc.items()}
    boots = patient_boot(yy, sc, gg, args.n_boot)

    # repeated CV with different patient splits
    rep = {m: [] for m in MODELS}
    for r in range(args.n_repeats):
        yr, ir, orr = run_cv(make_folds(1000 + r), task)
        for m in MODELS:
            v = orr[m][ir]
            f = np.isfinite(v)
            rep[m].append(safe_auc(yr[ir][f], v[f]))

    # size-matched subset (tumours where grades overlap in size)
    sm = (df["n_tiles"].values[idx][ok] >= 200) & (df["n_tiles"].values[idx][ok] <= 2000)

    for m in MODELS:
        lo, hi = np.percentile(boots[m], [2.5, 97.5])
        rows.append(dict(task=task, model=m, n=len(yy), n_pos=int(yy.sum()),
                         auc=round(roc_auc_score(yy, sc[m]), 3),
                         ci_lo=round(lo, 3), ci_hi=round(hi, 3),
                         repcv_mean=round(np.nanmean(rep[m]), 3),
                         repcv_sd=round(np.nanstd(rep[m]), 3),
                         # only meaningful for csPCa (where 3+3 and 3+4+ overlap in size)
                         auc_size_matched=round(safe_auc(yy[sm], sc[m][sm]), 3) if task == "csPCa" else np.nan,
                         n_size_matched=f"{int(sm.sum())} ({int(yy[sm].sum())} pos)" if task == "csPCa" else ""))
        col = np.full(len(df), np.nan)
        col[idx[ok]] = sc[m]
        oof_out[f"{task}__{m}"] = col

    for m in ["features", "features+size", "slide_features"]:
        d = boots[m] - boots["size"]
        delta_rows.append(dict(task=task, model=m,
                               delta_auc_vs_size=round(roc_auc_score(yy, sc[m]) - roc_auc_score(yy, sc["size"]), 3),
                               ci_lo=round(np.percentile(d, 2.5), 3), ci_hi=round(np.percentile(d, 97.5), 3),
                               p_better=round((d > 0).mean(), 3)))

res = pd.DataFrame(rows)
dlt = pd.DataFrame(delta_rows)
res.to_csv(f"{args.out}/results.csv", index=False)
dlt.to_csv(f"{args.out}/delta_vs_size.csv", index=False)
oof_out.to_csv(f"{args.out}/oof_predictions.csv", index=False)

pd.set_option("display.width", 200)
print(f"Settings: PCA={args.pca}, C={args.C}, folds={args.n_folds}, repeats={args.n_repeats}\n")
for task, (_, _, desc) in TASKS.items():
    print(f"=== {task}: {desc}")
    print(res[res.task == task].drop(columns="task").to_string(index=False))
    print()
print("=== AUC gain over size-only (patient bootstrap CI; p_better = share of resamples with gain > 0)")
print(dlt.to_string(index=False))

# ----------------------------------------------------------------------------
# 5. Hand-off table for the teacher model (out-of-fold only)
# ----------------------------------------------------------------------------
handoff = oof_out[["path_tumor_id", "patient_id", "fold", "gs_pair", "gs_ge7", "gs_ge4p3", "n_tiles"]].copy()
handoff["path_p_cspca"] = oof_out["csPCa__features"]
handoff["path_p_ge4p3"] = oof_out["ge4+3_all__features"]
handoff["feature_row"] = np.arange(len(df))  # row in tumor_features.npz
handoff.to_csv(f"{args.out}/handoff_oof.csv", index=False)
print(f"\nSaved to {args.out}/: folds.csv, results.csv, delta_vs_size.csv, oof_predictions.csv, handoff_oof.csv")
