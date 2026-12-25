"""
stain_check.py - is the grade probe partly reading slide staining?

Staining varies from slide to slide within each cohort, so the cohort checks don't rule it out, and
leave-one-patient-out doesn't either if high-grade tumours tend to sit on differently stained slides.

Each tumour's stain = mean red minus mean blue of its slides (the slide colour recorded at feature
extraction, <features_dir>/<patient>/<slide>.json "mean"), averaged over its slides weighted by the
in-focus tiles it has on each. Higher = pinker (more eosin), lower = bluer (more haematoxylin).

  1. stain alone      AUC of the stain value. Below 0.5 means bluer tumours are higher grade; the
                      strength is the distance from 0.5 in either direction.
  2. paired test      pathology alone vs stain alone. Stain is oriented in whichever direction
                      predicts grade better on these tumours, which flatters stain, so a gain for
                      pathology here is conservative.
  3. within stain     the probe's AUC inside each third of tumours by stain (similar staining).
                      If the probe works among similarly stained tumours, staining isn't driving it.

Reads tumor_predictions.csv from grade_probe.py (held-out scores); runs in seconds, no Slurm job.
Usage:
  python stain_check.py --pred <shared>/reports/grade_probe_checks/tumor_predictions.csv \
      --tumor_dir <shared>/labels/tumor_features --features_dir <shared>/features/256px_256um
Also imported by grade_probe.py, which runs it as part of --checks.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from paired_auc import ENDPOINT_CUT, ENDPOINT_DESC, paired_diff


def tumour_stain(tumor_dir, features_dir):
    """path_tumor_id -> stain (red minus blue), weighted by in-focus tiles per slide."""
    d = np.load(Path(tumor_dir) / "tumor_features.npz")
    js = {f.stem: f for f in Path(features_dir).glob("*/*.json")}
    rb = {}
    for s in np.unique(d["slide_names"]):
        if s in js:
            m = json.loads(js[s].read_text()).get("mean")
            if m:
                rb[s] = float(m[0]) - float(m[2])
    ps = pd.DataFrame({"tid": d["slide_tumor_ids"], "slide": d["slide_names"], "w": d["slide_n_tiles"]})
    ps["rb"] = ps.slide.map(rb)
    missing = int(ps.rb.isna().sum())
    ps = ps.dropna(subset=["rb"])
    stain = ps.groupby("tid").apply(lambda g: np.average(g.rb, weights=g.w))
    return stain, missing


def auc_ci(y, s, pats, n_boot=2000, seed=0):
    ok = ~np.isnan(s)
    y, s, pats = y[ok], s[ok], pats[ok]
    auc = roc_auc_score(y, s)
    rng = np.random.default_rng(seed)
    ups = np.unique(pats)
    idx_by = {p: np.where(pats == p)[0] for p in ups}
    b = []
    for _ in range(n_boot):
        i = np.concatenate([idx_by[p] for p in rng.choice(ups, len(ups))])
        if len(np.unique(y[i])) == 2:
            b.append(roc_auc_score(y[i], s[i]))
    lo, hi = np.percentile(b, [2.5, 97.5])
    return auc, lo, hi, int(ok.sum())


def run(pred, stain, n_boot=2000):
    lines, rows = [], []
    st = pred.path_tumor_id.map(stain).to_numpy(float)
    gg, pats = pred.grade_group.to_numpy(), pred.patient_id.to_numpy()
    lines.append(f"Stain (red minus blue) per tumour: median {np.nanmedian(st):.1f}, "
                 f"range {np.nanmin(st):.1f} to {np.nanmax(st):.1f}; tumours without a value: {int(np.isnan(st).sum())}")
    thirds = pd.qcut(pd.Series(st), 3, labels=["bluest third", "middle third", "pinkest third"]).to_numpy()
    for key, cut in ENDPOINT_CUT.items():
        col = f"{key}_tumour_level"
        if col not in pred:
            continue
        y = (gg >= cut).astype(int)
        path = pred[col].to_numpy(float)
        lines.append(f"{ENDPOINT_DESC[key]}:")
        auc, lo, hi, n = auc_ci(y, st, pats, n_boot)
        lines.append(f"  stain alone                     : AUC {auc:.2f} (95% CI {lo:.2f}-{hi:.2f}), {n} tumours"
                     f" -> {'bluer = higher grade' if auc < 0.5 else 'pinker = higher grade'}, "
                     f"strength {abs(auc - 0.5):.2f} from chance")
        rows.append(dict(endpoint=key, check="stain alone", auc=auc, lo=lo, hi=hi, n=n))
        oriented = st if auc >= 0.5 else -st
        d, (dlo, dhi), p, n2, _ = paired_diff(y, path, oriented, pats, n_boot)
        verdict = "gain" if dlo > 0 else "loss" if dhi < 0 else "no clear difference"
        lines.append(f"  pathology alone vs stain alone  : AUC difference {d:+.3f} (95% CI {dlo:+.3f} to {dhi:+.3f}),"
                     f" p = {p:.3f} -> {verdict}")
        rows.append(dict(endpoint=key, check="pathology vs stain (paired)", auc=d, lo=dlo, hi=dhi, n=n2, p=p))
        for t in ["bluest third", "middle third", "pinkest third"]:
            m = thirds == t
            npos, nneg = int(y[m].sum()), int((1 - y[m]).sum())
            if npos >= 2 and nneg >= 2:
                a, l, h, nn = auc_ci(y[m], path[m], pats[m], n_boot)
                lines.append(f"  probe within {t:<14}    : AUC {a:.2f} (95% CI {l:.2f}-{h:.2f}), "
                             f"{npos} pos / {nneg} neg")
                rows.append(dict(endpoint=key, check=f"probe within {t}", auc=a, lo=l, hi=h, n=nn))
            else:
                lines.append(f"  probe within {t:<14}    : too few positives or negatives ({npos} / {nneg})")
    lines.append("Reading: stain alone near 0.5, pathology clearly beating stain, and the probe holding up "
                 "within each stain third = staining isn't driving the result. Stain alone far from 0.5 is "
                 "a warning only if the probe also weakens among similarly stained tumours.")
    return lines, pd.DataFrame(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pred", required=True)
    p.add_argument("--tumor_dir", required=True)
    p.add_argument("--features_dir", required=True)
    p.add_argument("--n_boot", type=int, default=2000)
    a = p.parse_args()
    pred = pd.read_csv(a.pred)
    stain, missing = tumour_stain(a.tumor_dir, a.features_dir)
    if missing:
        print(f"WARNING: {missing} tumour-slide pairs have no slide colour in the feature .json files")
    lines, df = run(pred, stain, a.n_boot)
    text = "Staining check (patient-level bootstrap)\n" + "=" * 40 + "\n" + "\n".join(lines)
    out = Path(a.pred).parent
    (out / "stain_results.txt").write_text(text + "\n")
    df.round(4).to_csv(out / "stain_results.csv", index=False)
    print(text)
    print(f"\n-> {out}/stain_results.txt, stain_results.csv")


if __name__ == "__main__":
    main()
