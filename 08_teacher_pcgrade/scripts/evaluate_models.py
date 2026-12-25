"""Score the out-of-fold predictions of every trained model and compare each with the mpMRI radiomics model.

For each model in outputs/predictions/: probabilities averaged over the CV repeats, then AUC for >=4+3 vs <=3+4
(primary endpoint), AUC for GS>=7 vs 6, and quadratic-weighted kappa of the 4-class Gleason score, each with a
patient-level bootstrap 95 % CI, plus the paired patient-bootstrap difference vs the reference model (one-sided p for
model <= reference). When a teacher prediction file exists, the same table is also made on the lesions that have
pathology (the teacher's lesions), so every model is compared on the same lesions. Writes outputs/results/results.csv,
results_paired.csv and results.md.

    python scripts/evaluate_models.py
"""
import numpy as np
import pandas as pd

from pcgrade.eval.cv import average_repeats
from pcgrade.eval.metrics import bootstrap_ci, paired_auc_difference, paired_qwk_difference
from pcgrade.labels.gleason import NUM_SCORE_CLASSES as K
from pcgrade.utils.config import load_config, outputs_dir
from pcgrade.utils.seed import set_determinism
from pcgrade.utils.sidecar import write_sidecar

TEACHER = "pathology_mri_teacher"
ORDER = ["mpmri_radiomics", "hmmri_proxy_encoder", "lesion_size_only", TEACHER]
ENDPOINTS = {"auc_ge4p3": ("auc_gs_ge4p3", 1), "auc_ge7": ("auc_gs_ge7", 0)}


def ci_text(ci: pd.DataFrame, name: str) -> str:
    e, lo, hi = ci.loc[name, ["estimate", "ci_low", "ci_high"]]
    return "n/e" if np.isnan(e) else f"{e:.3f} [{lo:.3f}, {hi:.3f}]"


def diff_text(d: dict) -> tuple[str, float]:
    return f"{d['diff']:+.3f} [{d['ci_low']:+.3f}, {d['ci_high']:+.3f}]", round(d["p_one_sided"], 3)


def results_table(runs: dict, ref_name: str, boot: dict) -> pd.DataFrame:
    """One row per model: endpoint metrics with CIs and the paired difference vs the reference model."""
    ref = runs[ref_name]
    rows = []
    for name, avg in runs.items():
        ci = bootstrap_ci(avg, K, boot["n"], boot["seed"])
        y = avg.gs_class.to_numpy(int)
        row = {"model": name, "n_lesions": len(avg), "n_patients": avg.patient_id.nunique(),
               "n_ge4p3": int((y >= 2).sum()), "n_gs6": int((y == 0).sum())}
        for col, (metric, k) in ENDPOINTS.items():
            row[col] = ci_text(ci, metric)
            if name != ref_name:
                row[f"{col}_vs_ref"], row[f"{col}_p"] = diff_text(paired_auc_difference(avg, ref, k, boot["n"], boot["seed"]))
        row["qwk"] = ci_text(ci, "qwk_gs_class")
        if name != ref_name:
            row["qwk_vs_ref"], row["qwk_p"] = diff_text(paired_qwk_difference(avg, ref, K, boot["n"], boot["seed"]))
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    paths = load_config("paths")
    set_determinism(paths["runtime"]["seed"], paths["runtime"]["num_threads"])
    ev = load_config("eval")
    boot, ref_name = ev["bootstrap"], ev["reference_model"]
    pred_dir, res_dir = outputs_dir(paths, "predictions"), outputs_dir(paths, "results")
    files = sorted(pred_dir.glob("*.csv"), key=lambda f: (ORDER.index(f.stem) if f.stem in ORDER else len(ORDER), f.stem))
    runs = {f.stem: average_repeats(pd.read_csv(f)) for f in files}
    table = results_table({k: v for k, v in runs.items() if k != TEACHER}, ref_name, boot)
    table.to_csv(res_dir / "results.csv", index=False)
    note = (f"Repeat-averaged out-of-fold predictions, frozen 5-fold x 10-repeat patient-grouped CV. 95 % CI: patient "
            f"bootstrap (n={boot['n']}, seed {boot['seed']}). `_vs_ref`: paired patient-bootstrap difference vs "
            f"`{ref_name}`; `_p`: one-sided bootstrap p for model <= reference.")
    md = ["# Results", "", note, "", "## All labelled lesions (MRI models)", "",
          table.astype(object).fillna("").to_markdown(index=False), ""]
    print(table.to_string(index=False))
    if TEACHER in runs:
        ids = set(runs[TEACHER].lesion_id)
        paired = results_table({k: v[v.lesion_id.isin(ids)] for k, v in runs.items()}, ref_name, boot)
        paired.to_csv(res_dir / "results_paired.csv", index=False)
        md += ["## Lesions with pathology (every model on the teacher's lesions)", "",
               paired.astype(object).fillna("").to_markdown(index=False), ""]
        print(paired.to_string(index=False))
    (res_dir / "results.md").write_text("\n".join(md), encoding="utf-8")
    write_sidecar(res_dir / "results.md", {"bootstrap": boot, "reference_model": ref_name}, files, paths["runtime"]["seed"])


if __name__ == "__main__":
    main()
