"""
validate_matching.py - how reliable are the MRI lesion -> tumour matches (gold / high / likely)?

Check 2 (gold hold-out): rerun the teammate's matcher exactly as prepare_data.py does, but
without fixing the gold pairs, so it never sees them. Then compare its matches with the gold
labels, per tier. Agreement in the 'high' tier is a measured accuracy for that tier.

Check 3 (pathology side): for every paired lesion, compare the side of the gland the MRI lesion
is on (lesions.csv) with the side its matched tumour is outlined on in the pathology slides
(outline_tumor_matches.csv, reviewer-named outlines; patient's left = image right, confirmed).
The pathology outlines were never used by the MRI matcher, so this is independent evidence.

Usage:
  python validate_matching.py --lesions lesions.csv --gold gleason_labels.csv --tumors tumors.csv \
      --matches lesion_tumor_matches.csv --outline_matches outline_tumor_matches.csv \
      --config matching.yaml --pcgrade_src <shared>/code/pcgrade_src --out_dir <shared>/reports
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def check_gold(a, lesions, tumors, matches):
    sys.path.insert(0, a.pcgrade_src)
    import yaml
    from pcgrade.labels.lesion_matching import (add_tumor_ids, gold_anchors, loo_calibrations, match_all,
                                                size_anchors)
    cfg = yaml.safe_load(open(a.config))
    tumors = add_tumor_ids(tumors)
    gold = pd.read_csv(a.gold, dtype=str)
    if "mri_roi_name" in gold.columns:                        # gold label file (gleason_labels.csv)
        truth = gold_anchors(gold, lesions)                   # lesion_id -> gold path_tumor_id
    elif {"lesion_id", "tier", "path_tumor_id"} <= set(gold.columns):   # match table with gold rows
        g0 = gold[(gold.tier == "gold") & gold.path_tumor_id.notna()]
        truth = dict(zip(g0.lesion_id, g0.path_tumor_id))
    else:
        raise SystemExit("--gold must be the gold label file (with mri_roi_name) or a match table "
                         "with lesion_id, tier and path_tumor_id columns")
    if not truth:
        raise SystemExit("no gold lesions found in --gold")
    w = cfg["weights"]
    loc_only = match_all(lesions, tumors, w | {"size": 0.0, "rank": 0.0}, {}, cfg["anchor_tiers"], {})
    anchors = size_anchors(loc_only, lesions, tumors)
    fits = loo_calibrations(anchors, sorted(lesions.patient_id.unique()))
    blind = match_all(lesions, tumors, w, fits, cfg["tiers"], {}, candidates=True)

    g = blind[blind.lesion_id.isin(truth)].copy()
    g["gold_tumor"] = g.lesion_id.map(truth)
    g["agree"] = g.path_tumor_id == g.gold_tumor
    g["gold_in_candidates"] = [t in str(c).split("|") for t, c in zip(g.gold_tumor, g.candidate_set.fillna(""))]
    pair = tumors.set_index("path_tumor_id").gs_pair.to_dict()
    g["same_gleason"] = [pair.get(p) == pair.get(t) for p, t in zip(g.path_tumor_id, g.gold_tumor)]

    print(f"\nCHECK 2 - gold hold-out: {len(truth)} gold lesions; matcher run without them")
    if len(truth) < 20:
        print(f"  NOTE: only {len(truth)} gold lesions - accuracy estimates are very rough")
    tab = g.groupby("match_tier").agg(n=("agree", "size"), correct_tumour=("agree", "mean"),
                                      correct_gleason=("same_gleason", "mean"),
                                      gold_in_candidate_set=("gold_in_candidates", "mean")).round(2)
    print(tab.to_string())
    lab = g[g.match_tier.isin(["high", "likely"])]
    if len(lab):
        print(f"high + likely together: tumour correct {lab.agree.mean():.0%}, "
              f"Gleason correct {lab.same_gleason.mean():.0%} (n={len(lab)})")
    g.to_csv(Path(a.out_dir) / "check_gold_holdout.csv", index=False)
    return tab


def check_side(a, lesions, matches):
    om = pd.read_csv(a.outline_matches)
    named = om[om.outline_names.astype(str).str.contains(r"_t\d+$", regex=True)].copy()
    named["tumor"] = named.outline_names.astype(str).str.split("|").str[0]
    named = named[named.side.isin(["L", "R"])]
    named["w"] = named.ext_max_mm.clip(lower=0.1)
    side = {}
    for t, gt in named.groupby("tumor"):
        wl, wr = gt.loc[gt.side == "L", "w"].sum(), gt.loc[gt.side == "R", "w"].sum()
        frac = wl / (wl + wr)
        side[t] = "L" if frac >= 0.8 else ("R" if frac <= 0.2 else "both")

    lab = matches[matches.match_tier.isin(["gold", "high", "likely"]) & matches.path_tumor_id.notna()].copy()
    lab = lab.merge(lesions[["lesion_id", "side"]].rename(columns={"side": "mri_side"}), on="lesion_id", how="left")
    lab["path_side"] = lab.path_tumor_id.map(side)
    lab = lab[lab.path_side.notna()]

    def verdict(r):
        if r.mri_side not in ("L", "R") or r.path_side == "both":
            return "uninformative"
        return "agree" if r.mri_side == r.path_side else "disagree"

    lab["side_check"] = lab.apply(verdict, axis=1)
    print(f"\nCHECK 3 - MRI side vs pathology-outline side ({len(lab)} paired lesions with named outlines)")
    tab = lab.groupby(["match_tier", "side_check"]).size().unstack(fill_value=0)
    print(tab.to_string())
    inf = lab[lab.side_check != "uninformative"]
    for tr, gt in inf.groupby("match_tier"):
        print(f"  {tr}: sides agree in {(gt.side_check == 'agree').mean():.0%} of {len(gt)} informative lesions")
    bad = lab[lab.side_check == "disagree"]
    if len(bad):
        print("\nlesions whose MRI side contradicts the pathology side (check these):")
        print(bad[["lesion_id", "path_tumor_id", "match_tier", "mri_side", "path_side"]].to_string(index=False))
    lab.to_csv(Path(a.out_dir) / "check_side_consistency.csv", index=False)
    return tab


def main():
    p = argparse.ArgumentParser()
    for k in ("lesions", "gold", "tumors", "matches", "outline_matches", "config", "pcgrade_src", "out_dir"):
        p.add_argument(f"--{k}", required=True)
    p.add_argument("--skip_gold", action="store_true")
    a = p.parse_args()
    Path(a.out_dir).mkdir(parents=True, exist_ok=True)
    lesions = pd.read_csv(a.lesions)
    tumors = pd.read_csv(a.tumors)
    matches = pd.read_csv(a.matches)
    if not a.skip_gold:
        check_gold(a, lesions, tumors, matches)
    check_side(a, lesions, matches)
    print(f"\ndetails -> {a.out_dir}/check_gold_holdout.csv, check_side_consistency.csv")


if __name__ == "__main__":
    main()
