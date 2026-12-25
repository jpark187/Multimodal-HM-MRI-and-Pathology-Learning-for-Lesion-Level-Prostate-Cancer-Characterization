#!/usr/bin/env python3
"""
make_folds_csv.py - turn the saved CV splits (cv5_r10.json) into folds.csv.

One row per patient per repeat: repeat, seed, patient_id, test_fold
(the outer fold in which that patient is held out; in every other fold of that repeat it is
a training patient). Also checks that each patient is tested exactly once per repeat.

Usage (on the cluster):
  python3 make_folds_csv.py --splits <TEACHER_RUN>/data/splits/cv5_r10.json \
      --out <PIPELINE_DIR>/folds.csv
"""
import argparse
import csv
import json
from collections import Counter

ap = argparse.ArgumentParser()
ap.add_argument("--splits", required=True)
ap.add_argument("--out", required=True)
args = ap.parse_args()

s = json.load(open(args.splits))
rows, problems = [], []
for r, rep in enumerate(s["repeats"]):
    seen = Counter()
    for f, fold in enumerate(rep["folds"]):
        for pid in fold["test_patients"]:
            rows.append({"repeat": r, "seed": rep["seed"], "patient_id": pid, "test_fold": f})
            seen[pid] += 1
    everyone = set().union(*(set(fo["train_patients"]) | set(fo["test_patients"]) for fo in rep["folds"]))
    bad = [p for p in everyone if seen[p] != 1]
    if bad:
        problems.append(f"repeat {r}: {len(bad)} patient(s) not tested exactly once")

rows.sort(key=lambda x: (x["repeat"], x["test_fold"], x["patient_id"]))
with open(args.out, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=["repeat", "seed", "patient_id", "test_fold"])
    w.writeheader()
    w.writerows(rows)

n_pat = len({x["patient_id"] for x in rows})
print(f"{s['n_splits']} folds x {s['n_repeats']} repeats, grouped by {s['group_col']}, "
      f"stratified by {s['strat_col']}: {n_pat} patients, {len(rows)} rows -> {args.out}")
for r in range(len(s["repeats"])):
    sizes = Counter(x["test_fold"] for x in rows if x["repeat"] == r)
    print(f"  repeat {r} (seed {s['repeats'][r]['seed']}): test patients per fold {[sizes[f] for f in sorted(sizes)]}")
print("\n".join(problems) if problems else "Check passed: every patient is tested exactly once per repeat.")
