#!/usr/bin/env python3
"""
fold_composition.py - what each cross-validation test fold contains.

For every repeat and outer fold: number of test patients and lesions, lesions per Gleason class
(gs_class 0 = <=3+3, 1 = 3+4, 2 = 4+3, 3 = >=8), and how many of those lesions have pathology
(i.e. a teacher prediction). Counts only, no patient IDs, so the output can go in the repository.

Reads the teacher's targets, whose role == "test" rows are exactly the lesions scored in each fold.

Usage (on the cluster):
  python3 fold_composition.py \
      --targets <TEACHER_RUN>/outputs/distillation/teacher_targets.csv \
      --out <PIPELINE_DIR>/fold_composition.csv
"""
import argparse
import csv
from collections import defaultdict

CLASSES = {"0": "le_3+3", "1": "3+4", "2": "4+3", "3": "ge_8"}

ap = argparse.ArgumentParser()
ap.add_argument("--targets", required=True)
ap.add_argument("--out", required=True)
args = ap.parse_args()

folds = defaultdict(lambda: {"patients": set(), "lesions": 0, "with_path": 0,
                             **{c: 0 for c in CLASSES.values()}})
seen = defaultdict(set)
for r in csv.DictReader(open(args.targets)):
    if r["role"] != "test":
        continue
    key = (int(r["repeat"]), int(r["fold"]))
    if r["lesion_id"] in seen[key]:
        continue
    seen[key].add(r["lesion_id"])
    f = folds[key]
    f["patients"].add(r["patient_id"])
    f["lesions"] += 1
    cls = str(int(float(r["gs_class"])))
    f[CLASSES[cls]] += 1
    if r.get("teacher_p_gt0", "") not in ("", "nan", "NaN"):
        f["with_path"] += 1

rows = []
for (rep, fold), f in sorted(folds.items()):
    rows.append({"repeat": rep, "fold": fold, "n_patients": len(f["patients"]), "n_lesions": f["lesions"],
                 **{f"n_{c}": f[c] for c in CLASSES.values()}, "n_with_pathology": f["with_path"]})

with open(args.out, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)

cols = ["n_patients", "n_lesions"] + [f"n_{c}" for c in CLASSES.values()] + ["n_with_pathology"]
print("Repeat 0:")
print("  fold " + " ".join(f"{c[2:]:>12}" for c in cols))
for r in rows:
    if r["repeat"] == 0:
        print(f"  {r['fold']:>4} " + " ".join(f"{r[c]:>12}" for c in cols))
print("\nRange over all repeats and folds (min-max):")
for c in cols:
    vals = [r[c] for r in rows]
    print(f"  {c:<18} {min(vals)}-{max(vals)}")
total = {}
for r in rows:
    total.setdefault(r["repeat"], 0)
    total[r["repeat"]] += r["n_lesions"]
print(f"\nLesions per repeat: {sorted(set(total.values()))} (should be one number: every lesion tested once)")
print(f"Saved {len(rows)} rows -> {args.out}")
