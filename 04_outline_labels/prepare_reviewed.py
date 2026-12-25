"""
prepare_reviewed.py - tidy and check the reviewed QuPath outline files before labeling.

For every .geojson in the reviewed folder it:
  1. finds the matching slide in the tiling summaries (QuPath names like
     'SXX-XXXXX C13-1_01.vsi - 20x.geojson' are recognised) and renames the file to
     '<slide_name>.geojson' (use --dry_run to only report),
  2. counts Tumor / Uncertain shapes and flags problems:
       - shapes with no class (would be ignored)  - leftover 'Tumor (draft)' shapes
       - files with no Tumor or Uncertain shape    - duplicate files for one slide
       - files that match no slide
  3. lists slides with tiles but no reviewed file.

Writes reviewed_check.csv next to the reviewed folder.

Usage:
  python prepare_reviewed.py --reviewed <shared>/annotations/reviewed --summaries <v7>/summaries \
      [--no_tumor <shared>/annotations/no_tumor_slides.csv] [--dry_run]

Slides with no Tumor/Uncertain shape are flagged unless listed in --no_tumor (columns
slide_name,reason): only sections confirmed tumor-free (e.g. by the report) belong there,
since missing ink alone does not confirm benign tissue.
"""
import argparse
import csv
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from slide_names import slide_key  # noqa: E402


def classes(path):
    g = json.loads(Path(path).read_text())
    feats = g.get("features", g) if isinstance(g, dict) else g
    if isinstance(feats, dict):
        feats = [feats]
    count = defaultdict(int)
    names = []
    for f in feats:
        p = f.get("properties", {}) or {}
        c = p.get("classification")
        cls = ((c.get("name") if isinstance(c, dict) else c) or "").strip()
        count[cls or "(no class)"] += 1
        if cls.lower() in ("tumor", "uncertain"):
            names.append(p.get("name") or "")
    return count, names


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--reviewed", required=True)
    p.add_argument("--summaries", required=True)
    p.add_argument("--no_tumor", default=None, help="CSV slide_name,reason of confirmed tumor-free slides")
    p.add_argument("--dry_run", action="store_true")
    a = p.parse_args()

    confirmed = {}
    if a.no_tumor and Path(a.no_tumor).exists():
        for r in csv.DictReader(open(a.no_tumor)):
            if r.get("slide_name"):
                confirmed[slide_key(r["slide_name"].strip())] = (r.get("reason") or "").strip()

    slides = {}
    for s in Path(a.summaries).glob("*/*.json"):
        j = json.loads(s.read_text())
        if j.get("status") == "OK":
            slides[slide_key(j["slide_name"])] = (j["patient_id"], j["slide_name"])

    files = sorted(Path(a.reviewed).glob("*.geojson"))
    by_slide = defaultdict(list)
    rows, unmatched = [], []
    for f in files:
        key = slide_key(f.name)
        if key not in slides:
            unmatched.append(f.name)
            continue
        by_slide[key].append(f)

    renamed = 0
    for key, fs in sorted(by_slide.items()):
        patient, slide = slides[key]
        target = Path(a.reviewed) / f"{slide}.geojson"
        problems = []
        if len(fs) > 1:
            problems.append(f"{len(fs)} files for this slide: " + "; ".join(x.name for x in fs))
            f = max(fs, key=lambda x: x.stat().st_mtime)      # report on the newest
        else:
            f = fs[0]
        count, names = classes(f)
        n_t = sum(v for k, v in count.items() if k.lower() == "tumor")
        n_u = sum(v for k, v in count.items() if k.lower() == "uncertain")
        if count.get("(no class)"):
            problems.append(f"{count['(no class)']} shape(s) with no class")
        if any(k.lower() == "tumor (draft)" for k in count):
            problems.append("leftover 'Tumor (draft)' shapes")
        status = "outlined"
        if n_t + n_u == 0:
            if key in confirmed:
                status = f"confirmed no tumor ({confirmed[key] or 'no reason given'})"
            else:
                problems.append("no Tumor or Uncertain shapes - draw them, or add the slide to "
                                "--no_tumor if the section is confirmed tumor-free")
        if len(fs) == 1 and f.name != target.name:
            if a.dry_run:
                problems.append(f"would rename from '{f.name}'")
            elif target.exists():
                problems.append(f"cannot rename '{f.name}': {target.name} already exists")
            else:
                f.rename(target)
                renamed += 1
        rows.append({"patient_id": patient, "slide_name": slide, "file": target.name,
                     "status": status, "tumor_shapes": n_t, "uncertain_shapes": n_u,
                     "names": "|".join(sorted(set(names))), "problems": " / ".join(problems)})

    reviewed_keys = set(by_slide)
    not_reviewed = sorted(slides[k][1] for k in slides if k not in reviewed_keys)

    out = Path(a.reviewed).parent / "reviewed_check.csv"
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()) if rows else ["slide_name"])
        w.writeheader()
        w.writerows(rows)

    ok = [r for r in rows if not r["problems"]]
    n_conf = sum(r["status"].startswith("confirmed") for r in ok)
    print(f"Reviewed files: {len(files)} | matched to a slide: {sum(len(v) for v in by_slide.values())} "
          f"| renamed: {renamed}{' (dry run)' if a.dry_run else ''}")
    print(f"Slides ready to label: {len(ok)} ({n_conf} confirmed tumor-free) | with problems: {len(rows) - len(ok)} "
          f"| tiled but not reviewed: {len(not_reviewed)}")
    for r in rows:
        if r["problems"]:
            print(f"  PROBLEM {r['slide_name']}: {r['problems']}")
    for n in unmatched:
        print(f"  NO SLIDE MATCHES FILE: {n}")
    for s in not_reviewed[:20]:
        print(f"  NOT REVIEWED: {s}")
    if len(not_reviewed) > 20:
        print(f"  ... and {len(not_reviewed) - 20} more")
    print(f"Details -> {out}")


if __name__ == "__main__":
    main()
