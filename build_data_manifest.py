#!/usr/bin/env python3
"""
build_data_manifest.py - list where every data input and output of the pipeline lives on the cluster.

Writes DATA_MANIFEST.csv: one row per data location (step, what it is, path, exists, size,
file count, last modified, and for output folders the names of the items inside).
Only folder-level information is recorded, so no slide names or patient data end up in the file.

Usage (on the cluster):
  python3 build_data_manifest.py --out <PIPELINE_DIR>/DATA_MANIFEST.csv
"""
import argparse
import csv
import os
import time

DATA = "<DATA_DIR>"
W = "<WORK_DIR>"
B = "<SHARED_DIR>"
TR = "<TEACHER_RUN>"
Y = "<TILING_DIR>"
L = "<PCGRADE_DIR>"

# (step, description, path, list_contents)
# list_contents=True only for folders whose item names are not slide or accession names.
ENTRIES = [
    ("raw", "MRI scans (.mat), read-only source", DATA + "/HM-MRI_data", False),
    ("raw", "H&E whole-slide images, read-only source", DATA + "/Histopathology_data", False),
    ("raw", "Label sheet: inventory of the prostatectomy image data, prepare_data.py input", L + "/data/inputs/label_sheet.xlsx", False),
    ("0a", "Slide QC records", W + "/qc_slides.txt", False),
    ("0a", "Slide QC records", Y + "/labels/qc", False),
    ("1", "v7 tiling output: per-slide tile coordinates and status", Y + "/path_v7/coords", False),
    ("1", "v7 tiling output: per-slide summaries", Y + "/path_v7/summaries", False),
    ("1", "v7 tiling output: debug images and thumbnails", Y + "/path_v7/debug", False),
    ("1", "v7 tiling output: whole folder (incl. TFRecords)", Y + "/path_v7", True),
    ("2", "Tile sharpness scores (blur filter input)", B + "/labels/sharpness", False),
    ("3", "HistoEncoder tile features, <patient>/<slide>.npz", B + "/features/256px_256um", False),
    ("3", "HistoEncoder pretrained weights (public, TORCH_HOME)", B + "/weights/hub", False),
    ("3", "Slide list for feature jobs", B + "/code/<slide_list>.txt", False),
    ("3", "Slide list for feature jobs", B + "/code/new_slides.txt", False),
    ("4a", "Manual QuPath outlines (GeoJSON)", B + "/annotations/reviewed", False),
    ("4a", "Unfinished outline, not used", B + "/annotations/reviewed_pending", False),
    ("-", "Automatic outline drafts, not used", B + "/annotations/drafts", False),
    ("-", "Diagnostic output", B + "/diag", False),
    ("4a", "Slides confirmed tumor-free", B + "/annotations/no_tumor_slides.csv", False),
    ("4b", "Outline check results", B + "/annotations/reviewed_check.csv", False),
    ("-", "Superseded per-slide tile labels (not used)", B + "/labels/v7", False),
    ("5", "Team tile table (teacher input)", Y + "/labels/lesion_tiles.csv", False),
    ("0b", "Transcribed review forms", Y + "/Tumor Matching Pathology Report.xlsx", False),
    ("5", "Outline fixes applied at labelling time", Y + "/fixes.csv", False),
    ("5", "Per-tumor tile counts", Y + "/labels/lesion_summary.csv", False),
    ("5", "Tile-labelling checks", Y + "/labels/checks.txt", False),
    ("5", "Outline decisions log", Y + "/labels/outline_decisions.md", False),
    ("5", "Unassigned-outline template for the fixes file", Y + "/labels/unassigned_outlines.csv", False),
    ("6a", "MRI lesions", B + "/labels/lesions.csv", False),
    ("6a", "Report tumor table (corrected)", B + "/labels/tumors.csv", False),
    ("6a", "MRI lesion -> tumor matches (corrected)", B + "/labels/lesion_tumor_matches.csv", False),
    ("6b", "Pathology outline -> tumor matches", B + "/labels/outline_tumor_matches.csv", False),
    ("6b", "Slide orientation per patient", B + "/labels/orientation_by_patient.csv", False),
    ("7", "Gleason corrections record", B + "/labels/gleason_corrections.csv", False),
    ("7", "Pre-correction backups", B + "/labels/tumors.csv.bak_20261114", False),
    ("8", "Teacher prepared data (labels, features, inputs)", TR + "/data", True),
    ("8", "Teacher outputs (models, predictions, student inputs)", TR + "/outputs", True),
    ("9", "Pooled tumor features and lesion table", B + "/labels/tumor_features", True),
    ("8", "Out-of-fold predictions (MRI-only, teacher)", TR + "/outputs/predictions", True),
    ("8", "Model comparison tables", TR + "/outputs/results", True),
    ("8", "Teacher targets and MRI encoder features per repeat", TR + "/outputs/distillation", False),
    ("9b", "Pathology-only baseline inputs", Y + "/labels/mri_path", True),
    ("9b", "Pathology-only baseline results", Y + "/labels/path_model", True),
    ("10", "Student inputs without volume features", W + "/student_inputs_novol", True),
    ("10", "Student runs (predictions, fold choices, results; no model files)", W + "/student_runs", True),
    ("analysis", "Reports and figures", B + "/reports", True),
    ("logs", "Slurm job logs", W + "/logs", False),
]


def scan(path):
    """Return (size_bytes, n_files, newest_mtime) for a file or folder."""
    if os.path.isfile(path):
        st = os.stat(path)
        return st.st_size, 1, st.st_mtime
    size = n = 0
    newest = 0.0
    for root, dirs, files in os.walk(path, onerror=lambda e: None):
        for f in files:
            try:
                st = os.stat(os.path.join(root, f))
            except OSError:
                continue
            size += st.st_size
            n += 1
            newest = max(newest, st.st_mtime)
    return size, n, newest


def human(b):
    for unit in ["B", "KB", "MB", "GB", "TB"]:
        if b < 1024 or unit == "TB":
            return f"{b:.1f} {unit}" if unit != "B" else f"{b} B"
        b /= 1024


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="DATA_MANIFEST.csv")
    args = ap.parse_args()

    rows = []
    for step, desc, path, list_contents in ENTRIES:
        print(f"[{step}] {path}", flush=True)
        row = {"step": step, "description": desc, "path": path, "exists": "no",
               "size": "", "n_files": "", "last_modified": "", "contents": ""}
        if os.path.exists(path):
            try:
                size, n, newest = scan(path)
                row.update(exists="yes", size=human(size), n_files=n,
                           last_modified=time.strftime("%Y-%m-%d", time.localtime(newest)) if newest else "")
                if list_contents and os.path.isdir(path):
                    items = sorted(os.listdir(path))
                    row["contents"] = "; ".join(items[:25]) + (f"; ... (+{len(items) - 25})" if len(items) > 25 else "")
            except PermissionError:
                row["exists"] = "no read permission"
        elif path.startswith("D:/"):
            row["exists"] = "lab PC"
        rows.append(row)

    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\nWrote {args.out}")
    for r in rows:
        if r["exists"] != "yes":
            print(f"  {r['exists']:>18}: {r['path']}")


if __name__ == "__main__":
    main()
