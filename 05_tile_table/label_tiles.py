"""
label_tiles.py - give every tile a tumour ID and Gleason grade from the reviewed outlines.

Inputs
  --coords    path_v7/coords                         one <slide>.json per slide (tile centres cx, cy
                                                     in full-resolution pixels, plus status)
  --outlines  <SHARED_DIR>/annotations/reviewed      one <slide>.geojson per slide; tumour features are
                                                     class "Tumor" named <patient_id>_t<Ca#>
                                                     (e.g. <tumor_id>), plus "Uncertain"
  --lesions   Tumor Matching Pathology Report.xlsx   sheet "lesions" (or a CSV export of it):
                                                     case_id, ca_num, gleason_primary/secondary
                                                     (or GS Breakdown like "3+4")

Rules
  A tile is tested at its centre and its four corners.
    tumour    centre and all corners inside one Tumor outline
    boundary  centre inside a Tumor outline but some corner outside (straddles the ink line)
    uncertain centre inside an "Uncertain" outline
    overlap   centre inside two different tumours
    unassigned centre inside a Tumor outline with no tumour number (e.g. 'Tumor ?'); tumour
              tissue, but not usable for a lesion until --fixes gives it a Ca#
    benign    centre outside every outline
  --fixes CSV (slide, outline_name, tumor_id) renames outlines before labelling; the run writes
  unassigned_outlines.csv as a template for it.
  Only status == "ok" tiles are kept unless --all-status is given.
  case_id -> patient_id uses the same rule as Lam's repo (pcgrade.labels.tumor_sheet):
    '<case_id>' -> '<patient_id>', '<case_id>' / '<case_id>' -> '<patient_id>'.

Outputs (in --out_dir)
  lesion_tiles.parquet (or .csv if pyarrow is missing)   one row per tile
      patient_id, slide, ix, iy, cx, cy, status, label, tumor_id, ca_num,
      gleason_primary, gleason_secondary, grade_group
      -> join to features / TFRecords on (slide, cx, cy): the TFRecord location is the tile centre.
  lesion_summary.csv   tiles per (patient, tumour, slide, label)
  checks.txt           outlines without coords, tumour IDs missing from the sheet,
                       sheet tumours never outlined, overlapping outlines

Usage (on the cluster)
  python label_tiles.py \
      --coords   <TILING_DIR>/path_v7/coords \
      --outlines <SHARED_DIR>/annotations/reviewed \
      --lesions  "Tumor Matching Pathology Report.xlsx" \
      --out_dir  <TILING_DIR>/labels
"""
import argparse
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.path import Path as MplPath

PREFIXES = {"<protocol>": "<cohort>", "<protocol>": "<cohort>"}
NAME_RE = re.compile(r"^(?P<pid><cohort>\d+_pat\d+)_t(?P<ca>\d+)$")


# ── IDs ──────────────────────────────────────────────────────────────────────
def patient_id_from_case_id(case_id: str) -> str:
    """Same rule as pcgrade.labels.tumor_sheet.patient_id_from_case_id, after dropping '<case_prefix>_'."""
    s = str(case_id).strip().replace("<case_prefix>_", "")
    head, _, num = s.rpartition("-")
    if head not in PREFIXES:
        raise ValueError(f"unknown case id prefix in {case_id!r}")
    return f"{PREFIXES[head]}_<patient>{int(num):03d}"


def grade_group(p, s):
    if pd.isna(p) or pd.isna(s):
        return pd.NA
    p, s = int(p), int(s)
    t = p + s
    if t <= 6:
        return 1
    if t == 7:
        return 2 if p == 3 else 3
    return 4 if t == 8 else 5


# ── inputs ───────────────────────────────────────────────────────────────────
def read_lesions(path: Path) -> pd.DataFrame:
    df = pd.read_excel(path, sheet_name="lesions") if path.suffix.lower() in (".xlsx", ".xls") \
        else pd.read_csv(path)
    df = df.dropna(subset=["case_id", "ca_num"]).copy()
    if "gleason_primary" not in df or df["gleason_primary"].isna().any():
        bd = df["GS Breakdown"].astype(str).str.extract(r"(\d)\s*\+\s*(\d)")
        df["gleason_primary"] = df.get("gleason_primary", pd.Series(index=df.index)).fillna(bd[0])
        df["gleason_secondary"] = df.get("gleason_secondary", pd.Series(index=df.index)).fillna(bd[1])
    df["patient_id"] = df["case_id"].map(patient_id_from_case_id)
    df["ca_num"] = df["ca_num"].astype(int)
    df["gleason_primary"] = pd.to_numeric(df["gleason_primary"]).astype("Int64")
    df["gleason_secondary"] = pd.to_numeric(df["gleason_secondary"]).astype("Int64")
    df["grade_group"] = [grade_group(p, s) for p, s in zip(df.gleason_primary, df.gleason_secondary)]
    df["grade_group"] = df["grade_group"].astype("Int64")
    df["tumor_id"] = df.patient_id + "_t" + df.ca_num.astype(str)
    return df[["tumor_id", "patient_id", "ca_num", "gleason_primary", "gleason_secondary", "grade_group"]]


def polygons(geom):
    """GeoJSON Polygon / MultiPolygon -> list of (exterior, [holes]) as numpy arrays."""
    if geom["type"] == "Polygon":
        parts = [geom["coordinates"]]
    elif geom["type"] == "MultiPolygon":
        parts = geom["coordinates"]
    else:
        return []
    return [(np.asarray(p[0], float), [np.asarray(h, float) for h in p[1:]]) for p in parts if p]


def inside(points: np.ndarray, polys) -> np.ndarray:
    """Boolean mask: point inside any exterior and outside that exterior's holes."""
    hit = np.zeros(len(points), bool)
    for ext, holes in polys:
        m = MplPath(ext).contains_points(points)
        for h in holes:
            m &= ~MplPath(h).contains_points(points)
        hit |= m
    return hit


def read_fixes(path):
    """--fixes CSV (slide, outline_name, tumor_id) -> {(slide, outline_name): tumor_id}."""
    if path is None:
        return {}
    f = pd.read_csv(path, dtype=str).fillna("")
    return {(r.slide.strip(), r.outline_name.strip()): r.tumor_id.strip() for r in f.itertuples()}


def read_outlines(fn: Path, fixes: dict):
    """{tumor_id: polys}, {unassigned outline name: polys}, uncertain polys.
    A Tumor outline whose name is not <patient>_t<Ca#> (e.g. 'Tumor ?') is still tumour tissue: it is
    kept as 'unassigned' (never benign) unless --fixes gives it a tumour ID."""
    tumors, unassigned, uncertain = {}, {}, []
    for f in json.loads(fn.read_text())["features"]:
        p = f.get("properties", {}) or {}
        cls = (p.get("classification") or {}).get("name")
        if cls == "Tumor":
            name = str(p.get("name", "")).strip()
            name = fixes.get((fn.stem, name), name) or name
            target = tumors if NAME_RE.match(name) else unassigned
            target.setdefault(name, []).extend(polygons(f["geometry"]))
        elif cls == "Uncertain":
            uncertain.extend(polygons(f["geometry"]))
    return tumors, unassigned, uncertain


def read_tiles(fn: Path) -> tuple[pd.DataFrame, float]:
    d = json.loads(fn.read_text())
    t = pd.DataFrame(d["tiles"], columns=d["columns"])
    return t, float(d["tile_size_level0_px"])


# ── per slide ────────────────────────────────────────────────────────────────
def label_slide(tiles: pd.DataFrame, size: float, tumors: dict, uncertain: list, unassigned=None):
    n = len(tiles)
    c = tiles[["cx", "cy"]].to_numpy(float)
    x0, y0 = tiles["x0"].to_numpy(float), tiles["y0"].to_numpy(float)
    e = size - 1
    corners = [np.c_[x0, y0], np.c_[x0 + e, y0], np.c_[x0, y0 + e], np.c_[x0 + e, y0 + e]]
    label = np.full(n, "benign", dtype=object)
    tumor_id = np.full(n, None, dtype=object)
    hits = np.zeros(n, int)
    for tid, polys in sorted(tumors.items()):
        cin = inside(c, polys)
        if not cin.any():
            continue
        full = cin.copy()
        for k in corners:
            full &= inside(k, polys)
        hits += cin
        tumor_id[cin & (tumor_id == None)] = tid  # noqa: E711
        label[cin & full & (label == "benign")] = "tumor"
        label[cin & ~full & (label == "benign")] = "boundary"
    label[hits > 1] = "overlap"
    outline = np.full(n, None, dtype=object)
    unassigned_counts = {}
    for name, polys in sorted((unassigned or {}).items()):
        m = inside(c, polys) & (hits == 0) & (outline == None)  # noqa: E711
        label[m], outline[m] = "unassigned", name
        unassigned_counts[name] = int(m.sum())
    if uncertain:
        label[inside(c, uncertain) & (hits == 0) & (label == "benign")] = "uncertain"
    return label, tumor_id, outline, int((hits > 1).sum()), unassigned_counts


def main():
    ap = argparse.ArgumentParser(description="Label tiles with tumour ID and Gleason from reviewed outlines")
    ap.add_argument("--coords", required=True, type=Path)
    ap.add_argument("--outlines", required=True, type=Path)
    ap.add_argument("--lesions", required=True, type=Path)
    ap.add_argument("--out_dir", required=True, type=Path)
    ap.add_argument("--all-status", action="store_true", help="keep tiles with any status, not only 'ok'")
    ap.add_argument("--fixes", type=Path, default=None,
                    help="CSV with columns slide, outline_name, tumor_id: renames outlines before labelling "
                         "(e.g. 'Tumor ?' -> <tumor_id>, or a typo <tumor_id> -> <tumor_id>)")
    a = ap.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)

    lesions = read_lesions(a.lesions)
    fixes = read_fixes(a.fixes)
    unassigned_rows = []
    coords = {p.stem: p for p in a.coords.rglob("*.json")}
    rows, notes, seen = [], [], set()
    for gj in sorted(a.outlines.glob("*.geojson")):
        slide = gj.stem
        if slide not in coords:
            notes.append(f"no coords for outline {slide}")
            continue
        tumors, unassigned, uncertain = read_outlines(gj, fixes)
        tiles, size = read_tiles(coords[slide])
        if not a.all_status:
            tiles = tiles[tiles.status == "ok"].reset_index(drop=True)
        label, tid, outline, n_over, un_counts = label_slide(tiles, size, tumors, uncertain, unassigned)
        if n_over:
            notes.append(f"{slide}: {n_over} tiles inside two tumour outlines (label 'overlap')")
        pid = json.loads(coords[slide].read_text()).get("patient_id", "")
        for name, k in un_counts.items():
            notes.append(f"{slide}: outline {name!r} has no tumour number -> {k} tiles 'unassigned' "
                         f"(add it to --fixes once the Ca# is known)")
            unassigned_rows.append({"patient_id": patient_id_from_case_id(pid) if pid else "",
                                    "slide": slide, "outline_name": name, "n_tiles": k, "tumor_id": ""})
        out = tiles[["ix", "iy", "cx", "cy", "status"]].copy()
        out.insert(0, "slide", slide)
        out.insert(0, "patient_id", patient_id_from_case_id(pid) if pid else None)
        out["label"], out["tumor_id"], out["outline_name"] = label, tid, outline
        rows.append(out)
        seen.update(tumors)
        print(f"{slide}: {len(out)} tiles | " +
              ", ".join(f"{k} {v}" for k, v in Counter(label).most_common()))

    if not rows:
        raise SystemExit("no slides labelled - check --coords and --outlines")
    df = pd.concat(rows, ignore_index=True)
    df["ca_num"] = df.tumor_id.str.extract(r"_t(\d+)$")[0].astype("Int64")
    df = df.merge(lesions.drop(columns=["patient_id", "ca_num"]), on="tumor_id", how="left")

    missing = sorted(set(df.tumor_id.dropna()) - set(lesions.tumor_id))
    for m in missing:
        notes.append(f"outlined tumour not in lesions sheet: {m}")
    outlined_patients = set(df.patient_id)
    never = sorted(set(lesions[lesions.patient_id.isin(outlined_patients)].tumor_id) - seen)
    for m in never:
        notes.append(f"tumour in sheet but never outlined (may be only on unscanned/QC-failed slides): {m}")

    path = a.out_dir / "lesion_tiles.parquet"
    try:
        df.to_parquet(path, index=False)
    except Exception:
        path = path.with_suffix(".csv")
        df.to_csv(path, index=False)
    summ = (df.groupby(["patient_id", "tumor_id", "slide", "label"], dropna=False).size()
              .rename("n_tiles").reset_index())
    summ.to_csv(a.out_dir / "lesion_summary.csv", index=False)
    # template for --fixes: fill tumor_id for each unassigned outline, then rerun with --fixes
    if unassigned_rows:
        pd.DataFrame(unassigned_rows)[["patient_id", "slide", "outline_name", "n_tiles", "tumor_id"]] \
          .to_csv(a.out_dir / "unassigned_outlines.csv", index=False)
    (a.out_dir / "checks.txt").write_text("\n".join(notes) + ("\n" if notes else "no issues\n"))
    print(f"\n{len(df)} tiles, {df.slide.nunique()} slides, {df.patient_id.nunique()} patients -> {path}")
    print(df.label.value_counts().to_string())
    print(f"{len(notes)} check notes -> {a.out_dir / 'checks.txt'}")


if __name__ == "__main__":
    main()
