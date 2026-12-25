"""
outline_matching.py - match reviewed QuPath tumour outlines to pathology-report tumours.

Pathology counterpart of pcgrade.labels.lesion_matching (MRI lesion -> tumour). It reuses
that module's location parsing, clock-ring sectors, location cost, unmatched cost and tier
rules (and configs/matching.yaml), so both matchings follow the same conventions.

Matching unit ("outline group"), per slide:
  - shapes named 'Tumor ?A', 'Tumor ?B', ... : one group per letter (pieces of one tumour)
  - each shape named 'Tumor ?' (no letter)     : its own group
  - shapes named with a report number, e.g. 'Tumor 1' : a GOLD group, fixed to that tumour
  'Uncertain' shapes, the ink guide and drafts are not matched.

Per group it measures, on the slide's low-res gland mask, the same descriptors as
lesion_geometry (clock-sector fractions, side, lateral offset, off-centre fraction) and the
largest diameter in mm. Differences from the MRI matcher:
  - size is one-sided: a slice can show less of a tumour than its reported maximum, so only
    outlines clearly LARGER than the report size are penalised; no MRI calibration, no rank
  - several groups on a slide may match the same tumour (a small penalty per extra group)
  - any group may stay unmatched (tumours not in the table, e.g. not seen on MRI)
  - slide orientation is a setting (--orientation CSV per slide, default front-up and
    patient-left on image-right); each slide also reports how much better the match would be
    with left and right flipped, to flag slides that may be mounted the other way.

Output: outline_tumor_matches.csv (one row per group) with the tumour, costs, margin, tier,
candidate set and Gleason targets; labelled tiers follow matching.yaml.

Modes: by default, outlines named with a report tumour id ('<tumor_id>' or 'Tumor 2') are
gold and only 'Tumor ?' outlines are matched. --blind matches every outline as if unnamed and adds
agrees_with_name, to measure the matcher against the reviewer's identifications.

Usage:
  python outline_matching.py --reviewed <shared>/annotations/reviewed --summaries <v7>/summaries \
      --debug <v7>/debug --tumors <shared>/labels/tumors.csv --config <repo>/configs/matching.yaml \
      --pcgrade_src <shared>/code/pcgrade_src --out <shared>/labels/outline_tumor_matches.csv \
      [--orientation orientation.csv]
"""
import argparse
import csv
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage

MIDLINE_FRAC = 0.15          # same as lesion_geometry
SIZE_TOL = 1.15              # outline may exceed report size by 15% before any penalty
SIZE_FULL = 2.0              # cost reaches 1 at this many times the (tolerated) report size
DUP_PENALTY = 0.25           # each extra group assigned to an already-used tumour
FLIP_FLAG = 1.0              # flag slide if flipping left/right lowers total cost by this much


# ── helpers ───────────────────────────────────────────────────────────────────
def slide_key(name):
    s = Path(str(name)).name
    s = re.sub(r"\.geojson$", "", s, flags=re.I)
    s = re.sub(r"(\.vsi)?[\s_]*-[\s_]*\d+x$", "", s, flags=re.I)
    s = re.sub(r"_vsi$|\.vsi$", "", s, flags=re.I)
    return re.sub(r"\s+", "_", s).lower()


def project_patient_id(lab_id, known):
    """Map a lab case id to the tumour table's patient_id:
    '<case_id>' -> '<patient_id>', '<case_id>' -> '<patient_id>'."""
    if lab_id in known:
        return lab_id
    m = re.match(r"^(?:.*_)?(\d+)-\d+-0*(\d+)$", str(lab_id))
    if not m:
        return None
    irb, n = m.group(1), int(m.group(2))
    for c in (f"<cohort>{irb}_<patient>{n:03d}", f"<cohort>{irb}_<patient>{n}"):
        if c in known:
            return c
    return None


def read_groups(geojson):
    """Return dict group_key -> {'kind': 'gold'|'free', 'tumor_no': int|None, 'rings': [...]}"""
    g = json.loads(Path(geojson).read_text())
    feats = g.get("features", g) if isinstance(g, dict) else g
    groups, n_plain = {}, 0
    for f in feats if isinstance(feats, list) else [feats]:
        p = f.get("properties", {}) or {}
        c = p.get("classification")
        cls = ((c.get("name") if isinstance(c, dict) else c) or "").strip().lower()
        if cls != "tumor":
            continue
        geo = f.get("geometry") or {}
        polys = [geo["coordinates"]] if geo.get("type") == "Polygon" else (
            geo.get("coordinates", []) if geo.get("type") == "MultiPolygon" else [])
        name = (p.get("name") or "Tumor ?").strip()
        m_id = re.match(r"^(<cohort>\d+_pat\d+)_t(\d+)$", name, flags=re.I)
        m_gold = m_id or re.match(r"^tumou?r\s*#?\s*(\d+)$", name, flags=re.I)
        m_letter = re.match(r"^tumou?r\s*\?\s*([a-z])$", name, flags=re.I)
        if m_gold:
            no = int(m_gold.group(m_gold.lastindex))
            key, kind = f"gold_{no}", "gold"
        elif m_letter:
            key, kind, no = f"?{m_letter.group(1).upper()}", "free", None
        else:
            n_plain += 1
            key, kind, no = f"?{n_plain}", "free", None
        grp = groups.setdefault(key, {"kind": kind, "tumor_no": no, "polys": [], "names": set(),
                                      "name_patients": set()})
        if m_id:
            grp["name_patients"].add(m_id.group(1).lower())
        grp["polys"] += polys
        grp["names"].add(name)
    return groups


def gland_frame(tissue_mask_path):
    t = cv2.imread(str(tissue_mask_path), cv2.IMREAD_GRAYSCALE) > 127
    s = cv2.morphologyEx(t.astype(np.uint8), cv2.MORPH_CLOSE,
                         cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))) > 0
    s = ndimage.binary_fill_holes(s)
    lab, n = ndimage.label(s)
    s = lab == (np.argmax(ndimage.sum(s, lab, range(1, n + 1))) + 1)
    ys, xs = np.nonzero(s)
    return {"shape": t.shape, "gx": (xs.min() + xs.max()) / 2, "gy": ys.mean(),
            "hw": max((xs.max() - xs.min()) / 2, 1.0), "hap": max((ys.max() - ys.min()) / 2, 1.0)}


def feret_mm(pts_px, mpp):
    pts = np.unique(np.asarray(pts_px, float), axis=0)
    if len(pts) < 2:
        return 0.0
    try:
        from scipy.spatial import ConvexHull
        pts = pts[ConvexHull(pts).vertices]
    except Exception:
        pass
    d = np.sqrt(((pts[:, None, :] - pts[None, :, :]) ** 2).sum(-1)).max()
    return float(d * mpp / 1000.0)


def describe_group(grp, frame, ds, mpp, col_sign, row_sign, sector_fractions):
    m = np.zeros(frame["shape"], np.uint8)
    for rings in grp["polys"]:
        cv2.fillPoly(m, [np.round(np.asarray(r, float) / ds).astype(np.int32) for r in rings if len(r) >= 3], 1)
    yy, xx = np.nonzero(m)
    if len(xx) == 0:
        return None
    lat_all = col_sign * (xx - frame["gx"]) / frame["hw"]
    post_all = row_sign * (yy - frame["gy"]) / frame["hap"]
    fr, off = sector_fractions(lat_all, post_all)
    lat = col_sign * (xx.mean() - frame["gx"]) / frame["hw"]
    verts = [pt for rings in grp["polys"] for r in rings for pt in r]
    row = {"lat_norm": float(lat), "off_centre_frac": float(off),
           "side": "midline" if abs(lat) < MIDLINE_FRAC else ("L" if lat > 0 else "R"),
           "name_side": None, "name_ant": False, "ext_max_mm": feret_mm(verts, mpp)}
    row.update({f"sec{i}": float(fr[i]) for i in range(12)})
    return row


def size_cost(ext_mm, path_mm):
    if not (np.isfinite(ext_mm) and np.isfinite(path_mm)) or ext_mm <= 0 or path_mm <= 0:
        return 0.0
    r = ext_mm / (SIZE_TOL * path_mm)
    return 0.0 if r <= 1 else float(min(np.log(r) / np.log(SIZE_FULL), 1.0))


# ── assignment allowing several groups per tumour ─────────────────────────────
def solve(cost, unmatched, n_copies, BIG, solve_assignment):
    """Expand each tumour into n_copies columns (copies after the first cost DUP_PENALTY)."""
    n_g, n_t = cost.shape
    cols = [(j, k) for j in range(n_t) for k in range(n_copies)]
    exp = np.array([[cost[i, j] + (DUP_PENALTY * k if cost[i, j] < BIG else 0) for (j, k) in cols]
                    for i in range(n_g)]) if n_g else np.zeros((0, len(cols)))
    pairs, total = solve_assignment(exp, unmatched)
    return {i: cols[c][0] for i, c in pairs}, total


def match_slide(G, T, codes, w, BIG, unmatched, solve_assignment, location_cost, tiers, tier_fn, path_mm):
    n_g, n_t = len(G), len(T)
    cost = np.zeros((n_g, n_t))
    parts = {}
    for i, g in enumerate(G):
        for j in range(n_t):
            if codes[j].empty:
                loc, forb = 2.0 * 0.8, False          # uncoded tumour: fixed cost, as in lesion_matching
            else:
                c = location_cost(g, codes[j], w)
                forb, loc = c >= BIG, (0.0 if c >= BIG else c)
            sc = size_cost(g["ext_max_mm"], path_mm[j])
            parts[(i, j)] = (loc, sc)
            cost[i, j] = BIG if forb else loc + w["size"] * sc
    chosen, best = solve(cost, unmatched, max(n_g, 1), BIG, solve_assignment)
    out = []
    for i in range(n_g):
        if i not in chosen:
            out.append({"tumor": None, "tier": "unmatched", "margin": None, "total": None,
                        "loc": None, "size": None, "cands": ""})
            continue
        j = chosen[i]
        alt = cost.copy(); alt[i, j] = BIG
        _, t_alt = solve(alt, unmatched, max(n_g, 1), BIG, solve_assignment)
        margin = float(min(t_alt - best, 5.0))
        cands = []
        for k in range(n_t):
            forced = cost.copy(); forced[i, :] = BIG; forced[i, k] = cost[i, k]
            if cost[i, k] >= BIG:
                continue
            _, tk = solve(forced, unmatched, max(n_g, 1), BIG, solve_assignment)
            if tk - best < tiers["high"]["margin"] or k == j:
                cands.append(k)
        t = "uncoded" if codes[j].empty else tier_fn(cost[i, j], margin, bool(codes[j].unparsed), tiers)
        out.append({"tumor": j, "tier": t, "margin": round(margin, 3), "total": round(float(cost[i, j]), 3),
                    "loc": round(parts[(i, j)][0], 3), "size": round(parts[(i, j)][1], 3), "cands": cands})
    return out, best


# ── main ──────────────────────────────────────────────────────────────────────
def main():
    p = argparse.ArgumentParser()
    for k in ("reviewed", "summaries", "debug", "tumors", "config", "pcgrade_src", "out"):
        p.add_argument(f"--{k}", required=True)
    p.add_argument("--orientation", default=None,
                   help="CSV with slide_name or patient_id (lab id), front_up (1/0), left_on_right (1/0); "
                        "default 1,1 (front up, patient's left on the image's right)")
    p.add_argument("--blind", action="store_true",
                   help="match every outline as if unnamed and report agreement with the names "
                        "(validation); by default named outlines are gold")
    a = p.parse_args()

    sys.path.insert(0, a.pcgrade_src)
    import pandas as pd
    import yaml
    from pcgrade.labels.lesion_geometry import sector_fractions
    from pcgrade.labels.lesion_matching import (BIG, location_cost, parse_location, solve_assignment,
                                                tier, unmatched_cost)

    cfg = yaml.safe_load(open(a.config))
    w = dict(cfg["weights"]) | {"rank": 0.0}
    tiers, labelled = cfg["tiers"], set(cfg["labelled_tiers"])
    um = unmatched_cost(w)

    tumors = pd.read_csv(a.tumors, dtype={"path_tumor_no": "Int64"})
    known = set(tumors.patient_id.astype(str))
    orient, orient_pt = {}, {}
    if a.orientation:
        for r in csv.DictReader(open(a.orientation)):
            o = (int(r.get("front_up", 1) or 1), int(r.get("left_on_right", 1) or 1))
            if r.get("slide_name"):
                orient[slide_key(r["slide_name"])] = o
            elif r.get("patient_id"):
                orient_pt[r["patient_id"].strip()] = o

    rows, notes = [], []
    for gj in sorted(Path(a.reviewed).glob("*.geojson")):
        s_path = next(iter(Path(a.summaries).glob(f"*/{gj.stem}.json")), None)
        if s_path is None:
            notes.append(f"{gj.stem}: no tiling summary"); continue
        summ = json.loads(s_path.read_text())
        lab_pid, slide = summ["patient_id"], summ["slide_name"]
        pid = project_patient_id(lab_pid, known)
        groups = read_groups(gj)
        if not groups:
            continue
        if pid is None:
            notes.append(f"{slide}: patient {lab_pid} not in tumour table ({len(groups)} group(s) left unmatched)")
        T = tumors[tumors.patient_id.astype(str) == pid].reset_index(drop=True) if pid else tumors.iloc[0:0]
        codes = [parse_location(v if isinstance(v, str) else "") for v in T.get("path_location", [])]
        path_mm = (10.0 * T["dim_max_cm"].astype(float)).to_numpy() if len(T) else np.array([])
        frame = gland_frame(Path(a.debug) / lab_pid / slide / "tissue_mask.png")
        ds = float(summ["settings"].get("lowres_downsample", 32))
        front_up, left_on_right = orient.get(slide_key(slide), orient_pt.get(lab_pid, (1, 1)))
        signs = (1 if left_on_right else -1, 1 if front_up else -1)

        def describe(col_sign):
            out = {}
            for key, grp in groups.items():
                d = describe_group(grp, frame, ds, summ["mpp"], col_sign, signs[1], sector_fractions)
                if d:
                    out[key] = d
            return out

        desc = describe(signs[0])
        keys = list(desc)
        free = keys if a.blind else [k for k in keys if groups[k]["kind"] == "free"]
        res = {}
        if free and len(T):
            G = [pd.Series(desc[k]) for k in free]
            out, best = match_slide(G, T, codes, w, BIG, um, solve_assignment, location_cost, tiers, tier, path_mm)
            Gf = [pd.Series(d) for k, d in describe(-signs[0]).items() if k in free]
            _, best_flip = match_slide(Gf, T, codes, w, BIG, um, solve_assignment, location_cost, tiers, tier, path_mm)
            flip_gain = round(float(best - best_flip), 3)
            res = dict(zip(free, out))
        else:
            flip_gain = None
        for k in keys:
            named = (f"{pid}_t{groups[k]['tumor_no']}" if groups[k]["kind"] == "gold" and pid else None)
            typo = bool(groups[k]["name_patients"] and pid and groups[k]["name_patients"] != {pid.lower()})
            base = {"slide_name": slide, "lab_patient_id": lab_pid, "patient_id": pid, "group": k,
                    "named_tumor": named, "name_patient_mismatch": typo,
                    "outline_names": "|".join(sorted(groups[k]["names"])), "ext_max_mm": round(desc[k]["ext_max_mm"], 1),
                    "side": desc[k]["side"], "flip_gain": flip_gain,
                    "flip_flag": bool(flip_gain is not None and flip_gain >= FLIP_FLAG)}
            if groups[k]["kind"] == "gold" and not a.blind:
                tno = groups[k]["tumor_no"]
                hit = T[T.path_tumor_no == tno] if len(T) else T
                tid = hit.path_tumor_id.iloc[0] if len(hit) else None
                base.update(path_tumor_id=tid, match_tier="gold" if tid else "gold_not_in_table",
                            margin=None, total_cost=None, location_cost=None, size_cost=None, candidate_set=tid or "")
            else:
                r = res.get(k)
                if r is None or r["tumor"] is None:
                    base.update(path_tumor_id=None, match_tier="unmatched", margin=None, total_cost=None,
                                location_cost=None, size_cost=None, candidate_set="")
                else:
                    base.update(path_tumor_id=T.path_tumor_id[r["tumor"]], match_tier=r["tier"], margin=r["margin"],
                                total_cost=r["total"], location_cost=r["loc"], size_cost=r["size"],
                                candidate_set="|".join(sorted(T.path_tumor_id[c] for c in r["cands"])))
            base["agrees_with_name"] = (base.get("path_tumor_id") == named) if (a.blind and named) else None
            rows.append(base)

    df = pd.DataFrame(rows)
    if len(df):
        meta = tumors.set_index("path_tumor_id")
        lab = df.match_tier.isin(labelled)
        for col in ("gs_pair", "gs_sum", "gs_class", "gs_ge7", "gs_ge4p3", "gg_derived", "dim_max_cm", "path_location"):
            if col in meta:
                df[col] = df.path_tumor_id.where(lab).map(meta[col])
        df["labelled"] = lab
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out, index=False)

    print(f"{df.slide_name.nunique() if len(df) else 0} slides, {len(df)} outline groups -> {a.out}")
    if len(df):
        print(df.match_tier.value_counts().to_string())
        print(f"labelled (gets Gleason): {int(df.labelled.sum())} groups")
        typos = df[df.name_patient_mismatch]
        if len(typos):
            print(f"outline names whose patient part does not match the slide (possible typos): {len(typos)}")
            print(typos[["slide_name", "outline_names", "patient_id"]].to_string(index=False))
        if a.blind and df.agrees_with_name.notna().any():
            n = df[df.agrees_with_name.notna()]
            conf = n[n.match_tier.isin(["high", "likely"])]
            print(f"blind check: matches agree with names in {n.agrees_with_name.astype(bool).mean():.0%} "
                  f"of {len(n)} named groups ({conf.agrees_with_name.astype(bool).mean():.0%} of "
                  f"{len(conf)} confident matches)")
        flagged = df[df.flip_flag].slide_name.unique()
        print(f"slides where flipping left/right fits much better: {len(flagged)}"
              + (f" e.g. {', '.join(flagged[:5])}" if len(flagged) else ""))
    for n in notes[:20]:
        print("NOTE:", n)


if __name__ == "__main__":
    main()
