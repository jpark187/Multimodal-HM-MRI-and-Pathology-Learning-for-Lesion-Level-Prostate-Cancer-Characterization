"""Match MRI lesions to pathology tumors by clock-ring location and tumor size, with confidence tiers.

A pathology location code is a set of positions on a 12-position axial clock ring (`pcgrade.labels.location_codes`).
A lesion's off-centre voxels are binned into the same 12 sectors (`pcgrade.labels.lesion_geometry`). Per lesion-tumor
pair (0 = consistent or uninformative, 1 = contradicts):
    ring  1 - fraction of the lesion's off-centre voxels inside the code's sectors (adjacent sectors earn half
          credit); 0.3 when almost all lesion voxels lie near the gland centre.
    lat   lesion centroid side vs the code's sides (midline-aware).
    size  |log(pathology max mm) - calibrated log(MRI extent mm)| / (SIZE_SD_CAP * sd), capped at 1. MRI underestimates
          pathology size, so log(path_mm) = a + b log(ext_mm) is fitted leave-one-patient-out on unambiguous pairs.
    rank  |lesion size rank - tumor size rank| within a patient with at least two lesions and two tumors.
A lesion-name L/R token contradicting every side of the code, or an 'Ant' name with a code more than 90 degrees from
anterior, forbids the pair. Tumors without a code cost a fixed amount and are never matched confidently.

Per patient the Hungarian assignment (any lesion may stay unmatched) minimises the weighted cost. Confidence is the
margin: the extra total cost forced when the chosen pair is forbidden. Tiers: high (margin and cost thresholds, code
fully parsed), likely, ambiguous (never labelled; `candidate_set` lists the tumors it cannot be separated from), unmatched.
Gold lesions (pathology-form matches) are fixed first and removed from the pool.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from pcgrade.labels.location_codes import ParsedLocation, parse_location

BIG = 1e3
MARGIN_CAP = 5.0
UNMATCHED_COST = 2.0
SEC_COLS = [f"sec{i}" for i in range(12)]
MIN_OFF_CENTRE = 0.3
MID_ANGLES = (0, 180, 30, -30, 150, -150)
SIZE_SD_CAP = 2.0
MIN_FIT = 8
NO_CALIBRATION = {"a": 0.0, "b": 1.0, "s": 1.0}


def add_tumor_ids(tumors: pd.DataFrame) -> pd.DataFrame:
    """Accept `patient` or `patient_id`, and build path_tumor_id from path_tumor_no when missing."""
    t = tumors.copy()
    if "patient_id" not in t and "patient" in t:
        t = t.rename(columns={"patient": "patient_id"})
    if "path_tumor_id" not in t:
        t["path_tumor_id"] = t.patient_id + "_t" + t.path_tumor_no.astype(str)
    return t


def solve_assignment(cost: np.ndarray, unmatched: float) -> tuple[list[tuple[int, int]], float]:
    """Hungarian assignment on a square matrix that lets any lesion or tumor stay unmatched at `unmatched`."""
    n_l, n_t = cost.shape
    big = np.full((n_l + n_t, n_l + n_t), BIG)
    big[:n_l, :n_t] = cost
    big[np.arange(n_l), n_t + np.arange(n_l)] = unmatched
    big[n_l + np.arange(n_t), np.arange(n_t)] = unmatched
    big[n_l:, n_t:] = 0.0
    r, c = linear_sum_assignment(big)
    pairs = [(int(i), int(j)) for i, j in zip(r, c) if i < n_l and j < n_t]
    return pairs, float(big[r, c].sum())


def tumor_angles(p: ParsedLocation) -> frozenset | None:
    """Ring angles a code allows: explicit angles, else derived from side and A/P words; None if uninformative."""
    if p.angles:
        return p.angles
    pool = {s * a for s in (-1, 1) for a in (0, 30, 60, 90, 120, 150, 180)}
    if p.sides == {"R"}:
        pool = {a for a in pool if a <= 0 or a == 180}
    elif p.sides == {"L"}:
        pool = {a for a in pool if a >= 0}
    if p.ap == {"A"}:
        pool = {a for a in pool if abs(a) <= 60}
    elif p.ap == {"P"}:
        pool = {a for a in pool if abs(a) >= 120}
    informative = bool(p.sides) or bool(p.ap)
    return frozenset(pool) if informative else None


def _bins(angles) -> set:
    return {int(round(a / 30.0)) % 12 for a in angles}


def tumor_sides(angles) -> set:
    """Sides touched by a ring-angle set; midline-only positions touch both."""
    out = set()
    if any(a < 0 and a != -180 for a in angles):
        out.add("R")
    if any(0 < a < 180 for a in angles):
        out.add("L")
    return out or {"R", "L"}


def ring_cost(les: pd.Series, angles) -> float:
    if angles is None:
        return 0.0
    if les.off_centre_frac < MIN_OFF_CENTRE:
        return 0.3
    f = les[SEC_COLS].to_numpy(dtype=float)
    inside = _bins(angles)
    near = {(b + d) % 12 for b in inside for d in (-1, 1)} - inside
    return float(np.clip(1.0 - f[list(inside)].sum() - 0.5 * f[list(near)].sum(), 0.0, 1.0))


def lat_cost(les: pd.Series, angles) -> float:
    if angles is None:
        return 0.0
    near_mid = any(a in MID_ANGLES for a in angles)
    if les.side == "midline":
        return 0.0 if near_mid else 0.5
    if les.side in tumor_sides(angles) or (near_mid and abs(les.lat_norm) < 0.3):
        return 0.0
    return 1.0


def forbidden(les: pd.Series, angles) -> bool:
    """Hard constraints from the lesion name (side token, anterior token)."""
    if angles is None:
        return False
    ns = les.get("name_side")
    if isinstance(ns, str) and ns not in tumor_sides(angles):
        return True
    return bool(les.get("name_ant", False)) and not any(abs(a) <= 90 for a in angles)


def location_cost(les: pd.Series, code: ParsedLocation, w: dict) -> float:
    """Weighted ring + side cost of one pair; BIG when the pair is forbidden."""
    ang = tumor_angles(code)
    if forbidden(les, ang):
        return BIG
    return w["ring"] * ring_cost(les, ang) + w["lat"] * lat_cost(les, ang)


def fit_size_calibration(ext_mm, path_mm) -> dict:
    """OLS of log(path_mm) on log(ext_mm): intercept a, slope b, residual sd s, n, and the median path/MRI ratio.
    Falls back to slope 1 (pure offset) when fewer than MIN_FIT pairs exist."""
    x, y = np.log(np.asarray(ext_mm, float)), np.log(np.asarray(path_mm, float))
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(x) < MIN_FIT:
        return {"a": 0.0, "b": 1.0, "s": 1.0, "n": int(len(x)), "median_ratio": float("nan")}
    b, a = np.polyfit(x, y, 1)
    res = y - (a + b * x)
    return {"a": float(a), "b": float(b), "s": float(max(res.std(ddof=2), 0.15)), "n": int(len(x)),
            "median_ratio": float(np.exp(np.median(y - x)))}


def loo_calibrations(anchors: pd.DataFrame, patients) -> dict:
    """Per-patient calibration fitted on the anchor pairs (columns patient_id, ext_mm, path_mm) of all other patients."""
    return {p: fit_size_calibration(anchors.loc[anchors.patient_id != p, "ext_mm"],
                                    anchors.loc[anchors.patient_id != p, "path_mm"]) for p in patients}


def size_cost(ext_mm, path_mm, fit: dict, cap: float = SIZE_SD_CAP) -> float:
    """0 when the calibrated expectation matches the pathology size, 1 at `cap` standard deviations or more."""
    if not (np.isfinite(ext_mm) and np.isfinite(path_mm)) or ext_mm <= 0 or path_mm <= 0:
        return 0.0
    r = np.log(path_mm) - (fit["a"] + fit["b"] * np.log(ext_mm))
    return float(min(abs(r) / (cap * fit["s"]), 1.0))


def scaled_ranks(values: np.ndarray) -> np.ndarray:
    """Rank by descending value scaled to [0, 1] (0 = largest, ties share the mean rank); NaN stays NaN."""
    v = np.asarray(values, float)
    out = np.full(len(v), np.nan)
    ok = np.isfinite(v)
    if ok.sum() >= 2:
        out[ok] = (pd.Series(v[ok]).rank(ascending=False, method="average").to_numpy() - 1) / (ok.sum() - 1)
    elif ok.sum() == 1:
        out[ok] = 0.0
    return out


def cost_tables(les: pd.DataFrame, tum: pd.DataFrame, w: dict, fit: dict) -> dict:
    """Component cost matrices (lesions x tumors) and the weighted total; forbidden pairs hold BIG in `total`."""
    les, tum = les.reset_index(drop=True), tum.reset_index(drop=True)
    codes = [parse_location(v) for v in tum["path_location"]]
    ext = les["ext_max_mm"].to_numpy(float) if "ext_max_mm" in les else np.full(len(les), np.nan)
    path = 10.0 * tum["dim_max_cm"].to_numpy(float) if "dim_max_cm" in tum else np.full(len(tum), np.nan)
    use_rank = len(les) >= 2 and len(tum) >= 2
    rl = scaled_ranks(ext) if use_rank else np.full(len(les), np.nan)
    rt = scaled_ranks(path) if use_rank else np.full(len(tum), np.nan)
    shape = (len(les), len(tum))
    comp = {k: np.zeros(shape) for k in ("loc", "size", "rank", "total")}
    for i in range(len(les)):
        for j in range(len(tum)):
            if codes[j].empty:
                loc, forb = UNMATCHED_COST * 0.8, False
            else:
                c = location_cost(les.iloc[i], codes[j], w)
                forb = c >= BIG
                loc = 0.0 if forb else c
            comp["loc"][i, j] = loc
            comp["size"][i, j] = size_cost(ext[i], path[j], fit)
            comp["rank"][i, j] = 0.0 if not (np.isfinite(rl[i]) and np.isfinite(rt[j])) else abs(rl[i] - rt[j])
            comp["total"][i, j] = BIG if forb else loc + w["size"] * comp["size"][i, j] + w["rank"] * comp["rank"][i, j]
    return comp


def unmatched_cost(w: dict) -> float:
    return UNMATCHED_COST + 0.5 * (w["size"] + w["rank"])


def assign(total: np.ndarray, unmatched: float) -> dict:
    """Optimal assignment plus, for every assigned lesion, the margin to the best alternative assignment."""
    pairs, best = solve_assignment(total, unmatched)
    out = {}
    for i, j in dict(pairs).items():
        alt = total.copy()
        alt[i, j] = BIG
        _, alt_total = solve_assignment(alt, unmatched)
        out[i] = {"tumor": j, "margin": float(min(alt_total - best, MARGIN_CAP))}
    return {"chosen": out, "best": best}


def candidate_penalties(total: np.ndarray, unmatched: float, i: int, best: float) -> np.ndarray:
    """Extra total cost of forcing lesion i onto each tumor j, against the optimum `best`."""
    pen = np.full(total.shape[1], MARGIN_CAP * 10)
    for j in range(total.shape[1]):
        if total[i, j] >= BIG:
            continue
        forced = total.copy()
        forced[i, :] = BIG
        forced[i, j] = total[i, j]
        _, t = solve_assignment(forced, unmatched)
        pen[j] = t - best
    return pen


def tier(cost: float, margin: float, partial: bool, tiers: dict) -> str:
    if cost >= BIG:
        return "unmatched"
    if margin >= tiers["high"]["margin"] and cost <= tiers["high"]["cost"] and not partial:
        return "high"
    if margin >= tiers["likely"]["margin"] and cost <= tiers["likely"]["cost"]:
        return "likely"
    return "ambiguous"


def _empty_row(lesion_id, patient_id, match_tier="unmatched", tumor=None) -> dict:
    return {"lesion_id": lesion_id, "patient_id": patient_id, "path_tumor_id": tumor, "location_cost": None,
            "size_cost": None, "rank_cost": None, "total_cost": None, "margin": None, "match_tier": match_tier,
            "candidate_set": tumor or ""}


def match_patient(les: pd.DataFrame, tum: pd.DataFrame, w: dict, fit: dict, tiers: dict,
                  candidates: bool = False) -> list[dict]:
    """One row per lesion: assigned tumor, cost components, margin, tier, and (optionally) the candidate tumor set."""
    les, tum = les.reset_index(drop=True), tum.reset_index(drop=True)
    comp = cost_tables(les, tum, w, fit)
    um = unmatched_cost(w)
    a = assign(comp["total"], um)
    codes = [parse_location(v) for v in tum["path_location"]]
    rows = []
    for i in range(len(les)):
        row = _empty_row(les.lesion_id[i], les.patient_id[i])
        if i in a["chosen"]:
            j, margin = a["chosen"][i]["tumor"], a["chosen"][i]["margin"]
            cost = comp["total"][i, j]
            t = "uncoded" if codes[j].empty else tier(cost, margin, bool(codes[j].unparsed), tiers)
            row.update(path_tumor_id=tum.path_tumor_id[j], location_cost=round(float(comp["loc"][i, j]), 3),
                       size_cost=round(float(comp["size"][i, j]), 3), rank_cost=round(float(comp["rank"][i, j]), 3),
                       total_cost=round(float(cost), 3), margin=round(margin, 3), match_tier=t)
            if candidates:
                pen = candidate_penalties(comp["total"], um, i, a["best"])
                keep = [k for k in range(len(tum)) if pen[k] < tiers["high"]["margin"] or k == j]
                row["candidate_set"] = "|".join(sorted(tum.path_tumor_id[k] for k in keep))
        rows.append(row)
    return rows


def match_all(lesions: pd.DataFrame, tumors: pd.DataFrame, w: dict, fits: dict, tiers: dict, fixed: dict | None = None,
              candidates: bool = False) -> pd.DataFrame:
    """All patients. `fits` maps patient_id -> size calibration (NO_CALIBRATION when missing).
    `fixed` maps lesion_id -> path_tumor_id (gold anchors): removed from the pool, returned with match_tier 'gold'."""
    tumors = add_tumor_ids(tumors)
    fixed = fixed or {}
    rows = []
    for pid, les in lesions.groupby("patient_id", sort=True):
        tum = tumors[tumors.patient_id == pid].sort_values("path_tumor_id")
        if tum.empty:
            continue
        rows += [_empty_row(r.lesion_id, pid, "gold", fixed[r.lesion_id]) for r in les[les.lesion_id.isin(fixed)].itertuples()]
        free_l = les[~les.lesion_id.isin(fixed)].sort_values("lesion_id")
        free_t = tum[~tum.path_tumor_id.isin(set(fixed.values()))]
        if len(free_l) and len(free_t):
            rows += match_patient(free_l, free_t, w, fits.get(pid, NO_CALIBRATION), tiers, candidates)
        else:
            rows += [_empty_row(r.lesion_id, pid) for r in free_l.itertuples()]
    return pd.DataFrame(rows)


def pair_certainty(candidate_set: str, pair_of: dict) -> tuple[bool, str]:
    """(True, pair) when every candidate tumor has the same Gleason pair, else (False, '|'-joined pairs)."""
    ids = [c for c in str(candidate_set).split("|") if c]
    pairs = sorted({pair_of.get(c) for c in ids if pair_of.get(c) is not None})
    return (len(ids) > 0 and len(pairs) == 1), "|".join(pairs)


def gold_anchors(gold: pd.DataFrame, lesions: pd.DataFrame) -> dict:
    """lesion_id -> path_tumor_id for gold labels, joined on patient and ROI name."""
    g = add_tumor_ids(gold)
    truth = g.merge(lesions[["lesion_id", "patient_id", "name"]], left_on=["patient_id", "mri_roi_name"],
                    right_on=["patient_id", "name"])
    return dict(zip(truth.lesion_id, truth.path_tumor_id))


def size_anchors(matches: pd.DataFrame, lesions: pd.DataFrame, tumors: pd.DataFrame) -> pd.DataFrame:
    """Unambiguous pairs (gold or high) with MRI extent and pathology size, for the size calibration."""
    ext = lesions.set_index("lesion_id").ext_max_mm
    path_mm = 10 * add_tumor_ids(tumors).set_index("path_tumor_id").dim_max_cm
    a = matches[matches.match_tier.isin(["gold", "high"]) & matches.path_tumor_id.notna()].copy()
    a["ext_mm"] = a.lesion_id.map(ext)
    a["path_mm"] = a.path_tumor_id.map(path_mm)
    return a[["lesion_id", "patient_id", "path_tumor_id", "ext_mm", "path_mm"]].dropna()


def match_lesions(lesions: pd.DataFrame, tumors: pd.DataFrame, gold: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, dict]:
    """Full matcher. Step 1: location-only match (anchor tiers) gives unambiguous pairs. Step 2: the size calibration is
    fitted on those pairs leave-one-patient-out. Step 3: location + size match with the final tiers and candidate sets.
    Returns the per-lesion match rows and the calibration fitted on all anchors (for reporting)."""
    tumors = add_tumor_ids(tumors)
    w = cfg["weights"]
    fixed = gold_anchors(gold, lesions)
    location_only = match_all(lesions, tumors, w | {"size": 0.0, "rank": 0.0}, {}, cfg["anchor_tiers"], fixed)
    anchors = size_anchors(location_only, lesions, tumors)
    fits = loo_calibrations(anchors, sorted(lesions.patient_id.unique()))
    res = match_all(lesions, tumors, w, fits, cfg["tiers"], fixed, candidates=True)
    return res, fit_size_calibration(anchors.ext_mm, anchors.path_mm)


def lesion_match_table(lesions: pd.DataFrame, res: pd.DataFrame, tumors: pd.DataFrame, labelled_tiers) -> pd.DataFrame:
    """One row per MRI lesion with the match, its tier and, for labelled tiers only, the tumor's Gleason targets.
    Unlabelled lesions keep their best tumor in `candidate_tumor`; `certain_pair` marks candidate sets sharing one pair."""
    meta = add_tumor_ids(tumors).set_index("path_tumor_id")
    out = lesions[["lesion_id", "patient_id", "cancer_number", "name"]].merge(res, on=["lesion_id", "patient_id"], how="left")
    out["match_tier"] = out.match_tier.fillna("unmatched")
    labelled = out.match_tier.isin(labelled_tiers)
    out["candidate_tumor"] = out.path_tumor_id.where(~labelled)
    out.loc[~labelled, "path_tumor_id"] = None
    for col in ("gs_pair", "gs_sum", "gs_class", "gs_ge7", "gs_ge4p3", "gg_derived"):
        out[col] = out.path_tumor_id.map(meta[col])
    for col in ("gs_sum", "gs_class", "gs_ge7", "gs_ge4p3", "gg_derived"):
        out[col] = out[col].astype("Int64")
    out["mri_ext_mm"] = out.lesion_id.map(lesions.set_index("lesion_id").ext_max_mm)
    out["path_dim_max_mm"] = out.path_tumor_id.fillna(out.candidate_tumor).map(10 * meta.dim_max_cm)
    pair_of = meta.gs_pair.to_dict()
    cp = [pair_certainty(cs, pair_of) if (cs and t != "unmatched") else (False, "")
          for cs, t in zip(out.candidate_set.fillna(""), out.match_tier)]
    out["certain_pair"] = [c[0] for c in cp]
    out["candidate_pairs"] = [c[1] for c in cp]
    return out.sort_values("lesion_id").reset_index(drop=True)


def labelled_lesions(matches: pd.DataFrame, labelled_tiers) -> pd.DataFrame:
    """Lesions used for training and scoring: a labelled tier and a known Gleason class, sorted by lesion_id."""
    m = matches[matches.match_tier.isin(labelled_tiers) & matches.gs_class.notna()]
    return m.sort_values("lesion_id").reset_index(drop=True)
