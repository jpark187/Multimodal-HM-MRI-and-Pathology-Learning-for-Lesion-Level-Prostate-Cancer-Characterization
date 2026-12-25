"""Reduce one consolidated `.mat` case to a compact local cache, and read it back.

Cache layout (`data/cache/<patient_id>.npz`, flat keys, no pickles):
    hm/raw_cropped            (76, 76, N, 4, 4) float32   HM-MRI signal, axes (y, x, slice, b, TE)
    hm/b, hm/te               (4,)
    hm/crop_rectangle         (4,) int  1-based [x0, y0, x1, y1] on the 128 grid
    dwi/highb, dwi/b0         (128, 128, N) float32       b=1500/TE=57 and b=0/TE=57 from hybrid_data
    maps/<orig|pia>/<name>    (76, 76, N) float32         v_ep, v_st, v_lu, d_*, t2_*, adc, t2, r_square ...
    pred/<name>               (76, 76, N) bool            predicted cancer maps
    series/<nick>/image       float32 image_volume per series (hybrid_adc, hybrid_low_te, t2, unkXXXX)
    series/<nick>/<geom>      z_positions, image_orientation_patient, image_position_patient_x/_y, pixel_size
    roi/cancer/<k>/<nick>     bool mask of cancer number k in series <nick> (incl. hybrid_cropped)
    roi/benign/<j>/<nick>     bool mask of benign set j
    gland/<nick>              bool prostate mask
A JSON sidecar (`<patient_id>.json`) holds names, drawn_on_series, versions and the source path.
"""
from __future__ import annotations

import gc
import hashlib
import json
import re
from pathlib import Path
from typing import Any

import numpy as np

from pcgrade.io.mat_reader import load_mat

GEOM_KEYS = ("z_positions", "image_orientation_patient", "image_position_patient_x",
             "image_position_patient_y", "pixel_size")
ID_RE = re.compile(r"(<cohort>\d+)_pat(\d+)", re.IGNORECASE)


def patient_id_from_name(name: str) -> str:
    m = ID_RE.search(name)
    if not m:
        raise ValueError(f"cannot parse patient id from {name!r}")
    return f"{m.group(1).lower()}_<patient>{int(m.group(2)):03d}"


def _as_list(x: Any) -> list:
    if x is None:
        return []
    if isinstance(x, dict):
        return [x]
    if isinstance(x, np.ndarray) and x.size == 0:
        return []
    return list(x)


def check_b_te_axes(raw: np.ndarray, gland: np.ndarray | None, adc: np.ndarray, t2: np.ndarray,
                    b: np.ndarray, te: np.ndarray) -> tuple[bool, list[float]]:
    """True if axis 3 is b. Both orders are compared with the mono-exponential signal predicted from the
    case's own fitted ADC (um^2/ms) and T2 (ms) maps; the order with the smaller median log error wins.
    Returns the two errors [axis3_is_b, axis3_is_te]. (Raw decay ratios cannot tell the axes apart:
    this protocol's b and TE steps give similar decay.)"""
    sel = gland if gland is not None and gland.any() else np.ones(raw.shape[:3], bool)
    s = np.clip(raw[sel], 1e-3, None)
    model = -(b[None, :, None] * adc[sel][:, None, None] * 1e-3) - (te[None, None, :] - te[0]) / t2[sel][:, None, None]
    ok = np.isfinite(model).all(axis=(1, 2))

    def err(x: np.ndarray) -> float:
        return float(np.median(np.abs(np.log(x / x[:, :1, :1]) - model)[ok]))

    e_b, e_te = err(s), err(s.swapaxes(1, 2))
    return bool(e_b <= e_te), [round(e_b, 3), round(e_te, 3)]


def extract_case(data: dict[str, Any]) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    arrays: dict[str, np.ndarray] = {}
    meta: dict[str, Any] = {"version": data.get("version"), "final_file_version": data.get("final_file_version")}

    oi = data["orig_input"]
    raw_c = np.asarray(oi["hybrid_data_cropped"], dtype=np.float32)
    raw = np.asarray(oi["hybrid_data"], dtype=np.float32)
    gland_c = data.get("prostate", {}).get("hybrid_cropped")
    oo = data["orig_output"]
    ok, errs = check_b_te_axes(raw_c, gland_c, np.asarray(oo["adc"], dtype=np.float32),
                               np.asarray(oo["t2"], dtype=np.float32), np.asarray(oi["b"], dtype=np.float32),
                               np.asarray(oi["te"], dtype=np.float32))
    meta["b_te_axis_check"] = {"axis3_is_b": ok, "median_log_error_b_vs_te": errs}
    if not ok:  # keep (b, TE) order everywhere downstream
        raw_c, raw = raw_c.swapaxes(3, 4), raw.swapaxes(3, 4)
    arrays["hm/raw_cropped"] = raw_c
    arrays["hm/b"] = np.asarray(oi["b"], dtype=np.float32)
    arrays["hm/te"] = np.asarray(oi["te"], dtype=np.float32)
    arrays["hm/crop_rectangle"] = np.asarray(oi["crop_rectangle"])
    b, te = arrays["hm/b"], arrays["hm/te"]
    ib_hi, ib_0, ite_lo = int(np.argmax(b)), int(np.argmin(b)), int(np.argmin(te))
    arrays["dwi/highb"] = raw[:, :, :, ib_hi, ite_lo].copy()
    arrays["dwi/b0"] = raw[:, :, :, ib_0, ite_lo].copy()
    meta["highb_value"] = float(b[ib_hi])
    del raw

    for src, tag in (("orig_output", "orig"), ("pia", "pia"), ("additional_info", "add")):
        for k, v in (data.get(src) or {}).items():
            if isinstance(v, np.ndarray) and v.ndim == 3:
                key = f"pred/{tag}_{k}" if v.dtype == bool else f"maps/{tag}/{k}"
                arrays[key] = v if v.dtype == bool else v.astype(np.float32)

    meta["series"] = {}
    for nick, s in (data.get("series") or {}).items():
        arrays[f"series/{nick}/image"] = np.asarray(s["image_volume"], dtype=np.float32)
        for g in GEOM_KEYS:
            if g in s:
                arrays[f"series/{nick}/{g}"] = np.atleast_1d(np.asarray(s[g], dtype=np.float32))
        meta["series"][nick] = {"number": s.get("series_number"), "description": s.get("series_description"),
                                "shape": list(np.shape(s["image_volume"]))}

    meta["cancers"], meta["benigns"] = [], []
    for c in _as_list(data.get("cancers")):
        k = int(c["cancer_number"])
        meta["cancers"].append({"cancer_number": k, "name": c.get("name"), "drawn_on": c.get("drawn_on_series"),
                                "gleason_score_in_mat": c.get("gleason_score")})
        for key, v in c.items():
            if key.startswith("mask_"):
                arrays[f"roi/cancer/{k}/{key[5:]}"] = np.asarray(v, dtype=bool)
    for j, bn in enumerate(_as_list(data.get("benigns"))):
        meta["benigns"].append({"index": j, "name": bn.get("benign_set_name"), "drawn_on": bn.get("drawn_on_series")})
        for key, v in bn.items():
            if key.startswith("mask_"):
                arrays[f"roi/benign/{j}/{key[5:]}"] = np.asarray(v, dtype=bool)
    for nick, m in (data.get("prostate") or {}).items():
        arrays[f"gland/{nick}"] = np.asarray(m, dtype=bool)
    return arrays, meta


def roi_summary(arrays: dict[str, np.ndarray], meta: dict[str, Any]) -> list[dict[str, Any]]:
    gland = arrays.get("gland/hybrid_cropped")
    rows = []
    for c in meta["cancers"]:
        m = arrays.get(f"roi/cancer/{c['cancer_number']}/hybrid_cropped")
        if m is None:
            continue
        zs = np.where(m.any(axis=(0, 1)))[0]
        n = int(m.sum())
        rows.append({
            "cancer_number": c["cancer_number"], "name": c["name"], "drawn_on": c["drawn_on"],
            "n_vox_cropped": n,
            "slice_first": int(zs.min()) if zs.size else -1, "slice_last": int(zs.max()) if zs.size else -1,
            "frac_in_gland": round(float((m & gland).sum() / n), 3) if (gland is not None and n) else None,
        })
    return rows


def sha256(path: Path, chunk: int = 8 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while block := fh.read(chunk):
            h.update(block)
    return h.hexdigest()


def build_cache(src: Path, out_dir: Path) -> dict[str, Any]:
    """Load one .mat (one at a time), write <id>.npz + <id>.json, return a manifest row."""
    pid = patient_id_from_name(src.name)
    data = load_mat(src)
    arrays, meta = extract_case(data)
    del data
    gc.collect()
    meta.update({"patient_id": pid, "source": str(src)})
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_dir / f"{pid}.npz", **arrays)
    (out_dir / f"{pid}.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    rois = roi_summary(arrays, meta)
    row = {
        "patient_id": pid, "irb": pid.split("_")[0], "n_slices": arrays["hm/raw_cropped"].shape[2],
        "series": ";".join(sorted(meta["series"])), "n_cancers": len(meta["cancers"]),
        "n_benigns": len(meta["benigns"]), "axis3_is_b": meta["b_te_axis_check"]["axis3_is_b"],
        "rois": json.dumps(rois), "cache_mb": round((out_dir / f"{pid}.npz").stat().st_size / 1e6, 1),
    }
    del arrays
    gc.collect()
    return row


def load_cache(path: Path, keys: list[str] | None = None) -> dict[str, np.ndarray]:
    """Read selected keys (prefix match) from a case cache."""
    with np.load(path, allow_pickle=False) as z:
        names = z.files if keys is None else [n for n in z.files if any(n.startswith(k) for k in keys)]
        return {n: z[n] for n in names}
