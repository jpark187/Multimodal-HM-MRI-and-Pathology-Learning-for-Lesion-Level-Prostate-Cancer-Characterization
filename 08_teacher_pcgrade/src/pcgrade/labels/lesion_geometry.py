"""Per-lesion location descriptors (laterality, anterior/posterior, ring angle, TZ/PZ proxy, apex/mid/base, size) from a case cache.

Everything is computed from the ROI mask and gland mask on the ADC grid (DICOM geometry from the cache); image
intensities are never used. Patient axes come from image_orientation_patient (LPS: +x = patient left,
+y = posterior, +z = superior = base of the prostate).
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
from scipy import ndimage
from scipy.spatial import ConvexHull

SERIES_ORDER = ("hybrid_adc", "hybrid_low_te")
MIDLINE_FRAC = 0.15
AP_FRAC = 0.10
TZ_DEPTH = 0.60
APEX_FRAC = 1 / 3
BASE_FRAC = 2 / 3
RING_MIN_RADIUS = 0.2
FALLBACK_GLAND = {"cx": 63.5, "cy": 61.5, "half_w": 18.0, "half_ap": 13.5}


def name_side(name: str) -> str | None:
    """Laterality word in the ROI name ('left', 'right', or a lone L/R token); None if absent or both."""
    low = f" {str(name).lower()} "
    hits = set()
    if re.search(r"\bleft\b|\blt\b", low):
        hits.add("L")
    if re.search(r"\bright\b|\brt\b", low):
        hits.add("R")
    if not hits:
        hits.update(t.upper() for t in re.findall(r"\b\d*([lr])\b", low))
    return hits.pop() if len(hits) == 1 else None


def name_anterior(name: str) -> bool:
    """True when the ROI name carries an 'ant' or 'anterior' token."""
    return bool(re.search(r"\b(ant|anterior)\b", str(name).lower()))


def ring_angles(lat: np.ndarray, post: np.ndarray) -> np.ndarray:
    """Clock angle in degrees from anterior midline (0), toward patient left positive, posterior midline = +-180."""
    return np.degrees(np.arctan2(lat, -post))


def sector_fractions(lat: np.ndarray, post: np.ndarray) -> tuple[np.ndarray, float]:
    """Fraction of off-centre voxels in each of the 12 clock sectors (bin k centred at 30*k degrees, stored at
    index k mod 12) and the fraction of voxels that were off-centre (radius >= RING_MIN_RADIUS)."""
    keep = np.hypot(lat, post) >= RING_MIN_RADIUS
    out = np.zeros(12)
    if keep.any():
        k = np.round(ring_angles(lat[keep], post[keep]) / 30.0).astype(int) % 12
        out = np.bincount(k, minlength=12) / keep.sum()
    return out, float(keep.mean())


def _axes(iop: np.ndarray, z: np.ndarray):
    """Signs mapping array axes to patient directions: col increases toward Left if +1, row toward Posterior if +1."""
    col_dir, row_dir = iop[:3], iop[3:]
    return (1 if col_dir[0] >= 0 else -1), (1 if row_dir[1] >= 0 else -1), (1 if z[-1] >= z[0] else -1)


def describe_case(npz_path: Path, json_path: Path) -> list[dict]:
    """One descriptor row per cancer ROI of a case.

    Cases without a gland mask (<patient_id>) use the cohort-median gland centre and half-widths
    (`FALLBACK_GLAND`); their rows carry gland_source='cohort_median' and unknown zone/level."""
    meta = json.loads(Path(json_path).read_text(encoding="utf-8"))
    pid = meta["patient_id"]
    with np.load(npz_path, allow_pickle=False) as z:
        nick = next((n for n in SERIES_ORDER if f"gland/{n}" in z.files), None)
        gland_source = "gland_mask"
        if nick is None:
            nick = next((n for n in SERIES_ORDER if f"series/{n}/pixel_size" in z.files), None)
            gland_source = "cohort_median"
        if nick is None:
            return []
        gland = z[f"gland/{nick}"].astype(bool) if gland_source == "gland_mask" else None
        px = float(np.atleast_1d(z[f"series/{nick}/pixel_size"])[0])
        zpos = z[f"series/{nick}/z_positions"].astype(float)
        iop = z[f"series/{nick}/image_orientation_patient"].astype(float)
        rois = {c["cancer_number"]: (c["name"], z[f"roi/cancer/{c['cancer_number']}/{nick}"].astype(bool))
                for c in meta["cancers"] if f"roi/cancer/{c['cancer_number']}/{nick}" in z.files}
    col_sign, row_sign, z_sign = _axes(iop, zpos)
    dz = float(np.median(np.abs(np.diff(zpos)))) if zpos.size > 1 else 3.0
    if gland is not None:
        ys, xs, zs = np.nonzero(gland)
        if zs.size == 0:
            return []
        gx_mid, gy_mid = (xs.min() + xs.max()) / 2, ys.mean()
        half_w, half_ap = max((xs.max() - xs.min()) / 2, 1.0), max((ys.max() - ys.min()) / 2, 1.0)
        z_lo, z_hi = zs.min(), zs.max()
        dts = {k: ndimage.distance_transform_edt(gland[:, :, k]) for k in np.unique(zs)}
    else:
        gx_mid, gy_mid = FALLBACK_GLAND["cx"], FALLBACK_GLAND["cy"]
        half_w, half_ap = FALLBACK_GLAND["half_w"], FALLBACK_GLAND["half_ap"]
        z_lo = z_hi = None
        dts = {}
    rows = []
    for k, (name, m) in sorted(rois.items()):
        yy, xx, zz = np.nonzero(m)
        if zz.size == 0:
            continue
        cx, cy, cz = xx.mean(), yy.mean(), zz.mean()
        lat = col_sign * (cx - gx_mid) / half_w
        post = row_sign * (cy - gy_mid) / half_ap
        fr, off_frac = sector_fractions(col_sign * (xx - gx_mid) / half_w, row_sign * (yy - gy_mid) / half_ap)
        if gland is not None:
            zfrac = ((cz - z_lo) / max(z_hi - z_lo, 1)) if z_sign > 0 else ((z_hi - cz) / max(z_hi - z_lo, 1))
            kz = min(dts, key=lambda q: abs(q - int(np.clip(round(cz), z_lo, z_hi))))
            dt = dts[kz]
            ci, cj = int(np.clip(round(cy), 0, dt.shape[0] - 1)), int(np.clip(round(cx), 0, dt.shape[1] - 1))
            depth = float(dt[ci, cj] / dt.max()) if dt.max() > 0 else 0.0
            zone = "TZ" if depth >= TZ_DEPTH else "PZ"
            level = "apex" if zfrac < APEX_FRAC else ("base" if zfrac > BASE_FRAC else "mid")
            z_lo_frac = ((zz.min() - z_lo) / max(z_hi - z_lo, 1)) if z_sign > 0 else ((z_hi - zz.max()) / max(z_hi - z_lo, 1))
            gland_vox, gland_slices = int(gland.sum()), int(z_hi - z_lo + 1)
        else:
            zfrac = depth = z_lo_frac = float("nan")
            zone = level = "unknown"
            gland_vox = gland_slices = 0
        rows.append({
            "lesion_id": f"{pid}_c{k}", "patient_id": pid, "cancer_number": k, "name": name,
            "n_vox": int(m.sum()), "n_slices": int(np.unique(zz).size),
            "vol_mm3": round(float(m.sum()) * px * px * dz, 1),
            "diam_mm": round(float(max(np.ptp(xx) + 1, np.ptp(yy) + 1)) * px, 1),
            "lat_norm": round(float(lat), 3), "ap_norm": round(float(post), 3), "z_frac": round(float(zfrac), 3),
            "depth_norm": round(depth, 3),
            "side": "midline" if abs(lat) < MIDLINE_FRAC else ("L" if lat > 0 else "R"),
            "ap": "mid" if abs(post) < AP_FRAC else ("P" if post > 0 else "A"),
            "zone_proxy": zone, "level": level,
            "theta_deg": round(float(ring_angles(np.array(lat), np.array(post))), 1),
            "radius_norm": round(float(np.hypot(lat, post)), 3), "off_centre_frac": round(off_frac, 3),
            **{f"sec{i}": round(float(fr[i]), 4) for i in range(12)},
            "name_side": name_side(name), "name_ant": name_anterior(name),
            "lesion_z_lo_frac": round(float(z_lo_frac), 3),
            "gland_vox": gland_vox, "gland_slices": gland_slices, "gland_source": gland_source,
        })
    return rows


def feret_mm(xx: np.ndarray, yy: np.ndarray, px: float) -> float:
    """Largest in-plane distance (mm) between voxel extents of a projected ROI (convex-hull Feret diameter)."""
    pts = np.unique(np.stack([xx, yy], axis=1), axis=0).astype(float) * px
    if len(pts) == 1:
        return float(px)
    if len(pts) > 3:
        try:
            pts = pts[ConvexHull(pts).vertices]
        except Exception:
            pass
    d = np.sqrt(((pts[:, None, :] - pts[None, :, :]) ** 2).sum(-1)).max()
    return float(d + px)


def extent_case(npz_path: Path, json_path: Path) -> list[dict]:
    """Per-lesion MRI extent in mm from the cache only: in-plane Feret diameter, through-plane extent
    (slices spanned x median slice spacing) and their maximum (`ext_max_mm`)."""
    meta = json.loads(Path(json_path).read_text(encoding="utf-8"))
    pid = meta["patient_id"]
    rows = []
    with np.load(npz_path, allow_pickle=False) as z:
        nick = next((n for n in SERIES_ORDER if f"series/{n}/pixel_size" in z.files), None)
        if nick is None:
            return rows
        px = float(np.atleast_1d(z[f"series/{nick}/pixel_size"])[0])
        zpos = z[f"series/{nick}/z_positions"].astype(float)
        dz = float(np.median(np.abs(np.diff(zpos)))) if zpos.size > 1 else 3.0
        for c in meta["cancers"]:
            key = f"roi/cancer/{c['cancer_number']}/{nick}"
            if key not in z.files:
                continue
            yy, xx, zz = np.nonzero(z[key].astype(bool))
            if zz.size == 0:
                continue
            inpl, thr = feret_mm(xx, yy, px), float(np.ptp(zz) + 1) * dz
            rows.append({"lesion_id": f"{pid}_c{c['cancer_number']}", "inplane_mm": round(inpl, 2),
                         "through_mm": round(thr, 2), "ext_max_mm": round(max(inpl, thr), 2)})
    return rows
