"""mpMRI radiomics features of one lesion from the case cache (input of the mpMRI radiomics model).

First-order statistics (mean, std, p10, p50, p90) of scanner ADC, high-b DWI and T2 inside the radiologist ROI on
each series' own grid (no resampling), GLCM texture of ADC and T2, and lesion volume (`volume_ml`, also the input of
the lesion-size-only control). High-b and T2 are divided by the gland median because they have no absolute units.
ROIs are used as drawn, never clipped to the gland.
"""
from __future__ import annotations

import numpy as np
from skimage.feature import graycomatrix, graycoprops

PERCENTILES = (10, 50, 90)
GLCM_PROPS = ("contrast", "homogeneity", "energy", "correlation")


def first_order(values: np.ndarray, prefix: str) -> dict[str, float]:
    v = values[np.isfinite(values)]
    if v.size == 0:
        return {f"{prefix}_{s}": np.nan for s in ("mean", "std", *[f"p{p}" for p in PERCENTILES])}
    out = {f"{prefix}_mean": float(v.mean()), f"{prefix}_std": float(v.std())}
    out.update({f"{prefix}_p{p}": float(q) for p, q in zip(PERCENTILES, np.percentile(v, PERCENTILES))})
    return out


def glcm(image: np.ndarray, roi: np.ndarray, bin_width: float, prefix: str) -> dict[str, float]:
    """2D GLCM per slice (distance 1, 4 angles), fixed bin width, averaged over slices weighted by ROI area."""
    acc, weight = {p: 0.0 for p in GLCM_PROPS}, 0
    for z in np.where(roi.any(axis=(0, 1)))[0]:
        m = roi[:, :, z]
        if m.sum() < 4:
            continue
        ys, xs = np.where(m)
        img = image[ys.min():ys.max() + 1, xs.min():xs.max() + 1, z]
        msk = m[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
        q = np.clip(np.floor((img - img[msk].min()) / bin_width).astype(int) + 1, 1, 63)
        q[~msk] = 0
        mat = graycomatrix(q, [1], [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4], levels=64, symmetric=True)
        mat[0, :, :, :] = 0
        mat[:, 0, :, :] = 0
        if mat.sum() == 0:
            continue
        mat = mat / mat.sum(axis=(0, 1), keepdims=True).clip(min=1)
        for p in GLCM_PROPS:
            acc[p] += float(np.nanmean(graycoprops(mat, p))) * int(m.sum())
        weight += int(m.sum())
    return {f"{prefix}_glcm_{p}": (acc[p] / weight if weight else np.nan) for p in GLCM_PROPS}


def _voxel_ml(case: dict, series: str) -> float:
    px = float(case[f"series/{series}/pixel_size"][0])
    dz = np.diff(case[f"series/{series}/z_positions"])
    return px * px * (float(np.median(np.abs(dz))) if dz.size else 3.0) / 1000.0


def _gland_median(image: np.ndarray, gland: np.ndarray | None) -> float:
    if gland is None or not gland.any():
        return float(np.median(image))
    return float(np.median(image[gland]))


def mpmri_features(case: dict, k: int) -> dict[str, float]:
    """Feature dict of cancer ROI k; keys are missing when the ROI is absent on a series."""
    out: dict[str, float] = {}
    roi = case.get(f"roi/cancer/{k}/hybrid_adc")
    if roi is not None and roi.any():
        adc = case["series/hybrid_adc/image"]
        out["volume_ml"] = float(roi.sum()) * _voxel_ml(case, "hybrid_adc")
        out.update(first_order(adc[roi], "adc"))
        out.update(glcm(adc, roi, 100.0, "adc"))
        highb = case["dwi/highb"] / max(_gland_median(case["dwi/highb"], case.get("gland/hybrid_adc")), 1e-6)
        out.update(first_order(highb[roi], "highb"))
    roi_t2 = case.get(f"roi/cancer/{k}/t2")
    if roi_t2 is not None and roi_t2.any() and "series/t2/image" in case:
        t2 = case["series/t2/image"] / max(_gland_median(case["series/t2/image"], case.get("gland/t2")), 1e-6)
        out.update(first_order(t2[roi_t2], "t2"))
        out.update(glcm(t2, roi_t2, 0.1, "t2"))
    return out

