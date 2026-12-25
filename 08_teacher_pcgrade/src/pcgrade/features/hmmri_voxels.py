"""HM-MRI voxel table of one case (input of the HM-MRI proxy-encoder model).

Every voxel of the 76x76 grid that is in the gland, a cancer ROI or a benign ROI:
    signal   (n, 16) float32  raw b x TE signal, flattened b-major (b0TE57, b0TE70, ..., b1500TE200)
    ijk      (n, 3)  int16    voxel index (y, x, slice)
    cancer   (n,)    int8     cancer_number of the ROI containing the voxel (0 = none; last wins)
    benign   (n,)    bool     inside any benign ROI
    gland    (n,)    bool     inside the prostate mask
    fits     (n, 6)  float32  orig v_ep, v_st, v_lu, pia v_ep, v_st, v_lu
    shape    (3,)    int      grid shape
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from pcgrade.io.case_cache import load_cache

FITS = ("orig/v_ep", "orig/v_st", "orig/v_lu", "pia/v_ep", "pia/v_st", "pia/v_lu")
CACHE_KEYS = ["hm/raw_cropped", "maps/orig/v_", "maps/pia/v_", "roi/", "gland/hybrid_cropped"]


def case_voxels(cache_path: Path) -> dict[str, np.ndarray]:
    """Voxel arrays of one cached case, keyed as in the module docstring."""
    c = load_cache(cache_path, CACHE_KEYS)
    raw = c["hm/raw_cropped"]
    shape = raw.shape[:3]
    gland = c.get("gland/hybrid_cropped", np.zeros(shape, bool))
    cancer = np.zeros(shape, np.int8)
    benign = np.zeros(shape, bool)
    for key, m in sorted(c.items()):
        if key.startswith("roi/cancer/") and key.endswith("/hybrid_cropped"):
            cancer[m] = int(key.split("/")[2])
        elif key.startswith("roi/benign/") and key.endswith("/hybrid_cropped"):
            benign |= m
    keep = gland | (cancer > 0) | benign
    fits = np.column_stack([c[f"maps/{f}"][keep] if f"maps/{f}" in c else np.full(keep.sum(), np.nan) for f in FITS])
    return {"signal": raw[keep].reshape(-1, 16).astype(np.float32), "ijk": np.argwhere(keep).astype(np.int16),
            "cancer": cancer[keep], "benign": benign[keep], "gland": gland[keep], "fits": fits.astype(np.float32),
            "shape": np.array(shape)}
