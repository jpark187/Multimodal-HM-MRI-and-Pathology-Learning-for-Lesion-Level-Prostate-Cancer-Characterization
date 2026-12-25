"""Pathology tile bags: the HistoEncoder features of every tumour tile, grouped by pathology tumour.

Inputs are the team tile table (one row per tile with patient_id, slide, cx, cy, label, tumor_id and the tumour's
Gleason patterns) and the per-slide feature files `<lab patient>/<slide>.npz` (features, loc_x, loc_y). A tile is
joined to its feature row by slide name and tile centre. Slide names contain accession numbers, so messages give
counts only. Only `tumor` tiles that carry a tumour id are kept. For every slide with tumour tiles the mean of its
benign-candidate tiles is kept too, as the slide's own reference tissue: `load_tumor_bags` subtracts it from the
slide's tumour tiles, which removes most of the stain and scanner differences between slides.
"""
from __future__ import annotations

import gc
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

TILE_COLUMNS = ["patient_id", "slide", "cx", "cy", "label", "tumor_id", "gleason_primary", "gleason_secondary"]


from pcgrade.features.blur_filter import add_sharpness


def read_tile_table(path: str | Path) -> pd.DataFrame:
    """Tumour and benign-candidate tiles of the team tile table, sorted by slide and position."""
    df = pd.read_csv(path, usecols=TILE_COLUMNS, dtype={"slide": str, "tumor_id": str, "label": str})
    df = df[(df.label == "benign") | ((df.label == "tumor") & df.tumor_id.notna())]
    return df.sort_values(["slide", "cy", "cx"]).reset_index(drop=True)


def slide_feature_files(features_dir: str | Path) -> dict[str, Path]:
    """Slide name -> its feature file, from every patient folder under `features_dir`."""
    files = sorted(Path(features_dir).glob("*/*.npz"))
    out = {f.stem: f for f in files}
    if len(out) != len(files):
        raise ValueError(f"{len(files) - len(out)} duplicate slide names under {features_dir}")
    return out


def join_slide(tiles: pd.DataFrame, npz_path: Path) -> np.ndarray:
    """Feature row of each tile (same order as `tiles`) in the slide's feature file, matched on the tile centre."""
    with np.load(npz_path) as z:
        key = pd.Series(np.arange(len(z["loc_x"])), index=pd.MultiIndex.from_arrays([z["loc_x"], z["loc_y"]]))
        rows = key.reindex(pd.MultiIndex.from_arrays([tiles.cx.to_numpy(), tiles.cy.to_numpy()])).to_numpy()
        if np.isnan(rows).any():
            raise ValueError(f"{int(np.isnan(rows).sum())} of {len(rows)} tiles have no feature row in a slide file")
        return z["features"][rows.astype(int)]


def build_tumor_bags(tile_table: str | Path, features_dir: str | Path, sharpness_dir: str | Path | None = None,
                     min_sharpness: float | None = None) -> tuple[dict, pd.DataFrame]:
    """Arrays for `pathology_tiles.npz` and one summary row per tumour."""
    tiles = read_tile_table(tile_table)
    summary = tumor_summary(tiles[tiles.label == "tumor"])  # full extent, blurred tiles included -> size
    if min_sharpness is not None:
        if sharpness_dir is None:
            raise ValueError("min_sharpness is set but pathology_sharpness is not")
        n = len(tiles)
        tiles, missing = add_sharpness(tiles, sharpness_dir)
        assert len(tiles) == n, "sharpness table has duplicate (slide, cx, cy) rows"
        print(f"slides without sharpness scores: {missing}")
        tiles["keep"] = ~(tiles.sharpness < min_sharpness)  # unscored tiles kept, as in tumor_features.py
    else:
        tiles["keep"] = True
    files = slide_feature_files(features_dir)
    tumor_slides = sorted(tiles.loc[tiles.label == "tumor", "slide"].unique())
    missing = [s for s in tumor_slides if s not in files]
    if missing:
        raise FileNotFoundError(f"{len(missing)} of {len(tumor_slides)} slides with tumour tiles have no feature file")
    feats, tumor, slide, cx, cy, ref_mean, ref_n = [], [], [], [], [], [], []
    for i, s in enumerate(tumor_slides):
        st = tiles[tiles.slide == s]
        f = join_slide(st, files[s])
        is_t = (st.label == "tumor").to_numpy()
        keep = st.keep.to_numpy()
        tum = is_t & keep
        feats.append(f[tum].astype(np.float16))
        tumor.append(st.tumor_id.to_numpy()[tum])
        slide.append(np.full(tum.sum(), i, np.int32))
        cx.append(st.cx.to_numpy()[tum])
        cy.append(st.cy.to_numpy()[tum])
        ben = f[~is_t & keep]
        ref_n.append(len(ben))
        ref_mean.append(ben.mean(0) if len(ben) else np.zeros(f.shape[1], np.float32))
        del f, ben
        gc.collect()
    tumor = np.concatenate(tumor)
    tumor_ids = np.array(sorted(set(tumor)))
    arrays = {"features": np.concatenate(feats), "tumor": np.searchsorted(tumor_ids, tumor).astype(np.int32),
              "slide": np.concatenate(slide), "cx": np.concatenate(cx), "cy": np.concatenate(cy),
              "tumor_ids": tumor_ids, "slides": np.array(tumor_slides),
              "slide_ref_mean": np.vstack(ref_mean).astype(np.float32), "slide_ref_n": np.array(ref_n)}
    before = summary.set_index("path_tumor_id").n_tiles.reindex(tumor_ids)
    assert before.notna().all(), "a kept tumour is missing from the full-extent summary"
    arrays["n_tiles_before"] = before.to_numpy(np.int64)
    arrays["min_sharpness"] = np.float64(np.nan if min_sharpness is None else min_sharpness)
    print(f"bags: {len(arrays['features']):,} tumour tiles kept | {len(tumor_ids)} tumours "
          f"| {int(before.sum()):,} tiles before filtering")
    return arrays, summary


def tumor_summary(tumor_tiles: pd.DataFrame) -> pd.DataFrame:
    """One row per tumour: tile and slide counts and the Gleason patterns the tile table carries."""
    g = tumor_tiles.groupby("tumor_id", sort=True)
    out = pd.DataFrame({"n_tiles": g.size(), "n_slides": g.slide.nunique(), "patient_id": g.patient_id.first(),
                        "tiles_primary": g.gleason_primary.first(), "tiles_secondary": g.gleason_secondary.first(),
                        "tiles_grade_consistent": g.gleason_primary.nunique().eq(1) & g.gleason_secondary.nunique().eq(1)})
    return out.rename_axis("path_tumor_id").reset_index()


def grade_disagreements(summary: pd.DataFrame, tumors: pd.DataFrame) -> pd.DataFrame:
    """Tumours whose tile-table Gleason pair differs from the label pair in tumors.csv."""
    m = summary.merge(tumors[["path_tumor_id", "gs_pair"]], on="path_tumor_id", how="left")
    tile_pair = m.tiles_primary.astype("Int64").astype(str) + "+" + m.tiles_secondary.astype("Int64").astype(str)
    return m[tile_pair != m.gs_pair.astype(str)]


@dataclass
class TumourBags:
    """Slide-normalised tile features grouped by tumour (row t = tumor_ids[t])."""
    tiles: np.ndarray
    tile_index: list
    tumor_ids: np.ndarray
    n_tiles: np.ndarray

    def tiles_of(self, t: int) -> np.ndarray:
        return self.tiles[self.tile_index[t]]


def load_tumor_bags(path: str | Path) -> TumourBags:
    """Read pathology_tiles.npz and subtract each slide's benign reference from its tumour tiles."""
    with np.load(path) as z:
        x = z["features"].astype(np.float32)
        x -= z["slide_ref_mean"][z["slide"]]
        tumor, tumor_ids = z["tumor"], z["tumor_ids"].astype(str)
        n_before = z["n_tiles_before"] if "n_tiles_before" in z.files else None
    counts = np.bincount(tumor, minlength=len(tumor_ids))
    index = np.split(np.argsort(tumor, kind="stable"), np.cumsum(counts)[:-1])
    return TumourBags(x, index, tumor_ids, counts if n_before is None else n_before)
