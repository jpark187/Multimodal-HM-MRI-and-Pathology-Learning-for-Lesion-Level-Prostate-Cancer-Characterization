"""Tests for joining the tile table to the per-slide feature files and grouping tiles into tumour bags."""
import numpy as np
import pandas as pd
import pytest

from pcgrade.features.pathology_tiles import (
    build_tumor_bags,
    grade_disagreements,
    join_slide,
    load_tumor_bags,
)


def _slide(tmp_path, patient, name, locs, dim=4):
    d = tmp_path / patient
    d.mkdir(exist_ok=True)
    feats = np.arange(len(locs) * dim, dtype=np.float32).reshape(len(locs), dim)
    np.savez(d / f"{name}.npz", features=feats, loc_x=np.array([x for x, _ in locs]), loc_y=np.array([y for _, y in locs]))
    return feats


def _table(rows):
    return pd.DataFrame(rows, columns=["patient_id", "slide", "cx", "cy", "label", "tumor_id", "gleason_primary",
                                       "gleason_secondary"])


def test_join_matches_on_tile_centre(tmp_path):
    feats = _slide(tmp_path, "<case_id>", "S1", [(10, 10), (20, 10), (10, 20)])
    tiles = _table([["<patient_id>", "S1", 10, 20, "tumor", "t", 3, 4], ["<patient_id>", "S1", 10, 10, "benign", None, None, None]])
    np.testing.assert_array_equal(join_slide(tiles, tmp_path / "<case_id>" / "S1.npz"), feats[[2, 0]])


def test_join_refuses_tiles_without_features(tmp_path):
    _slide(tmp_path, "<case_id>", "S1", [(10, 10)])
    tiles = _table([["<patient_id>", "S1", 99, 99, "tumor", "t", 3, 4]])
    with pytest.raises(ValueError):
        join_slide(tiles, tmp_path / "<case_id>" / "S1.npz")


def test_bags_keep_tumour_tiles_and_slide_reference(tmp_path):
    feats = _slide(tmp_path, "<case_id>", "S1", [(0, 0), (1, 0), (2, 0), (3, 0)])
    rows = [["<patient_id>", "S1", 0, 0, "tumor", "<tumor_id>", 4, 3], ["<patient_id>", "S1", 1, 0, "tumor", "<tumor_id>", 3, 3],
            ["<patient_id>", "S1", 2, 0, "benign", None, None, None], ["<patient_id>", "S1", 3, 0, "boundary", None, None, None]]
    path = tmp_path / "tiles.csv"
    _table(rows).to_csv(path, index=False)
    arrays, summary = build_tumor_bags(path, tmp_path)
    assert arrays["tumor_ids"].tolist() == ["<tumor_id>", "<tumor_id>"]
    np.testing.assert_array_equal(arrays["features"].astype(np.float32), feats[[0, 1]])
    assert arrays["tumor"].tolist() == [1, 0]
    np.testing.assert_allclose(arrays["slide_ref_mean"][0], feats[2])
    assert summary.n_tiles.tolist() == [1, 1]
    tumors = pd.DataFrame({"path_tumor_id": ["<tumor_id>", "<tumor_id>"], "gs_pair": ["3+3", "3+4"]})
    assert grade_disagreements(summary, tumors).path_tumor_id.tolist() == ["<tumor_id>"]
    np.savez(tmp_path / "bags.npz", **arrays)
    bags = load_tumor_bags(tmp_path / "bags.npz")
    np.testing.assert_allclose(bags.tiles_of(1), feats[[0]] - feats[2])
    assert bags.n_tiles.tolist() == [1, 1]
