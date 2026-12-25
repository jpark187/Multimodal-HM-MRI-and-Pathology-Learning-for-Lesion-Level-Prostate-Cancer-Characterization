"""Tests for the lesion-to-tumor matcher: ring geometry, name constraints, tiers, gold anchors, size calibration and
cost, ranks, candidate sets, the full two-step matcher and the labelled-lesion filter."""
import numpy as np
import pandas as pd

from pcgrade.labels.lesion_geometry import feret_mm, name_anterior, name_side, ring_angles, sector_fractions
from pcgrade.labels.lesion_matching import (SEC_COLS, fit_size_calibration, labelled_lesions, lesion_match_table,
                                            loo_calibrations, match_all, match_lesions, pair_certainty, scaled_ranks,
                                            size_cost, tumor_angles)
from pcgrade.labels.location_codes import parse_location

W = {"ring": 3.0, "lat": 1.0, "size": 2.0, "rank": 1.0}
W_LOC = W | {"size": 0.0, "rank": 0.0}
TIERS = {"high": {"margin": 0.75, "cost": 0.6}, "likely": {"margin": 0.25, "cost": 1.5}}
FIT = {"a": 0.0, "b": 1.0, "s": 0.3}


def _les(rows):
    out = []
    for lid, pid, theta, ext, ns, ant in rows:
        lat, post = 0.6 * np.sin(np.radians(theta)), -0.6 * np.cos(np.radians(theta))
        fr, off = sector_fractions(np.array([lat]), np.array([post]))
        d = {"lesion_id": lid, "patient_id": pid, "cancer_number": int(lid[-1]), "name": f"roi{lid[-1]}",
             "ext_max_mm": ext, "side": "L" if lat > 0.15 else "R" if lat < -0.15 else "midline", "lat_norm": lat,
             "off_centre_frac": off, "name_side": ns, "name_ant": ant}
        d.update(dict(zip(SEC_COLS, fr)))
        out.append(d)
    return pd.DataFrame(out)


def _tum(codes, dims=None, pairs=None):
    n = len(codes)
    return pd.DataFrame({"patient_id": "p", "path_tumor_no": range(1, n + 1), "path_location": codes,
                         "dim_max_cm": dims or [np.nan] * n, "gs_pair": pairs or ["3+3"] * n})


def _loc(les, tum, fixed=None):
    return match_all(les, tum, W_LOC, {}, TIERS, fixed)


def test_ring_angle_convention():
    a = ring_angles(np.array([0.5, -0.5, 0.0]), np.array([0.0, 0.0, 0.5]))
    assert np.allclose(a, [90, -90, 180])
    fr, off = sector_fractions(np.array([0.0]), np.array([-0.6]))
    assert fr[0] == 1.0 and off == 1.0
    fr, off = sector_fractions(np.array([0.05]), np.array([0.05]))
    assert off == 0.0 and fr.sum() == 0.0


def test_matches_by_ring_position():
    les = _les([("p_c1", "p", -60, np.nan, None, False), ("p_c2", "p", 150, np.nan, None, False)])
    r = _loc(les, _tum(["LP, LPL", "RA, RAL"])).set_index("lesion_id")
    assert r.loc["p_c1", "path_tumor_id"] == "p_t2" and r.loc["p_c2", "path_tumor_id"] == "p_t1"
    assert (r.match_tier == "high").all()


def test_name_constraints_forbid_pairs():
    assert _loc(_les([("p_c1", "p", 80, np.nan, "R", False)]), _tum(["LL"])).match_tier.iloc[0] == "unmatched"
    assert _loc(_les([("p_c1", "p", 150, np.nan, None, True)]), _tum(["LP"])).match_tier.iloc[0] == "unmatched"


def test_identical_codes_are_not_high_and_partial_code_never_high():
    les = _les([("p_c1", "p", -90, np.nan, None, False), ("p_c2", "p", -90, np.nan, None, False)])
    assert "high" not in set(_loc(les, _tum(["RL", "RL"])).match_tier)
    assert _loc(_les([("p_c1", "p", -45, np.nan, None, False)]), _tum(["RAZ"])).match_tier.iloc[0] == "likely"


def test_gold_anchor_is_removed_from_pool():
    les = _les([("p_c1", "p", -45, np.nan, None, False), ("p_c2", "p", -45, np.nan, None, False)])
    r = _loc(les, _tum(["RA, RAL", "RA, RAL"]), fixed={"p_c1": "p_t1"}).set_index("lesion_id")
    assert r.loc["p_c1", "match_tier"] == "gold" and r.loc["p_c2", "path_tumor_id"] == "p_t2"


def test_tumor_angles_from_words():
    assert tumor_angles(parse_location("xyz")) is None
    assert max(tumor_angles(parse_location("right posterior"))) <= 180 and 30 not in tumor_angles(parse_location("right"))
    assert tumor_angles(parse_location("TZ")) is None


def test_name_tokens():
    assert name_side("Cancer 2 r ser 1103") == "R" and name_side("Cancer 2 l and r 1103") is None
    assert name_side("Cancer 1 lt ser 3") == "L" and name_side("Cancer 1 ser 1003") is None
    assert name_anterior("Cancer 1 r ant ser 1203") and not name_anterior("Cancer 1 ser 1203")


def test_calibration_recovers_bias_and_falls_back():
    ext = np.array([8, 10, 12, 15, 18, 22, 27, 33, 40, 50.0])
    fit = fit_size_calibration(ext, ext * 1.4)
    assert abs(fit["b"] - 1.0) < 1e-6 and abs(np.exp(fit["a"]) - 1.4) < 1e-6 and fit["median_ratio"] > 1.39
    assert fit_size_calibration([10, 12], [14, 16])["b"] == 1.0


def test_size_cost_bounds_and_unknown():
    assert size_cost(20.0, 20.0, FIT) == 0.0 and size_cost(20.0, 200.0, FIT) == 1.0
    assert size_cost(float("nan"), 20.0, FIT) == 0.0 and size_cost(20.0, float("nan"), FIT) == 0.0
    assert 0 < size_cost(20.0, 26.0, FIT) < 1


def test_scaled_ranks():
    r = scaled_ranks(np.array([30.0, 10.0, 20.0, np.nan]))
    assert r[0] == 0.0 and r[1] == 1.0 and r[2] == 0.5 and np.isnan(r[3])


def test_loo_calibration_excludes_own_patient():
    a = pd.DataFrame({"patient_id": ["x"] * 10 + ["y"] * 10, "ext_mm": np.tile(np.arange(10, 20.0), 2),
                      "path_mm": np.r_[np.arange(10, 20.0) * 1.0, np.arange(10, 20.0) * 3.0]})
    f = loo_calibrations(a, ["x", "y"])
    assert abs(np.exp(f["x"]["a"]) - 3.0) < 1e-6 and abs(np.exp(f["y"]["a"]) - 1.0) < 1e-6


def test_feret_diameter():
    assert abs(feret_mm(np.array([0, 4, 0, 4]), np.array([0, 0, 3, 3]), 1.0) - 6.0) < 1e-9


def test_size_breaks_tie_between_identical_codes():
    les = _les([("p_c1", "p", -60, 30.0, None, False)])
    tum = _tum(["RAL, RA", "RAL, RA"], [0.5, 3.0], ["3+3", "4+3"])
    loc = match_all(les, tum, W_LOC, {"p": FIT}, TIERS, candidates=True).iloc[0]
    both = match_all(les, tum, W, {"p": FIT}, TIERS, candidates=True).iloc[0]
    assert loc.match_tier == "ambiguous" and len(loc.candidate_set.split("|")) == 2
    assert both.path_tumor_id == "p_t2"


def test_pair_certainty():
    assert pair_certainty("p_t1|p_t2", {"p_t1": "3+4", "p_t2": "3+4"}) == (True, "3+4")
    assert pair_certainty("p_t1|p_t2", {"p_t1": "3+3", "p_t2": "4+3"}) == (False, "3+3|4+3")


def test_missing_size_columns_still_match():
    les = _les([("p_c1", "p", -60, np.nan, None, False)]).drop(columns="ext_max_mm")
    tum = _tum(["RAL"]).drop(columns="dim_max_cm")
    assert match_all(les, tum, W, {}, TIERS).iloc[0].path_tumor_id == "p_t1"


def test_full_matcher_and_labelled_filter():
    les = _les([("p_c1", "p", -60, 20.0, None, False), ("p_c2", "p", 150, 10.0, None, False)])
    tum = _tum(["LP, LPL", "RA, RAL"], [1.0, 2.0], ["4+3", "3+3"])
    tum = tum.assign(gs_sum=[7, 6], gs_class=[2, 0], gs_ge7=[1, 0], gs_ge4p3=[1, 0], gg_derived=[3, 1])
    gold = pd.DataFrame({"patient": ["p"], "path_tumor_no": ["1"], "mri_roi_name": ["roi2"]})
    cfg = {"weights": W, "anchor_tiers": TIERS,
           "tiers": {"high": {"margin": 1.25, "cost": 99.0}, "likely": {"margin": 0.5, "cost": 99.0}}}
    res, _ = match_lesions(les, tum, gold, cfg)
    table = lesion_match_table(les, res, tum, ["gold", "high", "likely"]).set_index("lesion_id")
    assert table.loc["p_c2", "match_tier"] == "gold" and table.loc["p_c2", "gs_pair"] == "4+3"
    assert table.loc["p_c1", "path_tumor_id"] == "p_t2" and table.loc["p_c1", "gs_class"] == 0
    assert list(labelled_lesions(table.reset_index(), ["gold"]).lesion_id) == ["p_c2"]
