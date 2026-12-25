"""Tests for Gleason score parsing, score classes and endpoints."""
from pathlib import Path

import pandas as pd
import pytest

from pcgrade.labels.gleason import SCORE_CLASSES, add_targets, grade_group, parse_pair, patterns, score_class

GOLD = Path("<LOCAL_PATH>")


@pytest.mark.parametrize("p,s,cls,gg", [
    (3, 3, 0, 1), (3, 4, 1, 2), (4, 3, 2, 3), (4, 4, 3, 4), (3, 5, 3, 4), (5, 3, 3, 4),
    (4, 5, 3, 5), (5, 4, 3, 5), (5, 5, 3, 5), (2, 3, 0, 1),
])
def test_class_and_gg(p, s, cls, gg):
    assert score_class(p, s) == cls
    assert grade_group(p, s) == gg


def test_classes_named():
    assert SCORE_CLASSES == ["<=6", "3+4", "4+3", ">=8"]


@pytest.mark.parametrize("v,want", [
    ("3+4", (3, 4)), ("4 + 3 = 7", (4, 3)), ("3+4=7 (tertiary 5)", (3, 4)),
    ("7", None), ("unset", None), (None, None), (float("nan"), None),
])
def test_parse_pair(v, want):
    assert parse_pair(v) == want


def test_patterns_sum_check():
    assert patterns(4, 3, 7) == (4, 3)
    assert patterns(None, None, "3+4") == (3, 4)
    assert patterns(None, None, 7) is None
    with pytest.raises(ValueError):
        patterns(3, 4, 8)
    with pytest.raises(ValueError):
        patterns(6, 3)


def test_add_targets_endpoints():
    df = pd.DataFrame({"gleason_primary": [3, 3, 4, 4, None],
                       "gleason_secondary": [3, 4, 3, 4, None],
                       "gleason_score": [6, 7, 7, 8, None]})
    t = add_targets(df)
    assert t["gs_class"].tolist()[:4] == [0, 1, 2, 3]
    assert t["gs_ge7"].tolist()[:4] == [0, 1, 1, 1]
    assert t["gs_ge4p3"].tolist()[:4] == [0, 0, 1, 1]
    assert t["gs_pair"].tolist()[:4] == ["3+3", "3+4", "4+3", "4+4"]
    assert t["gs_class"].isna().tolist()[4]


@pytest.mark.skipif(not GOLD.exists(), reason="gold labels not on this machine")
def test_gold_labels_consistent():
    g = add_targets(pd.read_csv(GOLD))
    ok = g["gs_class"].notna()
    assert ok.sum() > 0
    assert (g.loc[ok, "gg_derived"] == g.loc[ok, "grade_group"].astype("Int64")).all()
