"""Tests for the tumor-sheet case id parser and the label overrides."""
import pandas as pd
import pytest

from pcgrade.labels.gleason import add_targets
from pcgrade.labels.tumor_sheet import apply_overrides, patient_id_from_case_id

PREFIX = {"<protocol>": "<cohort>", "<protocol>": "<cohort>"}


def test_case_id():
    assert patient_id_from_case_id("<case_id>", PREFIX) == "<patient_id>"
    assert patient_id_from_case_id("<case_id>", PREFIX) == "<patient_id>"
    with pytest.raises(ValueError):
        patient_id_from_case_id("99-1-1", PREFIX)


def _tumors():
    return pd.DataFrame({"path_tumor_id": ["<tumor_id>", "<tumor_id>"], "gleason_score": ["3+4", "3+3"]})


def test_override_replaces_pair_and_target():
    out = add_targets(apply_overrides(_tumors(), {"<tumor_id>": "4+3"}), primary_col="_none", secondary_col="_none")
    assert out.gleason_score.tolist() == ["4+3", "3+3"]
    assert out.gleason_score_sheet.tolist() == ["3+4", "3+3"]
    assert out.gs_class.tolist() == [2, 0]
    assert out.gs_ge4p3.tolist() == [1, 0]


def test_override_unknown_tumor_is_an_error():
    with pytest.raises(ValueError):
        apply_overrides(_tumors(), {"<tumor_id>": "4+3"})
