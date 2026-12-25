"""Tests that MRI paths outside the allowed share folder are rejected."""
import pytest

from pcgrade.utils.share_guard import AccessViolation, assert_within

ROOT = r"<MRI_SHARE>"


def test_inside_ok():
    assert_within(ROOT + r"\<patient_id>_cons_pts.mat", ROOT)


@pytest.mark.parametrize("bad", [
    r"<MRI_SHARE>",
    r"<MRI_SHARE>",
    ROOT + r"\..\x.mat",
    r"<LOCAL_PATH>",
])
def test_outside_rejected(bad):
    with pytest.raises(AccessViolation):
        assert_within(bad, ROOT)
