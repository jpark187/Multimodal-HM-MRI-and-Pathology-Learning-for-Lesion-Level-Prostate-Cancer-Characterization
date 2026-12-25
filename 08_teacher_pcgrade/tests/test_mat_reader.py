"""Tests that the .mat reader converts MATLAB structs, cells, chars, scalars, vectors and masks as documented."""
import numpy as np
import pytest
from scipy.io import savemat

from pcgrade.io.mat_reader import load_mat


@pytest.fixture
def case(tmp_path):
    cell = np.empty((1, 2), dtype=object)
    cell[0, 0], cell[0, 1] = np.array([1.0, 2.0]), "b"
    savemat(tmp_path / "case.mat", {
        "scalar": 3.5,
        "vector": np.array([[1.0, 2.0, 3.0]]),
        "label": "tumor",
        "mask": np.array([[1, 0], [0, 1]], dtype=np.uint8),
        "counts": np.array([[2, 0], [0, 1]], dtype=np.uint8),
        "single_slice": np.ones((4, 5, 1)),
        "cell": cell,
        "one": {"name": "a", "size": 2.0},
        "many": np.array([{"name": "a"}, {"name": "b"}], dtype=object),
        "readme_doc": "notes",
    })
    return load_mat(tmp_path / "case.mat")


def test_scalar_vector_and_char(case):
    assert case["scalar"] == 3.5 and isinstance(case["scalar"], float)
    assert case["vector"].shape == (3,)
    assert case["label"] == "tumor"


def test_binary_mask_becomes_bool_but_counts_stay(case):
    assert case["mask"].dtype == bool
    assert case["counts"].dtype == np.uint8


def test_single_slice_volume_keeps_slice_axis(case):
    assert case["single_slice"].shape == (4, 5, 1)


def test_cell_is_list_even_with_one_row(case):
    assert isinstance(case["cell"], list) and len(case["cell"]) == 2
    assert case["cell"][1] == "b"


def test_struct_is_dict_and_struct_array_is_list(case):
    assert case["one"] == {"name": "a", "size": 2.0}
    assert [r["name"] for r in case["many"]] == ["a", "b"]


def test_readme_doc_and_scipy_meta_dropped(case):
    assert not {"readme_doc", "__header__", "__version__", "__globals__"} & set(case)


def test_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_mat(tmp_path / "absent.mat")
