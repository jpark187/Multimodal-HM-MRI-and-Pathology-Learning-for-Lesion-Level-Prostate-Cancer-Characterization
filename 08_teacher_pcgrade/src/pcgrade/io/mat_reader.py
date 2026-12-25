"""Read one MATLAB v7 `.mat` case into plain Python objects (dicts, lists, str, numbers, numpy arrays).

A 1x1 struct becomes a dict and a struct array a list of dicts. A cell array always becomes a list. A char array
becomes a str, a 1x1 array a Python scalar, and a vector a 1-D array (arrays with three or more axes keep their
shape, so a single-slice volume keeps its slice axis). An unsigned-integer array holding only 0 and 1 becomes a bool
mask. The `readme_doc` variable is dropped. MATLAB v7.3 (HDF5) files are not supported by scipy and raise an error.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from scipy.io import loadmat

SCIPY_META_KEYS = ("__header__", "__version__", "__globals__", "__function_workspace__", "readme_doc")


def load_mat(path: str | Path) -> dict[str, Any]:
    """Load a .mat file into a nested dict keyed by the MATLAB variable names."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    try:
        raw = loadmat(path, squeeze_me=False, struct_as_record=True)
    except NotImplementedError as exc:
        raise NotImplementedError(f"{path.name} is a MATLAB v7.3 (HDF5) file; re-save it with save(..., '-v7')") from exc
    return {name: _convert(value) for name, value in raw.items() if name not in SCIPY_META_KEYS}


def _convert(obj: Any) -> Any:
    """Turn one scipy value into a plain Python value, recursing into structs and cells."""
    if not isinstance(obj, np.ndarray):
        return obj
    if obj.dtype.names is not None:
        records = [{name: _convert(record[name]) for name in obj.dtype.names} for record in obj.ravel()]
        return records[0] if obj.size == 1 else records
    if obj.dtype == object:
        return _cell_to_list(obj)
    if obj.dtype.kind in "US":
        return "".join(str(s) for s in obj.ravel())
    if obj.size == 1:
        return obj.item()
    if obj.ndim <= 2:
        obj = obj.squeeze()
    return obj.astype(bool) if _is_binary_mask(obj) else obj


def _cell_to_list(arr: np.ndarray) -> list:
    """A 1xN or Nx1 cell becomes a flat list; a genuine 2-D cell becomes a list of row lists."""
    if arr.size == 0 or (arr.ndim <= 2 and 1 in arr.shape):
        return [_convert(item) for item in arr.ravel()]
    return [[_convert(item) for item in row] for row in np.atleast_2d(arr)]


def _is_binary_mask(arr: np.ndarray) -> bool:
    """True for an unsigned-integer array with at least two axes that contains only 0 and 1."""
    return arr.dtype.kind == "u" and arr.ndim >= 2 and arr.size > 0 and arr.max() <= 1
