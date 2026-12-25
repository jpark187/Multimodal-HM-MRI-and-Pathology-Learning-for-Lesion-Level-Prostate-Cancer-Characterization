"""Access guard: MRI files may only be read from the whitelisted share folder.

Nothing in this project lists or opens anything in the parent IRB<protocol> tree. Every MRI path goes
through `assert_within(path, mri_root)` before it is touched.
"""
from __future__ import annotations

import os
from pathlib import Path


class AccessViolation(PermissionError):
    pass


def _norm(p: str | Path) -> str:
    # abspath + normcase works for UNC paths without touching the network (unlike resolve()).
    return os.path.normcase(os.path.abspath(str(p)))


def assert_within(path: str | Path, root: str | Path) -> Path:
    """Return `path` if it lies inside `root`, else raise AccessViolation."""
    p, r = _norm(path), _norm(root)
    try:
        inside = os.path.commonpath([p, r]) == r
    except ValueError:  # different drives / UNC hosts
        inside = False
    if not inside:
        raise AccessViolation(f"Refusing to read outside the allowed MRI folder:\n  {path}\n  allowed: {root}")
    return Path(path)


def list_allowed(root: str | Path, pattern: str = "*.mat") -> list[Path]:
    """Sorted list of files matching `pattern` directly inside `root` (non-recursive)."""
    root = Path(root)
    files = sorted(root.glob(pattern), key=lambda q: q.name.lower())
    return [assert_within(f, root) for f in files if f.is_file()]
