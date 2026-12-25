"""Load YAML configs and resolve project-relative paths.

`configs/paths.yaml` holds the locations for the lab PC. When the environment variable PCGRADE_MACHINE names a
section under `machines` (for example `randi`), that section's entries replace the top-level ones.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml

from pcgrade import PROJECT_ROOT

MACHINE_ENV = "PCGRADE_MACHINE"


def load_config(name: str = "paths") -> dict[str, Any]:
    path = PROJECT_ROOT / "configs" / f"{name}.yaml"
    with open(path, encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    machine = os.environ.get(MACHINE_ENV)
    if name == "paths" and machine:
        if machine not in cfg.get("machines", {}):
            raise KeyError(f"{MACHINE_ENV}={machine} has no section under 'machines' in {path}")
        cfg = {**cfg, **cfg["machines"][machine]}
    return cfg


def project_path(p: str | Path) -> Path:
    """Absolute path; relative paths are taken relative to the project root."""
    p = Path(p)
    return p if p.is_absolute() or str(p).startswith("\\\\") else PROJECT_ROOT / p


def data_dir(cfg: dict, *parts: str) -> Path:
    d = project_path(cfg["data_dir"]).joinpath(*parts)
    d.mkdir(parents=True, exist_ok=True)
    return d


def outputs_dir(cfg: dict, *parts: str) -> Path:
    d = project_path(cfg["outputs_dir"]).joinpath(*parts)
    d.mkdir(parents=True, exist_ok=True)
    return d
