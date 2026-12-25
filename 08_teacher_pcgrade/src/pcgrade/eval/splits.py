"""Patient-grouped, Gleason-score-stratified repeated K-fold splits, written once and shared by every step.

The same split file is used by the MRI models, the pathology teacher and the distilled student, so no
test-fold patient is ever seen by any model trained for that fold.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold


def make_splits(lesions: pd.DataFrame, n_splits: int = 5, n_repeats: int = 10, seed0: int = 0,
                group_col: str = "patient_id", strat_col: str = "gs_class") -> dict:
    """lesions: one row per labeled lesion with lesion_id, patient_id, gs_class (pcgrade.labels.gleason)."""
    lesions = lesions.sort_values("lesion_id").reset_index(drop=True)
    out = {"n_splits": n_splits, "n_repeats": n_repeats, "group_col": group_col, "strat_col": strat_col,
           "repeats": []}
    for r in range(n_repeats):
        cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed0 + r)
        folds = []
        for tr, te in cv.split(lesions, lesions[strat_col], lesions[group_col]):
            folds.append({"train_patients": sorted(lesions.loc[tr, group_col].unique().tolist()),
                          "test_patients": sorted(lesions.loc[te, group_col].unique().tolist())})
        out["repeats"].append({"seed": seed0 + r, "folds": folds})
    return out


def save_splits(splits: dict, path: Path) -> None:
    if path.exists():
        raise FileExistsError(f"{path} exists; splits are frozen once created (delete it deliberately).")
    path.write_text(json.dumps(splits, indent=1), encoding="utf-8")


def load_splits(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))
