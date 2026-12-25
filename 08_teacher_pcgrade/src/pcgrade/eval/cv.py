"""Run any model over the frozen patient-grouped splits and collect out-of-fold predictions."""
from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd

TrainPredict = Callable[[pd.DataFrame, pd.DataFrame, int], np.ndarray]


def run_cv(labeled: pd.DataFrame, splits: dict, train_predict: TrainPredict, n_classes: int) -> pd.DataFrame:
    """labeled: one row per lesion (lesion_id, patient_id, gs_class, ...).
    train_predict(train_rows, test_rows, seed) -> (n_test, K-1) array of P(y > k).
    Returns one row per lesion x repeat with p_gt0..p_gt{K-2}."""
    labeled = labeled.sort_values("lesion_id").reset_index(drop=True)
    rows = []
    for r, rep in enumerate(splits["repeats"]):
        for f, fold in enumerate(rep["folds"]):
            train = labeled[labeled.patient_id.isin(fold["train_patients"])]
            test = labeled[labeled.patient_id.isin(fold["test_patients"])]
            if test.empty:
                continue
            p = train_predict(train, test, rep["seed"] * 100 + f)
            out = test[["lesion_id", "patient_id", "gs_class"]].copy()
            out["repeat"], out["fold"] = r, f
            for k in range(n_classes - 1):
                out[f"p_gt{k}"] = p[:, k]
            rows.append(out)
    return pd.concat(rows, ignore_index=True)


def average_repeats(oof: pd.DataFrame) -> pd.DataFrame:
    """One prediction per lesion: probabilities averaged over the CV repeats."""
    pcols = [c for c in oof.columns if c.startswith("p_gt")]
    return oof.groupby(["lesion_id", "patient_id", "gs_class"], as_index=False)[pcols].mean()
