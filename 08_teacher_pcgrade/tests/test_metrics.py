"""Tests for the ordinal logistic model and the endpoint metrics."""
import numpy as np
import pandas as pd

from pcgrade.eval.metrics import bootstrap_ci, point_metrics
from pcgrade.models.ordinal_logistic import fit_ordinal, predict_ordinal


def test_perfect_predictions():
    one = pd.DataFrame({"gs_class": [0, 1, 2, 3], "p_gt0": [0.1, 0.9, 0.9, 0.9], "p_gt1": [0.1, 0.2, 0.9, 0.9],
                        "p_gt2": [0.0, 0.1, 0.2, 0.9]})
    df = pd.concat([one] * 5, ignore_index=True)
    df["patient_id"] = [f"p{i}" for i in range(len(df))]
    m = point_metrics(df, 4)
    assert m["auc_gs_ge7"] == 1.0 and m["auc_gs_ge4p3"] == 1.0
    assert m["qwk_gs_class"] == 1.0 and m["mae_gs_class"] == 0.0
    ci = bootstrap_ci(df, 4, n=50)
    assert set(ci.columns) == {"estimate", "ci_low", "ci_high"}
    assert np.isnan(point_metrics(one, 4)["auc_gs_ge7"])


def test_ordinal_monotone_and_rare_threshold():
    rng = np.random.default_rng(0)
    y = np.repeat([0, 1, 2], 20)
    X = rng.normal(size=(60, 3)) + y[:, None]
    groups = np.arange(60) // 2
    y4 = y.copy()
    y4[0] = 3
    models = fit_ordinal(X, y4, groups, 4)
    assert isinstance(models[2], float)
    p = predict_ordinal(models, X)
    assert p.shape == (60, 3) and (np.diff(p, axis=1) <= 1e-12).all()


def test_paired_qwk_difference():
    from pcgrade.eval.metrics import paired_qwk_difference
    rng = np.random.default_rng(0)
    y = np.repeat([0, 1, 2, 3], 10)
    good = pd.DataFrame({"lesion_id": [f"l{i}" for i in range(40)], "patient_id": [f"p{i // 2}" for i in range(40)],
                         "gs_class": y})
    for k in range(3):
        good[f"p_gt{k}"] = (y > k).astype(float) * 0.8 + 0.1
    bad = good.copy()
    for k in range(3):
        bad[f"p_gt{k}"] = rng.uniform(size=40)
    d = paired_qwk_difference(good, bad, 4, n=200)
    assert d["qwk_a"] == 1.0 and d["diff"] > 0 and d["ci_low"] > 0
    same = paired_qwk_difference(good, good, 4, n=50)
    assert same["diff"] == 0.0 and same["ci_low"] == same["ci_high"] == 0.0
