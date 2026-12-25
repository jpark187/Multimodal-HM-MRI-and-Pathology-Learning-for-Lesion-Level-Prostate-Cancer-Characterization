"""Tests for the teacher's pathology experts, cross-fitting, nested distillation targets and product-of-experts fusion."""
import numpy as np
import pandas as pd
import pytest
import torch

from pcgrade.features.pathology_tiles import TumourBags
from pcgrade.models.pathology_experts import (
    GleasonPatternMIL,
    TissuePrototypes,
    cross_fitted,
    inner_folds,
    interval_loss,
    pattern_bounds,
)
from pcgrade.models import pathology_mri_teacher as teacher
from pcgrade.models.pathology_mri_teacher import product_of_experts


@pytest.mark.parametrize("pair, bounds", [((3, 3), (0.0, 0.05)), ((3, 4), (0.05, 0.5)), ((4, 3), (0.5, 0.95)),
                                          ((4, 4), (0.9, 1.0)), ((4, 5), (0.9, 1.0)), ((3, 5), (0.05, 0.5))])
def test_pattern_bounds(pair, bounds):
    assert pattern_bounds(*pair) == bounds


def test_interval_loss_is_zero_inside_and_grows_outside():
    lo, hi, w = np.array([0.05, 0.5]), np.array([0.5, 0.95]), torch.ones(2)
    assert float(interval_loss(torch.tensor([0.2, 0.7]), lo, hi, w)) == 0.0
    assert float(interval_loss(torch.tensor([0.01, 0.7]), lo, hi, w)) > 0.0
    assert float(interval_loss(torch.tensor([0.2, 0.99]), lo, hi, w)) > 0.0
    assert float(interval_loss(torch.tensor([0.0001, 0.9999]), np.array([0.0, 0.9]), np.array([0.05, 1.0]), w)) == 0.0


def test_inner_folds_keep_patients_together():
    groups = np.array(["a", "a", "b", "c", "c", "d", "e"])
    f = inner_folds(groups, 3, 0)
    for g in set(groups):
        assert len(set(f[groups == g])) == 1
    assert set(f) == {0, 1, 2}


def _bags(n_tumours=8, tiles=40, dim=40, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n_tumours * tiles, dim)).astype(np.float32)
    index = [np.arange(t * tiles, (t + 1) * tiles) for t in range(n_tumours)]
    bags = TumourBags(x, index, np.array([f"t{t}" for t in range(n_tumours)]), np.full(n_tumours, tiles))
    tumours = pd.DataFrame({"patient_id": [f"p{t // 2}" for t in range(n_tumours)], "gs_class": [0, 1] * (n_tumours // 2)})
    return bags, tumours


def test_cross_fitting_never_scores_a_tumour_with_a_model_that_saw_its_patient():
    bags, tumours = _bags()
    seen = {}

    class Recording:
        supervised = True

        def fit(self, bags_, tumours_, rows, seed):
            self.patients = set(tumours_.patient_id.iloc[rows])
            return self

        def transform(self, bags_, rows):
            for t in rows:
                seen.setdefault(int(t), []).append(tumours.patient_id.iloc[t] in self.patients)
            return np.zeros((len(rows), 1))

    train, test = np.arange(6), np.array([6, 7])
    z_tr, z_te = cross_fitted(Recording, bags, tumours, train, test, 0)
    assert z_tr.shape == (6, 1) and z_te.shape == (2, 1)
    assert all(seen[t] == [False] for t in train)


def test_prototypes_are_centred_log_ratios():
    bags, tumours = _bags()
    z = TissuePrototypes().fit(bags, tumours, np.arange(6), 0).transform(bags, [6, 7])
    assert z.shape == (2, 16)
    np.testing.assert_allclose(z.sum(1), 0.0, atol=1e-9)


def test_product_of_experts_is_monotone_and_averages_logits():
    a = np.array([[0.9, 0.5, 0.1]])
    b = np.array([[0.7, 0.6, 0.2]])
    p = product_of_experts(a, b, 0.5)
    assert np.all(np.diff(p, axis=1) <= 0)
    lg = lambda v: np.log(v / (1 - v))
    np.testing.assert_allclose(lg(p[0, 0]), 0.5 * lg(0.9) + 0.5 * lg(0.7))
    np.testing.assert_allclose(product_of_experts(a, a, 0.3), a)


def test_pattern_mil_learns_pattern4_tiles_from_tumour_grades():
    rng = np.random.default_rng(0)
    pairs = [(3, 3), (3, 4), (4, 3), (4, 4)] * 4
    share = {(3, 3): 0.0, (3, 4): 0.25, (4, 3): 0.75, (4, 4): 1.0}
    xs, index, start, is4 = [], [], 0, []
    for p in pairs:
        n4 = round(60 * share[p])
        x = rng.normal(size=(60, 80)).astype(np.float32)
        x[:n4, :10] += 3.0
        xs.append(x)
        index.append(np.arange(start, start + 60))
        is4.append(np.arange(60) < n4)
        start += 60
    bags = TumourBags(np.vstack(xs), index, np.array([f"t{i}" for i in range(len(pairs))]), np.full(len(pairs), 60))
    cls = [{(3, 3): 0, (3, 4): 1, (4, 3): 2, (4, 4): 3}[p] for p in pairs]
    tumours = pd.DataFrame({"patient_id": [f"p{i}" for i in range(len(pairs))], "gs_primary": [p[0] for p in pairs],
                            "gs_secondary": [p[1] for p in pairs], "gs_class": cls})
    m = GleasonPatternMIL().fit(bags, tumours, np.arange(len(pairs)), 0)
    p4 = np.concatenate([m.tile_pattern4(bags, t) for t in range(len(pairs))])
    is4 = np.concatenate(is4)
    assert p4[is4].mean() > 0.8
    assert p4[~is4].mean() < 0.2


def test_nested_targets_never_use_the_outer_test_or_own_patient(monkeypatch):
    bags, tumours = _bags()
    seen = []

    def fake_path(bags_, tumours_, train_rows, test_rows, seed):
        seen.append((set(tumours_.patient_id.iloc[train_rows]), set(tumours_.patient_id.iloc[test_rows])))
        return np.tile([0.8, 0.5, 0.2], (len(test_rows), 1)), np.full(len(test_rows), 0.3)

    def hmmri_fold(train, test, seed):
        seen.append((set(train.patient_id), set(test.patient_id)))
        return np.tile([0.6, 0.4, 0.1], (len(test), 1))

    monkeypatch.setattr(teacher, "pathology_expert", fake_path)
    pids = [f"p{i}" for i in range(4)] + ["q0", "q1", "q2", "q3"]
    lesions = pd.DataFrame({"lesion_id": [f"l{i}" for i in range(8)], "patient_id": pids,
                            "path_tumor_id": ["t0", "t2", "t4", "t6", None, None, None, None], "gs_class": [0, 1] * 4})
    rep = {"seed": 1, "folds": [{"train_patients": pids[1:], "test_patients": pids[:1]}]}
    out = teacher.nested_targets(bags, tumours, lesions, rep, hmmri_fold, 0)
    assert sorted(out[out.role == "train"].lesion_id) == sorted(lesions.lesion_id[1:])
    assert list(out[out.role == "test"].lesion_id) == ["l0"]
    for train_p, test_p in seen:
        assert not train_p & test_p
        assert "p0" not in train_p
    unpaired = out[out.path_p_gt0.isna()]
    assert set(unpaired.lesion_id) == {"l4", "l5", "l6", "l7"} and unpaired.teacher_p_gt0.isna().all()
    assert unpaired.hmmri_p_gt0.notna().all()
    np.testing.assert_allclose(out.loc[out.lesion_id == "l1", ["teacher_p_gt0", "teacher_p_gt1", "teacher_p_gt2"]].to_numpy()[0],
                               product_of_experts(np.array([[0.8, 0.5, 0.2]]), np.array([[0.6, 0.4, 0.1]]), 0.5)[0])
