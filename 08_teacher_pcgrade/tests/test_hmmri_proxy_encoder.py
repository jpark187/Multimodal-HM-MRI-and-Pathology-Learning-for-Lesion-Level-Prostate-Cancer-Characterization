"""Tests for the HM-MRI proxy encoder: input shapes, proxy labels, determinism and descriptor size on synthetic data."""
import numpy as np

from pcgrade.models import hmmri_proxy_encoder as hp


def _patient(rng, n=200):
    sig = rng.uniform(10, 1000, size=(n, 16)).astype(np.float32)
    cancer = (rng.random(n) < 0.3).astype(np.int8)
    sig[cancer > 0, 8:] *= 0.3
    fits = rng.random((n, 6)).astype(np.float32)
    fits[0, 0] = np.nan
    return sig, fits, np.ones(n, bool), cancer, np.zeros(n, bool)


def test_voxel_inputs_and_labels():
    sig, fits, gland, cancer, benign = _patient(np.random.default_rng(0))
    x = hp.voxel_inputs(sig, fits, gland)
    assert x.shape == (200, 19) and np.isfinite(x).all()
    assert np.allclose(np.median(x, axis=0), 0, atol=1e-5)
    y = hp.proxy_labels(cancer, benign, gland)
    assert ((y == 1) == (cancer > 0)).all() and (y >= 0).all()


def test_encoder_deterministic_and_descriptors():
    rng = np.random.default_rng(1)
    pats = [_patient(rng) for _ in range(3)]
    xs = [hp.voxel_inputs(s, f, g) for s, f, g, _, _ in pats]
    ys = [hp.proxy_labels(c, b, g) for _, _, g, c, b in pats]
    e1, e2 = hp.fit_encoder(xs, ys, seed=3, epochs=3), hp.fit_encoder(xs, ys, seed=3, epochs=3)
    z1, p1 = hp.encode(e1, xs[0])
    z2, p2 = hp.encode(e2, xs[0])
    assert z1.shape == (200, hp.EMB) and np.allclose(p1, p2)
    assert hp.lesion_descriptor(z1, p1).shape == (28,)
