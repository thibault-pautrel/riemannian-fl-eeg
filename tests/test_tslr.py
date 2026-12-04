"""TS+LR: tangent features of ill-conditioned covariances."""

import numpy as np

from rfl.experiments.run_tslr import EIG_FLOOR, _trace_normalise, tangent_features


def _covs(n, c, rng):
    A = rng.standard_normal((n, c, 4 * c))
    return np.einsum("nct,ndt->ncd", A, A)


def test_resolved_matrices_are_only_trace_normalised():
    X = _covs(5, 6, np.random.default_rng(0))
    tr = np.trace(X, axis1=1, axis2=2)[:, None, None]
    assert np.array_equal(_trace_normalise(X), X / tr)


def test_unresolved_eigenvalue_is_floored_and_features_are_finite():
    rng = np.random.default_rng(1)
    X = _covs(8, 6, rng)
    w, V = np.linalg.eigh(X[3])
    w[0] = -1e-3 * EIG_FLOOR * w[-1]                   # rounding noise below zero
    X[3] = (V * w) @ V.T
    out = _trace_normalise(X)
    w3 = np.linalg.eigvalsh(out[3])
    assert np.isclose(w3[0], EIG_FLOOR * w3[-1], rtol=1e-6)
    data = [{"train": (X[[0, 1, 2, 4, 5]], np.array([0, 1, 0, 1, 0])),
             "test": (X[[3, 6, 7]], np.array([1, 0, 1]))}]   # the bad matrix in test
    feats = tangent_features(data)
    assert all(np.isfinite(f[s][0]).all() for f in feats for s in f)
