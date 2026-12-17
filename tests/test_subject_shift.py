"""rfl/experiments/subject_shift.py: means, distances and the per-subject gains."""
from pathlib import Path

import numpy as np

from rfl.experiments import subject_shift as ss

PAPER = Path(__file__).resolve().parents[1] / "paper"


def _spd(rng, n, d, scale):
    a = rng.standard_normal((n, d, d)) * scale
    return ss._eig_fun(a + np.swapaxes(a, -1, -2), np.exp)


def test_gah_mean_and_distance_are_congruence_equivariant():
    rng = np.random.default_rng(0)
    X, T = _spd(rng, 40, 5, 0.3), rng.standard_normal((5, 5))
    G = ss.gah_mean(X)
    assert np.allclose(ss.gah_mean(T @ X @ T.T), T @ G @ T.T)
    assert np.isclose(ss.airm_distance(T @ G @ T.T, T @ X[0] @ T.T), ss.airm_distance(G, X[0]))


def test_subject_shifts_orders_the_subjects():
    """Subjects X_i = P_i Z P_i: the further P_i is from the middle one, the larger delta."""
    rng = np.random.default_rng(1)
    d, n, scales = 4, 300, [-0.4, -0.2, 0.0, 0.2, 0.4]
    covs, subjects = [], []
    for i, s in enumerate(scales):
        P = np.diag(np.exp(s * np.arange(d)))
        covs.append(P @ _spd(rng, n, d, 0.1) @ P)
        subjects += [i + 1] * n
    table = ss.subject_shifts(np.concatenate(covs), np.array(subjects))
    assert list(table.subject) == [1, 2, 3, 4, 5]
    assert min(table.delta[0], table.delta[4]) > max(table.delta[1], table.delta[3])
    assert min(table.delta[1], table.delta[3]) > table.delta[2]


def test_bn_gains_match_the_paper_table():
    gains = ss.bn_gains(PAPER / "BNCI2014_001" / "clients.csv")
    assert len(gains) == 9
    assert np.isclose(gains.acc_fedbn_fedper.mean(), 72.3, atol=0.05)
    assert np.isclose(gains.acc_sharedbn_shared.mean(), 42.1, atol=0.05)
