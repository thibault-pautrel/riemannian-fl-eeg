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


def _subjects(seed, n_sub=6, d=6, n_classes=3, n=18, rotation=0.6):
    """Clients of the model X = C Z C^T, C = P O: log Z is a class pattern plus noise,
    P is SPD and O a rotation, both drawn per client."""
    from scipy.linalg import expm
    rng = np.random.default_rng(seed)

    def sym(scale):
        A = scale * rng.standard_normal((d, d))
        return (A + A.T) / 2

    patterns = [sym(0.5) for _ in range(n_classes)]
    out = []
    for _ in range(n_sub):
        S = rotation * rng.standard_normal((d, d))
        C = expm(sym(0.6)) @ expm((S - S.T) / 2)
        client = {}
        for split, m in (("train", n), ("val", n_classes), ("test", 60)):
            y = np.arange(m) % n_classes
            Z = np.stack([expm(patterns[k] + sym(0.35)) for k in y])
            client[split] = (C @ Z @ C.T, y)
        out.append(client)
    return out


def _pooled_loss(feats):
    from rfl.experiments.run_tslr import _metrics, fit_and_score
    return _metrics(feats, fit_and_score(feats, "pooled", 1.0))["global_test_loss"]


def test_centre_sets_the_reference_point():
    data = _subjects(0)
    train, every, shared = (tangent_features(data, c) for c in ("train", "all", "global"))
    # At the mean of the matrices it was fitted on, the tangent vectors average to zero.
    assert np.allclose(train[0]["train"][0].mean(axis=0), 0, atol=1e-6)
    assert np.allclose(np.concatenate([X for X, _ in every[0].values()]).mean(axis=0), 0,
                       atol=1e-6)
    assert np.allclose(np.concatenate([f["train"][0] for f in shared]).mean(axis=0), 0,
                       atol=1e-6)
    assert not np.allclose(shared[0]["train"][0].mean(axis=0), 0, atol=1e-3)
    assert _pooled_loss(train) < _pooled_loss(shared)       # re-centring helps


def test_alignment_removes_the_rotations():
    from rfl.experiments.run_tslr import align_rotations
    rotated, plain = (tangent_features(_subjects(0, rotation=r)) for r in (0.6, 0.0))
    aligned = align_rotations(rotated)
    assert _pooled_loss(aligned) < 0.2 * _pooled_loss(rotated)
    assert _pooled_loss(aligned) < 3 * _pooled_loss(plain)
    # A rotation keeps the norm of every tangent vector.
    assert np.allclose(np.linalg.norm(aligned[2]["test"][0], axis=1),
                       np.linalg.norm(rotated[2]["test"][0], axis=1))


def test_cross_entropy_is_the_log_loss():
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import log_loss

    from rfl.experiments.run_tslr import _cross_entropy, _metrics, fit_and_score
    feats = tangent_features(_subjects(1))
    scores = fit_and_score(feats, "local", 1.0)
    (X, y), (Xt, yt) = feats[0]["train"], feats[0]["test"]
    clf = LogisticRegression(C=1.0, max_iter=5000).fit(X, y)
    assert np.isclose(scores[0]["test_loss"], log_loss(yt, clf.predict_proba(Xt)))
    m = _metrics(feats, scores)
    assert np.isclose(m["global_test_loss"], np.mean(m["per_client_test_loss"]))
    # A class the model never saw costs -log(floor); a constant model is certain.
    two = LogisticRegression(max_iter=5000).fit(X[y < 2], y[y < 2])
    assert _cross_entropy(two, Xt[yt == 2], yt[yt == 2]) > 20
    assert _cross_entropy(("const", 1), Xt[yt == 1], yt[yt == 1]) == 0


def test_test_loss_table_scores_nested_arms_on_the_smallest_subjects(tmp_path):
    import json

    from rfl.analysis.test_loss import read_runs, table
    from rfl.experiments.datasize import nested_subjects
    small = nested_subjects(range(1, 10), 101, 2)
    large = nested_subjects(range(1, 10), 101, 4)
    assert set(small) <= set(large)
    for m, subjects in ((2, small), (4, large)):
        run = tmp_path / f"tslr_pooled_U5_m{m}" / "default" / "seed101"
        run.mkdir(parents=True)
        (run / "fl_results.json").write_text(json.dumps({
            "config": {"seed": 101, "dataset": "BNCI2014_001"},
            "fl_info": {"client_subjects": [[s] for s in subjects]},
            "final_metrics": {"per_client_test_acc": [0.5 if s in small else 0.0
                                                      for s in subjects],
                              "per_client_test_loss": [1.0 if s in small else 9.0
                                                       for s in subjects]}}))
    t = table(read_runs([str(tmp_path)]))
    assert list(t.M) == [2, 4] and set(t.arm) == {"tslr_pooled_U5"}
    assert np.allclose(t.acc, 50) and np.allclose(t.loss, 1.0)


def test_tslr_theory_tables(tmp_path):
    import json

    from rfl.analysis import tslr_theory as TT
    rng = np.random.default_rng(0)
    for variant, gain in (("local", 0.0), ("pooled", 0.1), ("pooled_cglobal", 0.0)):
        for seed in (101, 102):
            run = tmp_path / f"mi_X_tslr_theory/final/tslr_{variant}_U5/default/seed{seed}"
            run.mkdir(parents=True)
            (run / "fl_results.json").write_text(json.dumps({
                "config": {"seed": seed, "dataset": "X"},
                "fl_info": {"client_subjects": [[s] for s in range(1, 8)]},
                "final_metrics": {
                    "per_client_test_acc": list(0.5 + gain + 0.01 * rng.random(7)),
                    "per_client_test_loss": list(1.0 - gain + 0.01 * rng.random(7))}}))
    rec = TT.records(tmp_path, "X")
    assert len(rec) == 3 * 2 * 7 and rec.M.isna().all()
    assert "Shared & 6" in "\n".join(TT.table(rec))        # 60 %: the gain of 10 points
    t = TT.tests(rec).set_index(["arm", "vs"])
    assert abs(t.loc[("pooled", "pooled_cglobal"), "diff"] - 10) < 1
    assert t.loc[("pooled", "pooled_cglobal"), "diff_loss"] < -0.09
    assert TT.subjects_table(rec, "X") is None


def test_federated_averaging_reaches_the_pooled_model():
    from rfl.experiments.run_tslr import _metrics, fedavg_logreg, fit_and_score, score
    for n_classes in (3, 2):        # two classes: the binary model of LogisticRegression
        feats = tangent_features(_subjects(0, n_sub=5, n_classes=n_classes))
        pooled = fit_and_score(feats, "pooled", 1.0)
        model = fedavg_logreg(feats, 1.0)
        fed = score(feats, [model] * len(feats))
        assert model.converged and model.gradient <= 1e-4
        assert all((a["test_pred"] == b["test_pred"]).all() for a, b in zip(fed, pooled))
        assert abs(_metrics(feats, fed)["global_test_loss"]
                   - _metrics(feats, pooled)["global_test_loss"]) < 1e-3
    # Several local steps: the clients drift, the common gradient stays above the tolerance.
    drift = fedavg_logreg(feats, 1.0, steps=20, max_rounds=2000)
    assert not drift.converged and drift.rounds == 2000
