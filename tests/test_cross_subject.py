"""Cross-subject protocol: folds, validation subjects, target split, adaptation, input
batch norm, per-subject statistics, runners, plans and analysis."""

import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

from rfl.experiments import cross_subject as L
from rfl.experiments import grid as G
from test_grid import root  # noqa: F401  (fixture)

N_SUBJECTS, PER_CLASS, N_CH, T = 4, 20, 6, 64


def _fake_eeg(n_subjects=N_SUBJECTS, per_class=PER_CLASS, seed=0):
    """Trials whose class sets the power of one channel, mixed per subject."""
    rng = np.random.default_rng(seed)
    X, y, subj = [], [], []
    for s in range(1, n_subjects + 1):
        A = np.eye(N_CH) + 0.3 * rng.normal(size=(N_CH, N_CH))
        for c in range(4):
            for _ in range(per_class):
                z = rng.normal(size=(N_CH, T))
                z[c] *= 3.0
                X.append(A @ z)
                y.append(c)
                subj.append(s)
    meta = pd.DataFrame({"subject": subj, "session": "0", "run": "0",
                         "event": np.asarray(y).astype(str)})
    return np.asarray(X, dtype=np.float32), np.asarray(y), meta


@pytest.fixture
def fake_moabb(monkeypatch):
    """The MOABB loader of every runner replaced by `_fake_eeg`."""
    import rfl.experiments.run_centralized_experiment as rc
    import rfl.federated.server as sv
    X, y, meta = _fake_eeg()

    def load(**kw):
        keep = meta.subject.isin(kw["subjects"]).to_numpy()
        return X[keep], y[keep], meta[keep].reset_index(drop=True)
    for mod in (sv, rc):
        monkeypatch.setattr(mod, "load_moabb_dataset", load)
        monkeypatch.setattr(mod, "filter_binary_task", lambda X, y, meta, **kw: (X, y, meta))
    return X, y, meta


COMMON = ["--dataset", "BNCI2014_001", "--subjects", "1", "2", "3", "4",
          "--batch-size", "16", "--learning-rate", "0.05", "--device", "cpu"]
SPD = ["--model", "spdnet", "--hidden-dim", "4"]
EEG = ["--model", "eegnet", "--resample", "0"]


def _run_fed(tmp_path, *extra, name="fed"):
    from rfl.experiments.run_federated_experiment import main
    out = tmp_path / name
    main([*COMMON, "--rounds", "2", *extra, "--save-dir", str(out)])
    return json.loads((out / "fl_results.json").read_text())


# ----------------------------------------------------------------------- folds
def test_folds_cover_every_subject_once():
    from rfl.data.registry import get_subjects
    for ds, n in (("BNCI2014_001", 9), ("Weibo2014", 10), ("PhysionetMI", 10),
                  ("Cho2017", 10), ("Liu2024", 10)):
        f = L.folds(ds)
        assert len(f) == n
        flat = [s for g in f for s in g]
        assert sorted(flat) == sorted(get_subjects(ds)) and len(set(flat)) == len(flat)
    assert all(len(g) == 1 for g in L.folds("BNCI2014_001"))
    sizes = [len(g) for g in L.folds("PhysionetMI")]
    assert max(sizes) - min(sizes) <= 1
    with pytest.raises(SystemExit):
        L.folds("Stieger2021")


# ------------------------------------------------------------------ target split
def _cfg(**kw):
    base = dict(seed=3, calibration_val_fraction=0.2, calibration_order="random",
                target_subjects=[2], target_ns=[0, 2, 5, 10])
    base.update(kw)
    return SimpleNamespace(**base)


def test_target_split_is_nested_and_drawn_as_in_the_datasize_study():
    from rfl.data.data_utils import split_indices
    from rfl.data.reduction import reduce_pool, subject_rng
    X, y, meta = _fake_eeg()
    X = np.arange(len(y))[:, None, None] * np.ones((1, 1, 1))    # trial ids
    subj = meta.subject.to_numpy()
    tr, va, te = split_indices(y, 0.1, 0.15, 3)
    (t,) = L.split_targets(X, y, subj, tr, va, te, [1, 2, 3, 4], _cfg())
    pool, test = t.X_pool[:, 0, 0].astype(int), t.X_test[:, 0, 0].astype(int)
    assert set(subj[pool]) == set(subj[test]) == {2}
    assert set(pool) == set(np.flatnonzero(subj == 2))            # all its trials
    prev = set()
    for n in (2, 5, 10):
        kept = set(pool[t.labeled[n]])
        assert all((y[list(kept)] == c).sum() == n for c in range(4))
        assert prev <= kept                                        # nested in N
        prev = kept
        a, b, _ = reduce_pool(np.flatnonzero(subj == 2).tolist(), [], y, n, 0.2, "random",
                              subject_rng(3, 1))
        assert kept == set(a + b)                   # the datasize draw, over all its trials
    assert set(test) == set(pool) - prev                           # the rest, at max N


def test_validation_of_the_target_fields():
    from rfl.federated.fl_config import FLConfig
    from rfl.utils.config import ExperimentConfig
    with pytest.raises(ValueError, match="need target_subjects"):
        ExperimentConfig(target_ns=[5])
    with pytest.raises(ValueError, match="not among"):
        ExperimentConfig(subjects=[1, 2], target_subjects=[3])
    with pytest.raises(ValueError, match="no source"):
        ExperimentConfig(subjects=[1, 2], target_subjects=[1, 2])
    with pytest.raises(ValueError, match="local-only"):
        ExperimentConfig(subjects=[1, 2], target_subjects=[1], target_role="local",
                         train_trials_per_class=5)
    with pytest.raises(ValueError, match="client-partition"):
        FLConfig(subjects=[1, 2], target_subjects=[1], fl_client_partition="iid")
    with pytest.raises(ValueError, match="'adapt' adapts"):
        FLConfig(subjects=[1, 2], target_subjects=[1], fl_local_only=True)
    FLConfig(subjects=[1, 2], target_subjects=[1], target_role="local",
             fl_local_only=True, train_trials_per_class=5)
    with pytest.raises(ValueError, match="combines the FedBN layers"):
        FLConfig(subjects=[1, 2], target_subjects=[1], target_ns=[0],
                 spdnet_use_batch_norm=True, spdnet_bn_mean_type="bures_wasserstein")
    # The within-subject configuration and hash are those of the code before.
    cfg = ExperimentConfig()
    assert not {"target_subjects", "target_ns", "target_role"} & set(cfg.to_dict())
    assert "target_subjects" in ExperimentConfig(subjects=[1, 2],
                                                 target_subjects=[1]).to_dict()


def test_inert_target_options_are_refused():
    from rfl.experiments.run_federated_experiment import prepare_args
    with pytest.raises(SystemExit):
        prepare_args(["--dataset", "BNCI2014_001", "--target-ns", "5"])
    with pytest.raises(SystemExit):
        prepare_args(["--dataset", "BNCI2014_001", "--target-subjects", "1",
                      "--target-role", "local", "--target-ns", "5"])


# ------------------------------------------------------------------------- heads
def test_head_matches_scikit_learn_and_stays_at_its_start_when_penalised():
    from sklearn.linear_model import LogisticRegression
    rng = np.random.default_rng(0)
    F = rng.normal(size=(60, 5))
    y = (F[:, 0] + 0.5 * rng.normal(size=60) > 0).astype(int) + (F[:, 1] > 1)
    W0, b0 = np.zeros((3, 5)), np.zeros(3)
    W, b = L.fit_head(F, y, 3, W0, b0, C=1.0)
    sk = LogisticRegression(C=1.0, max_iter=10000, tol=1e-10).fit(F, y)
    assert np.allclose(L._logits(F, W, b).argmax(1), sk.predict(F))
    assert np.allclose(W - W.mean(0), sk.coef_ - sk.coef_.mean(0), atol=1e-3)
    start = rng.normal(size=(3, 5))
    W, _ = L.fit_head(F, y, 3, start, b0, C=1e-8)
    assert np.allclose(W, start, atol=1e-4)
    fit = lambda X, Y, c: (lambda Z, p=L.fit_head(X, Y, 3, W0, b0, c): L._logits(Z, *p))
    assert L.choose_C(F, y, fit, L.C_GRID, 0) in L.C_GRID
    assert L.choose_C(F[:4], np.array([0, 1, 2, 2]), fit, L.C_GRID, 0) == 1.0


def test_fedbn_layers_of_a_new_subject_are_combined():
    from rfl.models.spd_batchnorm import weighted_spd_mean
    from rfl.models.spdnet import create_spdnet
    models = [create_spdnet(n_classes=2, n_channels=4, hidden_dim=3, use_batch_norm=True,
                            seed=s) for s in range(3)]
    states = []
    for i, m in enumerate(models):
        st = m.state_dict()
        A = torch.randn(3, 3, dtype=st["batch_norm.running_mean"].dtype)
        st["batch_norm.running_mean"] = A @ A.T + (i + 1) * torch.eye(3, dtype=A.dtype)
        st["batch_norm.parametrizations.Covbias.original"] = A + A.T
        states.append(st)
    target = create_spdnet(n_classes=2, n_channels=4, hidden_dim=3, use_batch_norm=True,
                           seed=9)
    before = {k: v.clone() for k, v in target.state_dict().items()}
    L.combine_local_norms(target, states, [1.0, 1.0, 2.0])
    after = target.state_dict()
    want = weighted_spd_mean([s["batch_norm.running_mean"] for s in states], [1, 1, 2],
                             target.batch_norm.mean_type)
    assert torch.allclose(after["batch_norm.running_mean"], want)
    k = "batch_norm.parametrizations.Covbias.original"   # the bias: GAH of the f(S_i)
    f = target.batch_norm.parametrizations.Covbias[0]
    with torch.no_grad():
        want = weighted_spd_mean([f(s[k]) for s in states], [1, 1, 2],
                                 target.batch_norm.mean_type)
        assert torch.allclose(f(after[k]), want, atol=1e-6)
    for k in ("classifier.weight", "bimap.weight"):  # the rest is left as it was
        if k in before:
            assert torch.equal(after[k], before[k])


# ----------------------------------------------------------------------- runners
@pytest.mark.parametrize("model", ["spdnet", "eegnet"])
def test_federated_run_sets_the_targets_apart_and_adapts(fake_moabb, tmp_path, model):
    net = (SPD + ["--use-batch-norm"] if model == "spdnet" else
           EEG + ["--eegnet-norm-type", "batch"])
    r = _run_fed(tmp_path, *net, "--target-subjects", "4",
                 "--target-ns", "0", "2", "5")
    info = r["fl_info"]
    assert info["client_subjects"] == [[1], [2], [3]]
    assert info["target_subjects"] == [4]
    tm = r["target_metrics"]
    assert tm["subjects"] == [4] and tm["ns"] == [0, 2, 5]
    got = {(x["n"], x["stats"], x["head"]) for x in tm["records"]}
    want = {(0, "none", "shared"), (0, "pool", "shared")}
    for n in (2, 5):
        want |= {(n, "labeled", "shared")}
        want |= {(n, s, h) for s in ("none", "pool", "labeled") for h in ("shared_ft", "local")}
    assert got == want
    assert all(0 <= x["acc"] <= 1 and x["n_test"] == tm["test_sizes"]["4"]
               for x in tm["records"])
    # The pool holds every trial of the target, the test all but the labeled at max N.
    assert tm["pool_sizes"]["4"] == 4 * PER_CLASS
    assert tm["test_sizes"]["4"] == 4 * PER_CLASS - 4 * 5
    assert sum(info["client_train_samples"]) + sum(info["client_val_samples"]) < \
        3 * 4 * PER_CLASS


def test_fedper_has_no_shared_head_for_a_new_subject(fake_moabb, tmp_path):
    r = _run_fed(tmp_path, *SPD, "--use-batch-norm", "--local-fc", "--target-subjects", "4",
                 "--target-ns", "0", "5")
    heads = {(x["n"], x["head"]) for x in r["target_metrics"]["records"]}
    assert heads == {(5, "local")}


def test_target_statistics_come_from_the_target_only(monkeypatch):
    from rfl.models.spdnet import create_spdnet
    from rfl.utils.config import ExperimentConfig
    X, y, meta = _fake_eeg()
    own = meta.subject.to_numpy() == 2
    Xs, ys = X[own], y[own]
    t = L.Target(2, Xs[:60], ys[:60], Xs[60:], ys[60:],
                 {5: np.flatnonzero(np.isin(np.arange(60), np.r_[0:60:3]))[:20]})
    cfg = ExperimentConfig(subjects=[1, 2], target_subjects=[2], target_ns=[0, 5],
                           spdnet_use_batch_norm=True, device="cpu")
    seen = []
    real = L.recalibrated
    monkeypatch.setattr(L, "recalibrated",
                        lambda m, ds, dev: seen.append(len(ds)) or real(m, ds, dev))
    model = create_spdnet(n_classes=4, n_channels=N_CH, hidden_dim=4, use_batch_norm=True)
    before = model.state_dict()["batch_norm.running_mean"].clone()
    out = L.evaluate_targets(model, [t], cfg, torch.device("cpu"), 4, shared_head=True,
                             verbose=False)
    assert seen == [60, 20]                       # the pool, then the 5 x 4 labeled trials
    assert torch.equal(model.state_dict()["batch_norm.running_mean"], before)  # a copy
    assert {r["stats"] for r in out["records"]} == {"none", "pool", "labeled"}
    # Under client-level DP, the statistics of the sources (local, not private) go.
    cfg.dp_enabled, cfg.dp_level = True, "client"
    out = L.evaluate_targets(model, [t], cfg, torch.device("cpu"), 4, shared_head=True,
                             verbose=False)
    assert {r["stats"] for r in out["records"]} == {"pool", "labeled"}


def test_local_role_trains_the_targets_alone(fake_moabb, tmp_path):
    r = _run_fed(tmp_path, *SPD, "--use-batch-norm", "--local-only", "--target-subjects",
                 "3", "4", "--target-role", "local", "--train-trials-per-class", "5",
                 "--bn-recalibrate")
    info = r["fl_info"]
    assert info["client_subjects"] == [[3], [4]] and info["reduced_clients"] == [0, 1]
    assert all(n == 4 * 4 for n in info["client_train_samples"])   # 4 of 5 per class
    assert r["target_metrics"] is None
    assert len(r["final_metrics"]["per_client_test_acc"]) == 2


def test_centralized_run_sets_the_targets_apart(fake_moabb, tmp_path):
    from rfl.experiments.run_centralized_experiment import main
    out = tmp_path / "central"
    main([*COMMON, *SPD, "--use-batch-norm", "--epochs", "2", "--target-subjects", "4",
          "--target-ns", "0", "5", "--save-dir", str(out)])
    r = json.loads((out / "centralized_results.json").read_text())
    d = r["dataset"]
    assert d["train_samples"] + d["val_samples"] + d["test_samples"] == 3 * 4 * PER_CLASS
    tm = r["target_metrics"]
    assert tm["subjects"] == [4]
    assert {(x["n"], x["head"]) for x in tm["records"]} == {
        (0, "shared"), (5, "shared"), (5, "shared_ft"), (5, "local")}
    # Per-subject test accuracies of the sources, consistent with the pooled one.
    per = r["test_metrics"]["per_subject_acc"]
    assert set(per) == {"1", "2", "3"}
    assert np.mean(list(per.values())) == pytest.approx(r["test_metrics"]["accuracy"])


def test_tslr_cross_subject(fake_moabb, tmp_path):
    from rfl.experiments.run_tslr import main
    out = tmp_path / "tslr"
    r = main(["--dataset", "BNCI2014_001", "--subjects", "1", "2", "3", "4", "--mode",
              "xsubj", "--target-subjects", "4", "--target-ns", "0", "5",
              "--save-dir", str(out)])
    assert r["fl_info"]["client_subjects"] == [[1], [2], [3]]
    got = {(x["n"], x["stats"], x["head"]) for x in r["target_metrics"]["records"]}
    assert got == {(0, "pool", "pooled"), (5, "pool", "pooled_plus"), (5, "pool", "local"),
                   (5, "labeled", "pooled"), (5, "labeled", "pooled_plus"),
                   (5, "labeled", "local")}
    with pytest.raises(SystemExit):
        main(["--dataset", "BNCI2014_001", "--mode", "xsubj", "--save-dir", str(out)])


def test_fedbn_combination_with_a_scalar_variance():
    from rfl.models.spdnet import create_spdnet
    models = [create_spdnet(n_classes=2, n_channels=4, hidden_dim=3, use_batch_norm=True,
                            bn_type="mean_var_scalar", seed=s) for s in range(2)]
    target = create_spdnet(n_classes=2, n_channels=4, hidden_dim=3, use_batch_norm=True,
                           bn_type="mean_var_scalar", seed=5)
    L.combine_local_norms(target, [m.state_dict() for m in models], [1.0, 1.0])
    for k, v in target.state_dict().items():
        if k.startswith("batch_norm.") and "Covbias" not in k and v.is_floating_point():
            avg = (models[0].state_dict()[k] + models[1].state_dict()[k]) / 2
            assert torch.allclose(v, avg.to(v.dtype))


# ================================================ multi-subject clients, input BN
COMMON6 = ["--dataset", "BNCI2014_001", "--batch-size", "16", "--learning-rate", "0.05",
          "--device", "cpu", "--model", "spdnet", "--hidden-dim", "4", "--use-batch-norm"]


@pytest.fixture
def six_subjects(monkeypatch):
    """The MOABB loader of every runner replaced by six fake subjects."""
    import rfl.experiments.run_centralized_experiment as rc
    import rfl.federated.server as sv
    X, y, meta = _fake_eeg(n_subjects=6)

    def load(**kw):
        keep = meta.subject.isin(kw["subjects"]).to_numpy()
        return X[keep], y[keep], meta[keep].reset_index(drop=True)
    for mod in (sv, rc):
        monkeypatch.setattr(mod, "load_moabb_dataset", load)
        monkeypatch.setattr(mod, "filter_binary_task", lambda X, y, meta, **kw: (X, y, meta))
    return X, y, meta


def _run(tmp_path, *extra, name="fed", rounds="2"):
    from rfl.experiments.run_federated_experiment import main
    out = tmp_path / name
    main([*COMMON6, "--subjects", *map(str, range(1, 7)), "--rounds", rounds, *extra,
          "--save-dir", str(out)])
    return json.loads((out / "fl_results.json").read_text()), out


# --------------------------------------------------------------------- groups
def test_clients_and_new_clients_are_balanced_runs_of_subjects():
    from rfl.federated.fl_config import create_client_subject_mapping as group
    assert group([1, 2, 3, 4, 5, 6, 7, 8], 3) == [[1, 2, 3], [4, 5, 6], [7, 8]]
    assert group(list(range(1, 10)), 2) == [[1, 2], [3, 4], [5, 6], [7, 8], [9]]
    sizes = [len(g) for g in group(list(range(96)), 5)]
    assert sizes == [5] * 16 + [4] * 4 and max(sizes) == 5
    assert group(list(range(52)), 2) == [list(range(i, i + 2)) for i in range(0, 52, 2)]
    cfg = type("C", (), {"target_group_size": 5})()
    assert L.target_groups(list(range(6)), cfg) == [list(range(6))]
    assert [len(g) for g in L.target_groups(list(range(11)), cfg)] == [6, 5]
    assert [len(g) for g in L.target_groups(list(range(3)), cfg)] == [3]


# --------------------------------------------------------------------- input BN
def test_input_batch_norm_sits_before_the_first_bimap_and_stays_local():
    from rfl.federated.aggregation import identify_batchnorm_keys
    from rfl.models.bn_recalibration import spd_batchnorm_layers
    from rfl.models.spdnet import create_spdnet
    m = create_spdnet(n_classes=2, n_channels=6, hidden_dims="4,3", epsilons="1e-3,1e-2",
                      use_batch_norm=True, input_batch_norm=True)
    assert m.batch_norm_in.running_mean.shape == (6, 6)
    assert [n for n, _ in spd_batchnorm_layers(m)] == ["batch_norm_in", "batch_norm",
                                                       "batch_norm_2"]
    assert {k for k in identify_batchnorm_keys(m.state_dict()) if "_in." in k}
    seen = []
    m.bimap.register_forward_pre_hook(lambda mod, a: seen.append(a[0].detach()))
    x = torch.randn(8, 6, 30)
    m.train()
    m(x @ x.transpose(1, 2) / 30)
    # The first BiMap reads matrices centred by the input layer: mean near the bias, I.
    mean = seen[0].double().mean(0)
    assert torch.allclose(mean, torch.eye(6, dtype=torch.float64), atol=0.35)
    with pytest.raises(ValueError, match="needs use_batch_norm"):
        create_spdnet(n_classes=2, n_channels=6, hidden_dim=4, input_batch_norm=True)
    without = create_spdnet(n_classes=2, n_channels=6, hidden_dim=4, use_batch_norm=True)
    assert not any("batch_norm_in" in k for k in without.state_dict())
    # A re-centring: the bias of the input layer does not train.
    assert not any(p.requires_grad for p in m.batch_norm_in.parameters())
    assert all(p.requires_grad for p in m.batch_norm.parameters())


@pytest.mark.parametrize("argv,tag", [
    (["--subjects-per-client", "1"], "inbn"),
    (["--subjects-per-client", "5"], "inbn_k5"),
    (["--subjects-per-client", "5", "--bn-per-subject"], "inbn"),
    (["--client-partition", "iid"], "inbn_all"),
    (None, "inbn_all")])
def test_the_floors_of_the_input_batch_norm_follow_its_domain(argv, tag):
    from rfl.experiments.cli_checks import input_domain_tag
    if argv is None:                                       # centralised runner
        from rfl.experiments.run_centralized_experiment import _build_arg_parser
        argv = []
    else:
        from rfl.experiments.run_federated_experiment import _build_arg_parser
    a = _build_arg_parser().parse_args(["--dataset", "BNCI2014_001", "--use-batch-norm",
                                        "--input-batch-norm", *argv])
    assert input_domain_tag(a) == tag


def test_input_batch_norm_option_config_and_floors(tmp_path):
    import types

    from rfl.experiments.analyze_covariances import floors_for, write_floors
    from rfl.federated.fl_config import FLConfig
    from rfl.utils.config import ExperimentConfig
    with pytest.raises(ValueError, match="needs SPDNet with spdnet_use_batch_norm"):
        ExperimentConfig(spdnet_input_batch_norm=True)
    cfg = ExperimentConfig(spdnet_use_batch_norm=True, spdnet_input_batch_norm=True)
    assert cfg.get_model_params()["input_batch_norm"] is True
    plain = FLConfig(spdnet_use_batch_norm=True)
    assert "input_batch_norm" not in plain.get_model_params()
    assert "spdnet_input_batch_norm" not in plain.to_dict()       # same hash as before
    rng = np.random.default_rng(0)
    A = rng.normal(size=(60, 8, 40))
    covs = A @ A.transpose(0, 2, 1) / 40
    D = np.diag([10.0] + [1.0] * 7)
    covs[30:] = D @ covs[30:] @ D                  # subjects 3 and 4: channel 0 dominates
    args = types.SimpleNamespace(percentiles=[5, 15], trace_normalize=True,
                                 max_subjects=0, exclude_subjects=[], max_samples=None,
                                 task="t", estimator="scm", resample=None,
                                 epsilon_clamp_percentile=15, floors_dir=str(tmp_path))
    args.client_sizes = [2]
    path = write_floors("D", covs, ["6"], args, groups=np.repeat([1, 2, 3, 4], 15))
    data = json.loads(open(path).read())["architectures"]["6"]
    assert set(data) == {"nobn", "bn", "inbn", "inbn_all", "inbn_k2"}
    inbn = float(floors_for("D", "6", True, 15, path, input_bn="inbn"))
    nobn = float(floors_for("D", "6", False, 15, path))
    assert inbn > 5 * nobn           # whitened matrices: spectrum near 1, not near 1/8
    assert data["inbn"]["15"]["floors"] != data["inbn_all"]["15"]["floors"]
    path2 = write_floors("E", covs, ["6"], args)
    with pytest.raises(KeyError, match="with input batch norm"):
        floors_for("E", "6", True, 15, path2, input_bn="inbn")


def test_input_batch_norm_is_refused_without_batch_norm_on_the_command_line():
    from rfl.experiments.run_federated_experiment import check_command
    with pytest.raises(SystemExit):
        check_command(["--dataset", "BNCI2014_001", "--input-batch-norm",
                       "--save-dir", "x"])


# --------------------------------------------------------------------- per subject
def test_per_subject_statistics_batches_state_and_recalibration(six_subjects, tmp_path):
    r, out = _run(tmp_path, "--subjects-per-client", "3", "--bn-per-subject",
                  "--input-batch-norm", "--report", "selected", "--bn-recalibrate")
    assert r["fl_info"]["client_subjects"] == [[1, 2, 3], [4, 5, 6]]
    assert r["config"]["fl_bn_per_subject"] is True
    states = torch.load(out / "client_states.pt")["local_states"]
    for cid, subs in ((0, (1, 2, 3)), (1, (4, 5, 6))):
        keys = [k for k in states[cid] if k.startswith("@subject/")]
        assert {k.split("/")[1] for k in keys} == {str(s) for s in subs}
        means = [states[cid][f"@subject/{s}/batch_norm_in.running_mean"] for s in subs]
        assert not torch.allclose(means[0], means[1])     # each subject has its own


def test_per_subject_client_uses_the_statistics_of_each_subject():
    from rfl.federated.client import FLClient
    from rfl.federated.fl_config import FLConfig
    from rfl.models.spdnet import create_spdnet
    X, y, meta = _fake_eeg(n_subjects=2)
    X[meta.subject.to_numpy() == 2, 0] *= 10.0       # channel 0 dominates subject 2
    subj = meta.subject.to_numpy()
    cfg = FLConfig(spdnet_use_batch_norm=True, spdnet_input_batch_norm=True,
                   fl_bn_per_subject=True, fl_subjects_per_client=2, batch_size=16,
                   learning_rate=0.05, device="cpu")
    c = FLClient(0, [1, 2], "BNCI2014_001", cfg, torch.device("cpu"))
    idx = np.arange(len(y))
    tr, va, te = idx[idx % 4 < 2], idx[idx % 4 == 2], idx[idx % 4 == 3]
    c.prepare_data_from_splits(X[tr], y[tr], X[va], y[va], X[te], y[te], verbose=False,
                               subject_of=(subj[tr], subj[va], subj[te]))
    c.set_model(create_spdnet(n_classes=4, n_channels=N_CH, hidden_dim=4,
                              use_batch_norm=True, input_batch_norm=True))
    steps = list(c.train_steps())
    n_train = len(tr)
    # B = 16, two subjects: a sub-batch of 8 from each, every training trial once.
    assert all(sorted(s for s, _, _ in step) == [1, 2] for step in steps[:-1])
    assert sum(len(y) for step in steps for _, _, y in step) == n_train
    assert all(len(y) >= 2 for step in steps for _, _, y in step)
    assert max(len(y) for _, _, y in steps[0]) == 8
    # Many subjects: sub-batches of at least 8 trials from distinct subjects.
    X6, y6, meta6 = _fake_eeg(n_subjects=6)
    s6 = meta6.subject.to_numpy()
    c6 = FLClient(1, list(range(1, 7)), "BNCI2014_001",
                  FLConfig(spdnet_use_batch_norm=True, fl_bn_per_subject=True,
                           fl_subjects_per_client=6, batch_size=16, device="cpu"),
                  torch.device("cpu"))
    c6.prepare_data_from_splits(X6, y6, X6[:0], y6[:0], X6[:0], y6[:0], verbose=False,
                                subject_of=(s6, s6[:0], s6[:0]))
    steps6 = list(c6.train_steps())
    assert all(len({s for s, _, _ in st}) == len(st) <= 2 for st in steps6)
    assert sorted(len(y) for st in steps6 for _, _, y in st)[0] >= 8
    assert sum(len(y) for st in steps6 for _, _, y in st) == len(y6)
    # Every training trial exactly once per epoch, whatever the run lengths (37 trials
    # in runs of 11: 11, 11, 15; 12 trials: one run of 12).
    import collections
    for n_trials in (37, 12):
        for s in list(c6._subject_data)[:2]:
            ds = c6._subject_data[s]['train']
            c6._subject_data[s]['train'] = torch.utils.data.Subset(ds, range(n_trials))
        c6.config.batch_size = 44                        # b = max(8, 44 / 4) = 11
        seen = collections.Counter()
        for st in c6.train_steps():
            for s, x, _ in st:
                seen.update((s, float(v)) for v in x.reshape(len(x), -1)[:, 0])
        assert max(seen.values()) == 1
        assert sum(seen.values()) == sum(len(d['train']) for d in c6._subject_data.values())
    # Five subjects, B = 32 (sub-batches of 8, D = 4 subjects per step): a pass of the
    # five is round(5 / 4) = 1 step of 40 trials, close to B (ceil would give steps of 3
    # and 2 subjects, 24 and 16 trials).
    c6.config.batch_size = 32
    c6._subject_data.pop(6)
    sizes = [len(st) for st in c6.train_steps()]
    n = [len(d['train']) for d in c6._subject_data.values()]
    runs = sum(max(1, m // 8 + (m % 8 >= 8)) for m in n)       # short last runs merged
    assert sizes[0] == 5 and sum(sizes) == runs
    c.train_local(2, torch.nn.CrossEntropyLoss(), 0.05)
    m1 = c._subject_buffers[1]["batch_norm_in.running_mean"].clone()
    m2 = c._subject_buffers[2]["batch_norm_in.running_mean"]
    assert m2[0, 0] > 3 * m1[0, 0]                     # the statistics of each subject
    ev = c.evaluate_local_model(torch.nn.CrossEntropyLoss(), splits=("test",))
    assert ev["test"]["n_samples"] == len(te)
    saved = c.local_state_dict()
    c._subject_buffers[1]["batch_norm_in.running_mean"].zero_()
    c.load_local_state(saved)
    assert torch.equal(c._subject_buffers[1]["batch_norm_in.running_mean"], m1)
    states = c.norm_states()
    assert [round(w, 6) for _, w in states] == [0.5, 0.5]
    assert torch.equal(states[1][0]["batch_norm_in.running_mean"], m2)


def test_per_subject_statistics_are_refused_where_they_mean_nothing():
    from rfl.federated.fl_config import FLConfig
    from rfl.experiments.run_federated_experiment import check_command
    with pytest.raises(ValueError, match="FedBN"):
        FLConfig(spdnet_use_batch_norm=True, fl_fedbn=False, fl_bn_per_subject=True,
                 fl_subjects_per_client=2)
    with pytest.raises(ValueError, match="a normalisation layer"):
        FLConfig(fl_bn_per_subject=True, fl_subjects_per_client=2)
    with pytest.raises(ValueError, match="several subjects per client"):
        FLConfig(spdnet_use_batch_norm=True, fl_bn_per_subject=True)
    # Local-only clients of several subjects keep statistics per subject too (their
    # selected state includes them: FLClient.snapshot).
    FLConfig(spdnet_use_batch_norm=True, fl_bn_per_subject=True,
             fl_subjects_per_client=2, fl_local_only=True)
    with pytest.raises(SystemExit):              # one subject per client: no effect
        check_command(["--dataset", "BNCI2014_001", "--use-batch-norm",
                       "--bn-per-subject", "--save-dir", "x"])


# --------------------------------------------------------------------- new clients
def test_new_clients_of_several_subjects_get_client_statistics(six_subjects, tmp_path):
    r, _ = _run(tmp_path, "--subjects-per-client", "2", "--bn-per-subject",
                "--input-batch-norm", "--target-subjects", "4", "5", "6",
                "--target-group-size", "3", "--target-ns", "0", "5")
    tm = r["target_metrics"]
    assert r["fl_info"]["client_subjects"] == [[1, 2], [3]]
    assert tm["groups"] == [[4, 5, 6]]
    got = {(x["n"], x["stats"], x["head"]) for x in tm["records"]}
    assert {(0, "pool", "shared"), (0, "client", "shared"), (5, "client", "local"),
            (5, "labeled", "shared")} <= got
    assert {x["subject"] for x in tm["records"]} == {4, 5, 6}


def test_client_statistics_are_those_of_the_union_of_the_pools(monkeypatch):
    from rfl.models.spdnet import create_spdnet
    from rfl.utils.config import ExperimentConfig
    X, y, meta = _fake_eeg(n_subjects=2)
    targets = []
    for s in (1, 2):
        own = meta.subject.to_numpy() == s
        targets.append(L.Target(s, X[own][:60], y[own][:60], X[own][60:], y[own][60:], {}))
    cfg = ExperimentConfig(subjects=[1, 2, 3], target_subjects=[1, 2], target_ns=[0],
                           target_group_size=2, spdnet_use_batch_norm=True, device="cpu")
    seen = []
    real = L.recalibrated
    monkeypatch.setattr(L, "recalibrated",
                        lambda m, ds, dev: seen.append(len(ds)) or real(m, ds, dev))
    model = create_spdnet(n_classes=4, n_channels=N_CH, hidden_dim=4, use_batch_norm=True)
    out = L.evaluate_targets(model, targets, cfg, torch.device("cpu"), 4, shared_head=True,
                             verbose=False)
    assert seen == [120, 60, 60]                   # the new client once, then each pool
    assert {r["stats"] for r in out["records"]} == {"none", "pool", "client"}




# ============================================================ validation subjects
def test_validation_subjects_are_the_next_fold_and_leave_the_floors():
    f = L.folds("Cho2017")
    for k in range(len(f)):
        assert L.validation_subjects("Cho2017", k) == f[(k + 1) % len(f)]
    assert L.validation_subjects("BNCI2014_001", 0) == [2, 3]     # two single folds
    args = L.fold_args("BNCI2014_001", 8, floors=False)
    assert args == ("--split-mode", "subject", "--calibration-order", "chronological",
                    "--target-subjects", "9",
                    "--val-subjects", "1", "2")
    cfg = SimpleNamespace(target_subjects=[4], target_role="adapt", val_subjects=[3])
    assert L.members([1, 2, 3, 4], cfg) == [1, 2]


def test_validation_subject_fields_are_checked():
    from rfl.utils.config import ExperimentConfig
    with pytest.raises(ValueError, match="need target_subjects"):
        ExperimentConfig(subjects=[1, 2, 3], val_subjects=[1])
    with pytest.raises(ValueError, match="not targets"):
        ExperimentConfig(subjects=[1, 2, 3], target_subjects=[1], val_subjects=[1])
    with pytest.raises(ValueError, match="no source"):
        ExperimentConfig(subjects=[1, 2], target_subjects=[1], val_subjects=[2])
    with pytest.raises(ValueError, match="'adapt'"):
        ExperimentConfig(subjects=[1, 2, 3], target_subjects=[1], target_role="local",
                         val_subjects=[2], train_trials_per_class=5)
    assert "val_subjects" not in ExperimentConfig().to_dict()      # hash unchanged


def test_subject_validation_recalibrates_each_subject_and_probes_with_five_trials(
        monkeypatch):
    from rfl.models.spdnet import create_spdnet
    from rfl.utils.config import ExperimentConfig
    X, y, meta = _fake_eeg()
    subj = meta.subject.to_numpy()
    held = L.split_held(X, y, subj, SimpleNamespace(val_subjects=[2, 3]))
    assert [h.subject for h in held] == [2, 3] and all(len(h.y) == 80 for h in held)
    cfg = ExperimentConfig(subjects=[1, 2, 3, 4], target_subjects=[4], val_subjects=[2, 3],
                           spdnet_use_batch_norm=True, device="cpu")
    seen = []
    real = L.recalibrated
    monkeypatch.setattr(L, "recalibrated",
                        lambda m, ds, dev: seen.append(len(ds)) or real(m, ds, dev))
    model = create_spdnet(n_classes=4, n_channels=N_CH, hidden_dim=4, use_batch_norm=True)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    v = L.subject_validation(model, held, cfg, torch.device("cpu"))
    assert seen == [80, 80] and v["acc"] > 0.4 and v["loss"] > 0  # chance: 0.25
    assert all(torch.equal(before[k], t) for k, t in model.state_dict().items())
    lab, scored = held[0].probe                        # 5 per class, the rest scored
    assert len(lab) == 5 * 4 and len(scored) == 80 - 20
    assert L.subject_validation(model, held, cfg, torch.device("cpu")) == v


@pytest.mark.parametrize("extra", [[], ["--local-fc"]])
def test_federated_run_selects_on_the_validation_subjects(fake_moabb, tmp_path, extra):
    r = _run_fed(tmp_path, *SPD, "--use-batch-norm", *extra, "--target-subjects", "4",
                 "--val-subjects", "3", "--target-ns", "0", "5", "--report", "selected")
    assert r["fl_info"]["client_subjects"] == [[1], [2]]
    h = r["round_history"]
    assert len(h["source_val_acc"]) == 2 and h["global_val_acc"] != h["source_val_acc"]
    assert r["target_metrics"]["subjects"] == [4]


def test_centralized_run_selects_on_the_validation_subjects(fake_moabb, tmp_path):
    from rfl.experiments.run_centralized_experiment import main
    out = tmp_path / "central"
    main([*COMMON, *SPD, "--use-batch-norm", "--epochs", "2", "--target-subjects", "4",
          "--val-subjects", "3", "--target-ns", "0", "--bn-recalibrate",
          "--save-dir", str(out)])
    r = json.loads((out / "centralized_results.json").read_text())
    d = r["dataset"]
    assert d["train_samples"] + d["val_samples"] + d["test_samples"] == 2 * 4 * PER_CLASS
    assert r["training"]["bn_recalibrated"]
    assert r["training"]["before_recalibration"] is None     # the validation re-estimates
    assert (out / "model_recalibrated.pt").exists() and not (out / "checkpoints").exists()


def test_tslr_chooses_C_on_the_validation_subjects(fake_moabb, tmp_path, monkeypatch):
    from rfl.experiments.run_tslr import main
    calls = []
    real = L.tslr_validation
    monkeypatch.setattr(L, "tslr_validation",
                        lambda *a: calls.append([h.subject for h in a[3]]) or real(*a))
    r = main(["--dataset", "BNCI2014_001", "--subjects", "1", "2", "3", "4", "--mode",
              "xsubj", "--target-subjects", "4", "--val-subjects", "3", "--target-ns", "0",
              "--save-dir", str(tmp_path / "t")])
    assert r["fl_info"]["client_subjects"] == [[1], [2]]
    assert calls == [[3]] * len(L.C_GRID)


# ======================================================================== plans
@pytest.fixture
def xsubj(monkeypatch):
    """The plans of the cross-subject study, imported for one dataset."""
    import importlib
    import sys

    import rfl.experiments.plans.mi_spdnet_bn as bn
    import rfl.experiments.plans.mi_spdnet_bn_calib as bncal
    names = ("rfl.experiments.plans.mi_xsubj_calib", "rfl.experiments.plans.mi_xsubj",
             "rfl.experiments.plans.mi_xsubj_eegnet_calib",
             "rfl.experiments.plans.mi_xsubj_eegnet", "rfl.experiments.plans.mi_xsubj_tslr")

    def load(dataset, **env):
        monkeypatch.setenv("RFL_DATASET", dataset)
        for k, v in env.items():
            monkeypatch.setenv(k, v)
        for mod in (bncal, bn):
            importlib.reload(mod)
        for name in names:
            sys.modules.pop(name, None)
        return tuple(importlib.import_module(name) for name in names)
    yield load
    for k in ("RFL_DATASET", "RFL_XSUBJ_K", "RFL_XSUBJ_INPUT", "RFL_XSUBJ_HEADS"):
        monkeypatch.delenv(k, raising=False)
    for mod in (bncal, bn):
        importlib.reload(mod)
    for name in names:                          # they need a dataset of the study
        sys.modules.pop(name, None)


def _fold_floors(dataset, archs):
    from pathlib import Path

    from rfl.experiments.analyze_covariances import PERCENTILES
    for k, targets in enumerate(L.folds(dataset)):
        path = Path(L.floors_path(dataset, k))
        path.parent.mkdir(parents=True, exist_ok=True)
        table = {tag: {f"{q:g}": {"floors": [1e-4 * q]} for q in PERCENTILES}
                 for tag in ("nobn", "bn", "inbn", "inbn_k5", "inbn_all")}
        excluded = targets + L.validation_subjects(dataset, k)
        path.write_text(json.dumps({"meta": {"exclude_subjects": excluded},
                                    "architectures": {a: table for a in archs}}))


def _score(j):          # best: lr 1e-3, batch 16, q 5, momentum 0.3 (fold 0: lr 3e-3)
    hp, fold0 = j.hp, j.arm.endswith("_f0")
    return (0.5 + 0.1 * (j.lr == (3e-3 if fold0 else 1e-3)) + 0.05 * (j.batch_size == 16)
            + 0.01 * (hp.get("--reeig-percentile") == 5)
            + 0.01 * (hp.get("--bn-momentum") == 0.3))


def _finish(plan, stage):
    from rfl.experiments.pipeline import advance
    from test_agg_study import _fake
    while (todo := advance(plan, stage, verbose=False)):
        for j in todo:
            _fake(j, _score(j))


def _parse(job):
    from test_agg_study import _parse as parse
    return parse(job)


def test_cross_subject_plans_tune_every_fold_on_its_validation_subjects(root, xsubj):
    calib, main, *_ = xsubj("Cho2017")
    assert len(calib.FOLDS) == 10 and calib.KS == [1, 5]
    step = calib.floors_step()
    assert step.argv[-4:] == ["--architectures", "16", "--client-sizes", "5"]
    assert not step.done()
    _fold_floors("Cho2017", ["16"])
    assert step.done()
    c1 = G.plan_jobs("mi_xsubj_calib", "sweep1")
    assert {j.arm for j in c1} == {a for k in range(10) for a in (
        f"central_spdnet_bn_f{k}", f"fed_spdnet_projavg_shared_inbn_kalls_f{k}")}
    _finish("mi_xsubj_calib", "sweep1")
    _finish("mi_xsubj_calib", "sweep2")
    s1 = G.plan_jobs("mi_xsubj", "sweep1")
    arms0 = {j.arm for j in s1 if j.arm.endswith("_f0")}
    assert arms0 == {
        "central_spdnet_bn_f0",
        *(f"fed_spdnet_projavg_{h}_bnshared_k1_f0" for h in ("shared", "fedper")),
        *(f"fed_spdnet_projavg_shared_{a}_kalls_f0" for a in ("bn", "inbn")),
        *(f"fed_spdnet_projavg_{h}_{a}_k{k}_f0" for h in ("shared", "fedper")
          for a in ("bn", "inbn") for k in ("1", "5", "5s"))}
    assert {j.seed for j in s1} == {1, 2}
    for j in s1:
        ns, k = _parse(j), int(j.arm.rsplit("_f", 1)[1])
        assert ns.target_subjects == L.folds("Cho2017")[k]
        assert ns.floors_file == L.floors_path("Cho2017", k)
        assert ns.reeig_percentile == 5 and ns.bn_momentum == 0.3
        assert ns.bn_recalibrate and not ns.target_ns and ns.optimizer == "adam"
        assert ns.split_mode == "subject" and ns.calibration_order == "chronological"
        assert ns.val_subjects == L.validation_subjects("Cho2017", k)
        assert ns.target_group_size == 5
        if "_bnshared_" in j.arm:
            assert not ns.fedbn and ns.subjects_per_client == 1
    _finish("mi_xsubj", "sweep1")
    final = G.plan_jobs("mi_xsubj", "final")
    assert len(final) == len(arms0) * 10 * 10
    for j in final:
        k = int(j.arm.rsplit("_f", 1)[1])
        assert j.lr == (3e-3 if k == 0 else 1e-3)          # tuned on its own fold
        assert _parse(j).target_ns == L.NS["Cho2017"]


def test_cross_subject_eegnet_tslr_and_small_datasets(root, xsubj):
    calib, main, ecal, eeg, ts = xsubj("BNCI2014_001")
    assert calib.KS == [1] and len(calib.FOLDS) == 9
    _finish("mi_xsubj_eegnet_calib", "sweep1")
    _finish("mi_xsubj_eegnet_calib", "sweep2")
    s1 = G.plan_jobs("mi_xsubj_eegnet", "sweep1")
    assert {j.arm for j in s1 if j.arm.endswith("_f3")} == {
        "central_eegnet_bn_f3", "central_eegnet_ea_f3",
        *(f"fed_eegnet_fedavg_{h}_{n}_k1_f3" for h in ("shared", "fedper")
          for n in ("bn", "ea", "bnshared"))}
    for j in s1:
        ns = _parse(j)
        assert ns.model == "eegnet" and "--target-group-size" not in j.args
        assert ns.optimizer == "adam" and ns.eegnet_input_norm == "per_trial_global"
        assert ns.euclidean_alignment == ("_ea_" in j.arm)
    jobs = G.plan_jobs("mi_xsubj_tslr", "final")
    assert len(jobs) == 9 * 10
    a = jobs[0].args
    assert a[a.index("--val-subjects") + 1] == "2" and a[a.index("--mode") + 1] == "xsubj"
    assert main.PIPELINE[1][0] == ("mi_xsubj_eegnet_calib", "sweep1")
    assert main.PIPELINE[2] == [("mi_xsubj_tslr", "final")]
    calib, main, *_ = xsubj("PhysionetMI", RFL_XSUBJ_K="5", RFL_XSUBJ_INPUT="inbn,rc",
                            RFL_XSUBJ_HEADS="fedper")
    assert main.KS == [5] and main.INPUTS == ["inbn", "rc"] and main.HEADS == ["fedper"]
    assert calib.reference("rc", 2) == "fed_spdnet_projavg_shared_rc_kalls_f2"
    calib, main, *_ = xsubj("Liu2024")             # the dimension of the within-subject study
    assert [type(s).__name__ for s in calib.arch_steps()] == ["Command", "tuple", "tuple"]
    assert main.PIPELINE[0][1] == ("mi_spdnet_bn_calib", "sweep1")
    with pytest.raises(SystemExit, match="covers"):
        xsubj("Stieger2021")


# ===================================================================== analysis
def test_analysis_tables_figure_and_tests(fake_moabb, tmp_path, capsys):
    """Final runs of two folds and two seeds, laid out as the plans write them."""
    from rfl.analysis import paper
    from rfl.analysis import xsubj as A
    from rfl.experiments.run_centralized_experiment import main as central
    from rfl.experiments.run_federated_experiment import main as fed
    from rfl.experiments.run_tslr import main as tslr
    root = tmp_path / "results"
    bn = SPD + ["--use-batch-norm"]
    for k, target, val in ((2, "3", "4"), (3, "4", "1")):
        tgt = ["--target-subjects", target]
        adapt = tgt + ["--val-subjects", val, "--target-ns", "0", "5"]
        for seed in ("101", "102"):
            def out(plan, arm):
                return str(root / f"mi_BNCI2014_001_{plan}" / "final" / f"{arm}_f{k}"
                           / "default" / f"seed{seed}")
            central([*COMMON, *bn, "--epochs", "2", *adapt, "--seed", seed,
                     "--save-dir", out("xsubj", "central_spdnet_bn")])
            for scope, flag in (("shared", []), ("fedper", ["--local-fc"]),
                                ("shared_bnshared", ["--no-fedbn"])):
                fed([*COMMON, *bn, "--rounds", "2", *flag, *adapt, "--seed", seed,
                     "--save-dir", out("xsubj", f"fed_spdnet_projavg_{scope}_bn_k1")])
            tslr(["--dataset", "BNCI2014_001", "--subjects", "1", "2", "3", "4",
                  "--mode", "xsubj", *adapt, "--seed", seed,
                  "--save-dir", out("xsubj_tslr", "tslr_xsubj")])
    rec, diverged = A.records(A.result_files(root, "BNCI2014_001"))
    assert set(rec.subject) == {3, 4} and set(rec.seed) == {101, 102}
    assert set(rec.source) == {"central", "shared", "fedper", "tslr"}
    assert set(rec.norm) == {"fedbn", "shared", "-"} and set(rec.fold) == {2, 3}
    s = A.summary(rec, diverged)
    assert (s.subjects == 2).all() and (s.seeds == 2).all()
    t = A.paired_tests(rec, min_pairs=1)
    assert {"recalibration", "new head", "norm", "central"} <= set(t.family)
    assert set(t.n_folds) == {2}                      # the unit of the tests: the fold
    out = tmp_path / "paper"
    paper.main(["BNCI2014_001", "--results", str(root), "--out", str(out), "--xsubj"])
    for name in ("tab_xsubj_N0.tex", "tab_xsubj_N5.tex", "fig_xsubj.tex",
                 "tab_xsubj_tests.tex", "xsubj_long.csv", "results.tex", "clients.csv"):
        assert (out / name).exists(), name
    tab = (out / "tab_xsubj_N5.tex").read_text()
    assert "TS+LR" in tab and "shared BN" in tab
    assert "\\input{tab_xsubj_N0}" in (out / "results.tex").read_text()
    clients = pd.read_csv(out / "clients.csv")
    assert set(clients.study) == {"xsubj"} and len(clients) == len(rec)


def test_euclidean_alignment_whitens_each_subject_and_runs_with_eegnet(fake_moabb, tmp_path):
    from rfl.data.data_utils import euclidean_alignment
    rng = np.random.default_rng(0)
    X = rng.standard_normal((40, 4, 50)) * np.array([1.0, 2.0, 3.0, 0.5])[None, :, None]
    subj = np.repeat([1, 2], 20)
    ref = np.arange(40) % 2 == 0                         # half the trials as reference
    A = euclidean_alignment(X, subj, ref)
    for s in (1, 2):
        R = np.einsum("nct,ndt->cd", A[(subj == s) & ref], A[(subj == s) & ref])
        assert np.allclose(R / (10 * 50), np.eye(4), atol=1e-8)
    r = _run_fed(tmp_path, "--model", "eegnet", "--euclidean-alignment",
                 "--target-subjects", "4", "--val-subjects", "3", "--target-ns", "0", "5",
                 "--split-mode", "subject")
    assert r["config"]["eegnet_euclidean_alignment"] and r["target_metrics"]["records"]
    with pytest.raises(ValueError, match="EEGNet only"):
        from rfl.utils.config import ExperimentConfig
        ExperimentConfig(model_type="spdnet", eegnet_euclidean_alignment=True)


def test_pooled_reference_plans_pool_every_subject_with_statistics_per_subject(
        root, monkeypatch):
    import importlib
    import sys

    import rfl.experiments.plans.mi_eegnet_bn as ebn
    import rfl.experiments.plans.mi_spdnet_bn as bn
    import rfl.experiments.plans.mi_spdnet_bn_calib as bncal
    monkeypatch.setenv("RFL_DATASET", "BNCI2014_001")
    for mod in (bncal, bn, ebn):
        importlib.reload(mod)
    monkeypatch.setattr(bn, "calibrated", lambda: ("--use-batch-norm",))
    monkeypatch.setattr(ebn, "calibrated", lambda: ("--use-batch-norm",))
    for name in ("rfl.experiments.plans.mi_spdnet_bn_pooled",
                 "rfl.experiments.plans.mi_eegnet_bn_pooled"):
        sys.modules.pop(name, None)
    spd = importlib.import_module("rfl.experiments.plans.mi_spdnet_bn_pooled")
    eeg = importlib.import_module("rfl.experiments.plans.mi_eegnet_bn_pooled")
    assert [c[0] for c in spd.PIPELINE] == [("mi_spdnet_bn_pooled", "sweep1"),
                                            ("mi_eegnet_bn_pooled", "sweep1")]
    for plan, arm in ((spd, "fed_spdnet_projavg_shared_bn_pooled"),
                      (eeg, "fed_eegnet_fedavg_shared_bn_pooled")):
        jobs = plan.STAGES["sweep1"]()
        assert {j.arm for j in jobs} == {arm}
        for j in jobs:
            ns = _parse(j)
            assert ns.subjects_per_client == 9 and ns.bn_per_subject
            assert ns.use_batch_norm and not ns.local_fc
    monkeypatch.delenv("RFL_DATASET")
    for mod in (bncal, bn, ebn):
        importlib.reload(mod)


def test_chronological_calibration_takes_the_first_trials_of_each_class():
    from rfl.data.data_utils import split_indices
    X, y, meta = _fake_eeg()
    X = np.arange(len(y))[:, None, None] * np.ones((1, 1, 1))
    subj = meta.subject.to_numpy()
    tr, va, te = split_indices(y, 0.1, 0.15, 3)
    (t,) = L.split_targets(X, y, subj, tr, va, te, [1, 2, 3, 4],
                           _cfg(calibration_order="chronological"))
    own = np.flatnonzero(subj == 2)
    for n in (2, 5, 10):
        kept = set(t.X_pool[t.labeled[n], 0, 0].astype(int))
        assert kept == {int(i) for c in range(4) for i in own[y[own] == c][:n]}
    lab, scored = L.probe_split(y[own], 5, 0, "chronological")
    assert all((y[own][lab] == c).sum() == 5 for c in range(4))
    assert all(lab[y[own][lab] == c].max() < scored[y[own][scored] == c].min()
               for c in range(4))
