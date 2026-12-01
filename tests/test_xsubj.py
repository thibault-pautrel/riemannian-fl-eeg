"""Input batch norm, per-subject statistics, multi-subject clients, new clients of
several subjects, and the plans of the cross-subject study."""

import importlib
import json
import sys

import numpy as np
import pytest
import torch

from rfl.experiments import grid as G
from rfl.experiments import loso as L
from test_loso import N_CH, _fake_eeg

COMMON = ["--dataset", "BNCI2014_001", "--batch-size", "16", "--learning-rate", "0.05",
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
    main([*COMMON, "--subjects", *map(str, range(1, 7)), "--rounds", rounds, *extra,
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
    covs[30:] *= 50.0                              # a second subject of another scale
    args = types.SimpleNamespace(percentiles=[5, 15], trace_normalize=True,
                                 max_subjects=0, exclude_subjects=[], max_samples=None,
                                 task="t", estimator="scm", resample=None,
                                 epsilon_clamp_percentile=15, floors_dir=str(tmp_path))
    path = write_floors("D", covs, ["6"], args, groups=np.repeat([1, 2], 30))
    data = json.loads(open(path).read())["architectures"]["6"]
    assert set(data) == {"nobn", "bn", "inbn"}
    inbn = float(floors_for("D", "6", True, 15, path, input_bn=True))
    nobn = float(floors_for("D", "6", False, 15, path))
    assert inbn > 5 * nobn           # whitened matrices: spectrum near 1, not near 1/8
    path2 = write_floors("E", covs, ["6"], args)
    with pytest.raises(KeyError, match="with input batch norm"):
        floors_for("E", "6", True, 15, path2, input_bn=True)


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
                   fl_bn_per_subject=True, fl_subjects_per_client=2, batch_size=8,
                   learning_rate=0.05, device="cpu")
    c = FLClient(0, [1, 2], "BNCI2014_001", cfg, torch.device("cpu"))
    idx = np.arange(len(y))
    tr, va, te = idx[idx % 4 < 2], idx[idx % 4 == 2], idx[idx % 4 == 3]
    c.prepare_data_from_splits(X[tr], y[tr], X[va], y[va], X[te], y[te], verbose=False,
                               subject_of=(subj[tr], subj[va], subj[te]))
    c.set_model(create_spdnet(n_classes=4, n_channels=N_CH, hidden_dim=4,
                              use_batch_norm=True, input_batch_norm=True))
    order = []
    hook = c.local_model.batch_norm_in.register_forward_pre_hook(
        lambda m, a: order.append(c._current_subject))
    for x, _ in c.batches("train", train=True):
        assert {c._current_subject} <= {1, 2}
        c.local_model(x)
    hook.remove()
    assert set(order) == {1, 2} and order != sorted(order)        # interleaved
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


# --------------------------------------------------------------------- plans
@pytest.fixture
def xsubj(monkeypatch):
    """The plans of the cross-subject study, imported for one dataset."""
    import rfl.experiments.plans.mi_spdnet_bn as bn
    import rfl.experiments.plans.mi_spdnet_bn_calib as bncal
    names = ("rfl.experiments.plans.mi_xsubj_calib", "rfl.experiments.plans.mi_xsubj")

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
    for k in ("RFL_DATASET", "RFL_XSUBJ_TUNE", "RFL_XSUBJ_K", "RFL_XSUBJ_INPUT",
              "RFL_XSUBJ_HEADS"):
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
                 for tag in ("nobn", "bn", "inbn")}
        path.write_text(json.dumps({"meta": {"exclude_subjects": targets},
                                    "architectures": {a: table for a in archs}}))


def _score(j):          # best: lr 0.1, batch 16, q 5, momentum 0.3
    hp = j.hp
    return (0.5 + 0.1 * (j.lr == 0.1) + 0.05 * (j.batch_size == 16)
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


def test_cross_subject_plans_tuned_on_the_first_fold(xsubj):
    calib, main = xsubj("Cho2017")
    assert len(calib.FOLDS) == 10 and calib.TUNED == [0]
    step = calib.floors_step()
    assert step.argv[-2:] == ["--architectures", "16"] and not step.done()
    _fold_floors("Cho2017", ["16"])
    assert step.done()
    _finish("mi_xsubj_calib", "sweep1")
    _finish("mi_xsubj_calib", "sweep2")
    s1 = G.plan_jobs("mi_xsubj", "sweep1")
    arms = {j.arm for j in s1}
    assert arms == {
        "central_spdnet_bn_f0", "central_spdnet_inbn_f0",
        *(f"fed_spdnet_projavg_{h}_{a}_k{k}_f0" for h in ("shared", "fedper")
          for a in ("bn", "inbn") for k in ("1", "5", "5s")),
        *(f"fed_spdnet_local_bn_U{n}_f0" for n in (5, 10, 20))}
    for j in s1:
        ns = _parse(j)
        assert ns.target_subjects == L.folds("Cho2017")[0]
        assert ns.reeig_percentile == 5 and ns.bn_momentum == 0.3
        assert ns.input_batch_norm == ("_inbn_" in j.arm + "_")
        if j.arm.startswith("fed_spdnet_projavg"):
            assert ns.subjects_per_client == (1 if "_k1_" in j.arm else 5)
            assert ns.bn_per_subject == j.arm.endswith("5s_f0")
            assert ns.target_group_size == 5 and ns.fedbn
            assert ns.local_fc == ("_fedper_" in j.arm)
    _finish("mi_xsubj", "sweep1")
    final = G.plan_jobs("mi_xsubj", "final")
    assert len(final) == len(arms) * 10 * 10
    by_fold = {}
    for j in final:
        by_fold.setdefault(int(j.arm.rsplit("_f", 1)[1]), []).append(j)
    assert sorted(by_fold) == list(range(10))
    for k, jobs in by_fold.items():
        for j in jobs:
            ns = _parse(j)
            assert ns.target_subjects == L.folds("Cho2017")[k]
            assert ns.floors_file == L.floors_path("Cho2017", k)
            assert j.lr == 0.1
            assert (ns.target_ns == L.NS["Cho2017"]) != ("_local_" in j.arm)


def test_cross_subject_subsets_and_liu2024(xsubj):
    calib, main = xsubj("PhysionetMI", RFL_XSUBJ_K="5", RFL_XSUBJ_INPUT="inbn",
                        RFL_XSUBJ_HEADS="fedper")
    assert main.KS == [5] and main.INPUTS == ["inbn"] and main.HEADS == ["fedper"]
    calib, main = xsubj("Liu2024")
    assert [type(s).__name__ for s in calib.arch_steps()] == ["Command", "tuple", "tuple"]
    assert calib.floors_step().argv[-4:] == ["16", "12", "20", "8"]
    with pytest.raises(SystemExit, match="covers"):
        xsubj("BNCI2014_001")


def test_analysis_tables_and_paired_tests(tmp_path):
    from rfl.analysis import xsubj as A
    rng = np.random.default_rng(0)
    root = tmp_path / "final"
    subjects = list(range(1, 9))
    for arm, cfg in (("fed_spdnet_projavg_shared_bn_k5_f0",
                      {"fl_subjects_per_client": 5}),
                     ("fed_spdnet_projavg_shared_inbn_k5_f0",
                      {"fl_subjects_per_client": 5, "spdnet_input_batch_norm": True}),
                     ("fed_spdnet_projavg_shared_bn_k5s_f0",
                      {"fl_subjects_per_client": 5, "fl_bn_per_subject": True})):
        for seed in (101, 102):
            bonus = 5.0 * ("inbn" in arm)
            recs = [{"subject": s, "n": 0, "stats": st, "head": "shared",
                     "acc": (50 + bonus + rng.normal() + (st == "client")) / 100}
                    for s in subjects for st in ("pool", "client")]
            d = root / arm / "lr0.1_B16_T3000" / f"seed{seed}"
            d.mkdir(parents=True)
            (d / "fl_results.json").write_text(json.dumps({
                "config": {"seed": seed, **cfg},
                "target_metrics": {"records": recs, "groups": [subjects[:4], subjects[4:]]}}))
    rec = A.records(str(root))
    assert len(rec) == 3 * 2 * 8 * 2 and set(rec.k) == {5}
    assert set(rec.train) == {"client", "subject"} and set(rec.input) == {"bn", "inbn"}
    s = A.summary(rec)
    assert len(s) == 3 * 2 and (s["count"] == 2).all()
    t = A.paired_tests(rec)
    inp = t[(t.factor == "input") & (t.stats == "pool")].iloc[0]
    assert inp.mean_diff == pytest.approx(5.0, abs=1.0) and inp.n_subjects == 8
    assert {"input", "train", "stats"} <= set(t.factor)
    A.main([str(root), "--out", str(tmp_path / "x")])
    tex = (tmp_path / "x_tables.tex").read_text()
    assert "input BN" in tex and "pool / as trained" in tex
