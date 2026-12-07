"""Baselines of the personalisation study: scopes of the head and batch norm (client,
subject, group of a pooled run), centralised training with personal parts (--pooled),
FedRep, SAM and batch statistics at evaluation (FedBS), Ditto, and ReEig floors
computed on the training covariances of a run."""

import json

import numpy as np
import pytest
import torch

from test_cross_subject import N_CH, _fake_eeg, six_subjects  # noqa: F401 (fixture)

COMMON = ["--dataset", "BNCI2014_001", "--batch-size", "16", "--learning-rate", "0.05",
          "--device", "cpu", "--subjects", "1", "2", "3", "4", "5", "6"]
SPD = ["--model", "spdnet", "--hidden-dim", "4"]
EEG = ["--model", "eegnet", "--resample", "0", "--eegnet-norm-type", "batch"]
CE = torch.nn.CrossEntropyLoss()


def _run(tmp_path, *extra, name="run", rounds="2"):
    from rfl.experiments.run_federated_experiment import main
    out = tmp_path / name
    main([*COMMON, "--rounds", rounds, *extra, "--save-dir", str(out)])
    return json.loads((out / "fl_results.json").read_text()), out


def _client(n_subjects=2, groups=None, **cfg):
    """One client of `n_subjects` fake subjects, its model set."""
    from rfl.federated.client import FLClient
    from rfl.federated.fl_config import FLConfig
    from rfl.models.spdnet import create_spdnet
    X, y, meta = _fake_eeg(n_subjects=n_subjects)
    subj = meta.subject.to_numpy()
    base = dict(batch_size=16, learning_rate=0.05, device="cpu",
                fl_subjects_per_client=n_subjects)
    base.update(cfg)
    config = FLConfig(**base)
    c = FLClient(0, list(range(1, n_subjects + 1)), "BNCI2014_001", config,
                 torch.device("cpu"), use_fedbn=config.fl_fedbn,
                 use_local_fc=config.fl_local_fc, groups=groups)
    idx = np.arange(len(y))
    tr, va, te = idx[idx % 4 < 2], idx[idx % 4 == 2], idx[idx % 4 == 3]
    c.prepare_data_from_splits(X[tr], y[tr], X[va], y[va], X[te], y[te], verbose=False,
                               subject_of=(subj[tr], subj[va], subj[te]))
    c.set_model(create_spdnet(n_classes=4, n_channels=N_CH, hidden_dim=4, seed=0,
                              use_batch_norm=config.spdnet_use_batch_norm,
                              stiefel=config.spdnet_stiefel))
    return c


def _heads(c):
    return {d: p["classifier.weight"].detach().clone()
            for d, p in c._domain_params["head"].items()}


# ------------------------------------------------------------------------ scopes
def test_scopes_map_to_the_levels_of_the_parts():
    from rfl.federated.domains import personal_levels
    from rfl.federated.fl_config import FLConfig
    bn = dict(spdnet_use_batch_norm=True)
    assert personal_levels(FLConfig(**bn)) == {
        "head": None, "bn_params": None, "bn_stats": None}
    c = FLConfig(fl_head_scope="subject", fl_bn_scope="subject",
                 fl_subjects_per_client=3, **bn)
    assert personal_levels(c) == {"head": "subject", "bn_params": "subject",
                                  "bn_stats": "subject"}
    assert c.fl_local_fc and c.fl_fedbn
    p = FLConfig(fl_pooled=True, fl_head_scope="client", fl_bn_scope="client",
                 fl_subjects_per_client=3, **bn)
    assert personal_levels(p) == {"head": "group", "bn_params": "group",
                                  "bn_stats": "group"}
    # Pooled with the defaults: the centralised model, one head and one batch norm.
    assert personal_levels(FLConfig(fl_pooled=True, **bn)) == {
        "head": None, "bn_params": None, "bn_stats": None}
    s = FLConfig(fl_pooled=True, fl_bn_per_subject=True, fl_bn_scope="client", **bn)
    assert personal_levels(s)["bn_stats"] == "subject"
    assert FLConfig(fl_bn_scope="shared", **bn).fl_fedbn is False
    # The defaults leave the configuration of earlier runs (and its hash) unchanged.
    d = FLConfig().to_dict()
    for k in ("fl_pooled", "fl_head_scope", "fl_bn_scope", "fl_fedrep_head_epochs",
              "fl_sam_rho", "fl_bn_eval_stats", "fl_ditto_lambda",
              "spdnet_reeig_floors_from"):
        assert k not in d


def test_invalid_combinations_are_refused():
    from rfl.federated.fl_config import FLConfig
    bn = dict(spdnet_use_batch_norm=True)
    with pytest.raises(ValueError, match="clients of several subjects"):
        FLConfig(fl_head_scope="subject")
    with pytest.raises(ValueError, match="batch norm"):
        FLConfig(fl_bn_scope="subject", fl_subjects_per_client=2)
    with pytest.raises(ValueError, match="contradicts"):
        FLConfig(fl_head_scope="shared", fl_local_fc=True)
    with pytest.raises(ValueError, match="no --local-only"):
        FLConfig(fl_pooled=True, fl_local_only=True)
    with pytest.raises(ValueError, match="DP"):
        FLConfig(fl_pooled=True, dp_enabled=True)
    with pytest.raises(ValueError, match="personal head"):
        FLConfig(fl_fedrep_head_epochs=10)
    with pytest.raises(ValueError, match="record-level DP"):
        FLConfig(fl_local_fc=True, fl_fedrep_head_epochs=10, dp_enabled=True)
    with pytest.raises(ValueError, match="a batch norm"):
        FLConfig(fl_bn_eval_stats="batch")
    with pytest.raises(ValueError, match="shared head"):
        FLConfig(fl_ditto_lambda=0.1, fl_local_fc=True)
    with pytest.raises(ValueError, match="one model per client"):
        FLConfig(fl_ditto_lambda=0.1, fl_bn_per_subject=True, fl_subjects_per_client=2,
                 **bn)
    with pytest.raises(ValueError, match="fl_ditto_lambda"):
        FLConfig(fl_ditto_epochs=2)
    with pytest.raises(ValueError, match="SPDNet, spdnet_hidden_dims"):
        FLConfig(spdnet_reeig_floors_from="train")


# --------------------------------------------------------------- domain copies
def test_a_head_per_subject_trains_on_its_subject_only():
    c = _client(fl_head_scope="subject")
    # No batch norm below the client: mixed batches, each trial routed to its head.
    assert c.unit_level is None and c.route_head
    assert set(c._domain_params["head"]) == {1, 2}
    h0 = _heads(c)
    assert torch.equal(h0[1], h0[2])                 # every copy starts from the same head
    # A step on trials of subject 1 only: the head of subject 2 gets no gradient, and
    # Adam leaves it unchanged.
    from rfl.training.optim import make_optimizer
    opt = make_optimizer(c.trainable_parameters(), c.config, 0.1)
    ds = c.train_loader.dataset
    one = np.flatnonzero(c._split_subjects["train"] == 1)[:8]
    x = torch.stack([ds[i][0] for i in one]); y = torch.stack([ds[i][1] for i in one])
    opt.zero_grad()
    c._step_loss([(None, x, y, c._ids(np.ones(len(one), dtype=int)))], CE, True)
    assert c._domain_params["head"][2]["classifier.weight"].grad is None
    opt.step()
    h1 = _heads(c)
    assert not torch.equal(h1[1], h0[1]) and torch.equal(h1[2], h0[2])
    # The training steps are the batches of the client, both subjects mixed.
    steps = list(c.train_steps())
    assert all(len(st) == 1 for st in steps)
    assert any(len(np.unique(st[0][3].numpy())) == 2 for st in steps)
    assert sum(len(st[0][2]) for st in steps) == len(ds)
    # A round: both heads move, apart; the upload carries no head.
    state, _ = c.train_local(1, CE, 0.05)
    h2 = _heads(c)
    assert not torch.equal(h2[1], h2[2])
    assert not any(k.startswith("classifier") for k in state)
    # The saved state rebuilds every head, in place.
    saved = c.local_state_dict()
    assert {"@subject/1/classifier.weight", "@subject/2/classifier.weight"} <= set(saved)
    obj = c._domain_params["head"][2]["classifier.weight"]
    with torch.no_grad():
        obj.zero_()
    c.load_local_state(saved)
    assert c._domain_params["head"][2]["classifier.weight"] is obj
    assert torch.equal(obj, h2[2])


def test_a_head_per_subject_with_a_batch_norm_per_subject_swaps_both():
    c = _client(fl_head_scope="subject", fl_bn_scope="subject", spdnet_use_batch_norm=True)
    assert c.unit_level == "subject" and not c.route_head
    steps = list(c.train_steps())
    assert all(len({u for u, *_ in st}) == len(st) for st in steps)
    c.train_local(1, CE, 0.05)
    h = _heads(c)
    assert not torch.equal(h[1], h[2])


def test_evaluation_routes_each_trial_to_the_head_of_its_subject():
    c = _client(fl_head_scope="subject")
    with torch.no_grad():               # subject 1 predicts 0, subject 2 predicts 3
        for sub, cls in ((1, 0), (2, 3)):
            p = c._domain_params["head"][sub]
            p["classifier.weight"].zero_()
            p["classifier.bias"].zero_()
            p["classifier.bias"][cls] = 9.0
    ev = c.evaluate_local_model(CE, splits=("test",))["test"]
    pred = np.asarray(ev["predictions"])
    assert (pred[c.test_subjects == 1] == 0).all()
    assert (pred[c.test_subjects == 2] == 3).all()


def test_a_batch_norm_per_subject_keeps_its_bias_and_statistics():
    c = _client(fl_bn_scope="subject", spdnet_use_batch_norm=True)
    assert set(c._domain_params["bn_params"]) == {1, 2} and set(c._domain_buffers) == {1, 2}
    c.train_local(2, CE, 0.05)
    b = {d: p["batch_norm.parametrizations.Covbias.original"]
         for d, p in c._domain_params["bn_params"].items()}
    assert not torch.allclose(b[1], b[2])
    m = {d: v["batch_norm.running_mean"] for d, v in c._domain_buffers.items()}
    assert not torch.allclose(m[1], m[2])
    # Snapshot and restore: the whole client, copies of every subject included.
    snap = c.snapshot()
    c.train_local(1, CE, 0.05)
    c.restore(snap)
    assert torch.equal(c._domain_params["bn_params"][1][
        "batch_norm.parametrizations.Covbias.original"], b[1])
    assert torch.equal(c._domain_buffers[2]["batch_norm.running_mean"], m[2])


def test_groups_of_a_pooled_client_share_their_copy():
    groups = {1: 0, 2: 0, 3: 1, 4: 1}
    # A head per group, one batch norm: mixed batches of the four subjects.
    c = _client(4, groups=groups, fl_pooled=True, fl_head_scope="client",
                fl_subjects_per_client=2)
    assert c.unit_level is None and c.route_head
    assert set(c._domain_params["head"]) == {0, 1}
    c.train_local(1, CE, 0.05)
    assert not torch.equal(*_heads(c).values())
    # A head per subject, a batch norm per group: sub-batches of one group, each trial
    # through the head of its subject.
    c2 = _client(4, groups=groups, fl_pooled=True, fl_head_scope="subject",
                 fl_bn_scope="client", fl_subjects_per_client=2, spdnet_use_batch_norm=True)
    assert c2.unit_level == "group" and c2.route_head
    assert set(c2._domain_params["head"]) == {1, 2, 3, 4}
    assert set(c2._domain_buffers) == {0, 1}
    steps = list(c2.train_steps())
    assert all(len({u for u, *_ in st}) == len(st) for st in steps)
    c2.train_local(1, CE, 0.05)
    assert not torch.allclose(c2._domain_buffers[0]["batch_norm.running_mean"],
                              c2._domain_buffers[1]["batch_norm.running_mean"])
    ev = c2.evaluate_local_model(CE, splits=("test",))["test"]
    assert ev["n_samples"] == len(c2.test_subjects)
    # A head per group, a batch norm per subject: sub-batches of one subject, the
    # head of its group swapped in.
    c3 = _client(4, groups=groups, fl_pooled=True, fl_head_scope="client",
                 fl_bn_scope="subject", fl_subjects_per_client=2, spdnet_use_batch_norm=True)
    assert c3.unit_level == "subject" and not c3.route_head
    c3.use_unit(3)
    assert c3.local_model.classifier.weight is c3._domain_params["head"][1][
        "classifier.weight"]


# ------------------------------------------------------------------------ pooled
def test_pooled_run_is_one_client_with_a_head_per_group(six_subjects, tmp_path):  # noqa: F811
    r, out = _run(tmp_path, *SPD, "--pooled", "--subjects-per-client", "3",
                  "--head-scope", "client")
    assert r["fl_info"]["client_subjects"] == [[1, 2, 3, 4, 5, 6]]
    assert r["personalisation"] == "central_hclient"
    states = torch.load(out / "client_states.pt")["local_states"][0]
    heads = [states[f"@group/{g}/classifier.weight"] for g in (0, 1)]
    assert not torch.equal(heads[0], heads[1])
    assert set(r["final_metrics"]["per_subject_test_acc"]) == {str(s) for s in range(1, 7)}
    from rfl.analysis.results import _federated_row
    row = _federated_row(r)
    assert row["scope"] == "central_hclient" and row["clients"] == "pooled"


def test_pooled_training_is_centralised_training():
    """One client, an optimiser kept across rounds, and an aggregation that returns the
    client's model exactly."""
    from rfl.federated.server import FLServer
    c = _client(fl_pooled=True, fl_head_scope="subject")
    server = FLServer(c.local_model, c.config, torch.device("cpu"))
    server.run_round(1, [c], CE, verbose=False)
    opt = c._optimizer
    steps = float(opt.state[c.trainable_parameters()[0]]["step"])
    server.run_round(2, [c], CE, verbose=False)
    assert c._optimizer is opt
    assert opt.state[c.trainable_parameters()[0]]["step"] > steps
    up = c.upload_state()
    for k, v in server.global_state_dict.items():
        if k in up:
            assert torch.equal(v, up[k]), k


def test_pooled_selected_round_restores_every_copy(six_subjects, tmp_path):  # noqa: F811
    r, out = _run(tmp_path, *SPD, "--use-batch-norm", "--pooled",
                  "--subjects-per-client", "2", "--head-scope", "subject",
                  "--bn-scope", "client", "--report", "selected", rounds="3")
    states = torch.load(out / "client_states.pt")["local_states"][0]
    assert {k.split("/")[0] for k in states if k.startswith("@")} == {"@subject", "@group"}
    assert r["final_metrics"]["global_test_acc"] == pytest.approx(
        r["round_history"]["global_test_acc"][r["selection"]["round"] - 1])


def test_local_clients_of_several_subjects_select_their_own_state(six_subjects, tmp_path):  # noqa: F811
    r, _ = _run(tmp_path, *SPD, "--use-batch-norm", "--subjects-per-client", "3",
                "--bn-per-subject", "--local-only", "--report", "selected", rounds="3")
    assert r["personalisation"] == "local"


# ------------------------------------------------------------------------ FedRep
def test_fedrep_trains_the_head_then_the_trunk():
    c = _client(fl_local_fc=True, fl_fedrep_head_epochs=2, fl_subjects_per_client=2)
    init = {k: v.clone() for k, v in c.local_model.state_dict().items()}
    trunk = c.local_model.bimap.weight.detach().clone()
    head = c.local_model.classifier.weight.detach().clone()
    torch.manual_seed(0)
    c.train_local(0, CE, 0.05)                       # head epochs only
    assert torch.equal(c.local_model.bimap.weight, trunk)
    head_after = c.local_model.classifier.weight.detach().clone()
    assert not torch.equal(head_after, head)
    # Same start and randomness, plus one trunk epoch: the head ends where the head
    # epochs left it (frozen in the trunk epochs), the trunk moved.
    c2 = _client(fl_local_fc=True, fl_fedrep_head_epochs=2, fl_subjects_per_client=2)
    c2.local_model.load_state_dict(init)
    torch.manual_seed(0)
    c2.train_local(1, CE, 0.05)
    assert torch.equal(c2.local_model.classifier.weight, head_after)
    assert not torch.equal(c2.local_model.bimap.weight, trunk)
    assert all(p.requires_grad for p in c2.local_model.parameters())   # flags restored


def test_fedrep_runs_with_a_head_per_subject(six_subjects, tmp_path):  # noqa: F811
    r, _ = _run(tmp_path, *SPD, "--subjects-per-client", "2", "--head-scope", "subject",
                "--fedrep-head-epochs", "2")
    assert r["personalisation"] == "fedrep_hsubject"
    assert r["config"]["fl_local_fc"] is True


# -------------------------------------------------------------------- SAM, FedBS
def test_sam_steps_from_w_with_the_gradient_at_the_perturbed_point():
    from rfl.federated.fl_config import FLConfig
    from rfl.federated.client import FLClient
    torch.manual_seed(0)

    class Net(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.classifier = torch.nn.Linear(3, 2)

        def forward(self, x):
            return self.classifier(x)
    model = Net()
    cfg = FLConfig(optimizer="sgd", batch_size=4, fl_sam_rho=0.5, device="cpu",
                   model_type="eegnet")
    c = FLClient(0, [1], "BNCI2014_001", cfg, torch.device("cpu"))
    c.local_model = model
    x, y = torch.randn(4, 3), torch.tensor([0, 1, 0, 1])
    w0 = [p.detach().clone() for p in model.parameters()]
    # Expected: g at w0, e = rho g / ||g||, g' at w0 + e, w1 = w0 - lr g'.
    m = torch.nn.Linear(3, 2)
    with torch.no_grad():
        m.weight.copy_(w0[0]); m.bias.copy_(w0[1])
    g = torch.autograd.grad(CE(m(x), y), list(m.parameters()))
    n = torch.norm(torch.stack([gi.norm() for gi in g]))
    with torch.no_grad():
        for p, gi in zip(m.parameters(), g):
            p.add_(0.5 * gi / n)
    g2 = torch.autograd.grad(CE(m(x), y), list(m.parameters()))
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    params = list(model.parameters())
    c._step_loss([(None, x, y)], CE, True)
    c._sam_second_pass([(None, x, y)], CE, params, 0.5)
    opt.step()
    for p, p0, gi in zip(model.parameters(), w0, g2):
        assert torch.allclose(p, p0 - 0.1 * gi, atol=1e-6)


def test_batch_statistics_at_evaluation_ignore_the_running_ones():
    c = _client(1, spdnet_use_batch_norm=True, fl_bn_eval_stats="batch",
                fl_subjects_per_client=1)
    c.train_local(1, CE, 0.05)
    ev = c.evaluate_local_model(CE, splits=("test",))["test"]
    bufs = {k: v.clone() for k, v in c.local_model.named_buffers()}
    with torch.no_grad():
        c.local_model.batch_norm.running_mean.mul_(5.0)
    ev2 = c.evaluate_local_model(CE, splits=("test",))["test"]
    assert ev2["predictions"] == ev["predictions"]
    assert torch.allclose(c.local_model.batch_norm.running_mean,
                          5.0 * bufs["batch_norm.running_mean"])       # left as it was
    assert not c.local_model.batch_norm.training
    # Batches of 8 trials, a last batch of one trial joined to the one before.
    from rfl.federated.client import _fixed_batches
    ds = torch.utils.data.TensorDataset(torch.zeros(17, 1), torch.zeros(17))
    assert [len(b[1]) for b in _fixed_batches(ds, 8)] == [8, 9]
    ds = torch.utils.data.TensorDataset(torch.zeros(18, 1), torch.zeros(18))
    assert [len(b[1]) for b in _fixed_batches(ds, 8)] == [8, 8, 2]


def test_fedbs_runs_for_both_networks(six_subjects, tmp_path):  # noqa: F811
    r, _ = _run(tmp_path, *EEG, "--fedbs", name="eeg")
    assert r["personalisation"] == "shared_fedbs"
    assert r["config"]["fl_sam_rho"] == 0.1 and r["config"]["fl_bn_eval_stats"] == "batch"
    r, _ = _run(tmp_path, *SPD, "--use-batch-norm", "--fedbs", "--local-fc", name="spd")
    assert r["personalisation"] == "fedper_fedbs"
    with pytest.raises(SystemExit):
        _run(tmp_path, *EEG, "--fedbs", "--no-fedbn", name="x")


# ------------------------------------------------------------------------- Ditto
def test_ditto_personal_model_moves_towards_the_global_one():
    """SGD: v <- v - lr (grad f(v) + lambda (v - w)). With lr lambda = 1 every step puts
    v at w minus one gradient step: v stays near the global model it received."""
    from rfl.federated.client import FLClient
    from rfl.federated.fl_config import FLConfig
    from rfl.federated.server import FLServer
    from rfl.models.spdnet import create_spdnet
    X, y, meta = _fake_eeg(n_subjects=2)
    X[meta.subject.to_numpy() == 2] = X[meta.subject.to_numpy() == 2][:, ::-1]

    def gap(lam):
        cfg = FLConfig(batch_size=16, device="cpu", optimizer="sgd", learning_rate=0.05,
                       lr_schedule="none", fl_ditto_lambda=lam)
        torch.manual_seed(0)
        model = create_spdnet(n_classes=4, n_channels=N_CH, hidden_dim=4, seed=0)
        clients = []
        for s in (1, 2):
            keep = np.flatnonzero(meta.subject.to_numpy() == s)
            c = FLClient(s, [s], "BNCI2014_001", cfg, torch.device("cpu"))
            c.prepare_data_from_splits(X[keep], y[keep], X[keep[:8]], y[keep[:8]],
                                       X[keep[:8]], y[keep[:8]], verbose=False)
            c.set_model(model)
            clients.append(c)
        server = FLServer(model, cfg, torch.device("cpu"))
        torch.manual_seed(0)
        server.run_round(1, clients, CE, verbose=False)
        w = {k: v.clone() for k, v in server.global_state_dict.items()}
        server.run_round(2, clients, CE, verbose=False)
        return sum(float((p - w[n]).norm()) for c in clients
                   for n, p in c.personal_model.named_parameters())
    assert gap(20.0) < 0.3 * gap(0.0)


def test_ditto_reports_the_personal_models(six_subjects, tmp_path):  # noqa: F811
    r, out = _run(tmp_path, *SPD, "--ditto-lambda", "0.5", "--report", "selected",
                  rounds="3")
    assert r["personalisation"] == "ditto"
    states = torch.load(out / "client_states.pt")["local_states"][0]
    assert "@ditto/bimap.weight" in states and "@ditto/classifier.weight" in states


# ------------------------------------------------------------------ ReEig floors
def test_train_floors_use_the_training_covariances_only(six_subjects, tmp_path):  # noqa: F811
    from rfl.experiments.analyze_covariances import architecture_floors, train_floors
    rng = np.random.default_rng(0)
    A = rng.normal(size=(50, 6, 30))
    covs = A @ A.transpose(0, 2, 1) / 30
    subj = np.repeat([1, 2], 25)
    info = train_floors(covs, subj, "4", False, 15)
    ref = architecture_floors(covs, [4], 15, False)
    assert info["floors"] == ",".join(f"{x:g}" for x in ref["floors"])
    capped = train_floors(covs, subj, "4", False, 15, max_samples=20)
    assert capped["n_matrices"] == 20 and capped["subjects"] == 2
    # The runner: floors on its own training trials, written to the configuration.
    r, out = _run(tmp_path, "--model", "spdnet", "--hidden-dims", "4",
                  "--reeig-percentile", "15", "--reeig-floors-from", "train")
    fl = r["reeig_floors"]
    assert fl["n_matrices"] == sum(r["fl_info"]["client_train_samples"])
    assert r["config"]["spdnet_epsilons"] == fl["floors"]
    assert r["config"]["spdnet_reeig_floors_from"] == "train"
    # Centralised runner: the same rule on the same training trials.
    from rfl.experiments.run_centralized_experiment import main as central
    central([*COMMON, "--model", "spdnet", "--hidden-dims", "4", "--reeig-percentile",
             "15", "--reeig-floors-from", "train", "--epochs", "1",
             "--save-dir", str(tmp_path / "c")])
    rc = json.loads((tmp_path / "c" / "centralized_results.json").read_text())
    assert rc["reeig_floors"]["floors"] == fl["floors"]


def test_train_floors_need_a_percentile_on_the_command_line():
    from rfl.experiments.run_federated_experiment import check_command
    with pytest.raises(SystemExit):
        check_command(["--dataset", "BNCI2014_001", "--reeig-floors-from", "train",
                       "--save-dir", "x"])


# --------------------------------------------------------------------------- MDM
def test_mdm_is_a_local_baseline(six_subjects, tmp_path):  # noqa: F811
    from rfl.experiments.run_tslr import main
    r = main(["--dataset", "BNCI2014_001", "--subjects", "1", "2", "3", "4", "5", "6",
              "--classifier", "mdm", "--save-dir", str(tmp_path / "mdm")])
    assert r["config"]["model_type"] == "mdm"
    assert len(r["final_metrics"]["per_client_test_acc"]) == 6
    assert r["final_metrics"]["global_test_acc"] > 0.5         # classes set the power
    from rfl.analysis.results import _federated_row
    assert _federated_row(r)["scope"] == "local"
    with pytest.raises(SystemExit):
        main(["--dataset", "BNCI2014_001", "--classifier", "mdm", "--mode", "pooled",
              "--save-dir", str(tmp_path / "x")])


# ------------------------------------------------------------------------- plans
@pytest.mark.parametrize("k", ["1", "2"])
def test_personalisation_plans_build_valid_commands(k, monkeypatch, tmp_path):
    import importlib
    import sys

    import rfl.experiments.plans.mi_eegnet_bn as ebn
    import rfl.experiments.plans.mi_spdnet_bn as bn
    import rfl.experiments.plans.mi_spdnet_bn_calib as bncal
    from rfl.experiments import run_centralized_experiment as rc
    from rfl.experiments import run_federated_experiment as rf
    monkeypatch.setenv("RFL_RESULTS", str(tmp_path))
    monkeypatch.setenv("RFL_DATASET", "BNCI2014_001")
    monkeypatch.setenv("RFL_PERS_K", k)
    for mod in (bncal, bn, ebn):
        importlib.reload(mod)
    monkeypatch.setattr(bn, "calibrated", lambda: (
        "--hidden-dims", "16", "--use-batch-norm", "--reeig-percentile", "15",
        "--bn-momentum", "0.1"))
    monkeypatch.setattr(ebn, "calibrated", lambda: (
        "--eegnet-norm-type", "batch", "--bn-momentum", "0.1"))
    import rfl.experiments.analyze_covariances as ac
    monkeypatch.setattr(ac, "floors_for", lambda *a, **k: "0.01")   # the study's file
    for name in ("mi_pers", "mi_pers_eegnet", "mi_pers_classical"):
        sys.modules.pop(f"rfl.experiments.plans.{name}", None)
    spd = importlib.import_module("rfl.experiments.plans.mi_pers")
    eeg = importlib.import_module("rfl.experiments.plans.mi_pers_eegnet")
    classical = importlib.import_module("rfl.experiments.plans.mi_pers_classical")
    assert len(spd.PIPELINE) == (3 if k == "1" else 2)
    for plan in (spd, eeg):
        jobs = plan.STAGES["sweep1"]()
        arms = {j.arm for j in jobs}
        assert any(a.endswith("_ditto") for a in arms)
        assert any(a.endswith("_pooled_hsubj_bnsubj") for a in arms)
        assert (any(a.endswith("_pooled_hclient_bnclient") for a in arms)) == (k == "2")
        # The batch-norm study's arms are not run again with one subject per client,
        # and the floors are those of the study's file.
        assert not any(a.startswith("central") for a in arms)
        assert any(a.endswith("_bn") for a in arms) == (k == "2")
        assert not any("--reeig-floors-from" in j.runner_args() for j in jobs)
        for arm in arms:
            j = next(j for j in jobs if j.arm == arm)
            argv = j.runner_args() + ["--save-dir", str(tmp_path / "x")]
            (rf if j.entry == "fed" else rc).check_command(argv)
        ditto = [j for j in jobs if j.arm.endswith("_ditto")]
        assert {j.hp.get("--ditto-lambda") for j in ditto} == {0.1}
    for j in classical.STAGES["final"]():
        from rfl.experiments.run_tslr import check_command
        check_command(j.runner_args() + ["--save-dir", str(tmp_path / "t")])
    monkeypatch.delenv("RFL_DATASET")
    monkeypatch.delenv("RFL_PERS_K")
    for mod in (bncal, bn, ebn):
        importlib.reload(mod)
    for name in ("mi_pers", "mi_pers_eegnet", "mi_pers_classical"):
        sys.modules.pop(f"rfl.experiments.plans.{name}", None)


# --------------------------------------------------- fixes of the review (Dec 2026)
def test_ditto_prox_compares_the_weights_under_trivialization():
    """The received model and the personal one have different charts: the proximal
    term must use W, not the chart coordinates."""
    from rfl.federated.client import _effective_tensors
    from rfl.models.spdnet import create_spdnet
    torch.manual_seed(0)
    g = create_spdnet(n_classes=4, n_channels=N_CH, hidden_dim=4, seed=0,
                      stiefel="trivialization")
    v = create_spdnet(n_classes=4, n_channels=N_CH, hidden_dim=4, seed=1,
                      stiefel="trivialization")
    v.load_state_dict(g.state_dict())                      # same W, other chart
    eg, ev = _effective_tensors(g), _effective_tensors(v)
    assert "bimap.weight" in eg
    assert torch.allclose(eg["bimap.weight"][0], ev["bimap.weight"][0], atol=1e-5)
    other = create_spdnet(n_classes=4, n_channels=N_CH, hidden_dim=4, seed=2,
                          stiefel="trivialization")
    d = _effective_tensors(other)["bimap.weight"][0] - eg["bimap.weight"][0]
    assert float(d.norm()) > 0.1
    # The client's prox: lambda / 2 ||W_v - W_g||^2 over the weights.
    c = _client(1, fl_ditto_lambda=2.0, fl_subjects_per_client=1,
                spdnet_stiefel="trivialization")
    assert "bimap.parametrizations.weight.original" in dict(
        c.personal_model.named_parameters())                 # parametrized BiMaps
    c.personal_model.load_state_dict(other.state_dict())
    c.local_model.load_state_dict(g.state_dict())
    seen = {}

    def spy(parts, criterion, trainable, model=None, keep=True, extra=None):
        seen["prox"] = float(extra(model))
        raise StopIteration
    c._step_loss = spy
    with pytest.raises(StopIteration):
        c._train_personal(CE, 0.0)
    w = {n: t for n, (t, _) in _effective_tensors(g).items()}
    want = sum(float(((t - w[n]) ** 2).sum())
               for n, (t, _) in _effective_tensors(other).items()
               if n in w and not n.startswith("batch_norm"))
    assert seen["prox"] == pytest.approx(want, rel=1e-5) and want > 0.1


def test_batch_statistics_use_shuffled_batches_in_dataset_order():
    c = _client(1, spdnet_use_batch_norm=True, fl_bn_eval_stats="batch",
                fl_subjects_per_client=1)
    ev = c.evaluate_local_model(CE, splits=("test",))["test"]
    ds = c.test_loader.dataset
    labels = [int(ds[i][1]) for i in range(len(ds))]
    assert ev["labels"] == labels                    # back in the order of the split
    order = np.concatenate(c._eval_order)
    assert sorted(order.tolist()) == list(range(len(ds)))
    assert order.tolist() != list(range(len(ds)))   # shuffled batches
    first = [labels[i] for i in order[:8]]
    assert len(set(first)) > 1


def test_routing_hook_ignores_copies_and_clears_after_errors():
    import copy
    c = _client(fl_head_scope="subject")
    clone = copy.deepcopy(c.local_model)
    with torch.no_grad():
        clone.classifier.weight.zero_(); clone.classifier.bias.zero_()
    ds = c.train_loader.dataset
    x = torch.stack([ds[i][0] for i in range(3)])
    c._route = c._ids(c._split_subjects["train"][:3])
    out = clone(x)
    assert torch.allclose(out, torch.zeros_like(out))        # its own (zero) head
    c._route = None

    def boom(*a, **k):
        raise RuntimeError("boom")
    c._step_parts = boom
    with pytest.raises(RuntimeError):
        c._step_loss([(None, x, torch.zeros(3, dtype=torch.long), c._ids([1, 1, 2]))],
                     CE, True)
    assert c._route is None


def test_batch_statistics_and_sam_leave_the_step_counters():
    c = _client(1, spdnet_use_batch_norm=True, fl_bn_eval_stats="batch", fl_sam_rho=0.1,
                fl_subjects_per_client=1)
    bn = c.local_model.batch_norm
    c.train_local(1, CE, 0.05)
    n = bn.training_step
    assert n == len(list(c.train_steps()))             # one per step, SAM included
    c.evaluate_local_model(CE, splits=("val", "test"))
    assert bn.training_step == n


@pytest.mark.parametrize("stiefel", ["projection", "trivialization"])
def test_pooled_run_gives_the_centralised_histories(six_subjects, tmp_path, stiefel):  # noqa: F811
    from rfl.experiments.run_centralized_experiment import main as central
    common = [*SPD, "--stiefel", stiefel, "--optimizer", "adam"]
    r, _ = _run(tmp_path, *common, "--pooled", rounds="3", name="p")
    central([*COMMON, *common, "--epochs", "3", "--save-dir", str(tmp_path / "c")])
    rc = json.loads((tmp_path / "c" / "centralized_results.json").read_text())
    h, hc = r["round_history"], rc["training"]
    np.testing.assert_allclose(h["avg_train_loss"], hc["train_loss_history"], rtol=1e-5)
    np.testing.assert_allclose(h["global_val_loss"], hc["val_loss_history"], rtol=1e-5)
    np.testing.assert_allclose(h["global_test_loss"], hc["test_loss_history"], rtol=1e-5)


def test_subject_metrics_compare_pooled_and_federated_runs(six_subjects, tmp_path):  # noqa: F811
    from rfl.analysis.results import _federated_row
    red = ["--train-trials-per-class", "3", "--reduced-subjects", "2"]
    rp, _ = _run(tmp_path, *SPD, "--pooled", "--head-scope", "subject", *red, name="p")
    rf, _ = _run(tmp_path, *SPD, "--subjects-per-client", "2", "--head-scope", "subject",
                 *red, name="f")
    for r in (rp, rf):
        row = _federated_row(r)
        accs = {int(k): v for k, v in r["final_metrics"]["per_subject_test_acc"].items()}
        assert set(accs) == set(range(1, 7))
        assert row["subject_mean_acc"] == pytest.approx(np.mean(list(accs.values())))
        reduced = r["fl_info"]["reduced_subjects"]
        assert len(reduced) == 2
        assert row["reduced_test_acc"] == pytest.approx(np.mean([accs[s] for s in reduced]))
    assert rp["fl_info"]["reduced_subjects"] == rf["fl_info"]["reduced_subjects"]


def test_capacity_matched_pairs_share_their_arch_label():
    from rfl.analysis.results import arch_name
    base = {"model_type": "spdnet", "spdnet_hidden_dim": 4, "spdnet_use_batch_norm": True}
    fedper = {**base, "fl_local_fc": True}
    pooled = {**base, "fl_pooled": True, "fl_head_scope": "subject",
              "fl_bn_scope": "subject"}
    assert arch_name(fedper) == arch_name(pooled)
    assert arch_name({**base, "fl_pooled": True}) == arch_name({**base, "fl_fedbn": False})
    k3 = {"fl_subjects_per_client": 3}
    assert arch_name({**base, **k3, "fl_bn_scope": "subject"}) == arch_name(
        {**base, **k3, "fl_pooled": True, "fl_bn_scope": "subject"})


def test_local_clients_can_keep_a_head_per_subject(six_subjects, tmp_path):  # noqa: F811
    r, out = _run(tmp_path, *SPD, "--subjects-per-client", "2", "--head-scope",
                  "subject", "--local-only", "--report", "selected", rounds="3")
    assert r["personalisation"] == "local_hsubject"
    states = torch.load(out / "client_states.pt")["local_states"][0]
    assert "@subject/1/classifier.weight" in states


def test_fedbs_options_are_checked_before_the_inert_rules():
    from rfl.experiments.run_federated_experiment import check_command
    base = ["--dataset", "BNCI2014_001", *EEG, "--save-dir", "x", "--fedbs"]
    check_command(base + ["--bn-eval-batch-size", "16"])
    for bad in (["--sam-rho", "0"], ["--bn-eval-stats", "running"], ["--no-fedbn"],
                ["--bn-scope", "shared"]):
        with pytest.raises(SystemExit):
            check_command(base + bad)


def test_datasize_pooled_plans_build_valid_commands(monkeypatch, tmp_path):
    """The centralised arms of the data quantity: two per scenario and network, one
    client of every subject, named so that the analysis reads norm and scenario."""
    import importlib
    import sys

    import rfl.experiments.plans.mi_spdnet_bn as bn
    from rfl.analysis.datasize import parse_arm
    from rfl.experiments import run_federated_experiment as rf
    monkeypatch.setenv("RFL_RESULTS", str(tmp_path))
    monkeypatch.setattr(bn, "calibrated", lambda: (
        "--hidden-dims", "16", "--use-batch-norm", "--reeig-percentile", "15",
        "--bn-momentum", "0.1"))
    import rfl.experiments.analyze_covariances as ac
    monkeypatch.setattr(ac, "floors_for", lambda *a, **k: "0.01")
    for name in ("mi_datasize_pooled", "mi_datasize_pooled_eegnet"):
        sys.modules.pop(f"rfl.experiments.plans.{name}", None)
    spd = importlib.import_module("rfl.experiments.plans.mi_datasize_pooled")
    eeg = importlib.import_module("rfl.experiments.plans.mi_datasize_pooled_eegnet")
    assert len(spd.PIPELINE) == 2
    for plan, model in ((spd, "spdnet"), (eeg, "eegnet")):
        jobs = plan.STAGES["sweep1"]()
        arms = {j.arm for j in jobs}
        assert len(arms) == 2 * len(spd.SCENARIOS)
        for arm in arms:
            p = parse_arm(arm)
            assert p["norm"] == "bn" and p["scenario"] in {s[0] for s in spd.SCENARIOS}
            j = next(j for j in jobs if j.arm == arm)
            args = j.runner_args()
            assert "--pooled" in args and "--bn-recalibrate" in args
            assert ("--head-scope" in args) == ("_hsubj_" in arm)
            assert not any(a.startswith("--head-refit") for a in args)
            rf.check_command(args + ["--save-dir", str(tmp_path / "x")])
