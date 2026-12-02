"""Client-level DP: accounting, schedule, the private aggregation and a full run."""

import json
import math

import numpy as np
import pytest
import torch

from rfl.federated.aggregation import AggregationRule, get_rule
from rfl.federated.privacy import client_level as CL
from rfl.federated.privacy.accountant import gaussian_profile
from rfl.geometry.stiefel import polar_projection, tangent_projection


def _stiefel(n, p, g):
    return polar_projection(torch.randn(n, p, generator=g, dtype=torch.float64))


def test_sigma_meets_the_target_exactly_and_grows_with_the_rounds():
    for eps, delta, n in ((1.0, 1e-5, 1), (10.0, 1e-5, 300), (4.0, 1e-3, 50)):
        sigma, _, mu = CL.calibrate_sigma(eps, delta, n)
        assert sigma == pytest.approx(2 * math.sqrt(n) / mu)
        assert gaussian_profile(eps, mu) == pytest.approx(delta, rel=1e-6)
        assert CL.epsilon_of_mu(CL.round_mu(sigma) * math.sqrt(n), delta) == \
            pytest.approx(eps, rel=1e-6)
    s1, _, _ = CL.calibrate_sigma(10.0, 1e-5, 100)
    s4, _, _ = CL.calibrate_sigma(10.0, 1e-5, 400)
    assert s4 == pytest.approx(2 * s1)                     # sqrt(N) composition


def test_participation_counts_follow_the_server_schedule():
    from rfl.federated.fl_config import FLConfig
    from rfl.federated.server import FLServer
    from rfl.models.spdnet import create_spdnet
    cfg = FLConfig(fl_client_fraction=0.3, seed=7, device="cpu")
    server = FLServer(create_spdnet(n_classes=2, n_channels=4, hidden_dim=2), cfg,
                      torch.device("cpu"))
    clients = list(range(10))
    counts = np.zeros(10, dtype=int)
    for t in range(40):
        for c in server._select_participants(clients, t, verbose=False):
            counts[c] += 1
    assert np.array_equal(counts, CL.participation_counts(10, 0.3, 40, 7))
    assert np.array_equal(CL.participation_counts(10, 1.0, 40, 7), np.full(10, 40))


def _clients(rule_name, k=3, spread=0.05, seed=0):
    g = torch.Generator().manual_seed(seed)
    W = _stiefel(8, 3, g)
    head = torch.randn(2, 6, generator=g, dtype=torch.float64)
    stiefel, states = [], []
    for _ in range(k):
        Wi = polar_projection(W + spread * torch.randn(8, 3, generator=g, dtype=torch.float64))
        hi = head + spread * torch.randn(2, 6, generator=g, dtype=torch.float64)
        stiefel.append({"bimap.weight": Wi})
        states.append({"bimap.weight": Wi, "classifier.weight": hi,
                       "batch_norm.running_mean": torch.eye(3, dtype=torch.float64)})
    glob = {"bimap.weight": W, "classifier.weight": head,
            "batch_norm.running_mean": torch.eye(3, dtype=torch.float64)}
    return get_rule(rule_name), glob, states, stiefel


@pytest.mark.parametrize("name", ["projavg", "rlavg", "retavg", "pseavg"])
def test_without_clipping_and_noise_each_rule_is_recovered(name):
    rule, glob, states, stiefel = _clients(name)
    agg, diag, _ = CL.private_aggregate(rule, glob, states, stiefel, C=1e6, noise_std=0.0,
                                     generator=torch.Generator().manual_seed(0))
    assert set(agg) == {"bimap.weight", "classifier.weight"}      # FedBN key left out
    W_t = glob["bimap.weight"]
    lifts = [rule.lift(W_t, s["bimap.weight"]) for s in stiefel]
    want = rule.back(W_t, sum(lifts) / len(lifts))
    assert torch.allclose(agg["bimap.weight"], want, atol=1e-10)
    if name == "projavg":
        mean = sum(s["bimap.weight"] for s in stiefel) / len(stiefel)
        assert torch.allclose(agg["bimap.weight"], polar_projection(mean), atol=1e-10)
    mean_head = sum(s["classifier.weight"] for s in states) / len(states)
    assert torch.allclose(agg["classifier.weight"], mean_head, atol=1e-12)
    assert diag["dp_clip_frac"] == 0.0 and diag["dp_lift_failed"] == 0.0


def _capture(rule, tangent):
    """The rule with back(W, V) = V, to read the noised mean update itself."""
    return AggregationRule(rule.aggregate, lift=rule.lift, back=lambda W, V: V,
                           tangent=tangent)


def test_clipping_bounds_every_update_and_the_noise_is_tangent():
    rule, glob, states, stiefel = _clients("rlavg", k=1, spread=0.5)
    agg, diag, _ = CL.private_aggregate(_capture(rule, True), glob, states, stiefel, C=0.1,
                                     noise_std=0.0,
                                     generator=torch.Generator().manual_seed(0))
    norm = math.sqrt(float((agg["bimap.weight"] ** 2).sum())
                     + float(((agg["classifier.weight"] - glob["classifier.weight"]) ** 2).sum()))
    assert norm == pytest.approx(0.1) and diag["dp_clip_frac"] == 1.0
    W = glob["bimap.weight"]
    same = [{"bimap.weight": W.clone()}]
    agg, _, _ = CL.private_aggregate(_capture(rule, True), glob,
                                  [{**states[0], "bimap.weight": W.clone()}], same, C=1.0,
                                  noise_std=1.0, generator=torch.Generator().manual_seed(1))
    V = agg["bimap.weight"]
    assert float(V.norm()) > 1.0
    assert torch.allclose(W.T @ V + V.T @ W, torch.zeros(3, 3, dtype=V.dtype), atol=1e-8)
    assert torch.allclose(tangent_projection(W, V), V, atol=1e-10)
    agg, _, _ = CL.private_aggregate(_capture(get_rule("projavg"), False), glob,
                                  [{**states[0], "bimap.weight": W.clone()}], same, C=1.0,
                                  noise_std=1.0, generator=torch.Generator().manual_seed(1))
    V = agg["bimap.weight"]                                       # ambient for projavg
    assert float((W.T @ V + V.T @ W).norm()) > 0.1


def test_the_noise_of_the_mean_has_the_announced_scale():
    from rfl.federated.fl_config import FLConfig
    cfg = FLConfig(dp_enabled=True, dp_level="client", split_mode="subject", dp_clip_C=0.5)
    cfg.dp_sigma = 3.0
    assert CL.noise_std(cfg, 9) == pytest.approx(1.5)
    cfg.dp_secure_aggregation = True
    assert CL.noise_std(cfg, 9) == pytest.approx(0.5)            # sigma C / sqrt(k)
    rule, glob, states, stiefel = _clients("projavg", k=4, spread=0.0)
    head = []
    for s in range(200):
        agg, _, _ = CL.private_aggregate(rule, glob, states, stiefel, C=1.0, noise_std=2.0,
                                      generator=torch.Generator().manual_seed(s))
        head.append((agg["classifier.weight"] - glob["classifier.weight"]).flatten())
    std = float(torch.cat(head).std())
    assert std == pytest.approx(2.0 / math.sqrt(4), rel=0.08)   # mean of 4 noises


def test_an_undefined_inverse_map_sends_the_zero_update():
    rule, glob, states, stiefel = _clients("retavg", k=2, spread=0.0)
    W = glob["bimap.weight"]
    far = -W                                   # outside the domain of R_W^{-1}
    stiefel[1] = {"bimap.weight": far}
    states[1] = {**states[1], "bimap.weight": far}
    agg, diag, _ = CL.private_aggregate(rule, glob, states, stiefel, C=1.0, noise_std=0.0,
                                     generator=torch.Generator().manual_seed(0))
    assert diag["dp_lift_failed"] == 0.5
    assert torch.allclose(agg["bimap.weight"], W, atol=1e-10)    # both updates are zero


def test_client_level_options_are_checked():
    from rfl.federated.fl_config import FLConfig
    from rfl.experiments.run_federated_experiment import check_command
    ok = FLConfig(dp_enabled=True, dp_level="client", split_mode="subject", spdnet_use_batch_norm=True,
                  spdnet_stiefel="trivialization", fl_local_fc=True)
    assert ok.dp_level == "client"
    assert "dp_level" not in FLConfig().to_dict()                 # old hashes kept
    for kw, msg in ((dict(fl_fedbn=False, spdnet_use_batch_norm=True), "shared batch"),
                    (dict(fl_weight_by_samples=True), "uniform weights"),
                    (dict(fl_local_only=True), "sends none"),
                    (dict(dp_accounting="prirfed"), "record-level")):
        with pytest.raises(ValueError, match=msg):
            FLConfig(dp_enabled=True, dp_level="client", split_mode="subject", **kw)
    with pytest.raises(ValueError, match="dp_level='client'"):
        FLConfig(dp_enabled=True, dp_secure_aggregation=True)
    with pytest.raises(SystemExit):
        check_command(["--dataset", "BNCI2014_001", "--secure-aggregation",
                       "--save-dir", "x"])
    with pytest.raises(SystemExit):
        check_command(["--dataset", "BNCI2014_001", "--dp-enabled", "--dp-level", "client",
                       "--dp-accountant-h", "0.1", "--save-dir", "x"])


def test_federated_run_with_client_level_dp(tmp_path):
    from rfl.data.synthetic import generate_synthetic_spd, save_dataset
    from rfl.experiments.run_federated_experiment import main
    path = tmp_path / "syn.npz"
    save_dataset(generate_synthetic_spd(n_clients=6, samples_per_client=40, n_channels=6,
                                        n_classes=2, seed=0), str(path))
    out = tmp_path / "run"
    main(["--synthetic-clients", str(path), "--model", "spdnet", "--hidden-dim", "4",
          "--use-batch-norm", "--local-fc", "--rounds", "4", "--client-fraction", "0.5",
          "--batch-size", "8", "--learning-rate", "0.05", "--device", "cpu",
          "--dp-enabled", "--dp-level", "client", "--dp-target-eps", "8",
          "--dp-clip-C", "0.5", "--save-dir", str(out)])
    r = json.loads((out / "fl_results.json").read_text())
    b = r["dp_budget"]
    assert b["level"] == "client" and b["realized_eps"] == pytest.approx(8.0, rel=1e-6)
    counts = CL.participation_counts(6, 0.5, 4, r["config"]["seed"])
    assert b["rounds_per_client_max"] == counts.max()
    assert b["sigma"] == pytest.approx(CL.calibrate_sigma(8.0, 1e-5, counts.max())[0])
    assert b["eps_any_schedule"] >= b["realized_eps"]
    h = r["round_history"]
    assert len(h["dp_clip_frac"]) == 4 and all(0 <= x <= 1 for x in h["dp_clip_frac"])
    assert r["config"]["dp_level"] == "client"


def test_a_non_finite_update_is_zero_and_float32_lifts_are_tangent():
    rule, glob, states, stiefel = _clients("rlavg", k=2, spread=0.1)
    bad = stiefel[1]["bimap.weight"].clone()
    bad[0, 0] = float("nan")
    stiefel[1] = {"bimap.weight": bad}
    states[1] = {**states[1], "bimap.weight": bad}
    agg, diag, _ = CL.private_aggregate(rule, glob, states, stiefel, C=1e6, noise_std=0.0,
                                     generator=torch.Generator().manual_seed(0))
    assert diag["dp_lift_failed"] == 0.5 and torch.isfinite(agg["bimap.weight"]).all()
    # float32 clients: the lift is tangent to machine precision of float64.
    rule, glob, states, stiefel = _clients("rlavg", k=1, spread=0.3)
    f32 = [{k: v.float() for k, v in s.items()} for s in states]
    st32 = [{k: v.float() for k, v in s.items()} for s in stiefel]
    g32 = {k: v.float() for k, v in glob.items()}
    agg, _, _ = CL.private_aggregate(_capture(rule, True), g32, f32, st32, C=1e6,
                                  noise_std=0.0, generator=torch.Generator().manual_seed(0))
    W = polar_projection(g32["bimap.weight"].double())
    V = agg["bimap.weight"].double()
    assert float((W.T @ V + V.T @ W).norm() / V.norm()) < 1e-6


def test_client_level_refuses_targets_with_batch_norm_and_needs_noise():
    from rfl.federated.fl_config import FLConfig
    from rfl.federated.server import FLServer
    from rfl.models.spdnet import create_spdnet
    with pytest.raises(ValueError, match="not private"):
        FLConfig(dp_enabled=True, dp_level="client", split_mode="subject", spdnet_use_batch_norm=True,
                 subjects=[1, 2, 3], target_subjects=[3], dataset="BNCI2014_001")
    # A re-centring batch norm: a new subject needs only its own statistics.
    FLConfig(dp_enabled=True, dp_level="client", split_mode="subject", spdnet_use_batch_norm=True,
             spdnet_bn_recentre=True, subjects=[1, 2, 3], target_subjects=[3],
             dataset="BNCI2014_001")
    cfg = FLConfig(dp_enabled=True, dp_level="client", split_mode="subject", device="cpu")
    with pytest.raises(ValueError, match="without noise"):
        FLServer(create_spdnet(n_classes=2, n_channels=4, hidden_dim=2), cfg,
                 torch.device("cpu"))


def test_adaptive_clipping_accounting_and_update():
    from types import SimpleNamespace
    sigma, sigma_bit, mu = CL.calibrate_sigma(5.0, 1e-5, 200, bit_share=0.1)
    mu_r = CL.round_mu(sigma, sigma_bit)
    assert mu_r * math.sqrt(200) == pytest.approx(mu)
    assert 1 / sigma_bit ** 2 == pytest.approx(0.1 * mu_r ** 2)
    plain, _, _ = CL.calibrate_sigma(5.0, 1e-5, 200)
    assert sigma == pytest.approx(plain / math.sqrt(0.9))     # the update pays the bit
    # Without bit noise, C moves to the target quantile of fixed update norms.
    cfg = SimpleNamespace(dp_sigma_bit=1e-12, dp_secure_aggregation=True,
                          dp_clip_lr=0.2, dp_clip_quantile=0.5, dp_clip_C=5.0)
    norms = np.linspace(0.1, 2.0, 41)
    C, g = 5.0, torch.Generator().manual_seed(0)
    for _ in range(300):
        C, share = CL.update_clip(C, int((norms <= C).sum()), len(norms), cfg, g)
    assert C == pytest.approx(np.median(norms), rel=0.1)
    # C stays within 100 times its start, whatever the share.
    for n_inside in (0, 41):
        C = 5.0
        for _ in range(2000):
            C, _ = CL.update_clip(C, n_inside, 41, cfg, g)
        assert C == pytest.approx(500.0 if n_inside == 0 else 0.05)


def test_adaptive_clipping_needs_secure_aggregation_and_calibrated_bits():
    from rfl.federated.fl_config import FLConfig
    from rfl.federated.server import FLServer
    from rfl.models.spdnet import create_spdnet
    kw = dict(model_type="spdnet", dp_enabled=True, dp_level="client", split_mode="subject",
              dp_adaptive_clip=True)
    with pytest.raises(ValueError, match="secure aggregation"):
        FLConfig(**kw)
    with pytest.raises(ValueError, match="dp_enabled"):
        FLConfig(model_type="spdnet", dp_adaptive_clip=True)
    with pytest.raises(ValueError, match="dp_clip_lr"):
        FLConfig(**kw, dp_secure_aggregation=True, dp_clip_lr=5.0)
    cfg = FLConfig(**kw, dp_secure_aggregation=True)
    cfg.dp_sigma = 10.0
    model = create_spdnet(n_classes=2, n_channels=4, hidden_dim=3)
    with pytest.raises(ValueError, match="clipping bits"):
        FLServer(model, cfg, torch.device("cpu"))


def test_a_failed_local_training_is_a_zero_update_under_client_dp(monkeypatch, tmp_path):
    from rfl.data.synthetic import generate_synthetic_spd, save_dataset
    from rfl.experiments.run_federated_experiment import main
    from rfl.federated.client import FLClient
    path = tmp_path / "syn.npz"
    save_dataset(generate_synthetic_spd(n_clients=4, samples_per_client=30, n_channels=6,
                                        n_classes=2, seed=0), str(path))
    real = FLClient.train_local

    def failing(self, *a, **kw):
        if self.client_id == 0:
            with torch.no_grad():           # what a failed training leaves behind
                for k, v in self.local_model.state_dict().items():
                    if "batch_norm" in k and v.is_floating_point():
                        v.fill_(float("nan"))
            raise torch.linalg.LinAlgError("eigh failed")
        return real(self, *a, **kw)
    monkeypatch.setattr(FLClient, "train_local", failing)
    out = tmp_path / "run"
    main(["--synthetic-clients", str(path), "--model", "spdnet", "--hidden-dim", "4",
          "--use-batch-norm", "--rounds", "2", "--batch-size", "8", "--learning-rate",
          "0.05", "--device", "cpu", "--dp-enabled", "--dp-level", "client",
          "--secure-aggregation", "--dp-target-eps", "8", "--save-dir", str(out)])
    r = json.loads((out / "fl_results.json").read_text())
    h = r["round_history"]
    assert not r.get("diverged") and h["dp_lift_failed"] == [0.25, 0.25]
    assert all(np.isfinite(h["avg_train_loss"]))


def test_adaptive_clipping_settings_enter_the_hash_only_when_it_is_on():
    from rfl.federated.fl_config import FLConfig
    off = FLConfig(model_type="spdnet", dp_enabled=True, dp_level="client", split_mode="subject").to_dict()
    assert not {"dp_clip_lr", "dp_clip_budget", "dp_clip_quantile"} & set(off)
    on = FLConfig(model_type="spdnet", dp_enabled=True, dp_level="client", split_mode="subject",
                  dp_secure_aggregation=True, dp_adaptive_clip=True).to_dict()
    assert on["dp_clip_lr"] == 0.1 and on["dp_clip_budget"] == 0.2


def test_federated_run_with_adaptive_clipping(tmp_path):
    from rfl.data.synthetic import generate_synthetic_spd, save_dataset
    from rfl.experiments.run_federated_experiment import main
    path = tmp_path / "syn.npz"
    save_dataset(generate_synthetic_spd(n_clients=6, samples_per_client=40, n_channels=6,
                                        n_classes=2, seed=0), str(path))
    out = tmp_path / "run"
    main(["--synthetic-clients", str(path), "--model", "spdnet", "--hidden-dim", "4",
          "--use-batch-norm", "--local-fc", "--rounds", "5", "--batch-size", "8",
          "--learning-rate", "0.05", "--device", "cpu", "--dp-enabled", "--dp-level",
          "client", "--secure-aggregation", "--dp-adaptive-clip", "--dp-clip-C", "0.05",
          "--dp-target-eps", "8", "--save-dir", str(out)])
    r = json.loads((out / "fl_results.json").read_text())
    b, h = r["dp_budget"], r["round_history"]
    assert b["adaptive_clip"] and b["sigma_bit"] > 0
    assert b["realized_eps"] == pytest.approx(8.0, rel=1e-6)
    assert len(h["dp_clip_C"]) == 5 and h["dp_clip_C"][0] == pytest.approx(0.05)


@pytest.mark.parametrize("name", ["retavg", "pseavg"])
def test_a_non_finite_client_weight_is_a_zero_update_for_every_rule(name):
    rule, glob, states, stiefel = _clients(name, k=2)
    stiefel[0] = {"bimap.weight": torch.full_like(stiefel[0]["bimap.weight"], float("nan"))}
    agg, diag, inside = CL.private_aggregate(rule, glob, states, stiefel, C=1e6,
                                             noise_std=0.0,
                                             generator=torch.Generator().manual_seed(0))
    assert diag["dp_lift_failed"] == 0.5 and inside == 1
    assert torch.isfinite(agg["bimap.weight"]).all()


def test_client_level_refuses_validation_driven_choices_and_iid_clients():
    from rfl.federated.fl_config import FLConfig
    kw = dict(model_type="spdnet", dp_enabled=True, dp_level="client", split_mode="subject")
    for bad in (dict(report_rule="selected"), dict(lr_schedule="plateau"),
                dict(report_rule="selected", early_stop_patience=5)):
        with pytest.raises(ValueError, match="validation records"):
            FLConfig(**kw, **bad)
    FLConfig(**kw, report_rule="selected", subjects=[1, 2, 3, 4], target_subjects=[4],
             val_subjects=[3])
    with pytest.raises(ValueError, match="IID"):
        FLConfig(**kw, fl_client_partition="iid")


def test_one_client_data_leaves_the_other_updates_unchanged(tmp_path, monkeypatch):
    """Each client trains on a random stream of its own: changing the data of client 0
    changes no other client's upload."""
    from rfl.data.synthetic import generate_synthetic_spd, save_dataset
    from rfl.experiments.run_federated_experiment import main
    seen = {}
    real = CL.private_aggregate

    def spy(rule, glob, states, stiefel, *a, **kw):
        seen.setdefault(tag, []).append([{k: v.clone() for k, v in s.items()}
                                         for s in states])
        return real(rule, glob, states, stiefel, *a, **kw)
    monkeypatch.setattr(CL, "private_aggregate", spy)
    from rfl.federated.client import FLClient
    train = FLClient.train_local

    def draws(self, *a, **kw):             # data-dependent draws, as dropout makes
        if self.client_id == 0:
            torch.rand(self.n_samples)
        return train(self, *a, **kw)
    monkeypatch.setattr(FLClient, "train_local", draws)
    for tag, n0 in (("a", 40), ("b", 20)):
        ds = generate_synthetic_spd(n_clients=3, samples_per_client=40, n_channels=6,
                                    n_classes=2, seed=0)
        ds = dict(ds)
        c0 = dict(ds["clients"][0])
        c0.update({k: v[:n0] for k, v in c0.items() if hasattr(v, "__len__")
                   and len(v) == 40})
        ds["clients"] = [c0] + list(ds["clients"][1:])
        path = tmp_path / f"{tag}.npz"
        save_dataset(ds, str(path))
        main(["--synthetic-clients", str(path), "--model", "spdnet", "--hidden-dim", "4",
              "--rounds", "1",
              "--batch-size", "8", "--learning-rate", "0.05", "--device", "cpu",
              "--dp-enabled", "--dp-level", "client", "--secure-aggregation",
              "--dp-target-eps", "8", "--save-dir", str(tmp_path / tag)])
    a, b = seen["a"][0], seen["b"][0]
    assert any(not torch.equal(a[0][k], b[0][k]) for k in a[0])
    for i in (1, 2):
        assert all(torch.equal(a[i][k], b[i][k]) for k in a[i])


def test_client_level_needs_a_split_per_subject_on_real_data():
    from rfl.federated.fl_config import FLConfig
    kw = dict(model_type="spdnet", dp_enabled=True, dp_level="client")
    with pytest.raises(ValueError, match="split_mode='subject'"):
        FLConfig(**kw)
    FLConfig(**kw, split_mode="subject")
    FLConfig(**kw, data_path="/tmp/syn.npz")              # synthetic clients: pre-split
    with pytest.raises(ValueError, match="act with dp_enabled"):
        FLConfig(model_type="spdnet", dp_level="client")
