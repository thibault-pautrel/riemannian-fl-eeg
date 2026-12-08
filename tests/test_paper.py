"""rfl/analysis/paper.py on a small fake results folder."""
import json
import shutil
import subprocess

import numpy as np

from rfl.analysis import paper

SUBJECTS = [1, 2, 3]


def _run(root, plan, arm, seed, cfg, acc, refit=None, central=False, pooled=False):
    d = root / plan / "final" / arm / "hp" / f"seed{seed}"
    d.mkdir(parents=True)
    cfg = {"dataset": "DS", "seed": seed, "learning_rate": 0.1, "batch_size": 8, **cfg}
    if central:
        (d / "centralized_results.json").write_text(json.dumps(
            {"config": cfg, "test_metrics": {"accuracy": float(np.mean(acc))}}))
        return
    final = {"per_client_test_acc": acc, "global_test_acc": float(np.mean(acc))}
    clients = [[s] for s in SUBJECTS]
    if pooled:                          # one client of every subject (--pooled)
        final = {"per_client_test_acc": [float(np.mean(acc))],
                 "per_subject_test_acc": {str(s): a for s, a in zip(SUBJECTS, acc)},
                 "global_test_acc": float(np.mean(acc))}
        clients = [SUBJECTS]
    res = {"config": cfg,
           "fl_info": {"client_subjects": clients},
           "final_metrics": final,
           "personalized_metrics": ({"personalized_per_client_test_acc": refit}
                                    if refit else None),
           "round_history": {"avg_test_acc": list(np.linspace(0.25, np.mean(acc), 50))}}
    (d / "fl_results.json").write_text(json.dumps(res))


def _fake(root, rng):
    norms = {"nobn": {}, "bn": {"use_bn": True}, "bnshared": {"use_bn": True, "fl_fedbn": False}}
    scopes = {"local": {"fl_local_only": True}, "fedper": {"fl_local_fc": True},
              "shared": {"fl_head_refit_epochs": "25,50"}}

    def net(model, norm):
        bn = norms[norm].get("use_bn", False)
        cfg = {"model_type": model, "fl_fedbn": norms[norm].get("fl_fedbn", True)}
        if model == "eegnet":
            cfg["eegnet_norm_type"] = "batch" if bn else "none"
        else:
            cfg.update(spdnet_hidden_dims="4", spdnet_reeig_percentile=15,
                       spdnet_use_batch_norm=bn)
        return cfg

    for model, plan in (("spdnet", "mi_DS_bn"), ("eegnet", "mi_DS_bn_eegnet")):
        for seed in (1, 2, 3):
            for norm in norms:
                for scope, s_cfg in scopes.items():
                    if scope == "local" and norm == "bnshared":
                        continue
                    acc = list(rng.uniform(0.4, 0.8, 3))
                    refit = list(rng.uniform(0.4, 0.8, 3)) if scope == "shared" else None
                    _run(root, plan, f"fed_{model}_{scope}_{norm}", seed,
                         {**net(model, norm), **s_cfg}, acc, refit)
                if norm != "bnshared":
                    _run(root, plan, f"central_{model}_{norm}", seed, net(model, norm),
                         list(rng.uniform(0.4, 0.8, 3)), central=True)
            # The personalisation baselines (mi_pers): FedPer + FedBN, the shared head
            # and the capacity-matched centralised arms.
            plan_p = "mi_DS_pers" + ("_eegnet" if model == "eegnet" else "")
            fedbn = net(model, "bn")
            for arm, a_cfg, pooled in (
                    ("fedrep", {"fl_local_fc": True, "fl_fedrep_head_epochs": 10}, False),
                    ("fedbs", {"fl_sam_rho": 0.1, "fl_bn_eval_stats": "batch"}, False),
                    ("ditto", {"fl_ditto_lambda": 0.1}, False),
                    ("pooled_hsubj_bnsubj", {"fl_pooled": True, "fl_head_scope": "subject",
                                             "fl_bn_scope": "subject"}, True),
                    ("pooled_bnsubj", {"fl_pooled": True, "fl_bn_scope": "subject"}, True),
                    ("pooled_hsubj", {"fl_pooled": True, "fl_head_scope": "subject"},
                     True)):
                _run(root, plan_p, f"fed_{model}_{arm}", seed, {**fedbn, **a_cfg},
                     list(rng.uniform(0.4, 0.8, 3)), pooled=pooled)
            for n in (5, 10, None):
                tag = f"U{n}" if n else "full"
                eeg = "_eegnet" if model == "eegnet" else ""
                for norm in ("nobn", "bn"):
                    _run(root, f"mi_DS_datasize{eeg}", f"fed_{model}_fedper_{norm}_{tag}",
                         seed, {**net(model, norm), "fl_local_fc": True,
                                "train_trials_per_class": n}, list(rng.uniform(0.3, 0.7, 3)))
                if model == "spdnet":           # no EEGNet IID run: an empty panel
                    _run(root, "mi_DS_datasize_iid", f"fed_spdnet_fedper_iid_bn_{tag}",
                         seed, {**net(model, "bn"), "fl_local_fc": True,
                                "fl_client_partition": "iid", "train_trials_per_class": n},
                         list(rng.uniform(0.3, 0.7, 3)))


def _classical(root, rng):
    for seed in (1, 2, 3):
        for clf in ("tslr", "mdm"):
            _run(root, "mi_DS_pers_classical", f"{clf}_local", seed,
                 {"model_type": clf, "tslr_mode": "local"}, list(rng.uniform(0.4, 0.8, 3)))
        for mode in ("local", "pooled"):
            for n in (3, 5, 10, None):
                _run(root, "mi_DS_datasize_tslr", f"tslr_{mode}_{f'U{n}' if n else 'full'}",
                     seed, {"model_type": "tslr", "tslr_mode": mode,
                            "train_trials_per_class": n}, list(rng.uniform(0.3, 0.7, 3)))


def _datasize_pooled(root, rng):
    """The centralised arms of the data quantity (plans/mi_datasize_pooled.py)."""
    for model in ("spdnet", "eegnet"):
        plan = "mi_DS_datasize_pooled" + ("_eegnet" if model == "eegnet" else "")
        net = ({"model_type": "eegnet", "eegnet_norm_type": "batch"} if model == "eegnet"
               else {"model_type": "spdnet", "spdnet_hidden_dims": "4",
                     "spdnet_reeig_percentile": 15, "spdnet_use_batch_norm": True})
        for arm, head in (("pooled_hsubj_bn", {"fl_head_scope": "subject"}), ("pooled_bn", {})):
            for n in (5, 10, None):
                for seed in (1, 2, 3):
                    _run(root, plan, f"fed_{model}_x_shared_{arm}_{f'U{n}' if n else 'full'}",
                         seed, {**net, **head, "fl_pooled": True, "fl_bn_scope": "subject",
                                "train_trials_per_class": n},
                         list(rng.uniform(0.3, 0.7, 3)), pooled=True)


def test_paper_writes_every_table_and_figure(tmp_path):
    _fake(tmp_path / "res", np.random.default_rng(0))
    out = tmp_path / "out"
    out.mkdir()
    (out / "tab_stale.tex").write_text("old")
    paper.main(["DS", "--results", str(tmp_path / "res"), "--out", str(out)])
    assert not (out / "tab_stale.tex").exists()
    names = {p.name for p in out.iterdir()}
    assert {"tab_bn.tex", "tab_bn_clients_spdnet.tex", "tab_bn_clients_eegnet.tex",
                     "fig_bn_rounds.tex", "tab_datasize.tex", "fig_datasize.tex",
                     "clients.csv", "results.tex"} <= names
    doc = (out / "results.tex").read_text()
    assert doc.count("\\input{") == 7 and "\\section{Data quantity}" in doc
    bn = (out / "tab_bn.tex").read_text()
    assert "Shared head &" in bn and "re-fitted" not in bn
    assert "\ncentralised & Shared head &" in bn and "\\mathbf" in bn
    per = (out / "tab_bn_clients_spdnet.tex").read_text()
    assert all(f"\n{s} &" in per for s in SUBJECTS) and "Mean &" in per
    ds = (out / "tab_datasize.tex").read_text()
    assert "\\emph{SPDNet}" in ds and "TS+LR" not in ds and "& all \\\\" in ds
    assert "xticklabels={5,10,all}" in (out / "fig_datasize.tex").read_text()
    fig = (out / "fig_datasize.tex").read_text()
    assert "\\emph{SPDNet, IID clients}" in ds and "EEGNet, IID" not in ds
    assert "title={SPDNet, IID clients}" in fig and "group/empty plot" in fig
    if shutil.which("pdflatex") and shutil.which("kpsewhich") and subprocess.run(
            ["kpsewhich", "pgfplots.sty"], capture_output=True).stdout:
        assert (out / "results.pdf").exists()          # the figures compile
    rounds = (out / "fig_bn_rounds.tex").read_text()
    assert "\\addlegendentry{FedPer}" in rounds and "\\addlegendentry{Local}" not in rounds
    assert "FedRep" not in rounds and "Ditto" not in rounds


def test_paper_baselines(tmp_path):
    """The rows of the baselines in tab_bn and in the paired tests, TS+LR in the data
    quantity."""
    rng = np.random.default_rng(1)
    _fake(tmp_path / "res", rng)
    _classical(tmp_path / "res", rng)
    _datasize_pooled(tmp_path / "res", rng)
    out = tmp_path / "out"
    paper.main(["DS", "--results", str(tmp_path / "res"), "--out", str(out)])
    bn = (out / "tab_bn.tex").read_text()
    for row in ("FedRep", "FedBS", "Ditto", "Shared head + FT", "Head per subject",
                "TS+LR, local", "TS+LR, centralised (re-centred per subject)"):
        assert f"& {row} &" in bn, row
    assert "MDM" not in bn                       # in clients.csv only
    assert "\ncentralised & Shared head &" in bn and "multicolumn{6}{c}" in bn
    # The centralised runs of the batch-norm study (no BN; one BN for all: shared BN)
    # have no per-subject accuracies: their cells fall back to the pooled test trials,
    # with a dagger. The pooled runs with a batch norm per subject have them.
    central = next(line for line in bn.splitlines() if line.startswith("centralised"))
    cells = central.split(" & ")
    assert "dagger" in cells[2] and "dagger" not in cells[3] and "dagger" in cells[4]
    assert "pooled test trials" in (out / "results.tex").read_text()
    # One row per seed and subject for each new arm; the FT rows from the re-fit.
    det = __import__("pandas").read_csv(out / "clients.csv")
    assert {"fedrep", "fedbs", "ditto", "ft", "central", "central_hsubject", "tslr",
            "tslr_pooled", "mdm"} <= set(det["head"])
    assert len(det[(det["head"] == "central_hsubject") & (det.model == "spdnet")
                   & (det.study == "bn")]) == 2 * 3 * 3
    tests = (out / "tab_bn_tests.tex").read_text()
    for arm in ("Centralised, head per subject, BN per subject", "FedRep, BN (FedBN)",
                "TS+LR, local", "TS+LR, centralised", "Shared head + FT, BN (FedBN)"):
        assert arm in tests, arm
    assert "MDM" not in tests
    # TS+LR: a block of the table at the N of the networks (no 3), grey on the figure.
    ds = (out / "tab_datasize.tex").read_text()
    assert "\\emph{TS+LR}" in ds and "Centralised, re-centred per subject & -- &" in ds
    assert "& 3 &" not in ds
    fig = (out / "fig_datasize.tex").read_text()
    assert fig.count("rflTSLR,") == 2 * 1 + 1 and "TS+LR, local" in fig
    # The centralised arms of the data quantity, in the blocks of the subject clients.
    spd = ds.split("\\emph{SPDNet}")[1].split("\\midrule")[0]
    assert "Centralised, head per subject & BN per subject &" in spd
    assert "Centralised, shared head & BN per subject &" in spd
    assert "rflCentralH, thick" in fig and "Centralised, head per subject" in fig
