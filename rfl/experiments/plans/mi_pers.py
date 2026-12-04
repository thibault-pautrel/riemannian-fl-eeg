"""Personalisation baselines (within-subject), added to the batch-norm study.

The arms the ICASSP 2027 reviewers asked for, in the protocol of the batch-norm study
(mi_spdnet_bn, mi_eegnet_bn: their calibrated models, SGD to convergence, ProjAvg or
FedAvg, the same seeds and splits, the same ReEig floors), so that they join its
tables. The arms already run there (centralised, shared head, FedPer, local, with FedBN
or a shared batch norm) are not run again. With one subject per client (K = 1):

    fed_..._shared_pooled_hsubj_bnsubj   centralised, a head and a batch norm per
                                         subject: capacity-matched to FedPer + FedBN
    fed_..._shared_pooled_bnsubj         centralised, a batch norm per subject: matched
                                         to the shared head + FedBN
    fed_..._shared_pooled_hsubj          centralised, a head per subject, one batch
                                         norm: matched to FedPer + shared BN
    fed_..._fedper_fedrep                FedRep (Collins et al., ICML 2021)
    fed_..._shared_fedbs                 FedBS (Jia et al., IEEE TNSRE 2024)
    fed_..._shared_ditto                 Ditto (Li et al., ICML 2021), lambda tuned
    fed_..._shared_ft                    with RFL_PERS_FT=1: shared head + FedBN again,
                                         then each client re-fits its head
                                         (refit_test_acc: FedAvg + fine-tuning)

plus TS+LR and MDM per subject (mi_pers_classical). The pooled arms run in the
federated runner with --pooled (rfl/federated/domains.py): one client of every subject,
an optimiser that keeps its state, a round is an epoch.

With RFL_PERS_K = K > 1, clients hold K consecutive subjects, and the plan runs every
arm at that client size, the scope question (per client or per subject) included:

    fed_..._{shared,fedper,local}_bn         the batch-norm study's arms, clients of K
    fed_..._fedper_hsubj                     a head per subject of each client
    fed_..._{shared,fedper}_bnsubj           a batch norm per subject of each client
    fed_..._shared_pooled_hclient_bnclient   centralised, head and batch norm per
                                             client: matched to FedPer + FedBN
    fed_..._shared_pooled_hsubj_bnclient     a head per subject, a batch norm per
                                             client: matched to fedper_hsubj

ReEig floors. FLOORS_FROM_TRAIN = False keeps the floors file of the batch-norm study,
so that the new arms share its floors. True computes the floors of each run on its own
training covariances (--reeig-floors-from train): then run every arm again.

    sweep1   learning rate x batch size (Ditto: at the first lambda)
    sweep2   lambda of Ditto, at the selected learning rate and batch size
    final    the selected values on the final seeds of the batch-norm study

    export RFL_DATASET=BNCI2014_001          # after mi_spdnet_bn and mi_eegnet_bn
    bash condor/submit_dag.sh mi_pers --memory 12GB
    python -m rfl.analysis.report $RFL_RESULTS/mi_BNCI2014_001_bn/final \\
        $RFL_RESULTS/mi_BNCI2014_001_pers/final --by model scope arch clients \\
        --metric subject_mean_acc

subject_mean_acc weighs every subject the same in every arm (pooled or not, K = 1 or
not). The capacity-matched pairs share their arch label: with K = 1, FedBN is one batch
norm per subject, as the pooled arm with --bn-scope subject.
"""

import os

from rfl.experiments.plans.mi_spdnet_bn import EXTEND as _EXTEND
from rfl.experiments.plans.mi_spdnet_bn_calib import (BUDGET, DATASET, FINAL_SEEDS, LR,
                                                      SETTINGS, SWEEP_SEEDS, TRAINING)
from rfl.experiments.protocol import DEFAULT_REFIT, Protocol, Variant

K = int(os.environ.get("RFL_PERS_K", "1"))
NAME = f"mi_{DATASET}_pers" + (f"_k{K}" if K > 1 else "")
FLOORS_FROM_TRAIN = False
FEDREP = ("--fedrep-head-epochs", "10")            # Collins et al. (2021), Section 5
DITTO_LAMBDA = [0.1, 0.01, 1.0]                    # Li et al. (2021) tune it in this range
EXTEND = {**_EXTEND, "--ditto-lambda": {"factor": 10, "min": 1e-4, "max": 100.0}}

POOLED = ("--pooled",)
HSUBJ, BNSUBJ = ("--head-scope", "subject"), ("--bn-scope", "subject")
HCLIENT, BNCLIENT = ("--head-scope", "client"), ("--bn-scope", "client")


def variants(bn) -> dict:
    """The variants of the study for the arguments `bn` of the calibrated model."""
    shared, fedper = ("fed_shared",), ("fed_fedper",)
    v = {
        "fedrep": Variant(args=bn + FEDREP, kinds=fedper),
        "fedbs": Variant(args=bn + ("--fedbs",), kinds=shared),
        "ditto": Variant(args=bn, kinds=shared, space={"--ditto-lambda": DITTO_LAMBDA}),
        "pooled_hsubj": Variant(args=bn + POOLED + HSUBJ, kinds=shared),
        "pooled_bnsubj": Variant(args=bn + POOLED + BNSUBJ, kinds=shared),
        "pooled_hsubj_bnsubj": Variant(args=bn + POOLED + HSUBJ + BNSUBJ, kinds=shared),
    }
    if os.environ.get("RFL_PERS_FT") == "1":
        # The shared arm again, re-fitted: FedAvg (test_acc) and FedAvg + FT.
        v["ft"] = Variant(args=bn + DEFAULT_REFIT, kinds=shared)
    if K > 1:
        v.update({
            "bn": Variant(args=bn, kinds=("fed_shared", "fed_fedper", "fed_local")),
            "hsubj": Variant(args=bn + HSUBJ, kinds=fedper),
            "bnsubj": Variant(args=bn + BNSUBJ, kinds=shared + fedper),
            "pooled_hclient_bnclient": Variant(args=bn + POOLED + HCLIENT + BNCLIENT,
                                               kinds=shared),
            "pooled_hsubj_bnclient": Variant(args=bn + POOLED + HSUBJ + BNCLIENT,
                                             kinds=shared),
        })
    return v


def floors(args: tuple) -> tuple:
    """`args` with the floors computed on the training covariances of each run."""
    return args + ("--reeig-floors-from", "train") if FLOORS_FROM_TRAIN else args


def study() -> Protocol:
    """The Protocol of the study, with the calibrated SPDNet of the batch-norm study."""
    from rfl.experiments.plans.mi_spdnet_bn import calibrated
    return Protocol(
        dataset=DATASET,
        models=("spdnet",),
        aggregations={"spdnet": ("projavg",)},
        model_args={"spdnet": TRAINING},
        kinds=("fed_shared", "fed_fedper", "fed_local"),
        common_args=("--subjects-per-client", str(K)),
        variants=variants(floors(calibrated())),
        space={"nodp": {"lr": LR, "batch_size": SETTINGS["batches"], "horizon": BUDGET},
               "dp": {}},
        search="staged",
        stage_keys=[["lr", "batch_size"], ["--ditto-lambda"]],
        refit_args=(),                     # the re-fit is an arm of its own (ft)
        sweep_seeds=SWEEP_SEEDS,
        final_seeds=FINAL_SEEDS,
        name=NAME,
    )


STAGES = {"sweep1": lambda: study().sweep(0),
          "sweep2": lambda: study().sweep(1),
          "final": lambda: study().final()}

# SPDNet, EEGNet and the classical baselines (per subject: with K = 1 only), chains of
# one DAG.
PIPELINE = [
    [("mi_pers", "sweep1"), ("mi_pers", "sweep2"), ("mi_pers", "final")],
    [("mi_pers_eegnet", "sweep1"), ("mi_pers_eegnet", "sweep2"),
     ("mi_pers_eegnet", "final")],
] + ([[("mi_pers_classical", "final")]] if K == 1 else [])
