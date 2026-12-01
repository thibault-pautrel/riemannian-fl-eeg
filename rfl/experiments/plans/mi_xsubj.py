"""Cross-subject study with multi-subject clients, step 2: train on the sources, adapt
to new clients.

Does a federated SPDNet generalise to a client that training never saw? PhysionetMI,
Cho2017 and Liu2024 (RFL_DATASET), 10 folds of consecutive subjects, each fold with the
settings of mi_xsubj_calib. Arms of fold k:

    central_spdnet_bn_f<k>                    centralised on the sources
    fed_spdnet_projavg_shared_<a>_kalls_f<k>  the sources pooled in one client, batch-norm
                                              statistics per subject (centralised
                                              domain-specific batch norm)
    fed_spdnet_projavg_<h>_<a>_k<K>_f<k>      clients of K subjects, statistics per client
    fed_spdnet_projavg_<h>_<a>_k<K>s_f<k>     clients of K subjects, statistics per subject
    fed_spdnet_local_bn_U<N>_f<k>             each target alone, N trials per class

    a  bn (batch norm after each block) | inbn (and an input batch norm, a re-centring)
    h  shared (shared head) | fedper (personal head)
    K  1 | 5 (at most K consecutive subjects per source client, sizes differing by 1)

FedBN everywhere: the normalisation layers stay on the clients. With per-subject
statistics (--bn-per-subject) a step takes one sub-batch per subject, each normalised
with its own statistics. K = 1 has one subject per client, so only per-client
statistics. Every source arm sets its running statistics exactly after training
(--bn-recalibrate): with statistics per subject, each subject sees only part of the
steps.

New clients. The targets of a fold form new clients of about TARGET_K = 5 consecutive
subjects (--target-group-size: two new clients per fold for PhysionetMI, one for Cho2017
and Liu2024), whatever K. The final runs adapt the reported model to each target, for
every N of loso.NS (rfl/experiments/loso.py, evaluate_targets): batch-norm statistics of
the sources ('none'), of the target alone ('pool', per-subject personalisation of the
new client), of its whole new client ('client', per-client personalisation) or of its N
labeled trials ('labeled'), and the head as trained, refitted towards it, or new. The
unit of the analysis is the test accuracy of a target subject (python -m
rfl.analysis.xsubj). A TS+LR reference with Riemannian re-centring runs in a chain of
its own (mi_xsubj_tslr).

Every run trains to convergence (plain SGD, ProjAvg, the schedule of mi_spdnet_bn_calib)
and is tuned on learning rate x batch size (3 seeds), on the validation trials of its
sources, then runs 10 final seeds. RFL_XSUBJ_TUNE (mi_xsubj_calib): 'first' tunes on
fold 0 and runs every fold with these values, 'fold' tunes every fold apart.

Subsets (environment, read when a stage is built, and when the DAG is written for K):

    RFL_XSUBJ_K       subjects per source client, default "1,5"
    RFL_XSUBJ_INPUT   architectures, default "bn,inbn"
    RFL_XSUBJ_HEADS   heads, default "shared,fedper"

    export RFL_DATASET=PhysionetMI
    bash condor/submit_dag.sh mi_xsubj --memory 12GB
    python -m rfl.experiments.pipeline status mi_xsubj
    python -m rfl.analysis.xsubj $RFL_RESULTS/mi_PhysionetMI_xsubj/final --out xsubj_PhysionetMI

Runs per dataset with the defaults (18 arms per fold: 1 central, 2 pooled, 12 federated,
3 local): 'first' 126 (calibration) + 648 (sweep of fold 0) + 1800 (finals of 10 folds)
+ 100 (TS+LR), plus 15 to 25 % of extensions in the sweeps.
"""

import re

from rfl.data.registry import DATASET_CONFIGS
from rfl.experiments import loso
from rfl.experiments.grid import Job
from rfl.experiments.plans.mi_spdnet_bn_calib import (
    BUDGET, EXTEND as _EXTEND, FINAL_SEEDS, LR, SETTINGS, SWEEP_SEEDS, TRAINING)
from rfl.experiments.plans.mi_xsubj_calib import (
    DATASET, FOLDS, KS, NS, POOLED, TUNED, _env, arch_steps, calibrated, floors_step,
    fold_args)
from rfl.experiments.protocol import Protocol, Variant

NAME = f"mi_{DATASET}_xsubj"
N_CLASSES = DATASET_CONFIGS[DATASET]["n_classes"]
TARGET_K = 5
HEAD_KINDS = {"shared": "fed_shared", "fedper": "fed_fedper"}
INPUTS = _env("RFL_XSUBJ_INPUT", "bn,inbn", ("bn", "inbn"))
HEADS = _env("RFL_XSUBJ_HEADS", "shared,fedper", tuple(HEAD_KINDS))
# The rules of the calibration, the batch of a local arm bounded by its training set.
EXTEND = loso.extend_rules(_EXTEND, N_CLASSES)
RECALIBRATE = ("--bn-recalibrate",)


def fold_variants(k: int) -> dict:
    """The variants of fold k (module docstring)."""
    from rfl.experiments.datasize import batch_grid
    group = ("--target-group-size", str(TARGET_K))
    fed_kinds = tuple(HEAD_KINDS[h] for h in HEADS)
    out = {}
    bn = calibrated(k, "bn")
    out[f"bn_f{k}"] = Variant(args=bn + RECALIBRATE + group, kinds=("central",))
    for tag in INPUTS:
        base = calibrated(k, tag) + RECALIBRATE
        out[f"{tag}_kalls_f{k}"] = Variant(args=base + POOLED + group,
                                           kinds=("fed_shared",))
        for K in KS:
            for per_subject in ((False, True) if K > 1 else (False,)):
                name = f"{tag}_k{K}{'s' if per_subject else ''}_f{k}"
                out[name] = Variant(
                    args=base + ("--subjects-per-client", str(K))
                    + (("--bn-per-subject",) if per_subject else ()) + group,
                    kinds=fed_kinds)
    for n in (n for n in NS if n > 0):
        out[f"bn_U{n}_f{k}"] = Variant(
            args=bn + ("--subjects-per-client", "1", "--target-role", "local",
                       "--train-trials-per-class", str(n), "--bn-recalibrate"),
            kinds=("fed_local",), space={"batch_size": batch_grid(n, N_CLASSES)})
    return out


def study() -> Protocol:
    variants = {}
    for k in TUNED:
        variants.update(fold_variants(k))
    return Protocol(
        dataset=DATASET, models=("spdnet",), aggregations={"spdnet": ("projavg",)},
        model_args={"spdnet": TRAINING}, common_args=(),
        kinds=("central", *sorted({HEAD_KINDS[h] for h in HEADS} | {"fed_shared"}),
               "fed_local"),
        variants=variants,
        space={"nodp": {"lr": LR, "batch_size": SETTINGS["batches"], "horizon": BUDGET},
               "dp": {}},
        search="staged", stage_keys=[["lr", "batch_size"]], refit_args=(),
        sweep_seeds=SWEEP_SEEDS, final_seeds=FINAL_SEEDS, name=NAME)


def to_fold(job: Job, k: int) -> Job:
    """A final job of fold 0, moved to fold k: same values, fold k's targets and
    floors (RFL_XSUBJ_TUNE=first)."""
    old, new = fold_args(0), fold_args(k)
    args = list(job.args)
    for i in range(len(args) - len(old) + 1):
        if tuple(args[i:i + len(old)]) == old:
            args[i:i + len(old)] = new
            break
    else:
        raise ValueError(f"{job.arm}: the arguments of fold 0 are not in {args}")
    return Job(arm=re.sub(r"_f0$", f"_f{k}", job.arm), entry=job.entry, seed=job.seed,
               hp=dict(job.hp), args=tuple(args))


def final() -> list:
    jobs = study().final()
    if TUNED == [0] and len(FOLDS) > 1:
        jobs = jobs + [to_fold(j, k) for k in range(1, len(FOLDS)) for j in jobs]
    return loso.with_target_ns(jobs, NS)


STAGES = {"sweep1": lambda: study().sweep(0), "final": final}
PIPELINE = [
    [*arch_steps(), floors_step(), ("mi_xsubj_calib", "sweep1"),
     ("mi_xsubj_calib", "sweep2"), ("mi_xsubj", "sweep1"), ("mi_xsubj", "final")],
    [("mi_xsubj_tslr", "final")],
]
