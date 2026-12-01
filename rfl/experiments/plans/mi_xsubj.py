"""Cross-subject study (SPDNet): train on source subjects, adapt to new subjects.

Question: does a model trained on some subjects, centrally or by federated learning,
generalise to a subject that training never saw? Datasets (RFL_DATASET): BNCI2014_001,
Weibo2014, PhysionetMI, Cho2017, Liu2024. The protocol (rfl/experiments/
cross_subject.py), shared by the SPDNet, EEGNet and TS+LR chains:

    folds        every subject is a target once: leave one subject out (BNCI2014_001,
                 Weibo2014) or one of 10 groups of consecutive subjects
    validation   in fold k, the targets of fold k + 1 (k + 1 and k + 2 with one subject
                 per fold) are held out of the sources. Every epoch or round, the model
                 a new subject would receive is scored on them, without labels
                 (statistics recomputed on the subject, shared head or linear probe).
                 This score drives the schedule, early stopping, the reported epoch or
                 round, and the choice of every hyperparameter
    tuning       nested: every fold is calibrated (mi_xsubj_calib) and tuned on its own
                 validation subjects, so no choice of a fold depends on its targets
                 (the BiMap dimension comes from the batch-norm study)
    floors       ReEig floors of each fold without its targets and validation subjects
    targets      after training, the reported model is adapted to each target for every
                 N of cross_subject.NS (evaluate_targets) and scored on its test trials

Arms of fold k (FedBN unless said otherwise):

    central_spdnet_bn_f<k>                    centralised on the sources
    fed_spdnet_projavg_shared_<a>_kalls_f<k>  the sources pooled in one client, batch-norm
                                              statistics per subject
    fed_spdnet_projavg_<h>_<a>_k<K>_f<k>      clients of K subjects, statistics per client
    fed_spdnet_projavg_<h>_<a>_k<K>s_f<k>     clients of K subjects, statistics per subject
    fed_spdnet_projavg_<h>_bnshared_k1_f<k>   one subject per client, shared batch norm
    fed_spdnet_local_bn_U<N>_f<k>             each target alone, N trials per class

    a  bn (batch norm after each block) | inbn (and an input batch norm, a re-centring)
    h  shared (shared head) | fedper (personal head)
    K  1, and 5 from 30 subjects on (at most K consecutive subjects per source client)

With per-subject statistics (--bn-per-subject) a step of about B trials takes
sub-batches of about max(8, B / s) trials from distinct subjects (s per client), each
normalised with its own statistics. Every source arm sets its running statistics
exactly after training (--bn-recalibrate). The targets of a fold form new clients of
about TARGET_K = 5 subjects (--target-group-size), whatever K: the adaptation gives a
target the statistics of the sources ('none'), of its own trials ('pool'), of its new
client ('client') or of its N labeled trials ('labeled'), and the head as trained,
refitted towards it, or new. A local arm trains a target alone on N trials per class
and selects on them (no validation subject).

Every run trains to convergence (plain SGD, ProjAvg, the schedule of mi_spdnet_bn_calib).
The arms are tuned on learning rate x batch size with 2 seeds, then run 10 final seeds.

Subsets (environment, read when a stage is built, and when the DAG is written for K):

    RFL_XSUBJ_K       subjects per source client (default "1,5" from 30 subjects, "1")
    RFL_XSUBJ_INPUT   architectures, default "bn,inbn"
    RFL_XSUBJ_HEADS   heads, default "shared,fedper"

The DAG holds three chains: SPDNet (mi_xsubj_calib, then this plan), EEGNet
(mi_xsubj_eegnet_calib, mi_xsubj_eegnet) and TS+LR (mi_xsubj_tslr).

    export RFL_DATASET=PhysionetMI
    bash condor/submit_dag.sh mi_xsubj --memory 12GB
    python -m rfl.experiments.pipeline status mi_xsubj
    python -m rfl.analysis.xsubj PhysionetMI         # tables, figure, paired tests
"""

from rfl.data.registry import DATASET_CONFIGS
from rfl.experiments import cross_subject as xs
from rfl.experiments.plans.mi_spdnet_bn_calib import (
    BUDGET, EXTEND as _EXTEND, FINAL_SEEDS, LR, SETTINGS, TRAINING)
from rfl.experiments.plans.mi_xsubj_calib import (
    DATASET, FOLDS, KS, NS, POOLED, _env, arch_steps, calibrated, floors_step)
from rfl.experiments.protocol import Protocol, Variant

NAME = f"mi_{DATASET}_xsubj"
N_CLASSES = DATASET_CONFIGS[DATASET]["n_classes"]
TARGET_K = 5
ARM_SEEDS = (1, 2)                           # seeds of the tuning of the arms
HEAD_KINDS = {"shared": "fed_shared", "fedper": "fed_fedper"}
INPUTS = _env("RFL_XSUBJ_INPUT", "bn,inbn", ("bn", "inbn"))
HEADS = _env("RFL_XSUBJ_HEADS", "shared,fedper", tuple(HEAD_KINDS))
# The rules of the calibration, the batch of a local arm bounded by its training set.
EXTEND = xs.extend_rules(_EXTEND, N_CLASSES)
RECALIBRATE = ("--bn-recalibrate",)


def target_group(k: int) -> tuple:
    """--target-group-size when the targets of fold k can form a new client."""
    return ("--target-group-size", str(TARGET_K)) if len(FOLDS[k]) > 1 else ()


def local_variants(k: int, base: tuple) -> dict:
    """The local arms of fold k: each target alone on N trials per class, with the
    batch sizes of the data-quantity study and without validation subjects."""
    from rfl.experiments.datasize import batch_grid
    return {f"bn_U{n}_f{k}": Variant(
        args=xs.local_args(base) + ("--subjects-per-client", "1", "--target-role",
                                    "local", "--train-trials-per-class", str(n))
        + RECALIBRATE,
        kinds=("fed_local",), space={"batch_size": batch_grid(n, N_CLASSES)})
        for n in NS if n > 0}


def fold_variants(k: int) -> dict:
    """The variants of fold k (module docstring)."""
    group = target_group(k)
    fed_kinds = tuple(HEAD_KINDS[h] for h in HEADS)
    bn = calibrated(k, "bn")
    out = {f"bn_f{k}": Variant(args=bn + RECALIBRATE + group, kinds=("central",)),
           f"bnshared_k1_f{k}": Variant(
               args=bn + RECALIBRATE + ("--subjects-per-client", "1", "--no-fedbn")
               + group, kinds=fed_kinds)}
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
    out.update(local_variants(k, bn))
    return out


def study() -> Protocol:
    variants = {}
    for k in range(len(FOLDS)):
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
        sweep_seeds=ARM_SEEDS, final_seeds=FINAL_SEEDS, name=NAME)


STAGES = {"sweep1": lambda: study().sweep(0),
          "final": lambda: xs.with_target_ns(study().final(), NS)}
PIPELINE = [
    [*arch_steps(), floors_step(), ("mi_xsubj_calib", "sweep1"),
     ("mi_xsubj_calib", "sweep2"), ("mi_xsubj", "sweep1"), ("mi_xsubj", "final")],
    [("mi_xsubj_eegnet_calib", "sweep1"), ("mi_xsubj_eegnet_calib", "sweep2"),
     ("mi_xsubj_eegnet", "sweep1"), ("mi_xsubj_eegnet", "final")],
    [("mi_xsubj_tslr", "final")],
]
