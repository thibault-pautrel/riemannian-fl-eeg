"""Cross-subject study, step 1 (SPDNet): ReEig floors and calibration, per fold.

The protocol is described in mi_xsubj. This plan fixes, on each fold, what the
batch-norm study fixes centrally (mi_spdnet_bn_calib), from the sources and the
validation subjects of the fold only (rfl/experiments/cross_subject.py):

    floors   ReEig floors of every fold without its targets and validation subjects
             ($RFL_RESULTS/reeig_floors/xsubj/), with the batch norm after each block
             (bn) and with an input batch norm, for each domain it normalises (a
             subject, a client of K subjects)
    sweep1   learning rate x batch size, q = 15
    sweep2   ReEig percentile q x momentum of the running mean

Architectures (RFL_XSUBJ_INPUT, default "bn,inbn"), each with the BiMap dimension of
the batch-norm study (the registry value, or for Liu2024 the best of its candidates in
mi_spdnet_bn_calib, within-subject):

    bn     [BiMap -> ReEig -> BN] -> LogEig -> Linear
    inbn   [BN] -> [BiMap -> ReEig -> BN] -> LogEig -> Linear, the input BN a
           re-centring (bias fixed at I)
    rc     inbn with every BN a re-centring (--bn-recentre): a new subject needs only
           its own statistics, nothing from the clients (client-level DP)

Each is calibrated on its pooled reference: the centralised SPDNet for bn, and for inbn
and rc the pooled sources with batch-norm statistics per subject (one client holding
every source, --bn-per-subject), so that the input BN normalises each subject, as in
the federated arms whose floors share the percentile. As the arms of mi_xsubj, they set
their running statistics exactly after training (--bn-recalibrate). Training: Adam
(default betas 0.9, 0.999: its momentum is not tuned) with the schedule of the
batch-norm study, learning rates LR. Selection: within a run, the epoch or round of
the lowest validation loss of the validation subjects (mi_xsubj, validation); between
settings, their mean validation accuracy over 3 seeds.

Runs per fold: (36 + 27) per architecture, plus the extensions. For Liu2024 the DAG
also holds the calibration of mi_spdnet_bn_calib, shared with mi_study: finish it from
mi_study first, the DAG then skips it.
"""

import os

from rfl.data.registry import get_subjects
from rfl.experiments import cross_subject as xs
from rfl.experiments.pipeline import Command
from rfl.experiments.plans.mi_spdnet_bn_calib import (
    BN, BUDGET, DATASET, EXTEND, FINAL_SEEDS, MOMENTUM, QUANTILES, SCHEDULE, SETTINGS,
    SWEEP_SEEDS, arch_args, floors_command, floors_ready)
from rfl.experiments.protocol import Protocol, Variant

if DATASET not in xs.DATASETS:
    raise SystemExit(f"RFL_DATASET={DATASET}: the cross-subject study covers "
                     f"{', '.join(xs.DATASETS)}")


def _env(name: str, default: str, allowed) -> list:
    out = [v.strip() for v in os.environ.get(name, default).split(",") if v.strip()]
    if not out or any(v not in allowed for v in out):
        raise SystemExit(f"{name}={os.environ.get(name)}: values among {list(allowed)}")
    return out


SUBJECTS = get_subjects(DATASET)
# Subjects per source client (mi_xsubj). Clients of 5 subjects need enough sources for
# several clients: from 30 subjects on. Read here: the floors depend on them.
KS = [int(k) for k in _env("RFL_XSUBJ_K", "1,5" if len(SUBJECTS) >= 30 else "1",
                           ("1", "2", "3", "5", "10"))]
FOLDS = xs.folds(DATASET)
NS = xs.NS[DATASET]
INPUT = {"bn": (), "inbn": ("--input-batch-norm",),
         "rc": ("--input-batch-norm", "--bn-recentre")}
INPUTS = _env("RFL_XSUBJ_INPUT", "bn,inbn", tuple(INPUT))
# Adam, its default betas, with the schedule of the batch-norm study.
TRAINING = ("--optimizer", "adam", "--stiefel", "trivialization") + SCHEDULE
LR = [3e-4, 1e-3, 3e-3, 1e-2]
# One client holding every source, statistics per subject.
POOLED = ("--subjects-per-client", str(len(SUBJECTS)), "--bn-per-subject")
# Exact running statistics after training, as in the arms of mi_xsubj.
RECAL = ("--bn-recalibrate",)
FLOOR_TAGS = ("bn", "inbn", *(f"inbn_k{k}" for k in KS if k > 1))
NAME = f"mi_{DATASET}_xsubj_calib"
EXTEND = EXTEND                              # the rules of mi_spdnet_bn_calib


ARCHS = list(SETTINGS["architectures"])


def arch() -> str:
    """The BiMap dimension: the single candidate, or the one the batch-norm study
    selected (its calibration must be finished)."""
    if len(ARCHS) == 1:
        return ARCHS[0]
    from rfl.experiments.plans.mi_spdnet_bn import calibrated
    args = calibrated()
    return args[args.index("--hidden-dims") + 1]


def arch_steps() -> list:
    """The steps of the batch-norm calibration that choose the architecture, if any."""
    if len(ARCHS) == 1:
        return []
    return [Command("floors", floors_command(), done=floors_ready),
            ("mi_spdnet_bn_calib", "sweep1"), ("mi_spdnet_bn_calib", "sweep2")]


def floors_step() -> Command:
    """The floors of every fold, for every candidate architecture (the choice is not
    known when the DAG is written) and every domain of the input batch norm."""
    sizes = [str(k) for k in KS if k > 1]
    return Command("xsubj_floors", ["python", "-m", "rfl.experiments.cross_subject",
                                    "floors", "--dataset", DATASET, "--architectures",
                                    *ARCHS, *(["--client-sizes", *sizes] if sizes else [])],
                   done=lambda: xs.floors_ready(DATASET, ARCHS, FLOOR_TAGS))


def fold_args(k: int) -> tuple:
    return xs.fold_args(DATASET, k, floors=True)


def reference(tag: str, k: int) -> str:
    """Arm of the calibration of architecture `tag` on fold k (module docstring)."""
    return (f"central_spdnet_bn_f{k}" if tag == "bn"
            else f"fed_spdnet_projavg_shared_{tag}_kalls_f{k}")


def calibration() -> Protocol:
    """The pooled reference of each architecture, on each fold."""
    a = arch()
    if not xs.floors_ready(DATASET, [a], FLOOR_TAGS):
        raise SystemExit(f"no ReEig floors per fold for {DATASET} yet. The DAG computes "
                         "them; by hand: " + " ".join(floors_step().argv))
    space = {"--reeig-percentile": QUANTILES, "--bn-momentum": MOMENTUM}
    variants = {}
    for k in range(len(FOLDS)):
        for tag in INPUTS:
            if tag == "bn":
                variants[f"bn_f{k}"] = Variant(args=arch_args(a) + BN + RECAL + fold_args(k),
                                               kinds=("central",), space=space)
            else:
                variants[f"{tag}_kalls_f{k}"] = Variant(
                    args=arch_args(a) + BN + INPUT[tag] + POOLED + RECAL + fold_args(k),
                    kinds=("fed_shared",), space=space)
    return Protocol(
        dataset=DATASET, models=("spdnet",), aggregations={"spdnet": ("projavg",)},
        kinds=tuple(k for k, on in (("central", "bn" in INPUTS),
                                    ("fed_shared", set(INPUTS) - {"bn"})) if on),
        model_args={"spdnet": TRAINING},
        common_args=(), variants=variants,
        space={"nodp": {"lr": LR, "batch_size": SETTINGS["batches"], "horizon": BUDGET},
               "dp": {}},
        search="staged", stage_keys=[["lr", "batch_size"],
                                     ["--reeig-percentile", "--bn-momentum"]],
        refit_args=(), sweep_seeds=SWEEP_SEEDS, final_seeds=FINAL_SEEDS, name=NAME)


def calibrated(k: int, tag: str) -> tuple:
    """The arguments of the arms of fold k with architecture `tag`: the settings
    calibrated on fold k, its targets, validation subjects and floors."""
    hp = calibration().selected_hp(reference(tag, k))
    return (arch_args(arch()) + BN + INPUT[tag]
            + ("--reeig-percentile", f"{hp['--reeig-percentile']:g}",
               "--bn-momentum", f"{hp['--bn-momentum']:g}") + fold_args(k))


STAGES = {"sweep1": lambda: calibration().sweep(0),
          "sweep2": lambda: calibration().sweep(1)}
