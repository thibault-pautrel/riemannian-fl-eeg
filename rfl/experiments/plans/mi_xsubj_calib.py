"""Cross-subject study with multi-subject clients, step 1: ReEig floors and calibration.

Question: does a federated SPDNet generalise to a client that training never saw? The
datasets are PhysionetMI, Cho2017 and Liu2024 (RFL_DATASET). Every subject is a target
once, in 10 folds of consecutive subjects (rfl/experiments/loso.py). The study itself is
mi_xsubj. This plan fixes, per architecture, what the batch-norm study fixes centrally
(mi_spdnet_bn_calib), on the sources of a fold only:

    floors   ReEig floors of every fold without its targets, with the batch norm after
             each block (bn) and with an input batch norm before the first BiMap (inbn)
    sweep1   learning rate x batch size of the centralised SPDNet, q = 15
    sweep2   ReEig percentile q x momentum of the running mean

Two architectures, with the BiMap dimension of the batch-norm study (the registry value,
or for Liu2024 the best of its four candidates in mi_spdnet_bn_calib):

    bn     [BiMap -> ReEig -> BN] -> LogEig -> Linear
    inbn   [BN] -> [BiMap -> ReEig -> BN] -> LogEig -> Linear

Tuning (RFL_XSUBJ_TUNE). 'first' (default): the calibration and the tuning of every arm
run on fold 0, and every fold uses the values of fold 0 with its own floors. The values
then come from the validation trials of the sources of fold 0, which include the
targets of the other folds: the choice of a learning rate or a percentile leaks, no
trial enters training. 'fold': every fold is calibrated and tuned on its own sources,
as in mi_loso, at ten times the sweep cost.

    export RFL_DATASET=PhysionetMI
    bash condor/submit_dag.sh mi_xsubj --memory 12GB      # this plan is its first steps

Runs: 126 with 'first', 1260 with 'fold', plus the extensions.
"""

import os

from rfl.experiments import loso
from rfl.experiments.pipeline import Command
from rfl.experiments.plans.mi_spdnet_bn_calib import (
    BN, BUDGET, DATASET, EXTEND, FINAL_SEEDS, LR, MOMENTUM, QUANTILES, SETTINGS,
    SWEEP_SEEDS, TRAINING, arch_args, floors_command, floors_ready)
from rfl.experiments.protocol import Protocol, Variant

DATASETS = ("PhysionetMI", "Cho2017", "Liu2024")
if DATASET not in DATASETS:
    raise SystemExit(f"RFL_DATASET={DATASET}: the cross-subject study covers "
                     f"{', '.join(DATASETS)}")
TUNE = os.environ.get("RFL_XSUBJ_TUNE", "first")
if TUNE not in ("first", "fold"):
    raise SystemExit(f"RFL_XSUBJ_TUNE={TUNE}: 'first' or 'fold'")
FOLDS = loso.folds(DATASET)
TUNED = [0] if TUNE == "first" else list(range(len(FOLDS)))
NS = loso.NS[DATASET]
INPUT = {"bn": (), "inbn": ("--input-batch-norm",)}
NAME = f"mi_{DATASET}_xsubj_calib"
EXTEND = EXTEND                              # the rules of mi_spdnet_bn_calib


def arch() -> str:
    """The BiMap dimension: the single candidate, or the one the batch-norm study
    selected (its calibration must be finished)."""
    archs = SETTINGS["architectures"]
    if len(archs) == 1:
        return archs[0]
    from rfl.experiments.plans.mi_spdnet_bn import calibrated
    args = calibrated()
    return args[args.index("--hidden-dims") + 1]


def arch_steps() -> list:
    """The steps of the batch-norm calibration that choose the architecture, if any."""
    if len(SETTINGS["architectures"]) == 1:
        return []
    return [Command("floors", floors_command(), done=floors_ready),
            ("mi_spdnet_bn_calib", "sweep1"), ("mi_spdnet_bn_calib", "sweep2")]


def floors_step() -> Command:
    """The floors of every fold, for every candidate architecture (the choice is not
    known when the DAG is written), with the input batch norm (tag 'inbn')."""
    archs = list(SETTINGS["architectures"])
    return Command("xsubj_floors", ["python", "-m", "rfl.experiments.loso", "floors",
                                    "--dataset", DATASET, "--architectures", *archs],
                   done=lambda: loso.floors_ready(DATASET, archs, tags=("bn", "inbn")))


def calibration() -> Protocol:
    """One central variant per tuned fold and architecture (module docstring)."""
    a = arch()
    if not loso.floors_ready(DATASET, [a], tags=("bn", "inbn")):
        raise SystemExit(f"no ReEig floors per fold with the input batch norm for "
                         f"{DATASET} yet. The DAG computes them; by hand: python -m "
                         f"rfl.experiments.loso floors --dataset {DATASET} "
                         f"--architectures {a}")
    variants = {f"{tag}_f{k}": Variant(args=arch_args(a) + BN + extra
                                       + loso.fold_args(DATASET, k, floors=True),
                                       space={"--reeig-percentile": QUANTILES,
                                              "--bn-momentum": MOMENTUM})
                for k in TUNED for tag, extra in INPUT.items()}
    return Protocol(
        dataset=DATASET, models=("spdnet",), aggregations={"spdnet": ("projavg",)},
        kinds=("central",), model_args={"spdnet": TRAINING}, variants=variants,
        space={"nodp": {"lr": LR, "batch_size": SETTINGS["batches"], "horizon": BUDGET},
               "dp": {}},
        search="staged", stage_keys=[["lr", "batch_size"],
                                     ["--reeig-percentile", "--bn-momentum"]],
        sweep_seeds=SWEEP_SEEDS, final_seeds=FINAL_SEEDS, name=NAME)


def calibrated(k: int, tag: str) -> tuple:
    """The arguments of the arms of fold k with architecture `tag` ('bn' or 'inbn'):
    calibrated settings (of fold 0 with RFL_XSUBJ_TUNE=first), floors of fold k."""
    hp = calibration().selected_hp(f"central_spdnet_{tag}_f{k if k in TUNED else 0}")
    return (arch_args(arch()) + BN + INPUT[tag]
            + ("--reeig-percentile", f"{hp['--reeig-percentile']:g}",
               "--bn-momentum", f"{hp['--bn-momentum']:g}")
            + loso.fold_args(DATASET, k, floors=True))


STAGES = {"sweep1": lambda: calibration().sweep(0),
          "sweep2": lambda: calibration().sweep(1)}
