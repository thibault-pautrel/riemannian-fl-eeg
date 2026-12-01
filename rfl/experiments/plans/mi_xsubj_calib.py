"""Cross-subject study with multi-subject clients, step 1: ReEig floors and calibration.

Question: does a federated SPDNet generalise to a client that training never saw? The
datasets are PhysionetMI, Cho2017 and Liu2024 (RFL_DATASET). Every subject is a target
once, in 10 folds of consecutive subjects (rfl/experiments/loso.py). The study itself is
mi_xsubj. This plan fixes, per architecture, what the batch-norm study fixes centrally
(mi_spdnet_bn_calib), on the sources of a fold only:

    floors   ReEig floors of every fold without its targets ($RFL_RESULTS/reeig_floors/
             xsubj/), with the batch norm after each block (bn) and with an input batch
             norm, for each domain it normalises (a subject, a client of K subjects)
    sweep1   learning rate x batch size, q = 15
    sweep2   ReEig percentile q x momentum of the running mean

Two architectures, with the BiMap dimension of the batch-norm study (the registry value,
or for Liu2024 the best of its four candidates in mi_spdnet_bn_calib):

    bn     [BiMap -> ReEig -> BN] -> LogEig -> Linear
    inbn   [BN] -> [BiMap -> ReEig -> BN] -> LogEig -> Linear, the input BN a
           re-centring (bias fixed at I)

Each is calibrated on its pooled reference: the centralised SPDNet for bn, and for inbn
the pooled sources with batch-norm statistics per subject (one client holding every
source, --bn-per-subject). The input BN then normalises each subject, as in the
federated arms whose floors share the percentile.

Tuning (RFL_XSUBJ_TUNE). 'first' (default): the calibration and the tuning of every arm
run on fold 0, and every fold uses the values of fold 0 with its own floors. The values
then come from the validation trials of the sources of fold 0, which include the
targets of the other folds: the choice of a learning rate or a percentile leaks, no
trial enters training. 'fold': every fold is calibrated and tuned on its own sources,
at ten times the sweep cost.

    export RFL_DATASET=PhysionetMI
    bash condor/submit_dag.sh mi_xsubj --memory 12GB      # this plan is its first steps

Runs: 126 with 'first', 1260 with 'fold', plus the extensions. For Liu2024 the DAG also
holds the calibration of mi_spdnet_bn_calib (318 runs), shared with mi_study: finish it
from mi_study first, the DAG then skips it.
"""

import os

from rfl.data.registry import get_subjects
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


def _env(name: str, default: str, allowed) -> list:
    out = [v.strip() for v in os.environ.get(name, default).split(",") if v.strip()]
    if not out or any(v not in allowed for v in out):
        raise SystemExit(f"{name}={os.environ.get(name)}: values among {list(allowed)}")
    return out


TUNE = _env("RFL_XSUBJ_TUNE", "first", ("first", "fold"))[0]
# Subjects per source client (mi_xsubj). Read here: the floors depend on them.
KS = [int(k) for k in _env("RFL_XSUBJ_K", "1,5", ("1", "2", "3", "5", "10"))]
FOLDS = loso.folds(DATASET)
TUNED = [0] if TUNE == "first" else list(range(len(FOLDS)))
NS = loso.NS[DATASET]
STUDY = "xsubj"                              # folder of the fold floors
INPUT = {"bn": (), "inbn": ("--input-batch-norm",)}
# One client holding every source, statistics per subject.
POOLED = ("--subjects-per-client", str(len(get_subjects(DATASET))), "--bn-per-subject")
FLOOR_TAGS = ("bn", "inbn", *(f"inbn_k{k}" for k in KS if k > 1))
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
    known when the DAG is written) and every domain of the input batch norm."""
    archs = list(SETTINGS["architectures"])
    sizes = [str(k) for k in KS if k > 1]
    return Command("xsubj_floors", ["python", "-m", "rfl.experiments.loso", "floors",
                                    "--dataset", DATASET, "--architectures", *archs,
                                    "--study", STUDY,
                                    *(["--client-sizes", *sizes] if sizes else [])],
                   done=lambda: loso.floors_ready(DATASET, archs, FLOOR_TAGS, STUDY))


def fold_args(k: int) -> tuple:
    return loso.fold_args(DATASET, k, floors=True, study=STUDY)


def reference(tag: str, k: int) -> str:
    """Arm of the calibration of architecture `tag` on fold k (module docstring)."""
    return (f"central_spdnet_bn_f{k}" if tag == "bn"
            else f"fed_spdnet_projavg_shared_inbn_kalls_f{k}")


def calibration() -> Protocol:
    """The pooled reference of each architecture, on each tuned fold."""
    a = arch()
    if not loso.floors_ready(DATASET, [a], FLOOR_TAGS, STUDY):
        raise SystemExit(f"no ReEig floors per fold for {DATASET} yet. The DAG computes "
                         "them; by hand: " + " ".join(floors_step().argv))
    space = {"--reeig-percentile": QUANTILES, "--bn-momentum": MOMENTUM}
    variants = {}
    for k in TUNED:
        variants[f"bn_f{k}"] = Variant(args=arch_args(a) + BN + fold_args(k),
                                       kinds=("central",), space=space)
        variants[f"inbn_kalls_f{k}"] = Variant(
            args=arch_args(a) + BN + INPUT["inbn"] + POOLED + fold_args(k),
            kinds=("fed_shared",), space=space)
    return Protocol(
        dataset=DATASET, models=("spdnet",), aggregations={"spdnet": ("projavg",)},
        kinds=("central", "fed_shared"), model_args={"spdnet": TRAINING},
        common_args=(), variants=variants,
        space={"nodp": {"lr": LR, "batch_size": SETTINGS["batches"], "horizon": BUDGET},
               "dp": {}},
        search="staged", stage_keys=[["lr", "batch_size"],
                                     ["--reeig-percentile", "--bn-momentum"]],
        refit_args=(), sweep_seeds=SWEEP_SEEDS, final_seeds=FINAL_SEEDS, name=NAME)


def calibrated(k: int, tag: str) -> tuple:
    """The arguments of the arms of fold k with architecture `tag` ('bn' or 'inbn'):
    calibrated settings (of fold 0 with RFL_XSUBJ_TUNE=first), floors of fold k."""
    hp = calibration().selected_hp(reference(tag, k if k in TUNED else 0))
    return (arch_args(arch()) + BN + INPUT[tag]
            + ("--reeig-percentile", f"{hp['--reeig-percentile']:g}",
               "--bn-momentum", f"{hp['--bn-momentum']:g}") + fold_args(k))


STAGES = {"sweep1": lambda: calibration().sweep(0),
          "sweep2": lambda: calibration().sweep(1)}
