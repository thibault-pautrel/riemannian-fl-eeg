"""Cross-subject study, step 1 (EEGNet): calibration of the momentum, per fold.

The protocol of mi_eegnet_bn_calib on each fold of mi_xsubj, with Adam and the per-trial
normalisation over all channels (per_trial_global): stage 1 tunes the learning
rate and the batch size of the centralised EEGNet with BatchNorm (with
--bn-recalibrate, as the arms), stage 2 the momentum of its running statistics, on the
validation subjects of the fold. EEGNet has no ReEig
floors.

Runs per fold: 36 + 9, plus the extensions.
"""

from rfl.experiments import cross_subject as xs
from rfl.experiments.plans.mi_eegnet_bn_calib import BN
from rfl.experiments.plans.mi_spdnet_bn_calib import (
    BUDGET, EXTEND, FINAL_SEEDS, MOMENTUM, SCHEDULE, SETTINGS, SWEEP_SEEDS)
from rfl.experiments.plans.mi_xsubj_calib import DATASET, FOLDS, LR

# Adam as SPDNet, and the per-trial normalisation over all channels, which keeps the
# relative power of the channels (the motor-imagery feature SPDNet sees).
TRAINING = ("--optimizer", "adam", "--eegnet-input-norm", "per_trial_global") + SCHEDULE
from rfl.experiments.protocol import Protocol, Variant

NAME = f"mi_{DATASET}_xsubj_eegnet_calib"
EXTEND = EXTEND


def calibration() -> Protocol:
    variants = {f"bn_f{k}": Variant(args=BN + ("--bn-recalibrate",)
                                    + xs.fold_args(DATASET, k, floors=False),
                                    space={"--bn-momentum": MOMENTUM})
                for k in range(len(FOLDS))}
    return Protocol(
        dataset=DATASET, models=("eegnet",), aggregations={"eegnet": ("fedavg",)},
        kinds=("central",), model_args={"eegnet": TRAINING}, variants=variants,
        space={"nodp": {"lr": LR, "batch_size": SETTINGS["batches"], "horizon": BUDGET},
               "dp": {}},
        search="staged", stage_keys=[["lr", "batch_size"], ["--bn-momentum"]],
        sweep_seeds=SWEEP_SEEDS, final_seeds=FINAL_SEEDS, name=NAME)


def calibrated(k: int) -> tuple:
    """The arguments of the arms of fold k: the momentum calibrated on fold k, its
    targets and validation subjects."""
    hp = calibration().selected_hp(f"central_eegnet_bn_f{k}")
    return (BN + ("--bn-momentum", f"{hp['--bn-momentum']:g}")
            + xs.fold_args(DATASET, k, floors=False))


STAGES = {"sweep1": lambda: calibration().sweep(0),
          "sweep2": lambda: calibration().sweep(1)}
