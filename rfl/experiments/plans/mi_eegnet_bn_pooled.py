"""Batch-norm study, pooled reference with statistics per subject: EEGNet (see
mi_spdnet_bn_pooled, which runs both networks in one DAG)."""

from rfl.experiments.plans import mi_eegnet_bn
from rfl.experiments.plans.mi_eegnet_bn_calib import TRAINING
from rfl.experiments.plans.mi_spdnet_bn_calib import (
    BUDGET, DATASET, FINAL_SEEDS, LR, SETTINGS, SWEEP_SEEDS)
from rfl.experiments.plans.mi_spdnet_bn_pooled import EXTEND, POOLED
from rfl.experiments.protocol import Protocol, Variant

NAME = f"mi_{DATASET}_bn_pooled_eegnet"
EXTEND = EXTEND


def study() -> Protocol:
    return Protocol(
        dataset=DATASET, models=("eegnet",), aggregations={"eegnet": ("fedavg",)},
        model_args={"eegnet": TRAINING}, kinds=("fed_shared",),
        variants={"bn_pooled": Variant(args=mi_eegnet_bn.calibrated() + POOLED)},
        space={"nodp": {"lr": LR, "batch_size": SETTINGS["batches"], "horizon": BUDGET},
               "dp": {}},
        search="staged", stage_keys=[["lr", "batch_size"]],
        refit_args=(),         # --bn-per-subject refuses a head re-fit
        sweep_seeds=SWEEP_SEEDS, final_seeds=FINAL_SEEDS, name=NAME)


STAGES = {"sweep1": lambda: study().sweep(0), "final": lambda: study().final()}
