"""Personalisation baselines with EEGNet (see mi_pers): the same arms and protocol, with
the EEGNet of the batch-norm study (BatchNorm, its calibrated momentum, FedAvg)."""

from rfl.experiments.plans.mi_eegnet_bn_calib import TRAINING
from rfl.experiments.plans.mi_pers import EXTEND, K, NAME as _NAME, variants
from rfl.experiments.plans.mi_spdnet_bn_calib import (BUDGET, DATASET, FINAL_SEEDS, LR,
                                                      SETTINGS, SWEEP_SEEDS)
from rfl.experiments.protocol import Protocol

NAME = _NAME + "_eegnet"
EXTEND = EXTEND


def study() -> Protocol:
    from rfl.experiments.plans.mi_eegnet_bn import calibrated
    return Protocol(
        dataset=DATASET,
        models=("eegnet",),
        aggregations={"eegnet": ("fedavg",)},
        model_args={"eegnet": TRAINING},
        kinds=("central", "fed_shared", "fed_fedper", "fed_local"),
        common_args=("--subjects-per-client", str(K)),
        variants=variants(calibrated()),
        space={"nodp": {"lr": LR, "batch_size": SETTINGS["batches"], "horizon": BUDGET},
               "dp": {}},
        search="staged",
        stage_keys=[["lr", "batch_size"], ["--ditto-lambda"]],
        refit_args=(),
        sweep_seeds=SWEEP_SEEDS,
        final_seeds=FINAL_SEEDS,
        name=NAME,
    )


STAGES = {"sweep1": lambda: study().sweep(0),
          "sweep2": lambda: study().sweep(1),
          "final": lambda: study().final()}
