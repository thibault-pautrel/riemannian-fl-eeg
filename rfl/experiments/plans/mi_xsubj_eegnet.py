"""Cross-subject study (EEGNet): the protocol of mi_xsubj with EEGNet.

Same folds, validation subjects, nested tuning, seeds and target adaptation as mi_xsubj,
FedAvg, Adam, the per-trial normalisation over all channels (per_trial_global), the
momentum of the BatchNorm from mi_xsubj_eegnet_calib. One subject per
client. Arms of fold k:

    central_eegnet_bn_f<k>                    centralised on the sources
    central_eegnet_ea_f<k>                    the same, with Euclidean alignment
    fed_eegnet_fedavg_<h>_bn_k1_f<k>          FedBN
    fed_eegnet_fedavg_<h>_ea_k1_f<k>          FedBN, with Euclidean alignment
    fed_eegnet_fedavg_<h>_bnshared_k1_f<k>    shared BatchNorm

Euclidean alignment (He & Wu, 2019; --euclidean-alignment) whitens the raw trials of
each subject by the mean spatial covariance of its training trials (a new subject: of
all its unlabeled trials). It is the Euclidean counterpart of the re-centring of
SPDNet's input batch norm and of TS+LR.

    export RFL_DATASET=BNCI2014_001
    bash condor/submit_dag.sh mi_xsubj --memory 12GB      # this plan is its EEGNet chain
"""

from rfl.experiments import cross_subject as xs
from rfl.experiments.plans.mi_spdnet_bn_calib import BUDGET, FINAL_SEEDS, SETTINGS
from rfl.experiments.plans.mi_xsubj import (ARM_SEEDS, EXTEND, HEAD_KINDS, HEADS,
                                            RECALIBRATE, target_group)
from rfl.experiments.plans.mi_xsubj_calib import DATASET, FOLDS, LR, NS
from rfl.experiments.plans.mi_xsubj_eegnet_calib import TRAINING, calibrated
from rfl.experiments.protocol import Protocol, Variant

NAME = f"mi_{DATASET}_xsubj_eegnet"
EXTEND = EXTEND


def fold_variants(k: int) -> dict:
    fed_kinds = tuple(HEAD_KINDS[h] for h in HEADS)
    bn, one = calibrated(k), ("--subjects-per-client", "1")
    ea = ("--euclidean-alignment",)
    out = {f"bn_f{k}": Variant(args=bn + RECALIBRATE + target_group(k), kinds=("central",)),
           f"ea_f{k}": Variant(args=bn + ea + RECALIBRATE + target_group(k),
                               kinds=("central",)),
           f"bn_k1_f{k}": Variant(args=bn + RECALIBRATE + one + target_group(k),
                                  kinds=fed_kinds),
           f"ea_k1_f{k}": Variant(args=bn + ea + RECALIBRATE + one + target_group(k),
                                  kinds=fed_kinds),
           f"bnshared_k1_f{k}": Variant(args=bn + RECALIBRATE + one + ("--no-fedbn",)
                                        + target_group(k), kinds=fed_kinds)}
    return out


def study() -> Protocol:
    variants = {}
    for k in range(len(FOLDS)):
        variants.update(fold_variants(k))
    return Protocol(
        dataset=DATASET, models=("eegnet",), aggregations={"eegnet": ("fedavg",)},
        model_args={"eegnet": TRAINING},
        kinds=("central", *sorted({HEAD_KINDS[h] for h in HEADS})),
        variants=variants,
        space={"nodp": {"lr": LR, "batch_size": SETTINGS["batches"], "horizon": BUDGET},
               "dp": {}},
        search="staged", stage_keys=[["lr", "batch_size"]], refit_args=(),
        sweep_seeds=ARM_SEEDS, final_seeds=FINAL_SEEDS, name=NAME)


STAGES = {"sweep1": lambda: study().sweep(0),
          "final": lambda: xs.with_target_ns(study().final(), NS)}
