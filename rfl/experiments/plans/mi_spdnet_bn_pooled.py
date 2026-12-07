"""Batch-norm study, pooled reference with statistics per subject (SPDNet and EEGNet).

The centralised reference of the batch-norm study (mi_spdnet_bn, mi_eegnet_bn) has one
batch norm for all the subjects, while FedBN normalises each subject (client) on its
own. "Federated against centralised" then also compares per-subject normalisation
against a shared one. This reference removes that confound: every subject pooled in one
client (--subjects-per-client n), one batch norm per subject (--bn-per-subject), a
shared head. It is the centralised model with domain-specific batch norm (Kobler et
al., NeurIPS 2022), trained as the other arms of the study (the calibrated settings of
mi_spdnet_bn_calib and mi_eegnet_bn_calib, learning rate x batch size tuned, 10 final
seeds). Each subject is scored with its own statistics; the result file records the
accuracy of each subject (final_metrics.per_subject_test_acc).

Arms: fed_spdnet_projavg_shared_bn_pooled, fed_eegnet_fedavg_shared_bn_pooled. The
calibrations come from mi_study (finished): the DAG only adds these runs.

    export RFL_DATASET=BNCI2014_001
    bash condor/submit_dag.sh mi_spdnet_bn_pooled --memory 12GB

Within subject, mi_pers supersedes it: its pooled arms keep the parameters and the
statistics of the batch norm per subject, with a shared head or a head per subject, and
rfl.analysis.paper reads them (block "centralised" of tab_bn), not this plan.
"""

from rfl.data.registry import get_subjects
from rfl.experiments.plans import mi_spdnet_bn
from rfl.experiments.plans.mi_spdnet_bn_calib import (
    BUDGET, DATASET, EXTEND, FINAL_SEEDS, LR, SETTINGS, SWEEP_SEEDS, TRAINING)
from rfl.experiments.protocol import Protocol, Variant

NAME = f"mi_{DATASET}_bn_pooled"
POOLED = ("--subjects-per-client", str(len(get_subjects(DATASET))), "--bn-per-subject")
EXTEND = EXTEND


def study() -> Protocol:
    return Protocol(
        dataset=DATASET, models=("spdnet",), aggregations={"spdnet": ("projavg",)},
        model_args={"spdnet": TRAINING}, kinds=("fed_shared",),
        variants={"bn_pooled": Variant(args=mi_spdnet_bn.calibrated() + POOLED)},
        space={"nodp": {"lr": LR, "batch_size": SETTINGS["batches"], "horizon": BUDGET},
               "dp": {}},
        search="staged", stage_keys=[["lr", "batch_size"]],
        refit_args=(),         # --bn-per-subject refuses a head re-fit
        sweep_seeds=SWEEP_SEEDS, final_seeds=FINAL_SEEDS, name=NAME)


STAGES = {"sweep1": lambda: study().sweep(0), "final": lambda: study().final()}
PIPELINE = [
    [("mi_spdnet_bn_pooled", "sweep1"), ("mi_spdnet_bn_pooled", "final")],
    [("mi_eegnet_bn_pooled", "sweep1"), ("mi_eegnet_bn_pooled", "final")],
]
