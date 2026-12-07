"""Data quantity, centralised arms with the personal capacity of the FedBN arms (SPDNet).

The federated arms of mi_datasize keep a batch norm on each client (FedBN), with a
personal head (FedPer) or a shared one. These arms train one model on the pooled trials
of every subject, with the same personal parts (rfl/federated/domains.py, --pooled):

    pooled_hsubj_bn   a head and a batch norm per subject: matched to FedPer + FedBN
    pooled_bn         a batch norm per subject, a shared head: matched to the shared
                      head + FedBN

The difference with the federated arm of the same N is the cost of the federation at
that data quantity. Scenarios, batch sizes, tuning, selection and training: those of
mi_datasize (a step holds sub-batches of distinct subjects, rfl/federated/client.py:
train_steps). No head re-fit: the head is already personal, or shared on purpose.
EEGNet: mi_datasize_pooled_eegnet. One DAG for both:

    export RFL_DATASET=BNCI2014_001
    bash condor/submit_dag.sh mi_datasize_pooled --memory 12GB
    python -m rfl.analysis.paper BNCI2014_001          # rows "Centralised" of tab_datasize

Cost per dataset (BNCI2014_001, 5 scenarios): 10 arms x (36 sweep runs + 10 final
seeds) per network, plus the extensions.
"""

from rfl.experiments.datasize import SELECTION, variants
from rfl.experiments.plans import mi_datasize as _DS
from rfl.experiments.plans.mi_datasize import DATASET, EXTEND, N_CLASSES, SCENARIOS
from rfl.experiments.plans.mi_spdnet_bn_calib import (BUDGET, FINAL_SEEDS, LR, SETTINGS,
                                                      SWEEP_SEEDS, TRAINING)
from rfl.experiments.protocol import Protocol

NAME = f"mi_{DATASET}_datasize_pooled"
EXTEND = EXTEND                 # the rules of mi_datasize
SELECTION = SELECTION
POOLED = ("--pooled", "--bn-scope", "subject")
HSUBJ = ("--head-scope", "subject")


def norms(bn: tuple) -> dict:
    """The two centralised arms (docstring), named so that rfl/analysis/datasize.py
    reads their normalisation (bn) and scenario from the arm."""
    return {"pooled_hsubj_bn": (bn + POOLED + HSUBJ, None), "pooled_bn": (bn + POOLED, None)}


def protocol(model: str, aggregation: str, training: tuple, bn: tuple, name: str
             ) -> Protocol:
    return Protocol(
        dataset=DATASET, models=(model,), aggregations={model: (aggregation,)},
        model_args={model: training}, kinds=("fed_shared",),
        variants=variants(norms(bn), SCENARIOS, SETTINGS["batches"], N_CLASSES),
        space={"nodp": {"lr": LR, "batch_size": SETTINGS["batches"], "horizon": BUDGET},
               "dp": {}},
        search="staged", stage_keys=[["lr", "batch_size"]], refit_args=(),
        sweep_seeds=SWEEP_SEEDS, final_seeds=FINAL_SEEDS, name=name)


def study() -> Protocol:
    from rfl.experiments.plans.mi_spdnet_bn import calibrated
    return protocol("spdnet", "projavg", TRAINING,
                    tuple(calibrated()) + ("--bn-recalibrate",), NAME)


STAGES = {"sweep1": lambda: study().sweep(0), "final": lambda: study().final()}
PIPELINE = [
    list(_DS.PIPELINE[:3]) + [("mi_datasize_pooled", "sweep1"),
                              ("mi_datasize_pooled", "final")],
    [("mi_datasize_pooled_eegnet", "sweep1"), ("mi_datasize_pooled_eegnet", "final")],
]
