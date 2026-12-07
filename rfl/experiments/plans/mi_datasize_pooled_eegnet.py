"""Data quantity, centralised arms with the personal capacity of the FedBN arms
(EEGNet). The arms and protocol of mi_datasize_pooled, with the EEGNet of
mi_datasize_eegnet."""

from rfl.experiments.datasize import SELECTION
from rfl.experiments.plans.mi_datasize import EXTEND
from rfl.experiments.plans.mi_datasize_eegnet import BN, TRAINING
from rfl.experiments.plans.mi_datasize_pooled import NAME as _NAME, protocol

NAME = _NAME + "_eegnet"
EXTEND = EXTEND
SELECTION = SELECTION


def study():
    return protocol("eegnet", "fedavg", TRAINING, BN, NAME)


STAGES = {"sweep1": lambda: study().sweep(0), "final": lambda: study().final()}
