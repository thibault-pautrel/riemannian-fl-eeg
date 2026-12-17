"""Data quantity, control of the stopping rule (SPDNet, the two smallest N).

In mi_datasize every arm reports the model of its lowest validation loss. A local model
is chosen on the validation trials of its own subject (one trial per class at N = 5),
a federated model on the validation trials of all the subjects. With few trials the two
rules differ in noise, and the comparison of local and federated training carries that
difference. Here no arm uses a validation trial during training: a fixed number of
rounds (epochs for the local models), a cosine learning rate, the last model reported.
The number of rounds is tuned with the learning rate and the batch size, for each arm,
on the validation accuracy of that last model (3 seeds), the same rule for every arm.

Arms: local, FedPer and shared head, batch norm kept on each client (FedBN), settings
of mi_datasize. If the gap between the arms is that of mi_datasize, the stopping rule
does not explain it.

    export RFL_DATASET=BNCI2014_001
    bash condor/submit_dag.sh mi_datasize_last --memory 12GB
    python -m rfl.analysis.test_loss $RFL_RESULTS/mi_BNCI2014_001_datasize_last/final
"""

from rfl.experiments.datasize import ALL_KINDS, SELECTION, scenarios, variants
from rfl.experiments.plans.mi_datasize import (DATASET, EXTEND, K_REDUCED, N_CLASSES,
                                               SETTINGS_DS)
from rfl.experiments.plans.mi_spdnet_bn_calib import (FINAL_SEEDS, LR, SETTINGS,
                                                      SWEEP_SEEDS)
from rfl.experiments.protocol import Protocol

NAME = f"mi_{DATASET}_datasize_last"
EXTEND = EXTEND                 # the rules of mi_datasize
SELECTION = SELECTION
SCENARIOS = scenarios(SETTINGS_DS["ns"][:2], [], K_REDUCED, full=False)
TRAINING = ("--optimizer", "sgd", "--stiefel", "trivialization",
            "--lr-schedule", "cosine", "--report", "last")
HORIZONS = [100, 300, 1000]     # rounds, or epochs of a local model


def study() -> Protocol:
    from rfl.experiments.plans.mi_spdnet_bn import calibrated
    bn = tuple(calibrated()) + ("--bn-recalibrate",)
    return Protocol(
        dataset=DATASET, models=("spdnet",), aggregations={"spdnet": ("projavg",)},
        model_args={"spdnet": TRAINING}, kinds=ALL_KINDS,
        variants=variants({"bn": (bn, None)}, SCENARIOS, SETTINGS["batches"], N_CLASSES),
        space={"nodp": {"lr": LR, "batch_size": SETTINGS["batches"], "horizon": HORIZONS},
               "dp": {}},
        search="staged", stage_keys=[["lr", "batch_size", "horizon"]],
        sweep_seeds=SWEEP_SEEDS, final_seeds=FINAL_SEEDS, name=NAME)


STAGES = {"sweep1": lambda: study().sweep(0), "final": lambda: study().final()}
