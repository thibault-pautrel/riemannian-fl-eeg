"""Personalisation baselines without a network (see mi_pers): per subject, tangent
space + logistic regression (its C chosen on each run's validation trials) and MDM, on
the final seeds and splits of the federated arms. Each subject's tangent space sits at
the mean of its own training covariances: it is also the re-centring reference
(Zanini et al., 2018) that the reviewers asked about."""

from rfl.experiments.grid import Job
from rfl.experiments.plans.mi_spdnet_bn_calib import DATASET, FINAL_SEEDS

NAME = f"mi_{DATASET}_pers_classical"


def jobs():
    out = []
    for clf in ("lr", "mdm"):
        for s in FINAL_SEEDS:
            out.append(Job(arm=f"{'tslr' if clf == 'lr' else 'mdm'}_local", entry="tslr",
                           seed=s, hp={}, args=["--dataset", DATASET, "--mode", "local",
                                                "--classifier", clf]))
    return out


STAGES = {"final": jobs}
