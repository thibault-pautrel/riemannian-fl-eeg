"""Cross-subject study, tangent space + logistic regression reference (see mi_xsubj).

One run per fold and final seed (rfl/experiments/run_tslr.py --mode loso), on the folds
of mi_xsubj: the pooled model of the sources, each re-centred on its own mean (Zanini et
al., 2018), then each target re-centred on its own trials, scored by that model, by that
model refitted with its N trials, and by a model of its N trials alone.
"""

from rfl.experiments.grid import Job
from rfl.experiments.plans.mi_xsubj_calib import DATASET, FOLDS, NS
from rfl.experiments.plans.mi_spdnet_bn_calib import FINAL_SEEDS

NAME = f"mi_{DATASET}_xsubj_tslr"


def jobs():
    return [Job(arm=f"tslr_loso_f{k}", entry="tslr", seed=s, hp={},
                args=["--dataset", DATASET, "--mode", "loso",
                      "--target-subjects", *map(str, targets),
                      "--target-ns", *map(str, NS)])
            for k, targets in enumerate(FOLDS) for s in FINAL_SEEDS]


STAGES = {"final": jobs}
