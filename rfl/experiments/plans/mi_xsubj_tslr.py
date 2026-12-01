"""Cross-subject study, tangent space + logistic regression reference (see mi_xsubj).

One run per fold and final seed (rfl/experiments/run_tslr.py --mode xsubj): the pooled
model of the sources, each re-centred on its own mean (Zanini et al., 2018), C chosen on
the validation subjects of the fold, each re-centred on its own trials. Then each target
is re-centred on its own trials and scored by that model, by that model refitted with
its N trials, and by a model of its N trials alone (C by cross-validation on them).
"""

from rfl.experiments import cross_subject as xs
from rfl.experiments.grid import Job
from rfl.experiments.plans.mi_spdnet_bn_calib import FINAL_SEEDS
from rfl.experiments.plans.mi_xsubj_calib import DATASET, FOLDS, NS

NAME = f"mi_{DATASET}_xsubj_tslr"


def jobs():
    return [Job(arm=f"tslr_xsubj_f{k}", entry="tslr", seed=s, hp={},
                args=["--dataset", DATASET, "--mode", "xsubj",
                      *xs.fold_args(DATASET, k, floors=False),
                      "--target-ns", *map(str, NS)])
            for k in range(len(FOLDS)) for s in FINAL_SEEDS]


STAGES = {"final": jobs}
