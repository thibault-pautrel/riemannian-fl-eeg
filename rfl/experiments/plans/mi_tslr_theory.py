"""TS+LR as a test bench: reference point, rotations and number of subjects.

Tangent space + logistic regression is a convex problem with an exact minimiser: the
cleanest place to test what the reference point of the tangent space, the rotations
between subjects and the number of subjects change (rfl/experiments/run_tslr.py). Arms
tslr_<variant>_<scenario>, for every scenario of mi_datasize, on the final seeds:

    local               a model per subject, tangent space at the mean of its training
                        trials
    local_call          the same, at the mean of all its trials (labels unused)
    pooled              one model, each subject re-centred on its training mean
    fed                 the pooled model trained by federated averaging: no trial leaves
                        its subject, and the re-centring is local
    pooled_call         one model, each subject re-centred on the mean of all its trials
    pooled_cglobal      one model, one tangent space for all the subjects: no re-centring
    pooled_align        pooled, then the rotations of the subjects aligned
    pooled_call_align   pooled_call, then the rotations aligned

Number of subjects, arms tslr_<variant>_<scenario>_m<M>: at the two smallest N, the
variants local, pooled and pooled_align on M subjects, nested for a given seed
(rfl/experiments/datasize.py:nested_subjects). The analysis scores every M on the
subjects of the smallest M.

Every arm chooses C on the validation cross-entropy (--C-select loss), since the test
cross-entropy is read next to the accuracy, from a grid that reaches lower than the
default one: with 64 channels and few trials the best C is below 0.01. The arms of
mi_datasize_tslr choose C on the validation accuracy, from the default grid: their
accuracies can differ from those of local and pooled here.

    export RFL_DATASET=Cho2017
    bash condor/submit_dag.sh mi_tslr_theory --memory 12GB
    python -m rfl.analysis.test_loss $RFL_RESULTS/mi_Cho2017_tslr_theory/final
"""

from rfl.data.registry import get_subjects
from rfl.experiments.datasize import nested_subjects
from rfl.experiments.grid import Job
from rfl.experiments.plans.mi_datasize import DATASET, SCENARIOS
from rfl.experiments.plans.mi_spdnet_bn_calib import FINAL_SEEDS

NAME = f"mi_{DATASET}_tslr_theory"
VARIANTS = {
    "local": ("--mode", "local"),
    "local_call": ("--mode", "local", "--centre", "all"),
    "pooled": ("--mode", "pooled"),
    "fed": ("--mode", "fed"),
    "pooled_call": ("--mode", "pooled", "--centre", "all"),
    "pooled_cglobal": ("--mode", "pooled", "--centre", "global"),
    "pooled_align": ("--mode", "pooled", "--align"),
    "pooled_call_align": ("--mode", "pooled", "--centre", "all", "--align"),
}
SUBJECTS = get_subjects(DATASET)
SIZES = [m for m in (5, 10, 20, 40, 80) if m < len(SUBJECTS)] + [len(SUBJECTS)]
SIZE_VARIANTS = ("local", "pooled", "pooled_align")
SIZE_SCENARIOS = SCENARIOS[:2]                  # the two smallest N
C_GRID = "0.0001,0.001,0.01,0.1,1,10,100"


def _job(arm: str, seed: int, args) -> Job:
    return Job(arm=arm, entry="tslr", seed=seed, hp={},
               args=["--dataset", DATASET, "--C-select", "loss", "--C-grid", C_GRID,
                     *args])


def jobs() -> list:
    out = [_job(f"tslr_{v}_{name}", s, [*sargs, *vargs])
           for name, sargs, _, _ in SCENARIOS for v, vargs in VARIANTS.items()
           for s in FINAL_SEEDS]
    out += [_job(f"tslr_{v}_{name}_m{m}", s,
                 [*sargs, *VARIANTS[v], "--subjects",
                  *map(str, nested_subjects(SUBJECTS, s, m))])
            for name, sargs, _, _ in SIZE_SCENARIOS for m in SIZES for v in SIZE_VARIANTS
            for s in FINAL_SEEDS]
    return out


STAGES = {"final": jobs}
