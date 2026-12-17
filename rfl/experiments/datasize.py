"""Building blocks of the data-quantity plans: when does federated training beat local?

Each subject keeps N calibration trials per class (rfl/data/reduction.py). Two scenarios:

    U<N>   every subject reduced to N (uniform)
    H<N>   K subjects reduced to N, the others keep all their trials (heterogeneous:
           new users with a short calibration join a federation of data-rich users)
    full   no reduction

For each scenario, every combination of the two levels of personalisation is an arm:

    head            shared (fed_shared, and its head re-fit in the final stage),
                    personal (fed_fedper), or nothing shared (fed_local)
    normalisation   the variants of the plan, here batch norm kept on each client (bn,
                    FedBN) or shared (bnshared, federated arms only)

The arm `fed_<model>_<agg>_<head>_<norm>_<scenario>` is tuned on its own (learning rate
x batch size), selected on the validation accuracy of the reduced clients
(`reduced_val_acc`), and trains to convergence within the round budget of its plan. The
batch sizes follow N (`batch_grid`): around half a client's training set in U<N>, the
dataset batches in H<N> (one batch size for every client).

The TS+LR baseline (rfl/experiments/run_tslr.py) has no training schedule: it chooses
its regularisation inside the run, so it only runs the final seeds (`tslr_jobs`).
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

from rfl.experiments.grid import Job
from rfl.experiments.protocol import Variant

FEDERATED = ("fed_shared", "fed_fedper")
ALL_KINDS = ("fed_shared", "fed_fedper", "fed_local")
SELECTION = {"metric": "reduced_val_acc"}


def scenarios(ns: Sequence[int], hetero_ns: Sequence[int], k_reduced: int,
              full: bool = True) -> List[Tuple[str, List[str], Optional[int], bool]]:
    """(name, arguments, N, heterogeneous) of every scenario (module docstring)."""
    out = [(f"U{n}", ["--train-trials-per-class", str(n)], n, False) for n in ns]
    if full:
        out.append(("full", [], None, False))
    out += [(f"H{n}", ["--train-trials-per-class", str(n), "--reduced-subjects",
                       str(k_reduced)], n, True) for n in hetero_ns]
    return out


def batch_grid(n: int, n_classes: int, val_fraction: float = 0.2) -> List[int]:
    """[b, b/2, 2b], b the power of two nearest below half a client's training set."""
    b = 2 ** int(math.floor(math.log2(max(4.0, n_train(n, n_classes, val_fraction) / 2))))
    return [b, max(2, b // 2), 2 * b]


def n_train(n: int, n_classes: int, val_fraction: float = 0.2) -> int:
    """Training trials of a client reduced to N trials per class (rfl/data/reduction.py)."""
    v = 0 if n < 2 else min(n - 1, max(1, int(round(val_fraction * n))))
    return n_classes * (n - v)


def extend_rules(base: Dict[str, Dict], n_classes: int):
    """EXTEND of a data-quantity plan: `base`, with the batch size of a U<N> arm bounded
    by the client's training set (a larger batch gives the same runs)."""
    import re

    def rules(arm: str) -> Dict[str, Dict]:
        m = re.search(r"_U(\d+)$", arm)
        if not m or "batch_size" not in base:
            return base
        cap = 2 ** math.ceil(math.log2(max(2, n_train(int(m.group(1)), n_classes))))
        return {**base, "batch_size": {**base["batch_size"],
                                       "max": min(cap, base["batch_size"].get("max", cap))}}
    return rules


def variants(norms: Dict[str, Tuple[Sequence[str], Optional[Sequence[str]]]],
             scens, full_batches: Sequence[int], n_classes: int) -> Dict[str, Variant]:
    """One Variant per (normalisation, scenario), named <norm>_<scenario>.

    `norms` maps a name to (arguments, arm kinds or None for every kind).
    """
    out = {}
    for sname, sargs, n, hetero in scens:
        batches = (list(full_batches) if (n is None or hetero)
                   else batch_grid(n, n_classes))
        space = {"batch_size": batches}
        for norm, (args, kinds) in norms.items():
            out[f"{norm}_{sname}"] = Variant(args=tuple(args) + tuple(sargs), kinds=kinds,
                                             space=dict(space))
    return out


def nested_subjects(subjects: Sequence[int], seed: int, m: int) -> List[int]:
    """The first m subjects of a permutation drawn with `seed`, sorted. For a given seed
    the m subjects are among the 2m (plans/mi_tslr_theory.py)."""
    import numpy as np
    perm = np.random.default_rng([int(seed), 15485863]).permutation(list(subjects))
    return sorted(int(s) for s in perm[:m])


def tslr_jobs(data_args: Sequence[str], scens, seeds: Sequence[int],
              extra: Sequence[str] = ()) -> List[Job]:
    """Final runs of the TS+LR baseline, local and pooled, for every scenario."""
    jobs = []
    for sname, sargs, _, _ in scens:
        for mode in ("local", "pooled"):
            for s in seeds:
                jobs.append(Job(arm=f"tslr_{mode}_{sname}", entry="tslr", seed=s, hp={},
                                args=[*data_args, *extra, *sargs, "--mode", mode]))
    return jobs
