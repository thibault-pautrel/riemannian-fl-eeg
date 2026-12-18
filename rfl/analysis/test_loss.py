"""Test accuracy and cross-entropy of the final runs of a study, per arm.

    python -m rfl.analysis.test_loss $RFL_RESULTS/mi_BNCI2014_001_datasize/final \\
        $RFL_RESULTS/mi_BNCI2014_001_tslr_theory/final --out loss_BNCI2014_001.csv

Each run gives the test accuracy (%) and the test cross-entropy of its reported model
(final_metrics of fl_results.json), as means over its clients, or over its subjects for
a run with one client of every subject. A run without per-client losses (the networks)
gives the loss pooled over the test trials (global_test_loss). Per arm: mean and
standard deviation over the seeds.

Arms named <arm>_m<M> hold M subjects, nested for a given seed (plans/mi_tslr_theory.py).
They are scored on the subjects of the smallest M of the arm, so that the rows of an arm
compare the same subjects.
"""

from __future__ import annotations

import argparse
import json
import os
import re
from typing import Iterable, List, Optional

import numpy as np
import pandas as pd

from rfl.analysis.results import _arm_of, find_result_files


def read_runs(roots: Iterable[str]) -> pd.DataFrame:
    """One row per federated-format run: arm, M (or None), seed, dataset, per client
    its subject, test accuracy and test loss (None without per-client losses), and
    `converged` (federated TS+LR: the rounds met the tolerance, else None)."""
    rows = []
    for path in find_result_files(roots):
        if os.path.basename(path) != "fl_results.json":
            continue
        with open(path) as f:
            res = json.load(f)
        final, cfg = res.get("final_metrics") or {}, res.get("config") or {}
        subjects = [s[0] if len(s) == 1 else None
                    for s in (res.get("fl_info") or {}).get("client_subjects") or []]
        acc = final.get("per_client_test_acc") or []
        per_subject = final.get("per_subject_test_acc") or {}
        if len(acc) == 1 and per_subject:       # one client of every subject
            subjects, acc = [int(s) for s in per_subject], list(per_subject.values())
        m = re.fullmatch(r"(.*)_m(\d+)", _arm_of(path) or "")
        rows.append({"arm": m.group(1) if m else _arm_of(path),
                     "M": int(m.group(2)) if m else None, "seed": cfg.get("seed"),
                     "dataset": cfg.get("dataset"), "subjects": subjects, "acc": acc,
                     "loss": final.get("per_client_test_loss"),
                     "global_loss": final.get("global_test_loss"),
                     "converged": ((res.get("tslr") or {}).get("fed") or {}).get("converged")})
    return pd.DataFrame(rows)


def _score(r: pd.Series, core: Optional[set]) -> pd.Series:
    """Accuracy (%) and loss of a run, on the subjects of `core` when given."""
    keep = [i for i, s in enumerate(r.subjects) if core is None or s in core]
    acc = 100 * float(np.mean([r.acc[i] for i in keep])) if keep else np.nan
    if r.loss:
        loss = float(np.mean([r.loss[i] for i in keep])) if keep else np.nan
    else:
        loss = r.global_loss if core is None and r.global_loss is not None else np.nan
    return pd.Series({"acc": acc, "loss": loss})


def table(runs: pd.DataFrame) -> pd.DataFrame:
    """Per arm (and M): number of seeds, mean and standard deviation of the accuracy and
    of the loss over the seeds."""
    from rfl.data.registry import get_subjects
    from rfl.experiments.datasize import nested_subjects
    m_min = runs.dropna(subset=["M"]).groupby("arm").M.min()

    def core(r) -> Optional[set]:
        if pd.isna(r.M):
            return None
        return set(nested_subjects(get_subjects(r.dataset), r.seed, int(m_min[r.arm])))

    scores = runs.apply(lambda r: _score(r, core(r)), axis=1)
    t = pd.concat([runs[["arm", "M", "seed"]], scores], axis=1)
    g = t.groupby(["arm", "M"], dropna=False)
    out = g.agg(seeds=("seed", "nunique"), acc=("acc", "mean"), acc_sd=("acc", "std"),
                loss=("loss", "mean"), loss_sd=("loss", "std")).reset_index()
    return out.sort_values(["arm", "M"], na_position="first").reset_index(drop=True)


def main(argv: Optional[List[str]] = None) -> pd.DataFrame:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("roots", nargs="+", help="folders of final runs")
    p.add_argument("--out", default=None, help="CSV file of the table")
    a = p.parse_args(argv)
    runs = read_runs(a.roots)
    if runs.empty:
        raise SystemExit(f"no fl_results.json under {a.roots}")
    t = table(runs)
    print(t.to_string(index=False, na_rep="", float_format=lambda v: f"{v:.3f}"))
    if a.out:
        t.to_csv(a.out, index=False)
        print(f"written: {a.out}")
    return t


if __name__ == "__main__":
    main()
