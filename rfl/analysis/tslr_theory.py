"""Tables of the TS+LR study of the reference point, the rotations and the number of
subjects (rfl/experiments/plans/mi_tslr_theory.py), written by rfl.analysis.paper.

    tab_tslr.tex            test accuracy (%) and test cross-entropy of each variant, per N
    tab_tslr_tests.tex      paired comparisons of the variants over the subjects, per N
    tab_tslr_subjects.tex   the arms run on M subjects, scored on the subjects of the
                            smallest M
    tslr_tests.csv          the comparisons of tab_tslr_tests.tex

A variant is local (a logistic regression per subject) or shared (one for all the
subjects). The reference point of the tangent space is the mean covariance of the
training trials of each subject, of all its trials (labels unused, marked *), or one
point for all the subjects (common reference).
"""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

VARIANTS = {"local": "Local", "local_call": "Local$^\\ast$",
            "pooled_cglobal": "Shared, common reference", "pooled": "Shared",
            "fed": "Shared, federated",
            "pooled_call": "Shared$^\\ast$", "pooled_align": "Shared, aligned",
            "pooled_call_align": "Shared$^\\ast$, aligned"}
# (arm, reference arm): the effect of the first against the second
CONTRASTS = [("pooled", "pooled_cglobal"), ("fed", "pooled"), ("pooled_align", "pooled"),
             ("pooled_call", "pooled"), ("local_call", "local"), ("local", "pooled"),
             ("local", "pooled_align")]
NAMES = ("tab_tslr", "tab_tslr_tests", "tab_tslr_subjects")
_NOTE = ("Local: a logistic regression per subject. Shared: one for all the subjects. "
         "The tangent space of a subject is taken at the mean covariance of its "
         "training trials, of all its trials with the labels unused ($\\ast$), or at "
         "one point for all the subjects (common reference). Federated: the shared "
         "regression is trained by federated averaging, no trial leaving its subject. "
         "Aligned: the tangent "
         "vectors of each subject are rotated towards a common frame.")
CAPTIONS = {
    "tab_tslr": "TS+LR, reference point and rotations: test accuracy (\\%) averaged over "
                "the subjects and, in brackets, test cross-entropy, means over the seeds, "
                "against the trials per class $N$. " + _NOTE,
    "tab_tslr_tests": "TS+LR, paired comparisons over the subjects for each $N$ (a "
                      "subject averaged over its seeds): difference of accuracy with its "
                      "Student 95\\,\\% interval, share of subjects improved, Wilcoxon "
                      "$p$-value (Holm within $N$) and difference of cross-entropy.",
    "tab_tslr_subjects": "TS+LR against the number of subjects $M$ of the study, at the "
                         "smallest $N$: accuracy (\\%) and cross-entropy on the subjects "
                         "of the smallest $M$, the same for every $M$ of a seed.",
}


def records(root: Path, dataset: str) -> Optional[pd.DataFrame]:
    """One row per run and subject: variant, N (inf: every trial), M (NaN: the main
    arms), seed, subject, acc (%), loss. None without runs."""
    from rfl.analysis.test_loss import read_runs
    final = root / f"mi_{dataset}_tslr_theory" / "final"
    runs = read_runs([str(final)]) if final.is_dir() else pd.DataFrame()
    late = sorted(set(runs.arm[runs.converged.eq(False)])) if len(runs) else []
    if late:
        print("warning: federated runs stopped at the round limit, before the "
              "tolerance: " + ", ".join(late))
    rows = []
    for r in runs.itertuples():
        m = re.fullmatch(r"tslr_(.+)_(U(\d+)|full)", r.arm)
        if not m or m.group(1) not in VARIANTS or not r.loss:
            continue
        n = float(m.group(3)) if m.group(3) else math.inf
        rows += [{"variant": m.group(1), "N": n, "M": r.M, "seed": r.seed, "subject": s,
                  "acc": 100 * a, "loss": v} for s, a, v in zip(r.subjects, r.acc, r.loss)]
    return pd.DataFrame(rows) if rows else None


def _n(n: float) -> str:
    return "all" if not np.isfinite(n) else f"{n:g}"


def _head(n: float) -> str:
    return f"$N = {n:g}$" if np.isfinite(n) else "all trials"


def table(rec: pd.DataFrame) -> List[str]:
    main = rec[rec.M.isna()]
    cell = main.groupby(["variant", "N", "seed"])[["acc", "loss"]].mean() \
               .groupby(["variant", "N"]).mean()
    ns = sorted(main.N.unique())
    lines = ["\\begin{tabular}{l" + "c" * len(ns) + "}", "\\toprule",
             "Variant & " + " & ".join(_head(n) for n in ns) + " \\\\", "\\midrule"]
    for v, label in VARIANTS.items():
        if v in cell.index.get_level_values(0):
            cells = [f"{cell.acc[v, n]:.1f} ({cell.loss[v, n]:.2f})" if (v, n) in cell.index
                     else "--" for n in ns]
            lines.append(f"{label} & " + " & ".join(cells) + " \\\\")
    return lines + ["\\bottomrule", "\\end{tabular}"]


def tests(rec: pd.DataFrame) -> pd.DataFrame:
    """Per N and contrast: the paired statistics of the accuracy (rfl.analysis.paper),
    Holm within N, and the mean difference of the cross-entropy."""
    from rfl.analysis.paper import _holm, _paired
    per = rec[rec.M.isna()].groupby(["variant", "N", "subject"])[["acc", "loss"]].mean()
    rows = []
    for n in sorted(rec.N[rec.M.isna()].unique()):
        group = []
        for a, b in CONTRASTS:
            if (a, n) not in per.index or (b, n) not in per.index:
                continue
            diff = (per.loc[(a, n)] - per.loc[(b, n)]).dropna()
            if len(diff) >= 2:
                group.append({"N": n, "arm": a, "vs": b, **_paired(diff.acc),
                              "diff_loss": diff.loss.mean()})
        rows += _holm(group)
    return pd.DataFrame(rows)


def tests_table(t: pd.DataFrame) -> List[str]:
    lines = ["\\begin{tabular}{lllrrrrr}", "\\toprule",
             "$N$ & Arm & vs & $\\Delta$ (pp) & 95\\,\\% CI & win & $p_\\mathrm{Holm}$ & "
             "$\\Delta$ loss \\\\", "\\midrule"]
    for r in t.to_dict("records"):
        q = r.get("p_holm", math.nan)
        p = "--" if not np.isfinite(q) else (f"\\textbf{{{q:.3f}}}" if q < 0.05 else f"{q:.3f}")
        lines.append(f"{_n(r['N'])} & {VARIANTS[r['arm']]} & {VARIANTS[r['vs']]} & "
                     f"{r['diff']:+.1f} & $\\pm${r['ci95']:.1f} & {r['win']:.2f} & {p} & "
                     f"{r['diff_loss']:+.3f} \\\\")
    return lines + ["\\bottomrule", "\\end{tabular}"]


def subjects_table(rec: pd.DataFrame, dataset: str) -> Optional[List[str]]:
    from rfl.data.registry import get_subjects
    from rfl.experiments.datasize import nested_subjects
    sub = rec[rec.M.notna()]
    if sub.empty:
        return None
    m_min, everyone = int(sub.M.min()), get_subjects(dataset)
    core: Dict[int, set] = {s: set(nested_subjects(everyone, s, m_min))
                            for s in sub.seed.unique()}
    sub = sub[[r.subject in core[r.seed] for r in sub.itertuples()]]
    cell = sub.groupby(["variant", "N", "M", "seed"])[["acc", "loss"]].mean() \
              .groupby(["variant", "N", "M"]).mean()
    ms = sorted(sub.M.unique())
    lines = ["\\begin{tabular}{ll" + "c" * len(ms) + "}", "\\toprule",
             "Variant & $N$ & " + " & ".join(f"$M = {int(m)}$" for m in ms) + " \\\\",
             "\\midrule"]
    for v, label in VARIANTS.items():
        for n in sorted(sub.N[sub.variant == v].unique()):
            cells = [f"{cell.acc[v, n, m]:.1f} ({cell.loss[v, n, m]:.2f})"
                     if (v, n, m) in cell.index else "--" for m in ms]
            lines.append(f"{label} & {_n(n)} & " + " & ".join(cells) + " \\\\")
    return lines + ["\\bottomrule", "\\end{tabular}"]


def write_all(root: Path, dataset: str, out: Path) -> None:
    """Write the tables of the study in `out` (nothing without runs)."""
    from rfl.analysis.paper import _write
    rec = records(root, dataset)
    if rec is None:
        return
    _write(out / "tab_tslr.tex", table(rec))
    t = tests(rec)
    if not t.empty:
        t.to_csv(out / "tslr_tests.csv", index=False)
        _write(out / "tab_tslr_tests.tex", tests_table(t))
    lines = subjects_table(rec, dataset)
    if lines:
        _write(out / "tab_tslr_subjects.tex", lines)
