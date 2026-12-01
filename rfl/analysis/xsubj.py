"""Tables and paired tests of the cross-subject study with multi-subject clients.

    python -m rfl.analysis.xsubj $RFL_RESULTS/mi_PhysionetMI_xsubj/final --out xsubj_PhysionetMI

Reads the final runs of rfl/experiments/plans/mi_xsubj.py. The unit is the test
accuracy of one target subject. Every subject is a target once per seed, in its fold. A
seed enters a mean only when every target subject has a result for it (rfl/analysis/
loso.py, `complete`): the tables average over the subjects, then give the mean and the
standard deviation over the seeds.

A row of the long table is one (run, target, N, stats, head):

    source   central | shared | fedper | local (the target alone on its N trials)
    input    bn | inbn (input batch norm)
    k        subjects per source client (0 for the central and local arms)
    train    client | subject: the running statistics of the sources, per client or
             per subject (--bn-per-subject)
    stats    none | pool | client | labeled: the statistics given to the target
    head     shared | shared_ft | local | scratch

Writes <out>_long.csv, <out>_summary.csv, <out>_tests.csv and <out>_tables.tex (one
table per N, rows the source arms, columns the adaptations). The paired tests
(Wilcoxon signed-rank over the target subjects, accuracies averaged over the seeds,
Holm within each comparison and N) vary one factor at a time, the others equal:

    input     inbn - bn
    train     subject - client (k > 1)
    k         5 - 1 (statistics per client)
    stats     client - pool (the target's statistics: its whole new client, or itself)
"""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path
from typing import List, Optional, Sequence

import numpy as np
import pandas as pd

KEY = ["source", "input", "k", "train", "stats", "head"]
FACTORS = {"input": ("inbn", "bn"), "train": ("subject", "client"), "k": (5, 1),
           "stats": ("client", "pool")}
SOURCES = {"central": "Centralised", "shared": "Shared head", "fedper": "FedPer",
           "local": "Local from scratch"}
HEADS = {"shared": "as trained", "shared_ft": "refitted", "local": "new",
         "scratch": ""}


def _fold(arm: str) -> Optional[int]:
    m = re.search(r"_f(\d+)$", arm)
    return int(m.group(1)) if m else None


def records(root: str) -> pd.DataFrame:
    """The long table of the module docstring, accuracies in %."""
    rows = []
    for path in sorted(Path(root).rglob("*_results.json")):
        if path.name not in ("fl_results.json", "centralized_results.json"):
            continue
        res = json.loads(path.read_text())
        if res.get("diverged"):
            continue
        cfg = res.get("config") or {}
        arm = path.parent.parent.parent.name
        central = path.name == "centralized_results.json"
        if central:
            source = "central"
        elif cfg.get("fl_local_only"):
            source = "local"
        else:
            source = "fedper" if cfg.get("fl_local_fc") else "shared"
        base = {"arm": arm, "fold": _fold(arm), "seed": int(cfg.get("seed", -1)),
                "source": source,
                "input": "inbn" if cfg.get("spdnet_input_batch_norm") else "bn",
                "k": 0 if source in ("central", "local") else
                int(cfg.get("fl_subjects_per_client", 1)),
                "train": "subject" if cfg.get("fl_bn_per_subject") else "client"}
        tm = res.get("target_metrics")
        if tm:
            group = {s: i for i, g in enumerate(tm.get("groups") or []) for s in g}
            for x in tm["records"]:
                rows.append({**base, "subject": int(x["subject"]),
                             "group": group.get(int(x["subject"])), "n": int(x["n"]),
                             "stats": x["stats"], "head": x["head"],
                             "acc": 100 * x["acc"]})
        elif source == "local" and cfg.get("target_subjects"):
            subs = (res.get("fl_info") or {}).get("client_subjects") or []
            accs = (res.get("final_metrics") or {}).get("per_client_test_acc") or []
            for s, a in zip(subs, accs):
                rows.append({**base, "subject": int(s[0]), "group": None,
                             "n": int(cfg.get("train_trials_per_class") or 0),
                             "stats": "", "head": "scratch", "acc": 100 * a})
    cols = ["arm", "fold", "seed", *KEY, "n", "subject", "group", "acc"]
    return pd.DataFrame(rows, columns=cols)


def complete(rec: pd.DataFrame) -> pd.DataFrame:
    """The rows of each (curve, N, seed) that covers every target subject."""
    n_all = rec.subject.nunique()
    size = rec.groupby(KEY + ["n", "seed"]).subject.transform("nunique")
    gone = rec[size < n_all].drop_duplicates(KEY + ["n", "seed"])
    if len(gone):
        print(f"warning: {len(gone)} (curve, N, seed) without every target subject left "
              "out of the means")
    return rec[size == n_all]


def summary(rec: pd.DataFrame) -> pd.DataFrame:
    """Mean over the subjects per seed, then mean, std and count over the seeds."""
    by_seed = complete(rec).groupby(KEY + ["n", "seed"]).acc.mean().reset_index()
    s = by_seed.groupby(KEY + ["n"]).acc.agg(["mean", "std", "count"]).reset_index()
    return s


def per_subject(rec: pd.DataFrame) -> pd.Series:
    """Accuracy of each target subject averaged over the complete seeds."""
    return complete(rec).groupby(KEY + ["n", "subject"]).acc.mean()


def paired_tests(rec: pd.DataFrame, min_pairs: int = 6) -> pd.DataFrame:
    """The paired tests of the module docstring."""
    from scipy.stats import wilcoxon

    from rfl.analysis.stats import holm_bonferroni, rank_biserial
    ps = per_subject(rec)
    curves = ps.reset_index()[KEY + ["n"]].drop_duplicates()
    rows = []
    for factor, (level, ref) in FACTORS.items():
        for c in curves[curves[factor] == level].itertuples(index=False):
            a = c._asdict()
            if factor == "train" and a["k"] <= 1:
                continue
            if factor == "k" and a["train"] != "client":
                continue
            b = {**a, factor: ref}
            ka, kb = tuple(a[x] for x in KEY + ["n"]), tuple(b[x] for x in KEY + ["n"])
            if kb not in set(map(tuple, curves.to_numpy().tolist())):
                continue
            va, vb = ps.loc[ka], ps.loc[kb]
            common = sorted(set(va.index) & set(vb.index))
            d = va.loc[common].to_numpy() - vb.loc[common].to_numpy()
            p = math.nan
            if len(common) >= min_pairs:
                try:
                    p = float(wilcoxon(d, zero_method="wilcox").pvalue)
                except ValueError:                     # every difference is zero
                    p = 1.0
            rows.append({"factor": factor, **{x: a[x] for x in KEY + ["n"]},
                         "vs": ref, "n_subjects": len(common),
                         "mean_diff": float(d.mean()) if len(d) else math.nan,
                         "win_rate": float(np.mean(d > 0)) if len(d) else math.nan,
                         "rank_biserial": rank_biserial(d) if len(d) else math.nan,
                         "p_value": p})
    t = pd.DataFrame(rows)
    if t.empty:
        return t
    t["p_holm"] = math.nan
    for _, g in t.groupby(["factor", "n"]):
        ok = g.p_value.notna()
        if ok.any():
            t.loc[g.index[ok], "p_holm"] = holm_bonferroni(g.p_value[ok].tolist())
    return t


def _arm_label(r) -> str:
    if r.source in ("central", "local"):
        return SOURCES[r.source] + (" (input BN)" if r.input == "inbn" else "")
    stats = ", BN per subject" if r.train == "subject" else ""
    inp = ", input BN" if r.input == "inbn" else ""
    return f"{SOURCES[r.source]}, $k={r.k}${stats}{inp}"


def tables(s: pd.DataFrame, caption: str) -> List[str]:
    """One LaTeX table per N: rows the source arms, columns the adaptations."""
    out = []
    for n, g in s.groupby("n"):
        g = g.assign(arm=[_arm_label(r) for r in g.itertuples()],
                     adapt=[f"{r.stats} / {HEADS.get(r.head, r.head)}".strip(" /")
                            for r in g.itertuples()],
                     cell=[f"{r.mean:.1f} $\\pm$ {r.std:.1f}" if r.count > 1
                           else f"{r.mean:.1f}" for r in g.itertuples()])
        pv = g.pivot_table(index="arm", columns="adapt", values="cell", aggfunc="first",
                           sort=False).fillna("--")
        cols = list(pv.columns)
        out += ["\\begin{table}[h]", "\\centering", "\\small",
                "\\begin{tabular}{l" + "c" * len(cols) + "}", "\\toprule",
                "Source arm & " + " & ".join(cols) + " \\\\", "\\midrule"]
        out += [f"{arm} & " + " & ".join(pv.loc[arm]) + " \\\\" for arm in pv.index]
        out += ["\\bottomrule", "\\end{tabular}",
                f"\\caption{{{caption} $N={n}$ trials per class (statistics / head).}}",
                "\\end{table}", ""]
    return out


def main(argv: Optional[Sequence[str]] = None) -> None:
    p = argparse.ArgumentParser(description="Cross-subject study (mi_xsubj): tables "
                                            "and paired tests.")
    p.add_argument("root", help="final folder of the study")
    p.add_argument("--out", required=True, help="prefix of the output files")
    a = p.parse_args(argv)
    rec = records(a.root)
    if rec.empty:
        raise SystemExit(f"no target result under {a.root}")
    s, t = summary(rec), paired_tests(rec)
    rec.to_csv(f"{a.out}_long.csv", index=False)
    s.to_csv(f"{a.out}_summary.csv", index=False)
    t.to_csv(f"{a.out}_tests.csv", index=False)
    Path(f"{a.out}_tables.tex").write_text("\n".join(tables(
        s, "Test accuracy (\\%) of the target subjects, mean $\\pm$ std over the seeds,")))
    print(f"{len(rec)} rows, {rec.subject.nunique()} target subjects -> {a.out}_*")


if __name__ == "__main__":
    main()
