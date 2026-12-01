"""Tables and paired tests of the cross-subject study with multi-subject clients.

    python -m rfl.analysis.xsubj $RFL_RESULTS/mi_PhysionetMI_xsubj/final --out xsubj_PhysionetMI

Reads the final runs of rfl/experiments/plans/mi_xsubj.py. The unit is a target
subject: its test accuracy is averaged over the seeds it has, then the subjects are
averaged. A diverged run (or a missing one) removes one seed of the subjects of its
fold only, and the tables count the diverged runs of each arm. The reader stops on two
result folders of the same arm and seed (an earlier selection left in the final stage),
and warns when subjects of the dataset have no result.

A row of the long table is one (run, target, N, stats, head):

    source   central | pooled (the sources in one client, statistics per subject) |
             shared | fedper | local (the target alone on its N trials)
    input    bn | inbn (input batch norm)
    k        subjects per source client: '1', '5', 'all' (pooled), '-' (central, local)
    train    client | subject: running statistics of the sources per client or per
             subject (--bn-per-subject)
    stats    none | pool | client | labeled: the statistics given to the target
    head     shared | shared_ft | local | scratch

Primary adaptation (`PRIMARY`): without labels (N = 0) the statistics of the target's
pool and the shared head; with N labeled trials per class, the statistics of these
trials and a new head. The paired tests compare, at the primary adaptation (or between
'client' and 'pool' for the statistics), one factor at a time:

    input     inbn - bn
    train     subject - client (k > 1)
    k         5 - 1 (statistics per client)
    stats     client - pool, every arm and head
    pooled    federated arm - pooled arm of the same input
    central   federated arm - centralised (input bn)
    scratch   arm - target alone on its N trials (N > 0)

Wilcoxon signed-rank over the target subjects (accuracies averaged over the seeds),
Holm within each comparison and N. The subjects of a fold share their trained models, so
the table also gives the share of folds whose mean difference is positive.

Writes <out>_long.csv, <out>_summary.csv, <out>_tests.csv and <out>_tables.tex (one
table per N: rows the source arms, columns the adaptations).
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

ARM = ["source", "input", "k", "train"]
KEY = ARM + ["stats", "head"]
PRIMARY = {True: ("labeled", "local"), False: ("pool", "shared")}    # N > 0, N = 0
SOURCES = {"central": "Centralised", "pooled": "Pooled, BN per subject",
           "shared": "Shared head", "fedper": "FedPer", "local": "Target alone"}
STATS_ORDER = ["none", "pool", "client", "labeled", ""]
HEADS = {"shared": "as trained", "shared_ft": "refitted", "local": "new",
         "scratch": "from scratch"}


def _fold(arm: str) -> Optional[int]:
    m = re.search(r"_f(\d+)$", arm)
    return int(m.group(1)) if m else None


def _arm(cfg: dict, res: dict, central: bool) -> dict:
    """The arm columns of a run (module docstring)."""
    if central:
        source, k = "central", "-"
    elif cfg.get("fl_local_only"):
        source, k = "local", "-"
    elif len((res.get("fl_info") or {}).get("client_subjects") or [0, 0]) == 1:
        source, k = "pooled", "all"
    else:
        source = "fedper" if cfg.get("fl_local_fc") else "shared"
        k = str(cfg.get("fl_subjects_per_client", 1))
    return {"source": source, "k": k,
            "input": "inbn" if cfg.get("spdnet_input_batch_norm") else "bn",
            "train": "subject" if cfg.get("fl_bn_per_subject") else "client"}


def records(root: str):
    """(long table of the module docstring, accuracies in %; one row per diverged run)."""
    rows, diverged, seen = [], [], {}
    for path in sorted(Path(root).rglob("*_results.json")):
        if path.name not in ("fl_results.json", "centralized_results.json"):
            continue
        res = json.loads(path.read_text())
        cfg = res.get("config") or {}
        arm, seed = path.parent.parent.parent.name, int(cfg.get("seed", -1))
        if (arm, seed) in seen:
            raise SystemExit(f"two results of {arm} seed {seed}: {seen[arm, seed]} and "
                             f"{path.parent}. Move the older selection out of the final "
                             "stage.")
        seen[arm, seed] = path.parent
        base = {"arm": arm, "fold": _fold(arm), "seed": seed, "dataset": cfg.get("dataset"),
                **_arm(cfg, res, path.name == "centralized_results.json")}
        if res.get("diverged"):
            diverged.append(base)
            continue
        tm = res.get("target_metrics")
        if tm:
            group = {s: i for i, g in enumerate(tm.get("groups") or []) for s in g}
            for x in tm["records"]:
                rows.append({**base, "subject": int(x["subject"]),
                             "group": group.get(int(x["subject"])), "n": int(x["n"]),
                             "stats": x["stats"], "head": x["head"],
                             "acc": 100 * x["acc"]})
        elif base["source"] == "local" and cfg.get("target_subjects"):
            subs = (res.get("fl_info") or {}).get("client_subjects") or []
            accs = (res.get("final_metrics") or {}).get("per_client_test_acc") or []
            for s, a in zip(subs, accs):
                assert len(s) == 1, f"{path}: a local client holds {s}"
                rows.append({**base, "subject": int(s[0]), "group": None,
                             "n": int(cfg.get("train_trials_per_class") or 0),
                             "stats": "", "head": "scratch", "acc": 100 * a})
    cols = ["arm", "fold", "seed", "dataset", *KEY, "n", "subject", "group", "acc"]
    return pd.DataFrame(rows, columns=cols), pd.DataFrame(diverged)


def check_subjects(rec: pd.DataFrame) -> None:
    """Warn when subjects of the dataset have no result."""
    from rfl.data.registry import get_subjects
    for ds in rec.dataset.dropna().unique():
        missing = sorted(set(get_subjects(ds)) - set(rec.subject[rec.dataset == ds]))
        if missing:
            print(f"warning: {ds}: {len(missing)} subjects without a result "
                  f"({missing[:10]}{' ...' if len(missing) > 10 else ''})")


def per_subject(rec: pd.DataFrame) -> pd.DataFrame:
    """Accuracy of each target subject averaged over its seeds, with their number."""
    return (rec.groupby(KEY + ["n", "fold", "subject"]).acc.agg(["mean", "count"])
            .reset_index().rename(columns={"mean": "acc", "count": "seeds"}))


def summary(rec: pd.DataFrame, diverged: pd.DataFrame) -> pd.DataFrame:
    """Mean over the subjects (each averaged over its seeds), standard error over the
    subjects, number of subjects, mean number of seeds, and diverged runs of the arm."""
    ps = per_subject(rec)
    s = (ps.groupby(KEY + ["n"])
         .agg(mean=("acc", "mean"), sd=("acc", "std"), subjects=("subject", "nunique"),
              seeds=("seeds", "mean")).reset_index())
    s["se"] = s["sd"] / np.sqrt(s["subjects"].clip(lower=1))
    div = (diverged.groupby(ARM).size().rename("diverged").reset_index()
           if len(diverged) else pd.DataFrame(columns=ARM + ["diverged"]))
    s = s.merge(div, on=ARM, how="left")
    s["diverged"] = s["diverged"].fillna(0).astype(int)
    return s.drop(columns="sd")


def _contrasts(curves: pd.DataFrame):
    """(family, curve a, curve b) of the module docstring, curves as dicts."""
    have = {tuple(r[x] for x in KEY + ["n"]) for _, r in curves.iterrows()}

    def find(c):
        return c if tuple(c[x] for x in KEY + ["n"]) in have else None

    for _, r in curves.iterrows():
        a = r.to_dict()
        primary = PRIMARY[a["n"] > 0]
        is_primary = (a["stats"], a["head"]) == primary
        fed = a["source"] in ("shared", "fedper")
        if is_primary and a["input"] == "inbn":
            yield "input", a, find({**a, "input": "bn"})
        if is_primary and fed and a["train"] == "subject":
            yield "train", a, find({**a, "train": "client"})
        if is_primary and fed and a["k"] == "5" and a["train"] == "client":
            yield "k", a, find({**a, "k": "1"})
        if a["stats"] == "client":
            yield "stats", a, find({**a, "stats": "pool"})
        if is_primary and fed:
            yield "pooled", a, find({**a, "source": "pooled", "k": "all",
                                     "train": "subject"})
            if a["input"] == "bn":
                yield "central", a, find({**a, "source": "central", "k": "-",
                                          "train": "client"})
        if is_primary and a["n"] > 0 and a["source"] != "local":
            yield "scratch", a, find({**a, "source": "local", "k": "-", "input": "bn",
                                      "train": "client", "stats": "", "head": "scratch"})


def paired_tests(rec: pd.DataFrame, min_pairs: int = 6) -> pd.DataFrame:
    """The paired tests of the module docstring."""
    from scipy.stats import wilcoxon

    from rfl.analysis.stats import holm_bonferroni, rank_biserial
    ps = per_subject(rec).set_index(KEY + ["n", "subject"])
    curves = ps.reset_index()[KEY + ["n"]].drop_duplicates()
    rows = []
    for family, a, b in _contrasts(curves):
        if b is None:
            continue
        va = ps.loc[tuple(a[x] for x in KEY + ["n"])]
        vb = ps.loc[tuple(b[x] for x in KEY + ["n"])]
        common = sorted(set(va.index) & set(vb.index))
        d = va.acc.loc[common].to_numpy() - vb.acc.loc[common].to_numpy()
        folds = va.fold.loc[common].to_numpy()
        by_fold = [d[folds == f].mean() for f in np.unique(folds)]
        p = math.nan
        if len(common) >= min_pairs:
            try:
                p = float(wilcoxon(d, zero_method="wilcox").pvalue)
            except ValueError:                     # every difference is zero
                p = 1.0
        rows.append({"family": family, **{x: a[x] for x in KEY + ["n"]},
                     "vs": "/".join(str(b[x]) for x in ARM + ["stats", "head"]
                                    if b[x] != a[x]),
                     "n_subjects": len(common),
                     "mean_diff": float(d.mean()) if len(d) else math.nan,
                     "win_rate": float(np.mean(d > 0)) if len(d) else math.nan,
                     "folds_positive": float(np.mean(np.array(by_fold) > 0))
                     if by_fold else math.nan,
                     "rank_biserial": rank_biserial(d) if len(d) else math.nan,
                     "p_value": p})
    t = pd.DataFrame(rows)
    if t.empty:
        return t
    t["p_holm"] = math.nan
    for _, g in t.groupby(["family", "n"]):
        ok = g.p_value.notna()
        if ok.any():
            t.loc[g.index[ok], "p_holm"] = holm_bonferroni(g.p_value[ok].tolist())
    return t


def _arm_label(r) -> str:
    inp = ", input BN" if r.input == "inbn" else ""
    if r.source in ("central", "pooled", "local"):
        return SOURCES[r.source] + inp
    stats = ", BN per subject" if r.train == "subject" else ""
    return f"{SOURCES[r.source]}, $k={r.k}${stats}{inp}"


def tables(s: pd.DataFrame, caption: str) -> List[str]:
    """One LaTeX table per N: rows the source arms, columns the adaptations."""
    out = []
    heads = list(HEADS)
    for n, g in s.groupby("n"):
        g = g.assign(order=[(STATS_ORDER.index(r.stats), heads.index(r.head))
                            for r in g.itertuples()])
        g = g.sort_values("order")
        g = g.assign(arm=[_arm_label(r) for r in g.itertuples()],
                     adapt=[f"{r.stats} / {HEADS[r.head]}" if r.stats else HEADS[r.head]
                            for r in g.itertuples()],
                     cell=[f"{r.mean:.1f} $\\pm$ {r.se:.1f}" for r in g.itertuples()])
        pv = g.pivot_table(index="arm", columns="adapt", values="cell", aggfunc="first",
                           sort=False).fillna("--")
        cols = list(pv.columns)
        out += ["\\begin{table}[h]", "\\centering", "\\small",
                "\\begin{tabular}{l" + "c" * len(cols) + "}", "\\toprule",
                "Source arm & " + " & ".join(cols) + " \\\\", "\\midrule"]
        out += [f"{arm} & " + " & ".join(pv.loc[arm]) + " \\\\" for arm in pv.index]
        out += ["\\bottomrule", "\\end{tabular}",
                f"\\caption{{{caption} $N={n}$ trials per class (statistics / head; "
                "FedPer has no shared head).}", "\\end{table}", ""]
    return out


def main(argv: Optional[Sequence[str]] = None) -> None:
    p = argparse.ArgumentParser(description="Cross-subject study (mi_xsubj): tables "
                                            "and paired tests.")
    p.add_argument("root", help="final folder of the study")
    p.add_argument("--out", required=True, help="prefix of the output files")
    a = p.parse_args(argv)
    rec, diverged = records(a.root)
    if rec.empty:
        raise SystemExit(f"no target result under {a.root}")
    check_subjects(rec)
    s, t = summary(rec, diverged), paired_tests(rec)
    rec.to_csv(f"{a.out}_long.csv", index=False)
    s.to_csv(f"{a.out}_summary.csv", index=False)
    t.to_csv(f"{a.out}_tests.csv", index=False)
    Path(f"{a.out}_tables.tex").write_text("\n".join(tables(
        s, "Test accuracy (\\%) of the target subjects, mean over the subjects of their "
           "mean over the seeds $\\pm$ standard error over the subjects,")))
    print(f"{len(rec)} rows, {rec.subject.nunique()} target subjects, "
          f"{len(diverged)} diverged runs -> {a.out}_*")


if __name__ == "__main__":
    main()
