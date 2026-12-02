"""Tables, figure and paired tests of the cross-subject study (rfl/experiments/
cross_subject.py, plans mi_xsubj*).

    python -m rfl.analysis.xsubj PhysionetMI --out paper/PhysionetMI
    python -m rfl.analysis.paper PhysionetMI --xsubj      # with the other studies

Reads the final runs of mi_<dataset>_xsubj, _xsubj_eegnet and _xsubj_tslr under
$RFL_RESULTS. The unit is a target subject: its test accuracy is averaged over the
seeds it has, then the subjects are averaged (standard error over the subjects). A
diverged or missing run removes one seed of the subjects of its fold only, and the
summary counts the diverged runs of each arm. The reader stops on two results of the
same arm and seed (an earlier selection left in the final stage), and warns when
subjects of the dataset have no result.

A row of the long table is one (run, target, N, stats, head):

    model    spdnet | eegnet | tslr
    source   central | pooled (the sources in one client, statistics per subject) |
             shared | fedper | tslr
    norm     fedbn | shared (shared batch norm) | '-' (no client)
    input    bn | inbn (SPDNet input batch norm) | rc (inbn, every batch norm a
             re-centring) | ea (EEGNet Euclidean alignment) | '-'
    k        subjects per source client: '1', '5', 'all' (pooled), '-'
    train    client | subject: running statistics of the sources per client or per
             subject (--bn-per-subject), '-'
    stats    none | pool | client | labeled: the statistics (TS+LR: the re-centring)
             given to the target
    head     shared | shared_ft | local | pooled | pooled_plus
             (TS+LR)

Primary adaptation (`PRIMARY`): the statistics of the target's own trials (all of them,
unlabeled), with the shared head without labels (N = 0), with a new head fitted on N
labeled trials per class (N > 0). The paired tests compare one factor at a time, at the
primary adaptation unless said otherwise:

    recalibration  primary statistics - those of the sources ('none'), same head
    new head       new head - refitted shared head (N > 0)
    stats          new client ('client') - the target's own trials ('pool'), every head
    input          inbn - bn, rc - inbn (SPDNet), ea - bn (EEGNet)
    train          statistics per subject - per client (k > 1)
    k              k > 1 - 1 (statistics per client)
    norm           FedBN - shared batch norm (k = 1)
    pooled         federated arm - pooled arm of the same input
    central        federated arm - centralised (input bn)

The unit of the tests is the fold. The targets of a fold share their trained models,
hyperparameters and validation subjects, so their differences are correlated: a test
over the subjects would be anticonservative (a simulated type I error of 0.08 to 0.25
at the 0.05 level). A subject's accuracy is averaged over its seeds, the differences
over the subjects of each fold, then a Wilcoxon signed-rank test runs over the folds
(9 or 10; one subject per fold for BNCI2014_001 and Weibo2014), Holm within each
network, comparison and N. The smallest exact p-value is then 2 / 2^9 or 2 / 2^10.
The win rate is over the subjects, folds_positive the share of folds improved.

Writes to --out: xsubj_long.csv, xsubj_summary.csv, xsubj_tests.csv (one test per row),
tab_xsubj_N<n>.tex (rows the source arms, columns the adaptations), tab_xsubj_tests.tex
(per network and comparison: median difference and significant tests, per N) and
fig_xsubj.tex (accuracy against N at the primary adaptation, one panel per network and
source).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

STUDIES = ("xsubj", "xsubj_eegnet", "xsubj_tslr")
ARM = ["model", "source", "norm", "input", "k", "train"]
KEY = ARM + ["stats", "head"]
PRIMARY = {True: ("pool", "local"), False: ("pool", "shared")}       # N > 0, N = 0
MODELS = {"spdnet": "SPDNet", "eegnet": "EEGNet", "tslr": "TS+LR"}
SOURCES = {"central": "Centralised", "pooled": "Pooled, BN per subject",
           "shared": "Shared head", "fedper": "FedPer",
           "tslr": "TS+LR"}
STATS_ORDER = ["none", "pool", "client", "labeled", ""]
HEADS = {"shared": "as trained", "shared_ft": "refitted", "local": "new",
         "pooled": "sources", "pooled_plus": "sources + target"}
# The TS+LR heads in the columns of the networks: the source model as trained, refitted
# with the target's trials, or a model of the target alone.
TSLR_COLUMN = {"pooled": "shared", "pooled_plus": "shared_ft", "local": "local"}
FAMILIES = ["recalibration", "new head", "stats", "input", "train", "k", "norm",
            "pooled", "central"]
COLOURS = {"rflBn": "2A78D6", "rflInbn": "1BAF7A", "rflRc": "D4881C", "rflShBn": "8E44AD",
           "rflTslr": "52514E"}


def primary(n: int) -> tuple:
    return PRIMARY[int(n) > 0]


def _fold(arm: str) -> Optional[int]:
    m = re.search(r"_f(\d+)$", arm)
    return int(m.group(1)) if m else None


def _arm(cfg: dict, res: dict, central: bool) -> dict:
    """The arm columns of a run (module docstring)."""
    model = str(cfg.get("model_type", "spdnet")).lower()
    if model == "tslr":
        return dict(model="tslr", source="tslr", norm="-", input="-", k="-", train="-")
    inp = ("rc" if cfg.get("spdnet_bn_recentre") else
           "inbn" if cfg.get("spdnet_input_batch_norm") else
           "ea" if cfg.get("eegnet_euclidean_alignment") else "bn")
    if central:
        return dict(model=model, source="central", norm="-", input=inp, k="-", train="-")
    norm = "fedbn" if cfg.get("fl_fedbn", True) else "shared"
    train = "subject" if cfg.get("fl_bn_per_subject") else "client"
    if len((res.get("fl_info") or {}).get("client_subjects") or [0, 0]) == 1:
        return dict(model=model, source="pooled", norm=norm, input=inp, k="all",
                    train=train)
    return dict(model=model, source="fedper" if cfg.get("fl_local_fc") else "shared",
                norm=norm, input=inp, k=str(cfg.get("fl_subjects_per_client", 1)),
                train=train)


def result_files(root: Path, dataset: str) -> List[Path]:
    """The result files of the final runs of the three plans."""
    out = []
    for study in STUDIES:
        d = Path(root) / f"mi_{dataset}_{study}" / "final"
        if d.is_dir():
            out += [p for p in sorted(d.rglob("*_results.json"))
                    if p.name in ("fl_results.json", "centralized_results.json")]
    return out


def records(files: Sequence[Path]):
    """(long table of the module docstring, accuracies in %; one row per diverged run)."""
    rows, diverged, seen = [], [], {}
    for path in files:
        res = json.loads(Path(path).read_text())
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
    cols = ["arm", "fold", "seed", "dataset", *KEY, "n", "subject", "group", "acc"]
    return pd.DataFrame(rows, columns=cols), pd.DataFrame(diverged, columns=[
        "arm", "fold", "seed", "dataset", *ARM])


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


# --------------------------------------------------------------------------- #
#  Paired tests
# --------------------------------------------------------------------------- #
def _contrasts(curves: pd.DataFrame):
    """(family, curve a, curve b) of the module docstring, curves as dicts."""
    have = {tuple(r[x] for x in KEY + ["n"]) for _, r in curves.iterrows()}

    def find(c):
        return c if tuple(c[x] for x in KEY + ["n"]) in have else None

    for _, r in curves.iterrows():
        a = r.to_dict()
        if a["source"] == "tslr":
            continue
        n = a["n"]
        is_primary = (a["stats"], a["head"]) == primary(n)
        fed = a["source"] in ("shared", "fedper")
        if is_primary:
            yield "recalibration", a, find({**a, "stats": "none"})
        if n > 0 and a["head"] == "local" and a["stats"] == primary(n)[0]:
            yield "new head", a, find({**a, "head": "shared_ft"})
        if a["stats"] == "client":
            yield "stats", a, find({**a, "stats": "pool"})
        if not is_primary:
            continue
        if a["input"] in ("inbn", "ea"):
            yield "input", a, find({**a, "input": "bn"})
        if a["input"] == "rc":
            yield "input", a, find({**a, "input": "inbn"})
        if fed and a["train"] == "subject":
            yield "train", a, find({**a, "train": "client"})
        if fed and a["k"] not in ("1", "all") and a["train"] == "client":
            yield "k", a, find({**a, "k": "1"})
        if fed and a["k"] == "1" and a["norm"] == "fedbn" and a["input"] == "bn":
            yield "norm", a, find({**a, "norm": "shared"})
        if fed and a["norm"] == "fedbn":
            yield "pooled", a, find({**a, "source": "pooled", "k": "all",
                                     "train": "subject"})
            if a["input"] == "bn":
                yield "central", a, find({**a, "source": "central", "norm": "-",
                                          "k": "-", "train": "-"})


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
        by_fold = np.array([d[folds == f].mean() for f in np.unique(folds)])
        p = math.nan
        if len(by_fold) >= min_pairs:
            try:
                p = float(wilcoxon(by_fold, zero_method="wilcox").pvalue)
            except ValueError:                     # every difference is zero
                p = 1.0
        rows.append({"family": family, **{x: a[x] for x in KEY + ["n"]},
                     "vs": "/".join(HEADS.get(b[x], str(b[x])) for x in KEY
                                    if b[x] != a[x] and b[x] not in ("", "-")),
                     "n_subjects": len(common), "n_folds": len(by_fold),
                     "mean_diff": float(d.mean()) if len(d) else math.nan,
                     "win_rate": float(np.mean(d > 0)) if len(d) else math.nan,
                     "folds_positive": float(np.mean(by_fold > 0))
                     if len(by_fold) else math.nan,
                     "rank_biserial": rank_biserial(d) if len(d) else math.nan,
                     "p_value": p})
    t = pd.DataFrame(rows)
    if t.empty:
        return t
    t["p_holm"] = math.nan
    for _, g in t.groupby(["model", "family", "n"]):
        ok = g.p_value.notna()
        if ok.any():
            t.loc[g.index[ok], "p_holm"] = holm_bonferroni(g.p_value[ok].tolist())
    order = [(list(MODELS).index(r.model), FAMILIES.index(r.family), r.n)
             for r in t.itertuples()]
    return t.assign(_o=order).sort_values("_o", kind="stable").drop(columns="_o")\
        .reset_index(drop=True)


# --------------------------------------------------------------------------- #
#  Tables and figure
# --------------------------------------------------------------------------- #
def arm_label(r) -> str:
    """Short label of a source arm (model excluded)."""
    if r["source"] == "tslr":
        return "TS+LR"
    inp = {"inbn": ", input BN", "ea": ", Euclidean alignment",
           "rc": ", re-centring BN"}.get(r["input"], "")
    if r["source"] in ("central", "pooled"):
        return SOURCES[r["source"]] + inp
    norm = ", shared BN" if r["norm"] == "shared" else ""
    stats = ", BN per subject" if r["train"] == "subject" else ""
    return f"{SOURCES[r['source']]}, $k={r['k']}${norm}{stats}{inp}"


def _arm_order(r) -> tuple:
    return (list(MODELS).index(r["model"]), list(SOURCES).index(r["source"]),
            r["input"], r["norm"] != "fedbn", r["k"], r["train"])


def tables(s: pd.DataFrame) -> Dict[int, List[str]]:
    """N -> one tabular: rows the source arms by network, columns the adaptations
    (statistics / head), mean $\\pm$ standard error over the subjects. For N > 0, the
    new head under every statistics and the other heads under the statistics of the
    target's own trials (every adaptation in xsubj_summary.csv)."""
    out = {}
    heads = list(HEADS)
    for n, g in s.groupby("n"):
        col = [TSLR_COLUMN.get(r.head, r.head) if r.model == "tslr" else r.head
               for r in g.itertuples()]
        if n > 0:     # the new head under every statistics, the others under 'pool'
            keep = [c == "local" or r.stats == "pool"
                    for r, c in zip(g.itertuples(), col)]
            g, col = g[keep], [c for c, k in zip(col, keep) if k]
        g = g.assign(adapt=[f"{r.stats} / {HEADS[c]}" if r.stats else HEADS[c]
                            for r, c in zip(g.itertuples(), col)],
                     order=[(STATS_ORDER.index(r.stats), heads.index(c))
                            for r, c in zip(g.itertuples(), col)])
        cols = list(dict.fromkeys(g.sort_values("order").adapt))
        best = g.groupby("adapt")["mean"].max()
        arms = sorted({tuple(r[x] for x in ARM) for _, r in g.iterrows()},
                      key=lambda a: _arm_order(dict(zip(ARM, a))))
        lines = ["\\begin{tabular}{ll" + "c" * len(cols) + "}", "\\toprule",
                 "Net. & Source arm & " + " & ".join(cols) + " \\\\", "\\midrule"]
        last = None
        for a in arms:
            d = dict(zip(ARM, a))
            if last is not None and d["model"] != last:
                lines.append("\\midrule")
            last = d["model"]
            sel = g[np.logical_and.reduce([g[x] == d[x] for x in ARM])]
            cells = []
            for c in cols:
                r = sel[sel.adapt == c]
                if r.empty:
                    cells.append("--")
                    continue
                r = r.iloc[0]
                m = (f"\\mathbf{{{r['mean']:.1f}}}" if r["mean"] == best[c]
                     else f"{r['mean']:.1f}")
                cells.append(f"${m} \\pm {0 if pd.isna(r.se) else r.se:.1f}$")
            lines.append(f"{MODELS[d['model']]} & {arm_label(d)} & " + " & ".join(cells)
                         + " \\\\")
        lines += ["\\bottomrule", "\\end{tabular}"]
        out[int(n)] = lines
    return out


def tests_table(t: pd.DataFrame) -> List[str]:
    """Summary of the paired tests (one test per row in xsubj_tests.csv): rows network x
    comparison, columns N, each cell the median difference over the tests of the family
    (pp) and the number of tests significant after Holm out of the tests."""
    ns = sorted(t.n.unique())
    lines = ["\\begin{tabular}{ll" + "c" * len(ns) + "}", "\\toprule",
             "Net. & Comparison & " + " & ".join(f"$N={int(n)}$" for n in ns)
             + " \\\\", "\\midrule"]
    for (m, fam), g in t.groupby(["model", "family"], sort=False):
        cells = []
        for n in ns:
            d = g[g.n == n]
            sig = int((d.p_holm < 0.05).sum())
            cells.append("--" if d.empty else
                         f"${d.mean_diff.median():+.1f}$ ({sig}/{len(d)})")
        lines.append(f"{MODELS[m]} & {fam} & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    return lines


def _style(r) -> str:
    colour = ("rflShBn" if r["norm"] == "shared" else
              "rflRc" if r["input"] == "rc" else
              "rflInbn" if r["input"] in ("inbn", "ea") else "rflBn")
    dash = {"subject": "densely dotted"}.get(r["train"],
                                              "dashed" if r["k"] not in ("1", "-", "all")
                                              else "solid")
    return f"{colour}, thick, {dash}, mark=*, mark size=1.2pt, mark options={{solid}}"


def figure(s: pd.DataFrame, path: Path) -> bool:
    """Accuracy against N at the primary adaptation: one panel per network and source,
    one curve per arm, with TS+LR (a model of the target alone) as reference."""
    from rfl.analysis.tikz import grid_figure
    prim = s[[(r.stats, r.head) == primary(r.n) for r in s.itertuples()]]
    ns = sorted(s.n.unique())
    panels = []

    def series(g, style):
        g = g.sort_values("n")
        return {"style": style, "x": g.n.tolist(), "y": g["mean"].tolist(),
                "err_lo": g.se.fillna(0).tolist(), "err_hi": g.se.fillna(0).tolist()}

    for m in ("spdnet", "eegnet"):
        refs = [(s[(s.model == "tslr") & (s["head"] == "local") & (s.stats == "pool")],
                 "rflTslr, thick, mark=diamond*")]
        for src in ("central", "pooled", "shared", "fedper"):
            sub = prim[(prim.model == m) & (prim.source == src)]
            if sub.empty:
                continue
            out = [series(g, _style(dict(zip(ARM, a))))
                   for a, g in sub.groupby(ARM, sort=False)]
            out += [series(g, st) for g, st in refs if not g.empty]
            allv = pd.concat([sub] + [g for g, _ in refs])
            lo = (allv["mean"] - allv.se.fillna(0)).min()
            hi = (allv["mean"] + allv.se.fillna(0)).max()
            panels.append({"title": f"{MODELS[m]}: {SOURCES[src]}",
                           "xlabel": "labeled target trials per class",
                           "ylabel": "test accuracy (\\%)", "xticks": ns, "xlog": False,
                           "ylog": False, "xmin": -1, "xmax": max(ns) + 1,
                           "ymin": math.floor(lo / 5) * 5, "ymax": math.ceil(hi / 5) * 5,
                           "series": out})
    if not panels:
        return False
    legend = [("FedBN", "rflBn, line width=2pt"),
              ("input BN / EA", "rflInbn, line width=2pt"),
              ("re-centring BN", "rflRc, line width=2pt"),
              ("shared BN", "rflShBn, line width=2pt"), ("k = 1", "black!70, thick"),
              ("k = 5", "black!70, thick, dashed"),
              ("BN per subject", "black!70, thick, densely dotted"),
              ("TS+LR, target only", "rflTslr, thick, mark=diamond*")]
    grid_figure(path, panels, legend, cols=min(4, len(panels)), legend_name="xsubjlegend",
                colours=COLOURS, legend_columns=4, width="0.24\\linewidth",
                comment="Cross-subject study: test accuracy of the target subjects against "
                        "N at the primary adaptation, mean and standard error over the "
                        "subjects.")
    print(f"written: {path}")
    return True


# --------------------------------------------------------------------------- #
#  Entry points
# --------------------------------------------------------------------------- #
def write_all(root: Path, dataset: str, out: Path) -> Optional[pd.DataFrame]:
    """Write every output of the module docstring to `out`. Returns the long table, or
    None without final runs."""
    from rfl.analysis.paper import _write
    files = result_files(root, dataset)
    if not files:
        return None
    rec, diverged = records(files)
    if rec.empty:
        return None
    check_subjects(rec)
    s, t = summary(rec, diverged), paired_tests(rec)
    out.mkdir(parents=True, exist_ok=True)
    for name, df in (("long", rec), ("summary", s), ("tests", t)):
        df.to_csv(out / f"xsubj_{name}.csv", index=False)
    for n, lines in tables(s).items():
        _write(out / f"tab_xsubj_N{n}.tex", lines)
    if not t.empty:
        _write(out / "tab_xsubj_tests.tex", tests_table(t))
    figure(s, out / "fig_xsubj.tex")
    print(f"{len(rec)} rows, {rec.subject.nunique()} target subjects, "
          f"{len(diverged)} diverged runs")
    return rec


def captions(out: Path) -> Dict[str, str]:
    """Captions of the cross-subject outputs found in `out` (rfl/analysis/paper.py)."""
    caps = {
        "fig_xsubj": "Cross-subject study: test accuracy of the target subjects against "
                     "$N$ at the primary adaptation, mean and standard error over the "
                     "subjects.",
        "tab_xsubj_tests": "Cross-subject study, paired Wilcoxon tests over the folds "
                           "(mean difference of their target subjects, each averaged over "
                           "its seeds), one "
                           "test per arm and adaptation of each comparison (module "
                           "docstring of rfl/analysis/xsubj.py): median of the mean "
                           "differences (pp), and tests significant after Holm within each "
                           "network, comparison and $N$ over the tests. Every test in "
                           "xsubj\\_tests.csv."}
    for p in sorted(out.glob("tab_xsubj_N*.tex")):
        n = p.stem.rsplit("N", 1)[1]
        caps[p.stem] = (f"Cross-subject study, $N = {n}$ labeled trials per class of the "
                        "target: test accuracy of the target subjects (\\%), mean over "
                        "the subjects of their mean over the seeds $\\pm$ standard error "
                        "over the subjects. Columns: statistics given to the target / "
                        "head (FedPer has no shared head; TS+LR: the source model, "
                        "refitted with the target's trials, or a model of the target "
                        "alone). For $N > 0$: the new head under every statistics, the "
                        "other heads under the target's own statistics. Best mean of each "
                        "column in bold.")
    return caps


def names(out: Path) -> List[str]:
    """The outputs of the study in `out`, in the order of the document."""
    tabs = sorted((p.stem for p in out.glob("tab_xsubj_N*.tex")),
                  key=lambda x: int(x.rsplit("N", 1)[1]))
    return tabs + ["fig_xsubj", "tab_xsubj_tests"]


def main(argv: Optional[Sequence[str]] = None) -> None:
    p = argparse.ArgumentParser(description="Cross-subject study: tables, figure and "
                                            "paired tests.")
    p.add_argument("dataset", help="for example PhysionetMI")
    p.add_argument("--results", default=os.environ.get("RFL_RESULTS", "results"),
                   help="results folder (default: $RFL_RESULTS)")
    p.add_argument("--out", default=None, help="output folder (default: paper/<dataset>)")
    a = p.parse_args(argv)
    if write_all(Path(a.results), a.dataset, Path(a.out or f"paper/{a.dataset}")) is None:
        raise SystemExit(f"no final cross-subject run of {a.dataset} under {a.results}")


if __name__ == "__main__":
    main()
