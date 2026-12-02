"""LaTeX tables and pgfplots figures of the batch-norm, data-quantity and cross-subject
studies.

    python -m rfl.analysis.paper BNCI2014_001 --out paper/BNCI2014_001 [--xsubj]

Reads the final runs of one dataset under $RFL_RESULTS (mi_<dataset>_bn, _bn_eegnet,
_datasize, _datasize_eegnet, _datasize_iid, _datasize_iid_eegnet, and with --xsubj
_xsubj, _xsubj_eegnet, _xsubj_tslr) and writes, for the studies that have runs:

    tab_bn.tex                 batch norm: client mean test accuracy of every arm
    tab_bn_tests.tex, bn_tests.csv
                               batch norm: paired tests over the subjects (`bn_tests`)
    tab_bn_clients_<model>.tex batch norm: test accuracy of each subject
    fig_bn_rounds.tex          batch norm: client mean test accuracy against the round
    tab_datasize.tex           data quantity: accuracy against N (scenario U), subject
                               clients, then IID clients (the control)
    fig_datasize.tex           data quantity: the same as a figure, one panel per network
                               and client partition
    tab_xsubj*.tex, fig_xsubj.tex, xsubj_*.csv
                               with --xsubj: cross-subject study (rfl/analysis/xsubj.py)
    clients.csv                every final run: test accuracy of each client
    results.tex, results.pdf   one document with all of them (pdf when pdflatex is found)

Accuracies are in %. Tables: mean ± standard deviation over the seeds, best mean in bold
(per row and network for the batch norm, per column and block for the data quantity), the
number of seeds in brackets when some are missing (diverged runs, left out). Figures:
mean over the seeds, with the standard error as error bars. A shared head is reported as
trained: a head re-fitted by each client after training, if any, is left out. A
centralised model is scored on
the pooled test trials.

Each tab_/fig_ file holds a bare `tabular` or `tikzpicture`, to \\input in a table or
figure. The tables need \\usepackage{booktabs}, the figures \\usepackage{pgfplots} and
\\usepgfplotslibrary{groupplots}.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
from pathlib import Path
from typing import List, Optional, Sequence

import numpy as np
import pandas as pd

from rfl.analysis import datasize as D
from rfl.analysis.results import load_runs
from rfl.analysis.tikz import grid_figure

MODELS = {"spdnet": "SPDNet", "eegnet": "EEGNet"}
HEADS = {"local": "Local", "fedper": "FedPer", "shared": "Shared head",
         "central": "Centralised", "pooled": "Pooled, BN per subject"}
NORMS = {"nobn": "no BN", "bn": "BN (FedBN)", "shared": "shared BN"}
# Colour: paradigm and head. Line and mark: normalisation.
COLOURS = {"rflLocal": "EB6834", "rflShared": "2A78D6", "rflFedper": "1BAF7A"}
HEAD_COLOUR = {"local": "rflLocal", "fedper": "rflFedper", "shared": "rflShared"}
NORM_LINE = {"bn": ("solid", "*"), "shared": ("dashed", "square*"),
             "nobn": ("densely dotted", "triangle*"), "": ("solid", "diamond*")}


def norm_of(arch: str) -> str:
    """Normalisation of an architecture label (rfl/analysis/results.py:arch_name)."""
    arch = str(arch)
    return "shared" if arch.endswith("bnshared") else "bn" if arch.endswith("_bn") else "nobn"


def final_runs(root: Path, dataset: str, studies: Sequence[str]) -> Optional[pd.DataFrame]:
    """The final runs of the plans `mi_<dataset>_<study>`, diverged runs left out."""
    dirs = [str(d) for s in studies if (d := root / f"mi_{dataset}_{s}" / "final").is_dir()]
    try:
        df = load_runs(*dirs) if dirs else None
    except FileNotFoundError:
        return None
    if df is None:
        return None
    div = df.diverged.fillna(False).astype(bool)
    if div.any():
        print(f"warning: {int(div.sum())} diverged run(s) left out: "
              + ", ".join(sorted(set(df.arm[div].astype(str)))))
    return df[~div].copy()


# --------------------------------------------------------------------------- #
#  Table helpers
# --------------------------------------------------------------------------- #
def _cell(stats: Optional[pd.Series], bold: bool, n_max: int) -> str:
    """'$m \\pm s$', the mean in bold, the number of seeds when below `n_max`."""
    if stats is None or not stats["count"]:
        return "--"
    m = f"\\mathbf{{{stats['mean']:.1f}}}" if bold else f"{stats['mean']:.1f}"
    s = stats["std"] if stats["count"] > 1 else 0.0
    n = f"\\,{{\\scriptsize ({int(stats['count'])})}}" if stats["count"] < n_max else ""
    return f"${m} \\pm {s:.1f}${n}"


def _best(values: List[Optional[pd.Series]]) -> Optional[float]:
    means = [v["mean"] for v in values if v is not None and v["count"]]
    return max(means) if means else None


def _stats(acc: pd.Series) -> pd.Series:
    return pd.Series({"mean": acc.mean(), "std": acc.std(), "count": acc.count()})


def _write(path: Path, lines: List[str]) -> None:
    path.write_text("\n".join(lines) + "\n")
    print(f"written: {path}")


# --------------------------------------------------------------------------- #
#  Batch-norm study
# --------------------------------------------------------------------------- #
def bn_cells(df: pd.DataFrame) -> pd.DataFrame:
    """One row per run and head: model, clients, head, norm, seed, acc (%)."""
    rows = []
    for _, r in df.iterrows():
        norm = norm_of(r.arch)
        if r.kind == "centralized":
            rows.append((r.model, "central", "central", norm, r.seed, r.test_acc))
            continue
        rows.append((r.model, r.clients, str(r.scope).replace("+refit", ""), norm, r.seed,
                     r.client_mean_acc))
    t = pd.DataFrame(rows, columns=["model", "clients", "head", "norm", "seed", "acc"])
    t = t.dropna(subset=["acc"])
    t["acc"] *= 100
    return t


def bn_table(cells: pd.DataFrame) -> List[str]:
    """Rows: client partition and head. Columns: network and normalisation."""
    models = [m for m in MODELS if m in set(cells.model)]
    norms = [n for n in NORMS if n in set(cells.norm)]
    k = len(norms)
    stats = {key: _stats(g.acc)
             for key, g in cells.groupby(["model", "clients", "head", "norm"])}
    n_max = int(max(s["count"] for s in stats.values()))
    lines = [f"\\begin{{tabular}}{{ll{'c' * k * len(models)}}}", "\\toprule",
             " & & " + " & ".join(f"\\multicolumn{{{k}}}{{c}}{{{MODELS[m]}}}" for m in models)
             + " \\\\",
             "".join(f"\\cmidrule(lr){{{3 + k * i}-{2 + k * (i + 1)}}}"
                     for i in range(len(models))),
             "Clients & Head & " + " & ".join([NORMS[n] for n in norms] * len(models))
             + " \\\\", "\\midrule"]
    groups = [(c, ["local", "fedper", "shared"])
              for c in ("subject", "iid") if c in set(cells.clients)]
    if "pooled" in set(cells.clients):
        groups.append(("pooled", ["shared"]))
    if "central" in set(cells.clients):
        groups.append(("central", ["central"]))
    for gi, (clients, heads) in enumerate(groups):
        if gi:
            lines.append("\\midrule")
        first = True
        for head in heads:
            parts = []
            for m in models:
                vals = [stats.get((m, clients, head, n)) for n in norms]
                best = _best(vals)
                parts += [_cell(v, v is not None and v["mean"] == best, n_max) for v in vals]
            if all(p == "--" for p in parts):
                continue
            name = "" if not first else {"subject": "subject", "iid": "IID",
                                         "central": "--",
                                         "pooled": "pooled, BN per subject"}[clients]
            lines.append(f"{name} & {HEADS[head]} & " + " & ".join(parts) + " \\\\")
            first = False
    lines += ["\\bottomrule", "\\end{tabular}"]
    return lines


def client_details(df: pd.DataFrame) -> pd.DataFrame:
    """One row per federated run and client: its subjects and test accuracies (%)."""
    rows = []
    for _, r in df[df.kind == "federated"].iterrows():
        with open(os.path.join(r.path, "fl_results.json")) as f:
            res = json.load(f)
        subjects = (res.get("fl_info") or {}).get("client_subjects") or []
        acc = (res.get("final_metrics") or {}).get("per_client_test_acc") or []
        per_subject = (res.get("final_metrics") or {}).get("per_subject_test_acc") or {}
        if len(acc) == 1 and per_subject:        # one client of every subject (pooled)
            subjects = [[s] for s in per_subject]
            acc = list(per_subject.values())
        for i, a in enumerate(acc):
            s = subjects[i] if i < len(subjects) else []
            rows.append({"arm": r.arm, "model": r.model, "arch": r.arch,
                         "clients": r.clients, "scope": r.scope,
                         "n_per_class": r.n_per_class, "seed": r.seed, "client": i,
                         "subjects": "+".join(str(x) for x in s),
                         "test_acc": 100 * a if a is not None else math.nan})
    return pd.DataFrame(rows)


def bn_tests(det: pd.DataFrame) -> pd.DataFrame:
    """Paired tests of the batch-norm study over the subjects (subject clients): each
    federated head against the local models of the same normalisation, and each
    normalisation against no batch norm for the same head. A subject's accuracy is
    averaged over its seeds; Wilcoxon signed-rank over the subjects, Student 95 %
    interval of the mean difference, Holm within each network."""
    from scipy.stats import t as student, wilcoxon

    from rfl.analysis.stats import holm_bonferroni
    d = det[det.clients.isin(["subject", "pooled"])].copy()
    if d.empty:
        return pd.DataFrame()
    d["norm"] = d.arch.map(norm_of)
    d["head"] = d.scope.str.replace("+refit", "", regex=False)
    d.loc[d.clients == "pooled", "head"] = "pooled"
    acc = d.groupby(["model", "head", "norm", "subjects"]).test_acc.mean()
    pairs = [((h, n), ("local", n)) for h in ("fedper", "shared") for n in NORMS]
    pairs += [((h, n), (h, "nobn")) for h in ("local", "fedper", "shared")
              for n in ("bn", "shared")]
    # FedBN against the pooled reference with a batch norm per subject.
    pairs += [(("shared", "bn"), ("pooled", "bn")), (("fedper", "bn"), ("pooled", "bn"))]
    rows = []
    for m in MODELS:
        group = []
        for a, b in pairs:
            if (m, *a) not in acc.index or (m, *b) not in acc.index:
                continue
            diff = (acc.loc[(m, *a)] - acc.loc[(m, *b)]).dropna()
            if len(diff) < 2:
                continue
            se = diff.std(ddof=1) / math.sqrt(len(diff))
            try:
                p = float(wilcoxon(diff.to_numpy()).pvalue) if len(diff) >= 6 else math.nan
            except ValueError:                # every difference is zero
                p = 1.0
            group.append({"model": m, "arm": f"{HEADS[a[0]]}, {NORMS[a[1]]}",
                          "vs": f"{HEADS[b[0]]}, {NORMS[b[1]]}", "n": len(diff),
                          "diff": diff.mean(),
                          "ci95": float(student.ppf(0.975, len(diff) - 1)) * se,
                          "win": float((diff > 0).mean()), "p_value": p})
        ok = [r for r in group if np.isfinite(r["p_value"])]
        for r, q in zip(ok, holm_bonferroni([r["p_value"] for r in ok])):
            r["p_holm"] = q
        rows += group
    return pd.DataFrame(rows)


def bn_tests_table(t: pd.DataFrame) -> List[str]:
    lines = ["\\begin{tabular}{lllrrrr}", "\\toprule",
             "Net. & Arm & vs & $\\Delta$ (pp) & 95\\,\\% CI & win & $p_\\mathrm{Holm}$ \\\\",
             "\\midrule"]
    for r in t.to_dict("records"):
        q = r.get("p_holm", math.nan)
        p = "--" if not np.isfinite(q) else (f"\\textbf{{{q:.3f}}}" if q < 0.05 else f"{q:.3f}")
        lines.append(f"{MODELS[r['model']]} & {r['arm']} & {r['vs']} & {r['diff']:+.1f} & "
                     f"$\\pm${r['ci95']:.1f} & {r['win']:.2f} & {p} \\\\")
    return lines + ["\\bottomrule", "\\end{tabular}"]


def client_table(det: pd.DataFrame, model: str) -> Optional[List[str]]:
    """Rows: subjects, then their mean. Columns: head and normalisation (subject clients)."""
    d = det[(det.model == model) & (det.clients == "subject")].copy()
    if d.empty:
        return None
    d["norm"] = d.arch.map(norm_of)
    d["base"] = d.scope.str.replace("+refit", "", regex=False)
    cols = [(h, n) for h in ("local", "fedper", "shared") for n in NORMS
            if not (h == "local" and n == "shared")]
    per = {(h, n): d[(d.base == h) & (d.norm == n)].assign(acc=lambda x: x.test_acc)
           for h, n in cols}
    cols = [c for c in cols if not per[c].empty]
    subjects = sorted(set(d.subjects), key=lambda s: [int(x) for x in s.split("+") if x])
    n_max = int(max(per[c].groupby("subjects").acc.count().max() for c in cols))
    spans = [(h, sum(1 for c in cols if c[0] == h)) for h in ("local", "fedper", "shared")]
    spans = [(h, k) for h, k in spans if k]
    head = ["Subject"] + [f"\\multicolumn{{{k}}}{{c}}{{{HEADS[h]}}}" for h, k in spans]
    rules, start = [], 2
    for _, k in spans:
        rules.append(f"\\cmidrule(lr){{{start}-{start + k - 1}}}")
        start += k
    lines = [f"\\begin{{tabular}}{{l{'c' * len(cols)}}}", "\\toprule",
             " & ".join(head) + " \\\\", "".join(rules),
             " & " + " & ".join(NORMS[n] for _, n in cols) + " \\\\", "\\midrule"]

    def row(name: str, vals: List[Optional[pd.Series]], n: int) -> str:
        best = _best(vals)
        return name + " & " + " & ".join(
            _cell(v, v is not None and v["mean"] == best, n) for v in vals) + " \\\\"

    for s in subjects:
        vals = [_stats(per[c][per[c].subjects == s].acc) for c in cols]
        lines.append(row(s, vals, n_max))
    # Mean over the subjects of each seed, then over the seeds: the client mean accuracy.
    means = [_stats(per[c].groupby("seed").acc.mean()) for c in cols]
    lines += ["\\midrule", row("Mean", means, max(int(m["count"]) for m in means)),
              "\\bottomrule", "\\end{tabular}"]
    return lines


def _points(length: int, n: int = 200) -> np.ndarray:
    """At most `n` evenly spaced indices of a curve of `length` rounds, the last included."""
    return np.unique(np.linspace(0, length - 1, min(n, length)).round().astype(int))


def bn_rounds(df: pd.DataFrame, path: Path) -> bool:
    """Client mean test accuracy against the round, one panel per network.

    Federated arms only: the local arm has no communication. A seed that stopped early keeps its last value up to the longest seed of its arm, so
    each curve runs until the last seed stops and ends on its plateau.
    """
    fed = df[(df.kind == "federated") & (df.clients == "subject") & (df.scope != "local")]
    panels, used = [], set()
    for m in [m for m in MODELS if m in set(fed.model)]:
        series, top = [], 0
        for (scope, arch), g in fed[fed.model == m].groupby(["scope", "arch"]):
            curves = []
            for p in g.path:
                with open(os.path.join(p, "fl_results.json")) as f:
                    h = (json.load(f).get("round_history") or {}).get("avg_test_acc")
                if h:
                    curves.append(np.asarray(h, float))
            if not curves:
                continue
            n = max(len(c) for c in curves)
            mean = 100 * np.mean([np.pad(c, (0, n - len(c)), mode="edge") for c in curves],
                                 axis=0)
            idx = _points(n)
            head, norm = scope.replace("+refit", ""), norm_of(arch)
            dash, _ = NORM_LINE[norm]
            series.append({"style": f"{HEAD_COLOUR[head]}, thick, {dash}",
                           "x": (idx + 1).tolist(), "y": mean[idx].tolist()})
            used.add((head, norm))
            top = max(top, n)
        if series:
            ys = [y for s in series for y in s["y"]]
            step = 10 ** math.floor(math.log10(top)) / (2 if top < 2.5 * 10 ** math.floor(
                math.log10(top)) else 1)
            ticks = [int(step * k) for k in range(int(top // step) + 1)]
            panels.append({"title": MODELS[m], "xlabel": "communication round",
                           "ylabel": "test accuracy (\\%)", "xticks": ticks,
                           "xmin": 0, "xmax": top, "xlog": False, "ylog": False,
                           "ymin": math.floor(min(ys) / 5) * 5,
                           "ymax": math.ceil(max(ys) / 5) * 5, "series": series})
    if not panels:
        return False
    legend = [(HEADS[h], f"{HEAD_COLOUR[h]}, line width=2pt")
              for h in ("fedper", "shared") if any(u[0] == h for u in used)]
    legend += [(NORMS[n], f"black!70, thick, {NORM_LINE[n][0]}")
               for n in NORMS if any(u[1] == n for u in used)]
    grid_figure(path, panels, legend, cols=len(panels), legend_name="bnroundslegend",
                colours=COLOURS, legend_columns=-1,
                comment="Client mean test accuracy against the round, subject clients, "
                        "mean over the final seeds.")
    print(f"written: {path}")
    return True


# --------------------------------------------------------------------------- #
#  Data-quantity study
# --------------------------------------------------------------------------- #
def _datasize_rows(df: pd.DataFrame) -> pd.DataFrame:
    """rfl/analysis/datasize.py:table, scenario U, with a head key and a norm key."""
    t = D.table(df)
    t = t[t.scenario == "U"].copy()

    def head(f: str) -> str:
        if f.startswith("Local"):
            return "local"
        return "refit" if "re-fitted" in f else "shared" if "shared head" in f else "fedper"

    t["head"] = t.family.map(head)
    t = t[t["head"] != "refit"]                 # the shared head is reported as trained
    t["normkey"] = t.norm.map({"": "", "BN": "bn", "FedBN": "bn", "shared BN": "shared",
                               "no BN": "nobn"})
    return t


DS_HEADS = {"local": "Local", "fedper": "FedPer", "shared": "Shared head"}
NORM_ORDER = ["nobn", "bn", "shared"]


PARTITIONS = {"subject": "", "iid": ", IID clients"}


def _blocks(t: pd.DataFrame, keep_empty: bool = False):
    """(title, rows) of each network and client partition, subject clients first.

    With keep_empty, a partition with runs yields every network of `t`, (title, None)
    when the partition has none of its runs: the grid of the figure stays aligned.
    """
    nets = [m for m in MODELS if m in set(t.model)]
    for c, suffix in PARTITIONS.items():
        if not (t.clients == c).any():
            continue
        for m in nets:
            b = t[(t.model == m) & (t.clients == c)]
            if not b.empty or keep_empty:
                yield MODELS[m] + suffix, (b if not b.empty else None)


def datasize_table(t: pd.DataFrame) -> List[str]:
    """Rows: curves, one block per network and client partition. Columns: N, then all."""
    ns = sorted(t.N.unique())
    names = ["all" if not np.isfinite(n) else f"{n:g}" for n in ns]
    n_max = int(t["count"].max())
    lines = [f"\\begin{{tabular}}{{ll{'c' * len(ns)}}}", "\\toprule",
             " & & \\multicolumn{" + str(len(ns)) + "}{c}{trials per class and subject} \\\\",
             f"\\cmidrule(lr){{3-{2 + len(ns)}}}",
             "Head & Normalisation & " + " & ".join(names) + " \\\\"]
    for title, b in _blocks(t):
        lines += ["\\midrule", f"\\multicolumn{{{2 + len(ns)}}}{{l}}{{\\emph{{{title}}}}} \\\\"]
        best = b.groupby("N")["mean"].max()
        for (h, nk), g in sorted(b.groupby(["head", "normkey"]),
                                 key=lambda kv: (list(DS_HEADS).index(kv[0][0]),
                                                 NORM_ORDER.index(kv[0][1]))):
            by_n = {r.N: r for _, r in g.iterrows()}
            cells = [_cell(by_n.get(n), n in by_n and by_n[n]["mean"] == best[n], n_max)
                     for n in ns]
            norm = NORMS.get(nk, "") if h != "local" else {"bn": "BN", "nobn": "no BN"}[nk]
            lines.append(f"{DS_HEADS[h]} & {norm} & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    return lines


def datasize_figure(t: pd.DataFrame, path: Path) -> bool:
    """Accuracy against N, one panel per network (columns) and client partition (rows)."""
    blocks = list(_blocks(t, keep_empty=True))
    if not blocks:
        return False
    nets = [m for m in MODELS if m in set(t.model)]
    ns = sorted(n for n in t.N.unique() if np.isfinite(n))
    has_all = bool((~np.isfinite(t.N)).any())
    x_all = 2 * max(ns)
    ticks = ns + ([x_all] if has_all else [])
    labels = [f"{n:g}" for n in ns] + (["all"] if has_all else [])
    panels, used = [], set()
    for title, sub in blocks:
        if sub is None:
            panels.append(None)
            continue
        series = []
        for (h, nk), g in sub.groupby(["head", "normkey"]):
            g = g.sort_values("N")
            dash, mark = NORM_LINE[nk]
            series.append({"style": f"{HEAD_COLOUR[h]}, thick, {dash}, mark={mark}, "
                                    "mark size=1.5pt, mark options={solid}",
                           "x": [x_all if not np.isfinite(n) else n for n in g.N],
                           "y": g["mean"].tolist(), "err_lo": g["se"].tolist(),
                           "err_hi": g["se"].tolist()})
            used.add((h, nk))
        panels.append({"title": title, "xlabel": "trials per class and subject",
                       "ylabel": "test accuracy (\\%)", "xticks": ticks,
                       "xticklabels": labels, "xmin": min(ns) / 1.3, "xmax": x_all * 1.3,
                       "ylog": False,
                       "ymin": math.floor((sub["mean"] - sub["se"].fillna(0)).min() / 5) * 5,
                       "ymax": math.ceil((sub["mean"] + sub["se"].fillna(0)).max() / 5) * 5,
                       "series": series})
    legend = [(DS_HEADS[h], f"{HEAD_COLOUR[h]}, line width=2pt")
              for h in DS_HEADS if any(u[0] == h for u in used)]
    legend += [(NORMS[n], f"black!70, thick, {NORM_LINE[n][0]}, mark={NORM_LINE[n][1]}, "
                          "mark options={solid}")
               for n in NORMS if any(u[1] == n for u in used)]
    grid_figure(path, panels, legend, cols=len(nets), legend_name="datasizelegend",
                colours=COLOURS, legend_columns=4,
                comment="Client mean test accuracy against the trials per class and "
                        "subject (scenario U), mean and standard error over the seeds.")
    print(f"written: {path}")
    return True


CAPTIONS = {
    "tab_bn": "Batch-norm study: client mean test accuracy (\\%), mean $\\pm$ std over "
              "the seeds, the number of seeds in brackets when runs diverged (left "
              "out). Best mean of each row and network in bold. The centralised row is "
              "the accuracy on the pooled test trials.",
    "tab_bn_tests": "Batch-norm study, subject clients: paired comparisons over the "
                    "subjects (accuracy of a subject averaged over its seeds). $\\Delta$: "
                    "mean difference, with its Student 95\\,\\% interval; win: share of "
                    "subjects improved; Wilcoxon signed-rank test, Holm within each "
                    "network.",
    "tab_bn_clients_spdnet": "Batch-norm study, SPDNet, subject clients: test accuracy of "
                             "each subject (\\%). Best mean of each row in bold.",
    "tab_bn_clients_eegnet": "Batch-norm study, EEGNet, subject clients: test accuracy of "
                             "each subject (\\%). Best mean of each row in bold.",
    "fig_bn_rounds": "Batch-norm study, subject clients, federated arms: client mean test "
                     "accuracy against the communication round, mean over the seeds. A "
                     "seed that stopped keeps its last value.",
    "tab_datasize": "Data quantity (every subject has $N$ trials per class): client mean "
                    "test accuracy (\\%). IID clients hold the same trials, dealt at "
                    "random. Best mean of each column and block in bold.",
    "fig_datasize": "Data quantity: client mean test accuracy against $N$, mean and "
                    "standard error over the seeds. IID clients hold the same trials, "
                    "dealt at random.",
}


def document(out: Path, dataset: str) -> Path:
    """results.tex: every table and figure of `out`, by study."""
    name = dataset.replace("_", "\\_")
    lines = ["\\documentclass[a4paper]{article}",
             "\\usepackage[margin=1.5cm]{geometry}",
             "\\usepackage{booktabs,graphicx,pgfplots}",
             "\\usepgfplotslibrary{groupplots}", "\\pgfplotsset{compat=1.16}",
             f"\\title{{Results on {name}}}", "\\date{\\today}",
             "\\begin{document}", "\\maketitle"]
    from rfl.analysis import xsubj as XS
    captions = {**CAPTIONS, **XS.captions(out)}
    for title, names in (("Batch norm", ("tab_bn", "tab_bn_tests", "tab_bn_clients_spdnet",
                                         "tab_bn_clients_eegnet", "fig_bn_rounds")),
                         ("Data quantity", ("tab_datasize", "fig_datasize")),
                         ("Cross-subject", XS.names(out))):
        names = [n for n in names if (out / f"{n}.tex").exists()]
        if not names:
            continue
        lines.append(f"\\section{{{title}}}")
        for n in names:
            caption = f"\\caption{{{captions[n]}}}"
            if n.startswith("tab"):          # caption above a table, below a figure
                lines += ["\\begin{table}[htbp]\\centering", caption,
                          "\\resizebox{\\ifdim\\width>\\linewidth\\linewidth\\else\\width\\fi}{!}"
                          f"{{\\input{{{n}}}}}", "\\end{table}"]
            else:
                lines += ["\\begin{figure}[htbp]\\centering", f"\\input{{{n}}}", caption,
                          "\\end{figure}"]
        lines.append("\\clearpage")
    lines.append("\\end{document}")
    path = out / "results.tex"
    _write(path, lines)
    return path


def compile_pdf(tex: Path) -> None:
    """Compile `tex` with pdflatex when it is installed."""
    if not shutil.which("pdflatex"):
        print(f"pdflatex not found: compile {tex} elsewhere")
        return
    r = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", tex.name],
                       cwd=tex.parent, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    pdf = tex.with_suffix(".pdf")
    print(f"written: {pdf}" if r.returncode == 0
          else f"pdflatex failed: see {tex.with_suffix('.log')}")


def main(argv: Optional[Sequence[str]] = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("dataset", help="for example BNCI2014_001")
    p.add_argument("--out", default=None, help="output folder (default: paper/<dataset>)")
    p.add_argument("--results", default=os.environ.get("RFL_RESULTS", "results"),
                   help="results folder (default: $RFL_RESULTS)")
    p.add_argument("--xsubj", action="store_true", help="add the cross-subject study")
    a = p.parse_args(argv)
    root, out = Path(a.results), Path(a.out or f"paper/{a.dataset}")
    out.mkdir(parents=True, exist_ok=True)
    for old in [*out.glob("tab_*.tex"), *out.glob("fig_*.tex"), *out.glob("results.*")]:
        old.unlink()                    # a study without runs leaves no stale file
    details = []

    bn = final_runs(root, a.dataset, ("bn", "bn_eegnet", "bn_pooled", "bn_pooled_eegnet"))
    if bn is not None:
        _write(out / "tab_bn.tex", bn_table(bn_cells(bn)))
        det = client_details(bn)
        details.append(det.assign(study="bn"))
        tests = bn_tests(det) if not det.empty else pd.DataFrame()
        if not tests.empty:
            tests.to_csv(out / "bn_tests.csv", index=False)
            _write(out / "tab_bn_tests.tex", bn_tests_table(tests))
        for m in MODELS:
            lines = client_table(det, m) if not det.empty else None
            if lines:
                _write(out / f"tab_bn_clients_{m}.tex", lines)
        bn_rounds(bn, out / "fig_bn_rounds.tex")

    ds = final_runs(root, a.dataset, ("datasize", "datasize_eegnet", "datasize_iid",
                                      "datasize_iid_eegnet"))
    if ds is not None:
        t = _datasize_rows(ds)
        _write(out / "tab_datasize.tex", datasize_table(t))
        datasize_figure(t, out / "fig_datasize.tex")
        details.append(client_details(ds).assign(study="datasize"))

    if a.xsubj:
        from rfl.analysis import xsubj as XS
        rec = XS.write_all(root, a.dataset, out)
        if rec is not None:
            details.append(rec.rename(columns={"acc": "test_acc"})
                           .assign(study="xsubj", subjects=rec.subject.astype(str)))

    if not details:
        raise SystemExit(f"no final run of {a.dataset} under {root}")
    pd.concat(details).to_csv(out / "clients.csv", index=False)
    print(f"written: {out / 'clients.csv'}")
    compile_pdf(document(out, a.dataset))


if __name__ == "__main__":
    main()
