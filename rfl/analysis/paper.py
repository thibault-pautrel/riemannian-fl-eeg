"""LaTeX tables and pgfplots figures of the batch-norm, data-quantity and cross-subject
studies.

    python -m rfl.analysis.paper BNCI2014_001 --out paper/BNCI2014_001 [--xsubj]

Reads the final runs of one dataset under $RFL_RESULTS (mi_<dataset>_bn, _bn_eegnet,
the personalisation baselines _pers, _pers_eegnet, _pers_classical, the data quantity
_datasize, _datasize_eegnet, _datasize_iid, _datasize_iid_eegnet, _datasize_tslr, and
with --xsubj _xsubj, _xsubj_eegnet, _xsubj_tslr) and writes, for the studies that have
runs:

    tab_bn.tex                 batch norm and baselines: mean test accuracy over the
                               subjects of every arm
    tab_bn_tests.tex, bn_tests.csv
                               batch norm and baselines: paired tests over the subjects
                               (`bn_tests`)
    tab_bn_clients_<model>.tex batch norm: test accuracy of each subject
    fig_bn_rounds.tex          batch norm: client mean test accuracy against the round
    tab_datasize_tests.tex, datasize_tests.csv
                               data quantity: paired tests over the subjects, per N
                               (`datasize_tests`)
    tab_tslr*.tex              TS+LR, reference point, rotations and number of subjects
                               (plan _tslr_theory, rfl/analysis/tslr_theory.py)
    tab_datasize.tex           data quantity: accuracy against N (scenario U), subject
                               clients, then IID clients (the control), then TS+LR
    fig_datasize.tex           data quantity: the same as a figure, one panel per network
                               and client partition, TS+LR in grey on the subject panels
    tab_xsubj*.tex, fig_xsubj.tex, xsubj_*.csv
                               with --xsubj: cross-subject study (rfl/analysis/xsubj.py)
    clients.csv                every final run: test accuracy of each client
    results.tex, results.pdf   one document with all of them (pdf when pdflatex is found)

Rows of tab_bn. With subject clients: Local, FedPer, FedRep, Shared head, Shared head +
FT (the shared head of the batch-norm study re-fitted by each client after training,
kept only when it raises the client's validation accuracy: FedAvg + fine-tuning), FedBS and Ditto. Centralised: one model on the pooled training
trials, with a shared head or a head per subject, and one batch norm per subject
(column "BN (FedBN)") or one for all (column "shared BN"). Each centralised cell has the
personal capacity of the federated cell above it (FedPer + FedBN and the head per
subject with a batch norm per subject, and so on): their difference is the cost of the
federation. The shared head with a shared batch norm is the centralised run of the
batch-norm study. Classical, in one cell across the networks: TS+LR local (one model per
subject) and TS+LR centralised (each subject re-centred on its Riemannian mean, then one
logistic regression on the trials of every subject: the classical counterpart of the
centralised shared head with a batch norm per subject). MDM (mi_pers_classical) is in
clients.csv only.

Every accuracy of tab_bn is the mean over the subjects of their own test accuracy
(client_mean_acc, subject_mean_acc), so that the federated, centralised and classical
rows estimate the same quantity. A centralised run without per-subject accuracies (run
before they were recorded) falls back to the accuracy on the pooled test trials, marked
with a dagger.

Accuracies are in %. Tables: mean ± standard deviation over the seeds, best mean in bold
(per row and network for the batch norm, per column and block for the data quantity), the
number of seeds in brackets when some are missing (diverged runs, left out). Figures:
mean over the seeds, with the standard error as error bars. A shared head is reported as
trained, and its re-fit (if any) on a row of its own (Shared head + FT).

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
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from rfl.analysis import datasize as D
from rfl.analysis.results import load_runs, refit_client_accs
from rfl.analysis.tikz import grid_figure

MODELS = {"spdnet": "SPDNet", "eegnet": "EEGNet"}
CLASSICAL = {"tslr": "TS+LR, local",
             "tslr_pooled": "TS+LR, centralised (re-centred per subject)"}
HEADS = {"local": "Local", "fedper": "FedPer", "fedrep": "FedRep", "shared": "Shared head",
         "ft": "Shared head + FT", "fedbs": "FedBS", "ditto": "Ditto",
         "central": "Shared head", "central_hsubject": "Head per subject", **CLASSICAL}
# Rows of tab_bn, by client partition.
ROWS = {"subject": ["local", "fedper", "fedrep", "shared", "ft", "fedbs", "ditto"],
        "iid": ["local", "fedper", "shared", "ft"],
        "pooled": ["central", "central_hsubject"],
        "classical": list(CLASSICAL)}
GROUPS = {"subject": "subject", "iid": "IID", "pooled": "centralised", "classical": "--"}
NORMS = {"nobn": "no BN", "bn": "BN (FedBN)", "shared": "shared BN"}
DAGGER = "$^\\dagger$"
# Colour: paradigm and head. Line and mark: normalisation.
COLOURS = {"rflLocal": "EB6834", "rflShared": "2A78D6", "rflFedper": "1BAF7A",
           "rflTSLR": "52514E", "rflTSLRpooled": "A3A29C",
           "rflCentralH": "7B4EA3", "rflCentral": "B79FD0"}
HEAD_COLOUR = {"local": "rflLocal", "fedper": "rflFedper", "shared": "rflShared",
               "central_hsubject": "rflCentralH", "central": "rflCentral"}
NORM_LINE = {"bn": ("solid", "*"), "shared": ("dashed", "square*"),
             "nobn": ("densely dotted", "triangle*"), "": ("solid", "diamond*")}


def norm_of(arch: str) -> str:
    """Normalisation of an architecture label (rfl/analysis/results.py:arch_name)."""
    arch = str(arch)
    return "shared" if arch.endswith("bnshared") else "bn" if arch.endswith("_bn") else "nobn"


def head_of(scope, clients) -> str:
    """Row key of a federated run: its personalisation (`scope`), or for a centralised
    run in the federated runner (clients 'pooled') its head."""
    s = str(scope).replace("+refit", "")
    if clients == "pooled":
        return "central_hsubject" if s.startswith("central_hsubject") else "central"
    return {"shared_fedbs": "fedbs"}.get(s, s)


def arm_label(head: str, norm: str) -> str:
    """Name of a cell of tab_bn in the paired tests."""
    if head in CLASSICAL:
        return CLASSICAL[head]
    if head.startswith("central"):
        n = "BN per subject" if norm == "bn" else NORMS[norm]
        return f"Centralised, {HEADS[head].lower()}, {n}"
    return f"{HEADS.get(head, head)}, {NORMS[norm]}"


def classical_key(model: str, scope) -> str:
    """Row key of a TS+LR or MDM run."""
    return model + ("_pooled" if str(scope) == "pooled" else "")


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


def _concat(*dfs: Optional[pd.DataFrame]) -> Optional[pd.DataFrame]:
    dfs = [d for d in dfs if d is not None]
    return pd.concat(dfs, ignore_index=True) if dfs else None


def classical_runs(root: Path, dataset: str) -> Optional[pd.DataFrame]:
    """TS+LR and MDM on all the trials: mi_<dataset>_pers_classical, completed by the
    runs on all the trials of mi_<dataset>_datasize_tslr (TS+LR pooled, and TS+LR per
    subject before mi_pers_classical has run)."""
    pc = final_runs(root, dataset, ("pers_classical",))
    dt = final_runs(root, dataset, ("datasize_tslr",))
    if dt is not None:
        dt = dt[dt.n_per_class.isna()]
        if pc is not None:
            done = set(zip(pc.model, pc.scope))
            dt = dt[[(m, sc) not in done for m, sc in zip(dt.model, dt.scope)]]
    return _concat(pc, dt)


# --------------------------------------------------------------------------- #
#  Table helpers
# --------------------------------------------------------------------------- #
def _cell(stats: Optional[pd.Series], bold: bool, n_max: int, mark: str = "") -> str:
    """'$m \\pm s$', the mean in bold, the number of seeds when below `n_max`, then
    `mark`."""
    if stats is None or not stats["count"]:
        return "--"
    m = f"\\mathbf{{{stats['mean']:.1f}}}" if bold else f"{stats['mean']:.1f}"
    s = stats["std"] if stats["count"] > 1 else 0.0
    n = f"\\,{{\\scriptsize ({int(stats['count'])})}}" if stats["count"] < n_max else ""
    return f"${m} \\pm {s:.1f}${n}{mark}"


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
    """One row per run and row of tab_bn: model, clients, head, norm, seed, acc (%),
    and `fallback` when the accuracy is that of the pooled test trials.

    The classical baselines get the model 'classical'. The centralised run of the
    batch-norm study is the centralised shared head with a shared batch norm. A shared
    head re-fitted after training adds a row 'ft' (its re-fitted accuracy)."""
    rows = []
    for _, r in df.iterrows():
        norm = norm_of(r.arch)
        if r.model in ("tslr", "mdm"):
            rows.append(("classical", "classical", classical_key(r.model, r.scope), "nobn",
                         r.seed, r.client_mean_acc, False))
            continue
        if r.kind == "centralized":
            fallback = pd.isna(r.subject_mean_acc)
            rows.append((r.model, "pooled", "central", "shared" if norm == "bn" else norm,
                         r.seed, r.test_acc if fallback else r.subject_mean_acc, fallback))
            continue
        head = head_of(r.scope, r.clients)
        rows.append((r.model, r.clients, head, norm, r.seed, r.client_mean_acc, False))
        if str(r.scope).endswith("+refit") and r.clients != "pooled":
            rows.append((r.model, r.clients, "ft", norm, r.seed, r.reduced_refit_test_acc,
                         False))
    t = pd.DataFrame(rows, columns=["model", "clients", "head", "norm", "seed", "acc",
                                    "fallback"])
    t = t.dropna(subset=["acc"])
    t["acc"] *= 100
    return t


def bn_table(cells: pd.DataFrame) -> List[str]:
    """Rows: client partition and head. Columns: network and normalisation. The
    classical baselines span the columns of every network."""
    models = [m for m in MODELS if m in set(cells.model)]
    norms = [n for n in NORMS if n in set(cells[cells.model != "classical"].norm)]
    k = len(norms)
    stats = {key: _stats(g.acc)
             for key, g in cells.groupby(["model", "clients", "head", "norm"])}
    marked = {key for key, g in cells.groupby(["model", "clients", "head", "norm"])
              if g.fallback.any()}
    n_max = int(max(s["count"] for s in stats.values()))
    lines = [f"\\begin{{tabular}}{{ll{'c' * k * len(models)}}}", "\\toprule",
             " & & " + " & ".join(f"\\multicolumn{{{k}}}{{c}}{{{MODELS[m]}}}" for m in models)
             + " \\\\",
             "".join(f"\\cmidrule(lr){{{3 + k * i}-{2 + k * (i + 1)}}}"
                     for i in range(len(models))),
             "Clients & Head & " + " & ".join([NORMS[n] for n in norms] * len(models))
             + " \\\\", "\\midrule"]
    groups = [c for c in ROWS if c in set(cells.clients)]
    for gi, clients in enumerate(groups):
        if gi:
            lines.append("\\midrule")
        first = True
        for head in ROWS[clients]:
            if clients == "classical":
                v = stats.get(("classical", "classical", head, "nobn"))
                if v is None:
                    continue
                parts = [f"\\multicolumn{{{k * len(models)}}}{{c}}{{{_cell(v, False, n_max)}}}"]
            else:
                parts = []
                for m in models:
                    keys = [(m, clients, head, n) for n in norms]
                    vals = [stats.get(key) for key in keys]
                    best = _best(vals)
                    parts += [_cell(v, v is not None and v["mean"] == best, n_max,
                                    DAGGER if key in marked else "")
                              for key, v in zip(keys, vals)]
                if all(p == "--" for p in parts):
                    continue
            name = GROUPS[clients] if first else ""
            lines.append(f"{name} & {HEADS[head]} & " + " & ".join(parts) + " \\\\")
            first = False
    lines += ["\\bottomrule", "\\end{tabular}"]
    return lines


def client_details(df: pd.DataFrame) -> pd.DataFrame:
    """One row per federated run and client: its subjects, test accuracy (%) and row of
    tab_bn (`head`, `norm`). A re-fitted shared head adds the rows of head 'ft'."""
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
        refit = refit_client_accs(res)
        classical = r.model in ("tslr", "mdm")
        base = {"arm": r.arm, "model": r.model, "arch": r.arch, "clients": r.clients,
                "scope": r.scope, "n_per_class": r.n_per_class, "seed": r.seed,
                "head": (classical_key(r.model, r.scope) if classical
                         else head_of(r.scope, r.clients)),
                "norm": "nobn" if classical else norm_of(r.arch)}
        for head, values in ((base["head"], acc), ("ft", refit)):
            for i, a in enumerate(values):
                s = subjects[i] if i < len(subjects) else []
                rows.append({**base, "head": head, "client": i,
                             "subjects": "+".join(str(x) for x in s),
                             "test_acc": 100 * a if a is not None else math.nan})
    return pd.DataFrame(rows)


def _paired(diff: pd.Series) -> Dict[str, float]:
    """A paired comparison over the subjects: mean difference, half-width of its Student
    95 % interval, share of subjects improved, Wilcoxon signed-rank p-value (NaN below 6
    subjects)."""
    from scipy.stats import t as student, wilcoxon
    se = diff.std(ddof=1) / math.sqrt(len(diff))
    try:
        p = float(wilcoxon(diff.to_numpy()).pvalue) if len(diff) >= 6 else math.nan
    except ValueError:                # every difference is zero
        p = 1.0
    return {"n": len(diff), "diff": diff.mean(),
            "ci95": float(student.ppf(0.975, len(diff) - 1)) * se,
            "win": float((diff > 0).mean()), "p_value": p}


def _holm(group: List[Dict]) -> List[Dict]:
    """`group` with the Holm-adjusted p-value of its tests ('p_holm')."""
    from rfl.analysis.stats import holm_bonferroni
    ok = [r for r in group if np.isfinite(r["p_value"])]
    for r, q in zip(ok, holm_bonferroni([r["p_value"] for r in ok])):
        r["p_holm"] = q
    return group


def bn_tests(det: pd.DataFrame) -> pd.DataFrame:
    """Paired tests of tab_bn over the subjects (subject clients). Batch-norm study:
    each federated head against the local models of the same normalisation, and each
    normalisation against no batch norm for the same head. Cost of the federation: each
    federated arm against the centralised arm of the same personal capacity.
    Baselines: FedPer + FedBN against FedRep, the re-fitted shared head, FedBS, Ditto,
    and TS+LR local and centralised. A subject's accuracy is averaged over its seeds; Wilcoxon signed-rank
    over the subjects, Student 95 % interval of the mean difference, Holm within each
    network (the classical baselines are compared with each network)."""
    d = det[det.clients.isin(["subject", "pooled"])]
    if d.empty:
        return pd.DataFrame()
    classical = d[d.model.isin(["tslr", "mdm"])]
    d = pd.concat([d[d.model.isin(list(MODELS))]]
                  + [classical.assign(model=m) for m in MODELS])
    acc = d.groupby(["model", "head", "norm", "subjects"]).test_acc.mean()
    pairs = [((h, n), ("local", n)) for h in ("fedper", "shared") for n in NORMS]
    pairs += [((h, n), (h, "nobn")) for h in ("local", "fedper", "shared")
              for n in ("bn", "shared")]
    pairs += [(("fedper", "bn"), ("central_hsubject", "bn")),
              (("shared", "bn"), ("central", "bn")),
              (("fedper", "shared"), ("central_hsubject", "shared"))]
    pairs += [(("fedper", "bn"), b) for b in (("fedrep", "bn"), ("ft", "bn"), ("fedbs", "bn"),
                                             ("ditto", "bn"), ("tslr", "nobn"),
                                             ("tslr_pooled", "nobn"))]
    rows = []
    for m in MODELS:
        group = []
        for a, b in pairs:
            if (m, *a) not in acc.index or (m, *b) not in acc.index:
                continue
            diff = (acc.loc[(m, *a)] - acc.loc[(m, *b)]).dropna()
            if len(diff) < 2:
                continue
            group.append({"model": m, "arm": arm_label(*a), "vs": arm_label(*b),
                          **_paired(diff)})
        rows += _holm(group)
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
    d["base"] = d["head"]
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
    scope = df.scope.astype(str).str.replace("+refit", "", regex=False)
    fed = df[(df.kind == "federated") & (df.clients == "subject")
             & scope.isin(["fedper", "shared"])]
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
        if f.startswith("Pooled"):
            return "pooled"
        if f.startswith("Centralised"):
            return "central_hsubject" if f.endswith("head per subject") else "central"
        return "refit" if "re-fitted" in f else "shared" if "shared head" in f else "fedper"

    t["head"] = t.family.map(head)
    t = t[t["head"] != "refit"]                 # the shared head is reported as trained
    t["normkey"] = t.norm.map({"": "", "BN": "bn", "FedBN": "bn", "BN per subject": "bn",
                               "shared BN": "shared", "no BN": "nobn"})
    t.loc[t.clients == "pooled", "clients"] = "subject"   # next to the subject clients
    nets = t.model.isin(list(MODELS))
    if nets.any():                              # TS+LR at the N of the networks only
        t = t[nets | t.N.isin(set(t.N[nets]))]
    return t


DS_PAIRS = [(("fedper", "bn"), ("local", "bn")), (("shared", "bn"), ("local", "bn")),
            (("shared", "bn"), ("fedper", "bn")),
            (("fedper", "bn"), ("central_hsubject", "bn")),
            (("shared", "bn"), ("central", "bn")),
            (("tslr_pooled", "nobn"), ("tslr", "nobn"))]


def datasize_tests(det: pd.DataFrame) -> pd.DataFrame:
    """Paired tests of tab_datasize over the subjects (subject clients), for each
    network and each N: the federated arms against the local models, against each other
    and against the centralised arm of the same personal capacity, and TS+LR
    centralised against local. Statistics as `bn_tests`, Holm within a network and N."""
    d = det[det.clients.isin(["subject", "pooled"])]
    if d.empty:
        return pd.DataFrame()
    d = d.assign(N=d.n_per_class.astype(float).fillna(math.inf))
    acc = d.groupby(["model", "N", "head", "norm", "subjects"]).test_acc.mean()
    rows = []
    order = [*MODELS, "tslr"]
    for m, n in sorted({k for k in zip(d.model, d.N) if k[0] in order},
                       key=lambda k: (order.index(k[0]), k[1])):
        group = []
        for a, b in DS_PAIRS:
            if (m, n, *a) not in acc.index or (m, n, *b) not in acc.index:
                continue
            diff = (acc.loc[(m, n, *a)] - acc.loc[(m, n, *b)]).dropna()
            if len(diff) >= 2:
                group.append({"model": m, "N": n, "arm": arm_label(*a),
                              "vs": arm_label(*b), **_paired(diff)})
        rows += _holm(group)
    return pd.DataFrame(rows)


def datasize_tests_table(t: pd.DataFrame) -> List[str]:
    lines = ["\\begin{tabular}{llllrrrr}", "\\toprule",
             "Net. & $N$ & Arm & vs & $\\Delta$ (pp) & 95\\,\\% CI & win & "
             "$p_\\mathrm{Holm}$ \\\\", "\\midrule"]
    for r in t.to_dict("records"):
        q = r.get("p_holm", math.nan)
        p = "--" if not np.isfinite(q) else (f"\\textbf{{{q:.3f}}}" if q < 0.05 else f"{q:.3f}")
        n = "all" if not np.isfinite(r["N"]) else f"{r['N']:g}"
        lines.append(f"{MODELS.get(r['model'], 'TS+LR')} & {n} & {r['arm']} & {r['vs']} & "
                     f"{r['diff']:+.1f} & $\\pm${r['ci95']:.1f} & {r['win']:.2f} & {p} \\\\")
    return lines + ["\\bottomrule", "\\end{tabular}"]


DS_HEADS = {"local": "Local", "pooled": "Centralised, re-centred per subject",
            "fedper": "FedPer",
            "shared": "Shared head", "central_hsubject": "Centralised, head per subject",
            "central": "Centralised, shared head"}
NORM_ORDER = ["", "nobn", "bn", "shared"]
TSLR_COLOUR = {"local": "rflTSLR", "pooled": "rflTSLRpooled"}


PARTITIONS = {"subject": "", "iid": ", IID clients"}


def _blocks(t: pd.DataFrame, keep_empty: bool = False):
    """(title, rows) of each network and client partition, subject clients first, then
    TS+LR (subject clients).

    With keep_empty (the figure), a partition with runs yields every network of `t`,
    (title, None) when the partition has none of its runs: the grid of the figure stays
    aligned. TS+LR is then drawn on the panels of subject clients (`datasize_figure`).
    """
    nets = [m for m in MODELS if m in set(t.model)]
    for c, suffix in PARTITIONS.items():
        if not (t.clients == c).any():
            continue
        for m in nets:
            b = t[(t.model == m) & (t.clients == c)]
            if not b.empty or keep_empty:
                yield MODELS[m] + suffix, (b if not b.empty else None)
    b = t[(t.model == "tslr") & (t.clients == "subject")]
    if not keep_empty and not b.empty:
        yield "TS+LR", b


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
            norm = ("BN per subject" if h.startswith("central")
                    else NORMS.get(nk, "") if h not in ("local", "pooled")
                    else {"bn": "BN", "nobn": "no BN"}.get(nk, "--"))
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
    tslr = t[(t.model == "tslr") & (t.clients == "subject")]
    panels, used = [], set()
    for title, sub in blocks:
        if sub is None:
            panels.append(None)
            continue
        series = []
        if "IID" not in title:                      # TS+LR on the subject panels
            for h, g in tslr.groupby("head"):
                g = g.sort_values("N")
                series.append({"style": f"{TSLR_COLOUR[h]}, thick, mark=diamond*, "
                                        "mark size=1.5pt",
                               "x": [x_all if not np.isfinite(n) else n for n in g.N],
                               "y": g["mean"].tolist(), "err_lo": g["se"].tolist(),
                               "err_hi": g["se"].tolist()})
                used.add(("tslr_" + h, ""))
            sub = pd.concat([sub, tslr])
        for (h, nk), g in sub[sub.model != "tslr"].groupby(["head", "normkey"]):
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
    legend += [(CLASSICAL["tslr" + ("_pooled" if h == "pooled" else "")],
                f"{c}, line width=2pt") for h, c in TSLR_COLOUR.items()
               if ("tslr_" + h, "") in used]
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
    "tab_bn": "Batch norm and personalisation baselines: test accuracy (\\%) averaged "
              "over the subjects, mean $\\pm$ std over the seeds, the number of seeds "
              "in brackets when runs diverged (left out). Best mean of each row and "
              "network in bold. Shared head + FT: the shared head re-fitted by each "
              "client after training, when the re-fit raises its validation accuracy. Centralised: one model trained on the pooled "
              "trials, with one batch norm per subject (column BN) or one for all; each "
              "centralised cell has the personal capacity of the federated cell of the "
              "same column (FedPer: head per subject). TS+LR, one value for both "
              "networks: local (one model per subject), and centralised (each subject "
              "re-centred on its Riemannian mean, then one logistic regression on the "
              "trials of every subject).",
    "tab_bn_tests": "Batch norm and personalisation baselines, subject clients: paired "
                    "comparisons over the subjects (accuracy of a subject averaged over "
                    "its seeds). $\\Delta$: mean difference, with its Student "
                    "95\\,\\% interval; win: share of subjects improved; Wilcoxon "
                    "signed-rank test, Holm within each network.",
    "tab_bn_clients_spdnet": "Batch-norm study, SPDNet, subject clients: test accuracy of "
                             "each subject (\\%). Best mean of each row in bold.",
    "tab_bn_clients_eegnet": "Batch-norm study, EEGNet, subject clients: test accuracy of "
                             "each subject (\\%). Best mean of each row in bold.",
    "fig_bn_rounds": "Batch-norm study, subject clients, federated arms: client mean test "
                     "accuracy against the communication round, mean over the seeds. A "
                     "seed that stopped keeps its last value.",
    "tab_datasize": "Data quantity (every subject has $N$ trials per class): client mean "
                    "test accuracy (\\%). IID clients hold the same trials, dealt at "
                    "random. Centralised: one model on the pooled trials, with a batch "
                    "norm per subject and a head per subject (capacity of FedPer + "
                    "FedBN) or a shared head (capacity of the shared head + FedBN). "
                    "TS+LR: local, and centralised after re-centring each subject. "
                    "Best mean of each column and block in bold.",
    "tab_datasize_tests": "Data quantity, subject clients: paired comparisons over the "
                          "subjects for each $N$ (accuracy of a subject averaged over "
                          "its seeds). Columns as the paired tests of the batch-norm "
                          "study, Holm within each network and $N$.",
    "fig_datasize": "Data quantity: client mean test accuracy against $N$, mean and "
                    "standard error over the seeds. IID clients hold the same trials, "
                    "dealt at random. Grey: TS+LR, local and centralised after "
                    "re-centring each subject.",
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
    from rfl.analysis import tslr_theory as TT, xsubj as XS
    captions = {**CAPTIONS, **TT.CAPTIONS, **XS.captions(out)}
    for title, names in (("Batch norm", ("tab_bn", "tab_bn_tests", "tab_bn_clients_spdnet",
                                         "tab_bn_clients_eegnet", "fig_bn_rounds")),
                         ("Data quantity", ("tab_datasize", "fig_datasize",
                                            "tab_datasize_tests")),
                         ("TS+LR: reference point and rotations", TT.NAMES),
                         ("Cross-subject", XS.names(out))):
        names = [n for n in names if (out / f"{n}.tex").exists()]
        if not names:
            continue
        lines.append(f"\\section{{{title}}}")
        for n in names:
            text = captions[n]
            if DAGGER in (out / f"{n}.tex").read_text():
                text += (f" {DAGGER}: accuracy on the pooled test trials (run without "
                         "per-subject accuracies).")
            caption = f"\\caption{{{text}}}"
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

    bn = _concat(final_runs(root, a.dataset, ("bn", "bn_eegnet", "pers", "pers_eegnet")),
                 classical_runs(root, a.dataset))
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

    ds = final_runs(root, a.dataset, ("datasize", "datasize_eegnet", "datasize_pooled",
                                      "datasize_pooled_eegnet", "datasize_iid",
                                      "datasize_iid_eegnet", "datasize_tslr"))
    if ds is not None:
        t = _datasize_rows(ds)
        _write(out / "tab_datasize.tex", datasize_table(t))
        datasize_figure(t, out / "fig_datasize.tex")
        det = client_details(ds)
        details.append(det.assign(study="datasize"))
        tests = datasize_tests(det) if not det.empty else pd.DataFrame()
        if not tests.empty:
            tests.to_csv(out / "datasize_tests.csv", index=False)
            _write(out / "tab_datasize_tests.tex", datasize_tests_table(tests))

    from rfl.analysis import tslr_theory as TT
    TT.write_all(root, a.dataset, out)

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
