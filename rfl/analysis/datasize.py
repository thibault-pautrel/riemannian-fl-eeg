"""Accuracy against the number of calibration trials: table and figure.

Reads the final runs of the data-quantity plans (mi_datasize, mi_datasize_eegnet,
mi_datasize_tslr, and the IID controls mi_datasize_iid, mi_datasize_iid_eegnet, which
the glob of the example below includes) and plots, for each scenario, the test accuracy
of every arm against N (calibration trials per class and subject, log scale). The
curves of IID clients have open markers:

    U   every subject has N trials: mean accuracy over the subjects
    H   a few subjects have N trials, the others all theirs: mean accuracy of the
        subjects with N trials

Each point is the mean over the seeds of `reduced_test_acc` (the mean accuracy of the
reduced clients, every client in U and full), with its standard error over the seeds.
The .csv holds every curve of both network models: compare SPDNet and EEGNet there.
One figure per network model (SPDNet, EEGNet), with the TS+LR baselines on each. The
colour gives the paradigm and the head (local, federated with a shared head, a shared
head re-fitted on each client, a personal head), the line style the normalisation
(solid: batch norm kept on each client, dashed: shared batch norm, dotted: none). The
table names each curve in full, for example "Federated · SPDNet · shared head · FedBN".
The point "all" (no reduction) is drawn at the right of the axis. With --pairs, each
federated curve minus the best local curve (chosen on validation), per subject (each
averaged over its seeds; per seed for IID clients): mean, Student 95 % interval and
Holm-corrected Wilcoxon test (`paired_gain`).

    python -m rfl.analysis.datasize $RFL_RESULTS/mi_BNCI2014_001_datasize*/final \\
        --out datasize_BNCI2014_001
"""

from __future__ import annotations

import argparse
import math
import re
from typing import Dict, Optional

import numpy as np
import pandas as pd

from rfl.analysis.results import load_runs

MODELS = {"spdnet": "SPDNet", "eegnet": "EEGNet", "tslr": "TS+LR"}
HEADS = {"shared": "shared head", "shared+refit": "shared head, re-fitted",
         "fedper": "personal head (FedPer)", "local": "", "pooled": ""}
NORMS = {"nobn": "no BN", "bn": "FedBN", "bnshared": "shared BN"}


def parse_arm(arm: str) -> Dict[str, Optional[str]]:
    """Scenario, normalisation and N from an arm name of the data-quantity plans."""
    m = re.search(r"_(nobn|bn|bnshared)_(U\d+|H\d+|full)$", arm or "")
    if m:
        norm, scen = m.group(1), m.group(2)
    else:
        t = re.search(r"_(U\d+|H\d+|full)$", arm or "")
        norm, scen = None, (t.group(1) if t else None)
    return {"norm": norm, "scenario": scen}


def family(model: str, scope: str) -> str:
    """Paradigm, model and head of a curve (its colour in the figure)."""
    m = MODELS.get(model, model)
    if str(scope).startswith("central"):         # --pooled (plans/mi_datasize_pooled.py)
        head = "head per subject" if "hsubject" in str(scope) else "shared head"
        return f"Centralised · {m} · {head}"
    if scope == "pooled":
        return f"Pooled re-centred · {m} (not federated)"
    if scope == "local":
        return f"Local · {m}"
    return f"Federated · {m} · {HEADS.get(scope, scope)}"


def norm_name(model: str, scope: str, norm: Optional[str]) -> str:
    """Normalisation of a curve (its line style in the figure)."""
    if model == "tslr" or norm is None:
        return ""
    if str(scope).startswith("central") and norm == "bn":
        return "BN per subject"
    if scope == "local":
        return "BN" if norm == "bn" else "no BN"
    return NORMS.get(norm, norm)


def label(model: str, scope: str, norm: Optional[str]) -> str:
    """Curve name: paradigm, model, head, normalisation."""
    n = norm_name(model, scope, norm)
    return family(model, scope) + (f" · {n}" if n else "")


def table(df: pd.DataFrame) -> pd.DataFrame:
    """One row per (scenario, curve, N): mean and standard error over the seeds."""
    rows = []
    for _, r in df.iterrows():
        p = parse_arm(r["arm"])
        if p["scenario"] is None:
            continue
        kind = p["scenario"][0] if p["scenario"] != "full" else "full"
        n = math.inf if p["scenario"] == "full" else int(p["scenario"][1:])
        scope = str(r["scope"]).replace("+refit", "")
        clients = r["clients"] if isinstance(r["clients"], str) else "subject"
        tag = " · IID clients" if clients == "iid" else ""
        base = {"scenario": kind, "N": n, "seed": r["seed"], "model": r["model"],
                "clients": clients, "norm": norm_name(r["model"], scope, p["norm"])}
        rows.append({**base, "family": family(r["model"], scope),
                     "curve": label(r["model"], scope, p["norm"]) + tag,
                     "acc": r["reduced_test_acc"]})
        if str(r["scope"]).endswith("+refit") and not pd.isna(r["reduced_refit_test_acc"]):
            rows.append({**base, "family": family(r["model"], "shared+refit"),
                         "curve": label(r["model"], "shared+refit", p["norm"]) + tag,
                         "acc": r["reduced_refit_test_acc"]})
    t = pd.DataFrame(rows)
    # 'full' belongs to both scenarios (every subject has all its trials).
    full = t[t.scenario == "full"]
    t = pd.concat([t[t.scenario != "full"], full.assign(scenario="U"),
                   full.assign(scenario="H")])
    g = t.groupby(["scenario", "model", "clients", "family", "norm", "curve", "N"])["acc"]
    out = g.agg(["mean", "count", "std"]).reset_index()
    out["se"] = out["std"] / np.sqrt(out["count"])
    out[["mean", "std", "se"]] *= 100
    return out


# Colour: paradigm and head. Line and marker: normalisation.
FAMILY_ORDER = ("Local · TS+LR", "Pooled re-centred", "Local", "shared head, re-fitted",
                "head per subject", "Centralised", "shared head", "personal head")
FAMILY_COLORS = ("#52514e", "#a3a29c", "#eb6834", "#eda100", "#7b4ea3", "#b79fd0",
                 "#2a78d6", "#1baf7a")
NORM_STYLES = {"": ("-", "D"), "FedBN": ("-", "o"), "BN": ("-", "o"),
               "BN per subject": ("-", "o"),
               "shared BN": ("--", "s"), "no BN": (":", "^")}


def _family_rank(f: str) -> int:
    for i, key in enumerate(FAMILY_ORDER):
        if key in f and not (key == "Local" and "TS+LR" in f) \
                and not (key == "shared head" and "re-fitted" in f):
            return i
    return len(FAMILY_ORDER)


def plot(tab: pd.DataFrame, path: str, title: str = "") -> None:
    """One figure, two panels (U, H). `tab` holds one network model and the baselines."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import NullLocator
    fams = sorted(tab.family.unique(), key=_family_rank)
    color = {f: FAMILY_COLORS[min(_family_rank(f), len(FAMILY_COLORS) - 1)] for f in fams}
    ns = sorted(n for n in tab.N.unique() if np.isfinite(n))
    x_full = (max(ns) * 2) if ns else 1
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    for ax, scen, ylab in ((axes[0], "U", "test accuracy, all subjects (%)"),
                           (axes[1], "H", "test accuracy, subjects with N trials (%)")):
        sub = tab[tab.scenario == scen]
        for (fam, norm, clients), d in sub.groupby(["family", "norm", "clients"]):
            d = d.sort_values("N")
            x = [x_full if not np.isfinite(n) else n for n in d.N]
            ls, mk = NORM_STYLES.get(norm, ("-", "o"))
            ax.errorbar(x, d["mean"], yerr=d["se"], color=color[fam], marker=mk, ls=ls,
                        lw=1.8, ms=6, capsize=2,
                        mfc="white" if clients == "iid" else color[fam])
        ax.set_xscale("log")
        ax.xaxis.set_minor_locator(NullLocator())
        has_full = bool((~np.isfinite(tab.N)).any())
        ax.set_xticks(ns + ([x_full] if has_full else []))
        ax.set_xticklabels([f"{n:g}" for n in ns] + (["all"] if has_full else []))
        ax.set_xlabel("calibration trials per class and subject (N)")
        ax.set_ylabel(ylab)
        ax.set_title("every subject has N trials" if scen == "U" else
                     "some subjects have N trials, the others all theirs", fontsize=10)
        ax.grid(alpha=0.25, lw=0.6)
        ax.spines[["top", "right"]].set_visible(False)
    handles = [Line2D([], [], color=color[f], lw=3) for f in fams]
    labels = list(fams)
    present = set(tab.norm)
    norms = [n for n in ("FedBN", "shared BN", "no BN")
             if n in present or (n == "FedBN" and "BN" in present)]
    handles += [Line2D([], [], color="#52514e", ls=NORM_STYLES[n][0],
                       marker=NORM_STYLES[n][1], lw=1.8) for n in norms]
    labels += [{"FedBN": "BN on each client (FedBN, local)"}.get(n, n) for n in norms]
    if (tab.clients == "iid").any():
        handles.append(Line2D([], [], color="#52514e", marker="o", mfc="white", ls=""))
        labels.append("IID clients (open markers)")
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=8.5,
               bbox_to_anchor=(0.5, 0.0))
    nrow = math.ceil(len(labels) / 3)
    fig.tight_layout(rect=(0, 0.04 * nrow + 0.02, 1, 1))
    if title:
        fig.text(0.5, 0.0, title, ha="center", va="top", fontsize=9)
    fig.savefig(path, dpi=200, bbox_inches="tight")


def paired_gain(df: pd.DataFrame) -> pd.DataFrame:
    """Per scenario, client partition and N: each federated curve (re-fitted heads
    included) minus the best local curve of the same scenario and partition.

    The best local curve is chosen on its validation accuracy (mean over the seeds),
    never on the test. With subject clients the unit is the subject: the difference of
    its test accuracies, each averaged over its seeds, then the mean over the subjects
    with a Student 95 % interval and a Wilcoxon signed-rank test, Holm-corrected over the
    federated curves of the scenario. With IID clients a client is no subject: the unit
    is the seed (the client mean accuracy). TS+LR has no IID run."""
    from scipy.stats import t as student, wilcoxon

    from rfl.analysis.results import subject_rows
    from rfl.analysis.stats import holm_bonferroni
    runs = []
    for _, r in df.iterrows():
        p = parse_arm(r["arm"])
        if p["scenario"] in (None, "full"):
            continue
        scope = str(r["scope"]).replace("+refit", "")
        clients = r["clients"] if isinstance(r["clients"], str) else "subject"
        tag = " · IID clients" if clients == "iid" else ""
        base = {"scenario": p["scenario"], "clients": clients, "seed": r["seed"],
                "path": r["path"], "val": r["reduced_val_acc"]}
        runs.append({**base, "curve": label(r["model"], scope, p["norm"]) + tag,
                     "acc": 100 * r["reduced_test_acc"], "refit": False})
        if str(r["scope"]).endswith("+refit") and not pd.isna(r["reduced_refit_test_acc"]):
            runs.append({**base, "curve": label(r["model"], "shared+refit", p["norm"]) + tag,
                         "acc": 100 * r["reduced_refit_test_acc"], "refit": True})
    t = pd.DataFrame(runs)
    if t.empty:
        return t
    subj = subject_rows(df)
    subj = subj[subj.reduced] if not subj.empty else subj
    out = []
    for (scen, clients), d in t.groupby(["scenario", "clients"]):
        local = [c for c in d.curve.unique() if c.startswith("Local")]
        vals = d[d.curve.isin(local)].groupby("curve").val.mean().dropna()
        if vals.empty:
            continue
        best = vals.idxmax()

        def unit_values(curve):
            dc = d[d.curve == curve]
            if clients == "iid":
                return dc.groupby("seed").acc.mean()
            s = subj[subj.path.isin(dc.path)]
            col = "refit_acc" if dc.refit.iloc[0] else "acc"
            return 100 * s.dropna(subset=[col]).groupby("subject")[col].mean()

        ref = unit_values(best)
        rows = []
        for c in d.curve.unique():
            if not c.startswith("Federated"):
                continue
            v = unit_values(c)
            diff = (v - ref).dropna()
            if len(diff) < 2:
                continue
            se = diff.std(ddof=1) / math.sqrt(len(diff))
            try:
                p = float(wilcoxon(diff.to_numpy()).pvalue) if len(diff) >= 6 else math.nan
            except ValueError:
                p = 1.0
            rows.append({"scenario": scen, "clients": clients, "curve": c, "vs": best,
                         "unit": "seed" if clients == "iid" else "subject",
                         "gain": diff.mean(),
                         "ci95": float(student.ppf(0.975, len(diff) - 1)) * se,
                         "n": len(diff), "p_value": p})
        ok = [r for r in rows if np.isfinite(r["p_value"])]
        for r, q in zip(ok, holm_bonferroni([r["p_value"] for r in ok])):
            r["p_holm"] = q
        out += rows
    return pd.DataFrame(out)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("roots", nargs="+", help="final folders of the data-quantity plans")
    p.add_argument("--out", default="datasize", help="prefix of the .csv and .png files")
    p.add_argument("--title", default="", help="line under the figure")
    p.add_argument("--pairs", action="store_true", help="also print the paired gains")
    a = p.parse_args(argv)
    df = load_runs(*a.roots)
    dup = df[df.duplicated(["arm", "seed"], keep=False)]
    if not dup.empty:
        raise SystemExit(
            f"{len(dup)} runs share an arm and a seed (final runs of an earlier selection "
            "left in the final folder?), for example:\n  "
            + "\n  ".join(dup.path.head(4)) + "\nMove the stale folders out, then rerun.")
    div = df[df.diverged]
    if not div.empty:
        print(f"warning: {len(div)} final run(s) diverged and are left out: "
              + ", ".join(sorted(set(div.arm))[:6]))
    df = df[~df.diverged]
    seeds = df.groupby("arm").seed.nunique()
    if seeds.nunique() > 1:
        print(f"warning: the arms have {seeds.min()} to {seeds.max()} final seeds "
              "(abandoned or diverged runs): the means are over different seeds")
    tab = table(df)
    tab.to_csv(f"{a.out}.csv", index=False)
    figures = []
    nets = [m for m in ("spdnet", "eegnet") if m in set(tab.model)]
    for m in nets or [None]:
        sub = tab[tab.model.isin([m, "tslr"])] if m else tab
        path = f"{a.out}_{m}.png" if m else f"{a.out}.png"
        plot(sub, path, a.title)
        figures.append(path)
    with pd.option_context("display.width", 200, "display.max_rows", 500):
        for scen in ("U", "H"):
            sub = tab[tab.scenario == scen]
            if sub.empty:
                continue
            piv = sub.pivot_table(index="curve", columns="N", values="mean").round(1)
            piv.columns = ["all" if not np.isfinite(c) else f"{c:g}" for c in piv.columns]
            print(f"\nscenario {scen} (mean test accuracy %, "
                  f"{'all subjects' if scen == 'U' else 'subjects with N trials'})")
            print(piv.to_string())
        if a.pairs:
            gains = paired_gain(df)
            print("\nfederated minus the best local curve (chosen on validation), per "
                  "subject (95 % Student interval, Wilcoxon, Holm):")
            print(gains.round(3).to_string(index=False) if not gains.empty
                  else "  (needs at least two units per arm)")
    print(f"\nwritten: {a.out}.csv " + " ".join(figures))


if __name__ == "__main__":
    main()
