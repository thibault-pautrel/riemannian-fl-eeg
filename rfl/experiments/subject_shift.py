#!/usr/bin/env python3
# file: rfl/experiments/subject_shift.py
"""
Does the gain of a local batch norm follow the shift of each subject?

Congruence model: subject i observes X_i = C_i Z C_i^T. A batch norm shared by the
subjects centres on one mean S and leaves on subject i the factor
T_i = S^{-1/2} S_i^{1/2}, where S_i is the mean of the subject. T_i is orthogonal if and
only if S_i = S, and

    delta_i = || log(S^{-1/2} S_i S^{-1/2}) ||_F

measures how far it is from orthogonal. This is the affine-invariant distance between
S_i and S. The model predicts that the subjects far from the shared mean lose the most
under a shared batch norm.

The script computes delta_i at the input of SPDNet: trace-normalised covariances of all
the trials of the subject, as the training pipeline estimates them, GAH means, and S the
GAH combination of the subject means with uniform weights (the rule of
rfl/models/spd_batchnorm.py). It compares delta_i with the gain of FedBN over a shared
batch norm for the same subject, read from paper/<dataset>/clients.csv (SPDNet, study
'bn', subject clients, full data), and reports the Spearman correlation for each head.
It also reports the ratio of the between-subject to the within-subject dispersion. It
never trains a model.

Usage:
    python -m rfl.experiments.subject_shift --datasets BNCI2014_001

Writes <output-dir>/<dataset>.csv (one row per subject) and <output-dir>/summary.csv.

Requirements: MOABB (the trials usually come from the cache, rfl/data/cache.py).
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from rfl.data.registry import get_subjects

DATASETS = ["BNCI2014_001", "Weibo2014", "Cho2017", "PhysionetMI"]
HEADS = ("shared", "fedper")


# --------------------------------------------------------------------------- #
#  SPD tools
# --------------------------------------------------------------------------- #
def _eig_fun(X: np.ndarray, fun) -> np.ndarray:
    w, V = np.linalg.eigh((X + np.swapaxes(X, -1, -2)) / 2)
    return (V * fun(w)[..., None, :]) @ np.swapaxes(V, -1, -2)


def gah_mean(X: np.ndarray) -> np.ndarray:
    """GAH mean of the matrices X (n, d, d): arithmetic #_{1/2} harmonic."""
    A = X.mean(0)
    H = np.linalg.inv(np.linalg.inv(X).mean(0))
    As, Ai = _eig_fun(A, np.sqrt), _eig_fun(A, lambda w: 1 / np.sqrt(w))
    return As @ _eig_fun(Ai @ H @ Ai, np.sqrt) @ As


def airm_distance(S: np.ndarray, X: np.ndarray) -> np.ndarray:
    """|| log(S^{-1/2} X S^{-1/2}) ||_F for one matrix or a stack X."""
    Si = _eig_fun(S, lambda w: 1 / np.sqrt(w))
    return np.sqrt((np.log(np.linalg.eigvalsh(Si @ X @ Si)) ** 2).sum(-1))


# --------------------------------------------------------------------------- #
#  Shift of each subject, gain of the local batch norm
# --------------------------------------------------------------------------- #
def subject_shifts(covs: np.ndarray, subjects: np.ndarray) -> pd.DataFrame:
    """One row per subject: delta (distance of its mean to the shared mean) and within
    (root mean square distance of its trials to its own mean)."""
    z = covs / np.trace(covs, axis1=-2, axis2=-1)[:, None, None]
    ids = np.unique(subjects)
    means = np.stack([gah_mean(z[subjects == s]) for s in ids])
    shared = gah_mean(means)
    within = [np.sqrt((airm_distance(m, z[subjects == s]) ** 2).mean())
              for s, m in zip(ids, means)]
    return pd.DataFrame({"subject": ids.astype(int), "delta": airm_distance(shared, means),
                         "within": within})


def bn_gains(clients_csv: Path) -> pd.DataFrame:
    """One row per subject: for each head, the test accuracy with FedBN and with a
    shared batch norm (mean over the seeds), and their difference."""
    df = pd.read_csv(clients_csv, dtype={"subjects": str})
    df = df[(df.model == "spdnet") & (df.study == "bn") & (df.clients == "subject")
            & df.n_per_class.isna() & df["head"].isin(HEADS)]
    acc = df.pivot_table(index="subjects", columns=["head", "norm"], values="test_acc")
    out = pd.DataFrame({"subject": acc.index.astype(int)})
    for head in HEADS:
        out[f"acc_fedbn_{head}"] = acc[head, "bn"].to_numpy()
        out[f"acc_sharedbn_{head}"] = acc[head, "shared"].to_numpy()
        out[f"gain_{head}"] = out[f"acc_fedbn_{head}"] - out[f"acc_sharedbn_{head}"]
    return out


def analyze(dataset: str, args) -> dict:
    """Shifts and gains of one dataset: writes <dataset>.csv, returns the summary."""
    from rfl.experiments.analyze_covariances import load_covariances

    loaded = load_covariances(dataset, get_subjects(dataset), args.task, args.estimator,
                              args.shrinkage, args.regularization, args.resample, None)
    table = subject_shifts(loaded["covs"], loaded["subjects"]).merge(
        bn_gains(Path(args.paper_dir) / dataset / "clients.csv"), on="subject")
    table.to_csv(Path(args.output_dir) / f"{dataset}.csv", index=False)

    summary = {"dataset": dataset, "subjects": len(table),
               "channels": loaded["n_channels"],
               "delta_mean": table.delta.mean(),
               "between_within": (table.delta ** 2).mean() / (table.within ** 2).mean()}
    for head in HEADS:
        rho, pval = spearmanr(table.delta, table[f"gain_{head}"])
        summary.update({f"gain_{head}": table[f"gain_{head}"].mean(),
                        f"rho_{head}": rho, f"p_{head}": pval})
    return summary


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.strip().split("\n")[0])
    p.add_argument("--datasets", type=str, nargs="+", default=DATASETS)
    p.add_argument("--task", type=str, default="all_classes")
    p.add_argument("--estimator", type=str, default="scm", choices=["scm", "lwf"])
    p.add_argument("--shrinkage", type=float, default=0.0)
    p.add_argument("--regularization", type=float, default=0.0)
    p.add_argument("--resample", type=float, default=128.0)
    p.add_argument("--paper-dir", type=str, default="paper",
                   help="Folder of the paper tables (paper/<dataset>/clients.csv).")
    p.add_argument("--output-dir", type=str, default="results/subject_shift")
    args = p.parse_args(argv)

    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    summary = pd.DataFrame([analyze(d, args) for d in args.datasets])
    summary.to_csv(Path(args.output_dir) / "summary.csv", index=False)
    print(summary.to_string(index=False, float_format=lambda v: f"{v:.3g}"))


if __name__ == "__main__":
    main()
