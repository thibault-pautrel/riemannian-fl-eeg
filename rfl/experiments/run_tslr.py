"""Tangent space + logistic regression: the classical Riemannian baseline, per client.

The clients and their data are those of the federated runs (the same split, the same
covariances, the same reduction of rfl/data/reduction.py), so the baseline is paired
with every federated arm of the same seed. Two modes:

    local    each client maps its covariances to the tangent space at the Riemannian
             mean of its own training covariances (pyRiemann TangentSpace) and fits its
             own logistic regression. Nothing is shared.
    pooled   the same per-client tangent spaces, which re-centre every client on its
             own mean (Zanini et al., 2018), then one logistic regression on the training
             vectors of all clients. A non-federated transfer reference: the data are
             pooled.

    xsubj    the cross-subject protocol (rfl/experiments/cross_subject.py,
             --target-subjects): the pooled model of the source subjects, then each
             target re-centred on its own trials and scored as the pooled model, the
             pooled model refitted with its N trials, and a model of its N trials alone
             (target_metrics).

Variants of the two modes, for the study of the reference point and of the rotations
(rfl/experiments/plans/mi_tslr_theory.py):

    --mode fed   the pooled model trained by federated averaging: each client is
                 re-centred on its own mean, takes --fed-local-steps gradient steps on
                 all its trials (1 by default: one local epoch), and the server averages
                 the regressions, until the gradient meets the tolerance of the pooled
                 solver or --fed-max-rounds (`fedavg_logreg`). C is the one the pooled
                 model chooses. The result records whether the rounds converged and how
                 far the federated model ends from the pooled one (tslr.fed)
    --centre     the reference point of a client's tangent space: the mean of its
                 training covariances ('train', the default), of all its covariances,
                 test trials included, labels unused ('all'), or the mean of the
                 training covariances of every client, the same point for all: no
                 re-centring ('global', pooled mode)
    --align      pooled mode: after re-centring, each client's tangent vectors are
                 rotated towards a common frame, from its training class means
                 (`align_rotations`)
    --C-select   'loss' chooses C on the validation cross-entropy instead of the
                 accuracy: the choice for a study of the test loss, which the most
                 accurate C can leave far above that of a constant prediction

With --classifier mdm, each client classifies by minimum distance to the Riemannian
class means of its training covariances (MDM, Barachant et al., 2012; pyRiemann),
instead of tangent space + logistic regression (local mode only, no hyperparameter;
model 'mdm' in the result tables).

The inverse regularisation C is chosen on the validation accuracy of the reduced clients
(all clients without reduction), or of the validation subjects (--val-subjects, each
re-centred on its own trials), from --C-grid, and reported in fl_results.json in the
format of the federated runner (rfl/analysis/results.py reads it; model 'tslr', scope
'local' or 'pooled'). The metrics hold the accuracy and the cross-entropy of the test
trials (global_test_loss, per_client_test_loss).

    python -m rfl.experiments.run_tslr --dataset BNCI2014_001 --mode local \\
        --train-trials-per-class 10 --seed 1 --save-dir out/tslr
"""

from __future__ import annotations

import argparse
import json
import os
import warnings
from typing import Any, Dict, List

import numpy as np

from rfl.experiments.cross_subject import add_split_args, add_target_args, split_config


def _build_arg_parser() -> argparse.ArgumentParser:
    from rfl.data.reduction import add_reduction_args
    from rfl.data.registry import DATASET_CONFIGS
    from rfl.experiments.cli_checks import HelpFormatter
    p = argparse.ArgumentParser(allow_abbrev=False, formatter_class=HelpFormatter,
                                description="Tangent space + logistic regression per "
                                            "client (local) or on re-centred pooled "
                                            "clients (pooled).")
    g = p.add_argument_group("data")
    g.add_argument("--dataset", default=None, choices=sorted(DATASET_CONFIGS))
    g.add_argument("--synthetic-clients", default=None,
                   help="Synthetic SPD .npz: each stored client is one subject.")
    g.add_argument("--subjects", type=int, nargs="+", default=None)
    g.add_argument("--task", default="all_classes",
                   choices=["binary", "all_classes", "no_rest"])
    g.add_argument("--resample", type=float, default=128.0)
    g.add_argument("--fmin", type=float, default=8.0)
    g.add_argument("--fmax", type=float, default=32.0)
    g.add_argument("--val-size", type=float, default=0.10)
    add_split_args(g)
    g.add_argument("--test-size", type=float, default=0.15)
    g.add_argument("--cov-estimator", default="scm", choices=["scm", "lwf"])
    g.add_argument("--cov-shrinkage", type=float, default=0.0)
    g.add_argument("--cov-regularization", type=float, default=0.0)
    add_reduction_args(p)
    add_target_args(p, roles=False)
    g = p.add_argument_group("baseline")
    g.add_argument("--mode", default="local", choices=["local", "pooled", "fed", "xsubj"],
                   help="'xsubj' needs --target-subjects and --target-ns.")
    g.add_argument("--classifier", default="lr", choices=["lr", "mdm"],
                   help="Tangent space + logistic regression, or minimum distance to "
                        "the Riemannian class means (MDM, local mode only).")
    g.add_argument("--centre", default="train", choices=CENTRES,
                   help="Reference point of a client's tangent space: the mean of its "
                        "training covariances, of all its covariances (labels unused), "
                        "or of the training covariances of every client (no "
                        "re-centring, pooled mode).")
    g.add_argument("--align", action="store_true",
                   help="Pooled mode: rotate the re-centred tangent vectors of each "
                        "client towards a common frame (training class means).")
    from rfl.experiments.cross_subject import C_GRID
    g.add_argument("--C-grid", default=",".join(f"{c:g}" for c in C_GRID),
                   help="Inverse regularisations tried; the best on validation is kept.")
    g.add_argument("--fed-local-steps", type=int, default=1,
                   help="--mode fed: gradient steps of a client per round, on all its "
                        "trials (1: one local epoch).")
    g.add_argument("--fed-max-rounds", type=int, default=50000,
                   help="--mode fed: rounds at most (they stop at the tolerance).")
    g.add_argument("--C-select", default="acc", choices=["acc", "loss"],
                   help="Validation criterion that chooses C: accuracy or cross-entropy.")
    g.add_argument("--seed", type=int, default=42,
                   help="Seed of the split and of the reduction (as the other runners).")
    g.add_argument("--save-dir", required=True)
    return p


def _client_arrays(client) -> Dict[str, tuple]:
    """(matrices, labels) of each split of a client, as float64 arrays."""
    out = {}
    for split, loader in (("train", client.train_loader), ("val", client.val_loader),
                          ("test", client.test_loader)):
        ds = loader.dataset
        X = [np.asarray(ds[i][0], dtype=np.float64) for i in range(len(ds))]
        y = [int(ds[i][1]) for i in range(len(ds))]
        out[split] = (np.stack(X) if X else np.zeros((0, 1, 1)), np.asarray(y))
    return out


# The covariances are stored in float32 (rfl/data/datasets.py): an eigenvalue below this
# fraction of the largest one is rounding noise, possibly zero or negative.
EIG_FLOOR = float(np.finfo(np.float32).eps)


def _trace_normalise(X: np.ndarray) -> np.ndarray:
    """Each matrix divided by its trace, its eigenvalues floored at EIG_FLOOR times the
    largest. Without the floor, the logarithm of an unresolved eigenvalue makes the
    tangent vector infinite or NaN, or dominated by noise (Weibo2014 subjects 5 and 8,
    one Liu2024 trial). A matrix that float32 resolves is returned unchanged."""
    tr = np.trace(X, axis1=1, axis2=2).clip(min=1e-12)
    X = X / tr[:, None, None]
    w, V = np.linalg.eigh(X)
    low = w[:, 0] < EIG_FLOOR * w[:, -1]
    if low.any():
        w = np.maximum(w[low], EIG_FLOOR * w[low, -1:])
        X = X.copy()
        X[low] = (V[low] * w[:, None, :]) @ np.swapaxes(V[low], 1, 2)
    return X


CENTRES = ("train", "all", "global")


def tangent_features(clients_data: List[Dict[str, tuple]],
                     centre: str = "train") -> List[Dict[str, tuple]]:
    """Per client: the vectors of each split in a tangent space, whose reference point
    is the mean of the client's training matrices ('train'), of all its matrices
    ('all'), or of the training matrices of every client ('global')."""
    from pyriemann.tangentspace import TangentSpace

    def fit(X):
        return TangentSpace(metric="riemann").fit(X)

    data = [{s: (_trace_normalise(X) if len(X) else X, y) for s, (X, y) in d.items()}
            for d in clients_data]
    shared = (fit(np.concatenate([d["train"][0] for d in data]))
              if centre == "global" else None)
    out = []
    for d in data:
        ts = shared or fit(d["train"][0] if centre == "train" else
                           np.concatenate([X for X, _ in d.values() if len(X)]))
        out.append({s: (ts.transform(X) if len(X) else np.zeros((0, 1)), y)
                    for s, (X, y) in d.items()})
    return out


def align_rotations(feats: List[Dict[str, tuple]], sweeps: int = 20,
                    steps: int = 10) -> List[Dict[str, tuple]]:
    """Rotate the tangent vectors of each client towards a common frame.

    A tangent vector is a symmetric matrix L. With M_ik the mean training matrix of
    class k on client i, the rotations Q_i in O(d) and the references R_k minimise

        sum_i sum_k || Q_i^T M_ik Q_i - R_k ||^2

    by alternating R_k = mean_i Q_i^T M_ik Q_i with, for each client, the steps
    Q_i <- polar factor of sum_k (M_ik + a I) Q_i (R_k + b I). The shifts a, b make both
    matrices positive semi-definite: the objective is then a convex function of Q_i to
    maximise, and each step increases it. Every split of client i becomes
    Q_i^T L Q_i. Only the training trials and their labels are used.
    """
    from pyriemann.geometry.tangentspace import unupper, upper
    mats = [{s: (unupper(X) if len(y) else None) for s, (X, y) in f.items()}
            for f in feats]
    classes = np.unique(np.concatenate([f["train"][1] for f in feats]))

    def psd(S):
        return S - min(0.0, float(np.linalg.eigvalsh(S)[0])) * np.eye(len(S))

    means = [{k: psd(m["train"][f["train"][1] == k].mean(axis=0))
              for k in classes if (f["train"][1] == k).any()}
             for m, f in zip(mats, feats)]
    d = next(iter(means[0].values())).shape[0]
    Q = [np.eye(d) for _ in feats]
    for _ in range(sweeps):
        R = {k: psd(np.mean([q.T @ m[k] @ q for q, m in zip(Q, means) if k in m], axis=0))
             for k in classes}
        for i, m in enumerate(means):
            for _ in range(steps):
                U, _, Vt = np.linalg.svd(sum(M @ Q[i] @ R[k] for k, M in m.items()))
                Q[i] = U @ Vt
    return [{s: ((upper(q.T @ m[s] @ q) if m[s] is not None else X), y)
             for s, (X, y) in f.items()} for f, m, q in zip(feats, mats, Q)]


class LinearSoftmax:
    """A multinomial logistic regression given by its weights (features and intercept
    in rows, classes in columns), with the two methods the scoring uses."""

    def __init__(self, weights: np.ndarray, classes: np.ndarray):
        self.weights, self.classes_ = weights, classes

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        z = X @ self.weights[:-1] + self.weights[-1]
        z = np.exp(z - z.max(axis=1, keepdims=True))
        return z / z.sum(axis=1, keepdims=True)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.classes_[self.predict_proba(X).argmax(axis=1)]


def fedavg_logreg(feats: List[Dict[str, tuple]], C: float, steps: int = 1,
                  max_rounds: int = 50000, tol: float = 1e-4) -> LinearSoftmax:
    """Federated averaging of a multinomial logistic regression over the clients.

    With n trials in all and n_i on client i, the clients minimise together

        F(W) = sum_i (n_i / n) F_i(W),   F_i(W) = mean loss of client i + ||W||^2 / (2 C n),

    the objective of LogisticRegression(C) on the pooled trials (the intercept is not
    penalised, and see `ridge` below for two classes). Each round, every client starts from the server model and takes `steps`
    gradient steps on F_i with all its trials (one step: one local epoch), and the
    server averages the client models with the weights n_i / n. The step is 1 / L, L the
    largest smoothness constant of the F_i. The rounds stop when no entry of the
    gradient of F exceeds `tol`, the default tolerance of LogisticRegression: the model
    is then as converged as the pooled one.

    With one step per round this is gradient descent on F, and it reaches the pooled
    minimiser. With more steps the clients drift towards their own minimisers and the
    averaged model settles elsewhere: the tolerance may never be met.

    The model carries `rounds`, `converged` and `gradient` (largest entry at the end).
    """
    classes = np.unique(np.concatenate([f["train"][1] for f in feats]))
    data = []
    for f in feats:
        X, y = f["train"]
        data.append((np.hstack([X, np.ones((len(X), 1))]),
                     (y[:, None] == classes[None, :]).astype(float)))
    n = sum(len(X) for X, _ in data)
    # With two classes LogisticRegression has one weight vector w, and the two columns
    # here end at -w/2 and w/2: twice the penalty gives them the penalty of w.
    ridge = (2.0 if len(classes) == 2 else 1.0) / (C * n)
    lr = 1 / (max(0.5 * np.linalg.eigvalsh(X.T @ X / len(X))[-1] for X, _ in data) + ridge)

    def gradient(X, Y, W):              # of F_i
        z = X @ W
        P = np.exp(z - z.max(axis=1, keepdims=True))
        g = X.T @ (P / P.sum(axis=1, keepdims=True) - Y) / len(X)
        g[:-1] += ridge * W[:-1]
        return g

    W = np.zeros((data[0][0].shape[1], len(classes)))
    for rounds in range(max_rounds + 1):
        first = [gradient(X, Y, W) for X, Y in data]            # at the server model
        size = float(np.abs(sum(len(X) / n * g for (X, _), g in zip(data, first))).max())
        if size <= tol or rounds == max_rounds:
            break
        new = np.zeros_like(W)
        for (X, Y), g in zip(data, first):
            Wi = W - lr * g
            for _ in range(steps - 1):
                Wi -= lr * gradient(X, Y, Wi)
            new += len(X) / n * Wi
        W = new
    model = LinearSoftmax(W, classes)
    model.rounds, model.converged, model.gradient = rounds, size <= tol, size
    return model


def fit_and_score(feats: List[Dict[str, tuple]], mode: str, C: float) -> List[Dict[str, float]]:
    """`score` of a logistic regression per client ('local') or of one for all the
    clients ('pooled')."""
    from sklearn.linear_model import LogisticRegression

    def model():
        return LogisticRegression(C=C, max_iter=5000)

    if mode == "pooled":
        clf = model().fit(np.concatenate([f["train"][0] for f in feats]),
                          np.concatenate([f["train"][1] for f in feats]))
        clfs = [clf] * len(feats)
    else:
        clfs = []
        for f in feats:
            X, y = f["train"]
            if len(np.unique(y)) < 2:           # one class: predict it
                clfs.append(("const", int(y[0])))
            else:
                clfs.append(model().fit(X, y))
    return score(feats, clfs)


def score(feats: List[Dict[str, tuple]], clfs: list) -> List[Dict[str, float]]:
    """Per client and its model: {'val': accuracy, 'test': accuracy, 'val_pred',
    'test_pred', 'val_loss': mean cross-entropy, 'test_loss'}."""
    out = []
    for f, clf in zip(feats, clfs):
        row = {}
        for s in ("val", "test"):
            X, y = f[s]
            if not len(y):
                row[s], row[f"{s}_pred"] = float("nan"), np.zeros(0, dtype=int)
                row[f"{s}_loss"] = float("nan")
                continue
            pred = (np.full(len(y), clf[1]) if isinstance(clf, tuple) else clf.predict(X))
            row[s], row[f"{s}_pred"] = float((pred == y).mean()), pred
            row[f"{s}_loss"] = _cross_entropy(clf, X, y)
        out.append(row)
    return out


PROB_FLOOR = 1e-12      # a class the model never saw has probability 0: floored


def _cross_entropy(clf, X: np.ndarray, y: np.ndarray) -> float:
    """Mean cross-entropy (natural logarithm) of a fitted model on (X, y)."""
    known = np.array([clf[1]]) if isinstance(clf, tuple) else clf.classes_
    proba = np.ones((len(y), 1)) if isinstance(clf, tuple) else clf.predict_proba(X)
    col = {int(c): j for j, c in enumerate(known)}
    p = np.array([proba[i, col[int(c)]] if int(c) in col else 0.0
                  for i, c in enumerate(y)])
    return float(-np.log(np.maximum(p, PROB_FLOOR)).mean())


def mdm_scores(clients_data: List[Dict[str, tuple]]) -> List[Dict[str, Any]]:
    """Per client: MDM fitted on its trace-normalised training covariances, scored on
    its validation and test covariances (the rows of `fit_and_score`)."""
    from pyriemann.classification import MDM
    out = []
    for d in clients_data:
        Xtr, ytr = d["train"]
        clf = (MDM(metric="riemann").fit(_trace_normalise(Xtr), ytr)
               if len(np.unique(ytr)) > 1 else None)
        row = {}
        for s in ("val", "test"):
            X, y = d[s]
            if not len(y):
                row[s], row[f"{s}_pred"] = float("nan"), np.zeros(0, dtype=int)
                continue
            pred = (np.full(len(y), int(ytr[0])) if clf is None
                    else clf.predict(_trace_normalise(X)))
            row[s], row[f"{s}_pred"] = float((pred == y).mean()), np.asarray(pred)
        out.append(row)
    return out


def _metrics(feats, scores) -> Dict[str, Any]:
    from sklearn.metrics import f1_score
    out: Dict[str, Any] = {}
    for s in ("val", "test"):
        y = np.concatenate([f[s][1] for f in feats])
        p = np.concatenate([r[f"{s}_pred"] for r in scores])
        accs = [r[s] for r in scores]
        out[f"global_{s}_acc"] = float((p == y).mean()) if len(y) else float("nan")
        out[f"global_{s}_f1"] = (float(f1_score(y, p, average="macro", zero_division=0))
                                 if len(y) else float("nan"))
        out[f"avg_{s}_acc"] = float(np.nanmean(accs))
        out[f"std_{s}_acc"] = float(np.nanstd(accs))
        out[f"per_client_{s}_acc"] = [float(a) for a in accs]
        if all(f"{s}_loss" in r for r in scores):          # TS+LR (MDM has no loss)
            loss = np.array([r[f"{s}_loss"] for r in scores])
            n = np.array([len(f[s][1]) for f in feats])
            out[f"global_{s}_loss"] = (float(np.nansum(loss * n) / n.sum())
                                       if n.sum() else float("nan"))
            out[f"per_client_{s}_loss"] = [float(v) for v in loss]
    return out


def _parse(argv=None):
    from rfl.experiments.cli_checks import explicit_dests, inert_option_errors
    p = _build_arg_parser()
    args = p.parse_args(argv)
    if (args.dataset is None) == (args.synthetic_clients is None):
        p.error("provide exactly one of --dataset or --synthetic-clients")
    errors = inert_option_errors(p, args, explicit_dests(p, argv))
    if errors:
        p.error("options without effect in this run:\n  " + "\n  ".join(errors))
    try:
        C_grid = [float(c) for c in args.C_grid.split(",") if c.strip()]
    except ValueError:
        p.error(f"--C-grid {args.C_grid!r}: comma-separated numbers")
    if not C_grid or min(C_grid) <= 0:
        p.error("--C-grid needs positive values")
    from rfl.data.reduction import validate
    try:
        validate(args)
    except ValueError as e:
        p.error(str(e))
    if (args.mode == "xsubj") != bool(args.target_subjects):
        p.error("--mode xsubj and --target-subjects go together")
    if args.mode == "xsubj" and not args.target_ns:
        p.error("--mode xsubj needs --target-ns")
    if args.mode == "xsubj" and args.train_trials_per_class:
        p.error("--mode xsubj draws the N trials of the targets from --target-ns: "
                "--train-trials-per-class would reduce the sources")
    if args.mode == "xsubj" and args.synthetic_clients:
        p.error("--mode xsubj needs a real dataset (--dataset)")
    if args.classifier == "mdm" and args.mode != "local":
        p.error("--classifier mdm is a local baseline: use --mode local")
    plain = args.mode != "pooled" or args.classifier == "mdm"
    if args.align and (plain or args.centre == "global"):
        p.error("--align rotates re-centred clients before a pooled model: use --mode "
                "pooled with --centre train or all")
    if args.centre == "global" and plain:
        p.error("--centre global gives every client the same tangent space: use --mode "
                "pooled")
    if args.centre != "train" and (args.mode == "xsubj" or args.classifier == "mdm"):
        p.error("--centre has no effect with --mode xsubj or --classifier mdm")
    if args.C_select == "loss" and (args.mode == "xsubj" or args.val_subjects
                                    or args.classifier == "mdm"):
        p.error("--C-select loss needs the validation trials of the clients and a "
                "logistic regression: not with --mode xsubj, --val-subjects or "
                "--classifier mdm")
    if args.classifier == "mdm" and "C_grid" in explicit_dests(p, argv):
        p.error("--C-grid has no effect with --classifier mdm")
    return p, args, C_grid


def check_command(argv) -> None:
    """Parse and check a command line without loading data (rfl/experiments/grid.py)."""
    _parse(argv)


def main(argv=None) -> Dict[str, Any]:
    p, args, C_grid = _parse(argv)
    os.makedirs(args.save_dir, exist_ok=True)

    from rfl.data.reduction import reduction_config
    from rfl.experiments.cross_subject import target_config
    from rfl.federated.fl_config import FLConfig
    from rfl.federated.server import create_fl_clients_and_targets, create_fl_clients_synthetic
    import torch
    is_syn = args.synthetic_clients is not None
    if not is_syn and args.subjects is None:
        from rfl.data.registry import get_subjects
        args.subjects = get_subjects(args.dataset)
    src = "synthetic" if is_syn else args.dataset
    config = FLConfig(
        experiment_name="tslr", dataset=src, subjects=[] if is_syn else args.subjects,
        data_path=os.path.abspath(args.synthetic_clients) if is_syn else "",
        model_type="spdnet", data_type="spd" if is_syn else "covariance",
        task=args.task, resample=args.resample, fmin=args.fmin, fmax=args.fmax,
        val_size=args.val_size, test_size=args.test_size, **split_config(args),
        cov_estimator=args.cov_estimator, cov_shrinkage=args.cov_shrinkage,
        cov_regularization=args.cov_regularization, fl_aggregation="projavg",
        seed=args.seed, data_split_seed=args.seed, **reduction_config(args),
        **target_config(args))
    device = torch.device("cpu")
    targets, held = [], []
    if is_syn:
        from rfl.data.synthetic import load_clients
        clients = create_fl_clients_synthetic(load_clients(args.synthetic_clients),
                                              config, device, verbose=False)
    else:
        clients, targets, held = create_fl_clients_and_targets(
            args.dataset, args.subjects, 1, config, device, verbose=True)
    data = [_client_arrays(c) for c in clients]
    if args.classifier == "mdm":
        return _mdm_main(args, config, clients, data)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        feats = tangent_features(data, args.centre)
        if args.align:
            feats = align_rotations(feats)
        reduced = [c.client_id for c in clients if c.reduced] or list(range(len(clients)))
        tried = {}
        fit_mode = "pooled" if args.mode in ("xsubj", "fed") else args.mode
        X_src = np.concatenate([f["train"][0] for f in feats]) if held else None
        y_src = np.concatenate([f["train"][1] for f in feats]) if held else None
        for C in C_grid:
            scores = fit_and_score(feats, fit_mode, C)
            if held:                    # the validation subjects choose C
                from rfl.experiments.cross_subject import tslr_validation
                tried[C] = (tslr_validation(X_src, y_src, C, held, config), scores)
            else:
                tried[C] = (float(np.nanmean([scores[i]["val"] for i in reduced])), scores)
    val_loss = {c: float(np.nanmean([tried[c][1][i]["val_loss"] for i in reduced]))
                for c in C_grid}
    crit = ({c: -v for c, v in val_loss.items()} if args.C_select == "loss"
            else {c: tried[c][0] for c in C_grid})
    scored = [c for c in C_grid if np.isfinite(crit[c])]
    if scored:
        best = max(scored, key=lambda c: (crit[c], -C_grid.index(c)))
        rule = "best val" + (" loss" if args.C_select == "loss" else "")
    else:
        # No validation trial on the reduced clients (N = 1): C cannot be chosen.
        best = 1.0 if 1.0 in C_grid else C_grid[len(C_grid) // 2]
        rule = "no validation trial: fixed"
        print(f"[tslr] warning: the reduced clients have no validation trial; C={best:g} "
              "is fixed instead of chosen")
    scores, fed = tried[best][1], None
    if args.mode == "fed":              # C of the pooled model, then federated averaging
        model = fedavg_logreg(feats, best, args.fed_local_steps, args.fed_max_rounds)
        pooled, scores = scores, score(feats, [model] * len(feats))
        same = np.concatenate([a["test_pred"] == b["test_pred"]
                               for a, b in zip(scores, pooled)])
        fed = {"local_steps": args.fed_local_steps, "rounds": model.rounds,
               "converged": bool(model.converged), "gradient": model.gradient,
               "pooled_test_acc": _metrics(feats, pooled)["avg_test_acc"],
               "pooled_test_loss": _metrics(feats, pooled)["global_test_loss"],
               "same_test_predictions": float(same.mean())}
    final = _metrics(feats, scores)
    target_metrics = None
    if args.mode == "xsubj":
        from rfl.experiments.cross_subject import tslr_targets
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            target_metrics = tslr_targets(
                np.concatenate([f["train"][0] for f in feats]),
                np.concatenate([f["train"][1] for f in feats]), best, targets, config,
                C_grid)

    cfg = config.to_dict()
    cfg.update(model_type="tslr", tslr_mode=args.mode, tslr_C_grid=C_grid)
    results = {
        "config": cfg,
        "fl_info": {"n_clients": len(clients),
                    "client_subjects": [c.subjects for c in clients],
                    "client_train_samples": [len(d["train"][1]) for d in data],
                    "client_val_samples": [len(d["val"][1]) for d in data],
                    "train_trials_per_class": config.train_trials_per_class,
                    "reduced_clients": [c.client_id for c in clients if c.reduced],
                    "target_subjects": list(config.target_subjects)},
        "personalisation": args.mode,
        "report_rule": "last",
        "final_metrics": final,
        "last_round_metrics": final,
        "personalized_metrics": None,
        "round_history": {},
        "target_metrics": target_metrics,
        "tslr": {"mode": args.mode, "centre": args.centre, "align": args.align, "fed": fed,
                 "C": best, "C_rule": rule,
                 "val_acc_by_C": {f"{c:g}": tried[c][0] for c in C_grid},
                 "val_loss_by_C": {f"{c:g}": val_loss[c] for c in C_grid}},
    }
    with open(os.path.join(args.save_dir, "fl_results.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(f"[tslr] {args.mode}: C={best:g}  val (reduced clients) {tried[best][0]:.4f}  "
          f"test {final['global_test_acc']:.4f} (pooled), "
          f"{final['avg_test_acc']:.4f} (client mean), "
          f"loss {final['global_test_loss']:.4f}")
    return results


def _mdm_main(args, config, clients, data) -> Dict[str, Any]:
    """The MDM baseline (--classifier mdm): nothing to choose on validation."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        scores = mdm_scores(data)
    final = _metrics(data, scores)
    cfg = config.to_dict()
    cfg.update(model_type="mdm", tslr_mode="local")
    results = {
        "config": cfg,
        "fl_info": {"n_clients": len(clients),
                    "client_subjects": [c.subjects for c in clients],
                    "client_train_samples": [len(d["train"][1]) for d in data],
                    "client_val_samples": [len(d["val"][1]) for d in data],
                    "train_trials_per_class": config.train_trials_per_class,
                    "reduced_clients": [c.client_id for c in clients if c.reduced],
                    "target_subjects": []},
        "personalisation": "local",
        "report_rule": "last",
        "final_metrics": final,
        "last_round_metrics": final,
        "personalized_metrics": None,
        "round_history": {},
        "target_metrics": None,
        "tslr": {"mode": "local", "classifier": "mdm"},
    }
    with open(os.path.join(args.save_dir, "fl_results.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(f"[mdm] local: test {final['global_test_acc']:.4f} (pooled), "
          f"{final['avg_test_acc']:.4f} (client mean)")
    return results


if __name__ == "__main__":
    main()
