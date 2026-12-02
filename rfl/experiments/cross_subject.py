"""Cross-subject protocol: a model trained on source subjects, adapted to new subjects.

Folds. Each subject is a target once, in min(10, n) folds of consecutive subjects
(`folds`): leave one subject out for BNCI2014_001 and Weibo2014 (9 and 10 subjects),
leave one of 10 groups out for PhysionetMI, Cho2017 and Liu2024. A run of a fold gets
its targets with --target-subjects and its validation subjects with --val-subjects
(`fold_args`). Hyperparameters are chosen per fold on its validation subjects (nested
cross-validation, rfl/experiments/plans/mi_xsubj_calib.py), so that no choice of a fold
depends on its targets. One exception: the BiMap dimension comes from the batch-norm
study (registry value, or for Liu2024 its within-subject calibration on every subject).

Split. The trials of every subject are split with the split of the run
(rfl/data/data_utils.py:trial_split; the plans split each subject on its own,
--split-mode subject), then the targets are set apart (`split_targets`). The sources
keep their training, validation and test trials. The split of a target plays no role:
from all its trials, N labeled trials per class are drawn with the procedure of the
data-quantity study (rfl/data/reduction.py:reduce_pool), nested in N. With
--calibration-order chronological (the plans), they are the first N trials of each
class in recording order, as a calibration at the start of a session. With 'random',
they are drawn with the generator of the subject's position and the run seed. A target then has:

    pool    all its trials, without their labels: the statistics of its recording
    test    all its trials outside the labeled ones of the largest N, the same for
            every arm and every N

The targets never enter training, validation, early stopping or model selection.

Validation (`subject_validation`, --val-subjects). In each fold, the targets of the
next fold, or of the next two with one subject per fold (`validation_subjects`), are
held out of the sources: they never train either.
Every epoch or round, the model a new subject would receive (`new_subject_model`) is
scored on them as in the adaptation with labels: batch-norm statistics recomputed on
the subject's trials, a new head fitted on PROBE_N = 5 labeled trials per class (taken
as the targets' labeled trials, chronological or drawn once per subject and seed,
C = PROBE_C, features standardised on the subject's trials so
that the loss does not follow their scale), scored on its other trials. The criterion is
the same for every arm, with or without a shared head, so that the arms compared are
tuned for the same task. TS+LR is the exception: its features do not depend on its C,
so a probe could not choose C, and its pooled model is scored as it is (zero-shot). Loss, accuracy and F1 are averaged over these subjects and
replace the validation metrics of the sources: they drive the schedule, early stopping,
the reported epoch or round, and the selection of the hyperparameters. The sources keep
their validation trials, unused for selection.

Adaptation (`evaluate_targets`), after training, in the job that trained the model.
The model given to a new subject (`new_subject_model`) is the reported model. Its
normalisation layers are the shared ones (shared batch norm, centralised model), or,
with FedBN, the combination of the clients' layers (`combine_local_norms`): SPD running
means and SPD biases combined in the geometry of the layer, the parameters of torch
batch norms averaged. For each target, N and statistics:

    stats   'none'     those layers as they are
            'pool'     running statistics recomputed on the pool (all the target's
                       trials, unlabeled: a transductive re-centring, as Euclidean
                       alignment or Riemannian re-centring of the target session)
            'client'   recomputed on the pools of every subject of the target's new
                       client (--target-group-size k > 1: the targets form new
                       clients of about k consecutive subjects, `target_groups`)
            'labeled'  recomputed on the N x K labeled trials only (N > 0)
    head    'shared'     the trained head as it is (shared head and centralised model)
            'shared_ft'  logistic regression on the frozen trunk's features, with an
                         L2 penalty towards the shared head (N > 0)
            'local'      the same towards 0: a new head (N > 0, every arm)

A head solves min_W CE(W) + lambda ||W - W0||^2 exactly (L-BFGS, float64), the bias
unpenalised. lambda = 1 / (2 C n), the scaling of scikit-learn's C, and C is chosen in
C_GRID by stratified cross-validation on the N labeled trials (accuracy, then loss,
then the smaller C). The trunk stays frozen. The records go to `target_metrics` of the
result file: one per target, N, stats and head, with the accuracy on the target's test.

TS+LR (`tslr_targets`, rfl/experiments/run_tslr.py --mode xsubj). Each source is
re-centred on its own mean (Zanini et al., 2018), one logistic regression is fitted on
the sources (C on the validation subjects, each re-centred on its own trials,
`tslr_validation`, or on the validation trials of the sources without them). A target is re-centred on the mean of its pool
('pool') or of its N labeled trials ('labeled'), then scored by the source model
('pooled'), by the source model refitted with its N trials ('pooled_plus', same C), or
by a model of its N trials alone ('local', C by cross-validation as above).

ReEig floors per fold (`python -m rfl.experiments.cross_subject floors`): the floors file of
analyze_covariances, computed without the targets and the validation subjects of the
fold.
"""

from __future__ import annotations

import argparse
import copy
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

ROLES = ("adapt", "local")
MAX_FOLDS = 10
VAL_MIN = 2                    # validation subjects per fold, at least
# The datasets of the protocol.
DATASETS = ("BNCI2014_001", "Weibo2014", "PhysionetMI", "Cho2017", "Liu2024")
# Calibration trials per class of the targets. PhysionetMI has about 19 trials per
# class in the pool of a subject, Liu2024 about 17: their values are those of the
# data-quantity study. Cho2017 has about 85.
NS: Dict[str, List[int]] = {"BNCI2014_001": [0, 5, 10, 20], "Weibo2014": [0, 5, 10, 20],
                            "PhysionetMI": [0, 3, 5, 10], "Cho2017": [0, 5, 10, 20],
                            "Liu2024": [0, 3, 5, 10]}
C_GRID = (0.01, 0.1, 1.0, 10.0, 100.0)          # the grid of run_tslr.py
PROBE_N, PROBE_C = 5, 1.0                       # the probe of subject_validation
CV_FOLDS = 5


# --------------------------------------------------------------------------- #
#  Folds and configuration
# --------------------------------------------------------------------------- #
def folds(dataset: str, subjects: Optional[Sequence[int]] = None) -> List[List[int]]:
    """Target subjects of each fold of `dataset`: min(MAX_FOLDS, n) groups of
    consecutive subjects, of sizes differing by at most one."""
    if dataset not in DATASETS:
        raise SystemExit(f"{dataset}: no cross-subject folds (rfl/experiments/"
                         f"cross_subject.py covers {', '.join(DATASETS)})")
    from rfl.data.registry import get_subjects
    subs = list(subjects) if subjects is not None else get_subjects(dataset)
    return [[int(s) for s in g]
            for g in np.array_split(np.asarray(subs), min(MAX_FOLDS, len(subs)))]


def validate(config) -> None:
    """Check the cross-subject fields of an ExperimentConfig (ValueError)."""
    targets = list(config.target_subjects or [])
    ns = list(config.target_ns or [])
    role = config.target_role
    if role not in ROLES:
        raise ValueError(f"target_role must be one of {ROLES}, got {role!r}")
    k = int(getattr(config, "target_group_size", 1))
    if k < 1:
        raise ValueError(f"target_group_size must be at least 1, got {k}")
    if not targets:
        if ns or role != "adapt" or k != 1 or getattr(config, "val_subjects", None):
            raise ValueError("target_role, target_ns, target_group_size and "
                             "val_subjects need target_subjects")
        return
    if k > 1 and role != "adapt":
        raise ValueError("target_group_size groups the targets for their adaptation: "
                         "use it with target_role 'adapt'")
    if config.data_path:
        raise ValueError("target_subjects needs a real dataset (--dataset)")
    if len(set(targets)) != len(targets):
        raise ValueError(f"target_subjects has duplicates: {targets}")
    missing = [s for s in targets if s not in config.subjects]
    if missing:
        raise ValueError(f"target_subjects {missing} are not among the subjects")
    held = list(getattr(config, "val_subjects", None) or [])
    if held:
        if role != "adapt":
            raise ValueError("val_subjects are held out of the sources: use them with "
                             "target_role 'adapt'")
        if len(set(held)) != len(held) or set(held) & set(targets):
            raise ValueError(f"val_subjects {held} must be distinct and not targets")
        if [s for s in held if s not in config.subjects]:
            raise ValueError(f"val_subjects {held} are not all among the subjects")
    if any(int(n) < 0 for n in ns) or len(set(ns)) != len(ns):
        raise ValueError(f"target_ns must be distinct non-negative numbers, got {ns}")
    if getattr(config, "split_type", "random") != "random":
        raise ValueError("target_subjects sets subjects apart after the random split: "
                         "use split_type 'random'")
    if getattr(config, "fl_client_partition", "subject") != "subject":
        raise ValueError("target_subjects sets subjects apart: use it with "
                         "--client-partition subject")
    if role == "adapt":
        if getattr(config, "fl_local_only", False):
            raise ValueError("target_role 'adapt' adapts a federated model: "
                             "--local-only has none (use target_role 'local')")
        if len(targets) + len(held) >= len(config.subjects):
            raise ValueError("target_subjects and val_subjects leave no source subject "
                             "to train on")
        if config.train_trials_per_class:
            raise ValueError("with target_role 'adapt', the targets get their N trials "
                             "from target_ns: train_trials_per_class would reduce the "
                             "sources")
        if ((ns or held) and getattr(config, "fl_fedbn", False)
                and config.spdnet_use_batch_norm and config.model_type.lower() == "spdnet"):
            from rfl.models.spd_batchnorm import SHARED_MEAN_TYPES
            if config.spdnet_bn_mean_type not in SHARED_MEAN_TYPES:
                raise ValueError("a new subject combines the FedBN layers of the clients: "
                                 f"spdnet_bn_mean_type must be one of {SHARED_MEAN_TYPES}")
        return
    if ns:
        raise ValueError("target_ns acts with target_role 'adapt'")
    if not config.train_trials_per_class:
        raise ValueError("target_role 'local' trains on N trials per class of the "
                         "targets: set train_trials_per_class")
    if not getattr(config, "fl_local_only", False):
        raise ValueError("target_role 'local' is the local-from-scratch reference: it "
                         "needs the federated runner with local-only training")


def add_split_args(g) -> None:
    """--split-mode and --test-split-seed (data_utils.trial_split), for every runner."""
    g.add_argument("--split-mode", default="global", choices=["global", "subject"],
                   help="global: one stratified split of all trials; subject: each "
                        "subject split on its own, its test trials the same for every "
                        "seed (needed by client-level DP, used by the cross-subject "
                        "study).")
    g.add_argument("--test-split-seed", type=int, default=None,
                   help="With --split-mode subject: seed of the test trials, the same "
                        "for every run seed (default: the run seed).")


def split_config(args) -> Dict[str, Any]:
    """The split fields of the config, from add_split_args."""
    return dict(split_mode=args.split_mode, test_split_seed=args.test_split_seed)


def add_target_args(p: argparse.ArgumentParser, roles: bool = True) -> None:
    """--target-subjects, --target-ns and (federated runner) --target-role."""
    g = p.add_argument_group("cross-subject protocol (rfl/experiments/cross_subject.py)")
    g.add_argument("--target-subjects", type=int, nargs="+", default=[],
                   help="Subjects set apart after the split: never trained on, adapted "
                        "and scored after training.")
    g.add_argument("--target-ns", type=int, nargs="+", default=[],
                   help="Calibration trials per class of the target adaptation (0: "
                        "unlabeled trials only). Empty: no adaptation.")
    g.add_argument("--val-subjects", type=int, nargs="+", default=[],
                   help="Source subjects held out for validation: never trained on, they "
                        "score the model as a new subject receives it, for the schedule, "
                        "early stopping and model selection (subject_validation).")
    g.add_argument("--target-group-size", type=int, default=1,
                   help="The targets form new clients of about this many consecutive "
                        "subjects: the adaptation also recomputes the batch-norm "
                        "statistics on the unlabeled trials of the whole new client.")
    if roles:
        g.add_argument("--target-role", default="adapt", choices=ROLES,
                       help="'local': the targets are the only clients (with "
                            "--local-only and --train-trials-per-class).")


def target_config(args) -> dict:
    """The cross-subject fields of the configuration, from parsed arguments."""
    return dict(target_subjects=[int(s) for s in args.target_subjects],
                target_ns=[int(n) for n in args.target_ns],
                target_role=getattr(args, "target_role", "adapt"),
                target_group_size=int(args.target_group_size),
                val_subjects=[int(s) for s in getattr(args, "val_subjects", [])])


def members(all_subjects: Sequence[int], config) -> List[int]:
    """The subjects that become clients (or the centralised training set)."""
    targets = set(config.target_subjects or [])
    if not targets:
        return list(all_subjects)
    if config.target_role == "local":
        return [s for s in all_subjects if s in targets]
    held = targets | set(getattr(config, "val_subjects", None) or [])
    return [s for s in all_subjects if s not in held]


# --------------------------------------------------------------------------- #
#  Target split
# --------------------------------------------------------------------------- #
@dataclass
class Target:
    """The trials of one target subject (module docstring, Split)."""
    subject: int
    X_pool: np.ndarray
    y_pool: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    labeled: Dict[int, np.ndarray] = field(default_factory=dict)  # N -> pool positions


@dataclass
class Held:
    """All the trials of one validation subject (module docstring, Validation), with
    their dataset once built (`subject_validation`)."""
    subject: int
    X: np.ndarray
    y: np.ndarray
    ds: Any = None
    probe: Any = None


def split_held(X_all: np.ndarray, y_all: np.ndarray, subject_of: np.ndarray,
               config) -> List[Held]:
    """The Held of each subject of config.val_subjects."""
    subject_of = np.asarray(subject_of)
    return [Held(int(s), X_all[subject_of == s], y_all[subject_of == s])
            for s in (getattr(config, "val_subjects", None) or [])]


def split_targets(X_all: np.ndarray, y_all: np.ndarray, subject_of: np.ndarray,
                  train_idx, val_idx, test_idx, all_subjects: Sequence[int],
                  config) -> List[Target]:
    """The Target of each subject of config.target_subjects (module docstring, Split)."""
    from rfl.data.reduction import reduce_pool, subject_rng
    subject_of = np.asarray(subject_of)
    out = []
    for sub in config.target_subjects:
        pool = np.flatnonzero(subject_of == sub)          # all its trials, in time order
        labeled = {}
        for n in sorted(int(n) for n in config.target_ns if int(n) > 0):
            ktr, kva, _ = reduce_pool(pool.tolist(), [], y_all, n,
                                      float(config.calibration_val_fraction),
                                      config.calibration_order,
                                      subject_rng(config.seed, list(all_subjects).index(sub)))
            labeled[n] = np.searchsorted(pool, np.sort(np.array(ktr + kva, dtype=int)))
        test = (np.setdiff1d(np.arange(len(pool)), labeled[max(labeled)]) if labeled
                else np.arange(len(pool)))
        out.append(Target(int(sub), X_all[pool], y_all[pool], X_all[pool[test]],
                          y_all[pool[test]], labeled))
    return out


# --------------------------------------------------------------------------- #
#  The model of a new subject
# --------------------------------------------------------------------------- #
def combine_local_norms(model, states: Sequence[Dict[str, Any]],
                        weights: Sequence[float]) -> None:
    """Set the normalisation layers of `model` to the combination of `states`, in place.

    SPD batch norm: the running means and the SPD biases are combined with `weights` in
    the geometry of the layer (rfl/models/spd_batchnorm.py). A bias is stored as the
    symmetric matrix S of its parametrization: the biases f(S_i) are combined, then
    mapped back to S. The clients trained their biases apart, so their mean on the
    manifold replaces the mean of the S_i that a shared batch norm takes during the
    rounds, where the S_i stay close. Other parameters (the scalar of 'mean_var_scalar')
    and the torch batch norms: averaged with `weights`.
    """
    import torch
    from rfl.federated.param_groups import identify_bn_buffer_names, identify_bn_param_names
    from rfl.models.spd_batchnorm import weighted_spd_mean
    from rfl.models.spdnet import BatchNormSPD
    spd, bias = {}, {}
    for n, m in model.named_modules():
        if BatchNormSPD is not None and isinstance(m, BatchNormSPD):
            spd[f"{n}.running_mean"] = m.mean_type
            bias[f"{n}.parametrizations.Covbias.original"] = (
                m.mean_type, m.parametrizations.Covbias[0])
    w = np.asarray(weights, dtype=float) / float(np.sum(weights))
    state = model.state_dict()
    for k in identify_bn_param_names(model) | identify_bn_buffer_names(model):
        vals = [s[k] for s in states]
        if k in spd:
            state[k] = weighted_spd_mean(vals, list(w), spd[k])
        elif k in bias:
            mean_type, f = bias[k]
            with torch.no_grad():
                B = weighted_spd_mean([f(v) for v in vals], list(w), mean_type)
                state[k] = f.right_inverse(B).to(vals[0].dtype)
        elif vals[0].is_floating_point():
            state[k] = sum(float(wi) * v.double() for wi, v in zip(w, vals)).to(vals[0].dtype)
        else:
            state[k] = torch.stack(vals).max()
    model.load_state_dict(state)


def new_subject_model(clients: Sequence[Any], reported_state: Dict[str, Any],
                      weights: Sequence[float]):
    """The reported federated model as a new subject receives it (module docstring).
    With per-subject statistics, every subject of every client is one of the layers
    combined, with its share of its client's weight."""
    model = copy.deepcopy(clients[0].local_model)
    model.load_state_dict(reported_state)
    if clients[0].use_fedbn and clients[0]._bn_buffer_names:
        states, w = [], []
        for c, wc in zip(clients, weights):
            for state, share in c.norm_states():
                states.append(state)
                w.append(float(wc) * share)
        combine_local_norms(model, states, w)
    return model


# --------------------------------------------------------------------------- #
#  Logistic heads
# --------------------------------------------------------------------------- #
def fit_head(F: np.ndarray, y: np.ndarray, n_classes: int, W0: np.ndarray,
             b0: np.ndarray, C: float) -> Tuple[np.ndarray, np.ndarray]:
    """argmin_{W, b} mean CE(F W^T + b, y) + lambda ||W - W0||^2, lambda = 1 / (2 C n).

    L-BFGS-B (scipy) from (W0, b0) in float64, with the exact gradient. The problem is
    convex in (W, b): the solution does not depend on the solver beyond its tolerance.
    """
    from scipy.optimize import minimize
    X = np.asarray(F, dtype=np.float64)
    Y = np.asarray(y, dtype=int)
    d = X.shape[1]
    W0 = np.asarray(W0, dtype=np.float64).reshape(n_classes, d)
    onehot = np.eye(n_classes)[Y]
    lam = 1.0 / (2.0 * float(C) * len(Y))

    def objective(theta):
        W, b = theta[:-n_classes].reshape(n_classes, d), theta[-n_classes:]
        z = X @ W.T + b
        z = z - z.max(axis=1, keepdims=True)
        logp = z - np.log(np.exp(z).sum(axis=1, keepdims=True))
        p = np.exp(logp)
        f = -np.mean(logp[np.arange(len(Y)), Y]) + lam * np.sum((W - W0) ** 2)
        G = (p - onehot) / len(Y)
        gW = G.T @ X + 2.0 * lam * (W - W0)
        return f, np.concatenate([gW.ravel(), G.sum(axis=0)])

    theta0 = np.concatenate([W0.ravel(), np.asarray(b0, dtype=np.float64).ravel()])
    res = minimize(objective, theta0, jac=True, method="L-BFGS-B",
                   options={"maxiter": 500, "gtol": 1e-10, "ftol": 1e-14})
    return res.x[:-n_classes].reshape(n_classes, d), res.x[-n_classes:]


def _logits(F: np.ndarray, W: np.ndarray, b: np.ndarray) -> np.ndarray:
    return F @ W.T + b


def _loss(logits: np.ndarray, y: np.ndarray) -> float:
    z = logits - logits.max(axis=1, keepdims=True)
    logp = z - np.log(np.exp(z).sum(axis=1, keepdims=True))
    return float(-logp[np.arange(len(y)), y].mean())


def choose_C(X: np.ndarray, y: np.ndarray, fit: Callable, grid: Sequence[float],
             seed: int) -> float:
    """C of `grid` by stratified cross-validation on (X, y): best accuracy, then lowest
    loss, then the smaller C. `fit(X, y, C)` returns a function of X giving logits (or
    log-probabilities). Without two trials of each class, the middle of the grid."""
    from sklearn.model_selection import StratifiedKFold
    counts = np.bincount(y)
    k = min(CV_FOLDS, int(counts[counts > 0].min()))
    if k < 2:
        return float(sorted(grid)[len(grid) // 2])
    splits = list(StratifiedKFold(k, shuffle=True, random_state=seed).split(X, y))
    scores = []
    for C in grid:
        acc, loss = [], []
        for tr, va in splits:
            logits = fit(X[tr], y[tr], C)(X[va])
            acc.append(float((logits.argmax(1) == y[va]).mean()))
            loss.append(_loss(logits, y[va]))
        scores.append((float(np.mean(acc)), -float(np.mean(loss)), -float(C)))
    return float(-max(scores)[2])


def _scores(pred: np.ndarray, y: np.ndarray) -> Dict[str, float]:
    from sklearn.metrics import f1_score
    return {"acc": float((pred == y).mean()),
            "f1": float(f1_score(y, pred, average="macro", zero_division=0)),
            "n_test": int(len(y))}


# --------------------------------------------------------------------------- #
#  Network adaptation
# --------------------------------------------------------------------------- #
def _dataset(config, X, y):
    from rfl.data.datasets import build_dataset
    return build_dataset(X, y, config.data_type, normalization_type=config.normalization_type,
                         estimator=config.cov_estimator, shrinkage=config.cov_shrinkage,
                         regularization=config.cov_regularization)


def features(model, ds, device) -> np.ndarray:
    """Inputs of the classifier head over `ds`, the model in evaluation mode (its mode
    restored after)."""
    import torch
    from torch.utils.data import DataLoader
    out: List[Any] = []
    handle = model.classifier.register_forward_pre_hook(
        lambda _m, args: out.append(args[0].detach().double().cpu()))
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            for x, _ in DataLoader(ds, batch_size=256, shuffle=False):
                model(x.to(device))
    finally:
        handle.remove()
        model.train(was_training)
    return torch.cat(out).reshape(len(ds), -1).numpy()


def recalibrated(model, ds, device):
    """A copy of `model` whose batch-norm statistics are those of `ds`
    (rfl/models/bn_recalibration.py)."""
    from torch.utils.data import DataLoader
    from rfl.models.bn_recalibration import recalibrate
    m = copy.deepcopy(model)
    recalibrate(m, DataLoader(ds, batch_size=256, shuffle=False), device)
    return m


def _cv_seed(config, subject: int) -> int:
    """Seed of the cross-validation folds of one target, fixed by the run seed."""
    return int(np.random.default_rng([int(config.seed), int(subject), 31]).integers(2 ** 31))


def target_groups(subjects: Sequence[int], config) -> List[List[int]]:
    """The new clients the targets form: round(n / k) runs of consecutive subjects
    (k = --target-group-size), of sizes differing by at most one. A fold of 6 targets
    with k = 5 is one new client of 6, not two of 3."""
    from rfl.federated.fl_config import balanced_groups
    k = int(getattr(config, "target_group_size", 1))
    return balanced_groups(list(subjects), max(1, int(len(subjects) / k + 0.5)))


def _record(t: Target, n: int, stats: str, head: str, logits: np.ndarray,
            C: Optional[float]) -> Dict[str, Any]:
    return {"subject": t.subject, "n": n, "stats": stats, "head": head, "C": C,
            **_scores(logits.argmax(1), t.y_test)}


def _fitted_heads(F_lab, y_lab, F_test, starts, n_classes: int, seed: int):
    """(head, test logits, C) of each start (name, (W0, b0)), C by cross-validation."""
    out = []
    for name, (W0, b0) in starts:
        def fit(X, y, C, W0=W0, b0=b0):
            W, b = fit_head(X, y, n_classes, W0, b0, C)
            return lambda Z: _logits(Z, W, b)
        C = choose_C(F_lab, y_lab, fit, C_GRID, seed)
        out.append((name, fit(F_lab, y_lab, C)(F_test), C))
    return out


def evaluate_targets(model, targets: Sequence[Target], config, device, n_classes: int,
                     shared_head: bool, verbose: bool = True) -> Dict[str, Any]:
    """The adaptations of the module docstring, for every target. Returns the
    `target_metrics` entry of the result file."""
    has_bn = bool(config.has_batch_norm())
    shared = (model.classifier.weight.detach().double().cpu().numpy(),
              model.classifier.bias.detach().double().cpu().numpy())
    starts = ([("shared_ft", shared)] if shared_head else []) + \
        [("local", tuple(np.zeros_like(a) for a in shared))]
    ns = sorted(int(n) for n in config.target_ns)
    labeled_ns = [n for n in ns if n > 0]
    records: List[Dict[str, Any]] = []
    groups = target_groups([t.subject for t in targets], config)
    by_client = {}
    if has_bn and len(groups) < len(targets):
        for g in groups:
            union = [t for t in targets if t.subject in g]
            m = recalibrated(model, _dataset(config, np.concatenate([t.X_pool for t in union]),
                                             np.concatenate([t.y_pool for t in union])), device)
            by_client.update({s: m for s in g})
    for t in targets:
        test_ds = _dataset(config, t.X_test, t.y_test)
        pool_ds = _dataset(config, t.X_pool, t.y_pool)
        seed = _cv_seed(config, t.subject)
        # Statistics of the sources, of the pool, or of the new client: the same for
        # every N.
        modes = (("none", "pool") + (("client",) if by_client else ())) if has_bn \
            else ("none",)
        if has_bn and _client_dp(config):
            # The statistics of the sources combine the clients' local running means,
            # which are not private: only the target's own statistics.
            modes = tuple(m for m in modes if m != "none")
        for stats in modes:
            if stats == "none":
                m = model
            elif stats == "client":
                m = by_client[t.subject]
            else:
                m = recalibrated(model, pool_ds, device)
            F_pool, F_test = features(m, pool_ds, device), features(m, test_ds, device)
            if shared_head and 0 in ns:
                records.append(_record(t, 0, stats, "shared", _logits(F_test, *shared), None))
            for n in labeled_ns:
                pos = t.labeled[n]
                for head, logits, C in _fitted_heads(F_pool[pos], t.y_pool[pos], F_test,
                                                     starts, n_classes, seed):
                    records.append(_record(t, n, stats, head, logits, C))
        # Statistics of the N labeled trials.
        for n in labeled_ns if has_bn else []:
            pos = t.labeled[n]
            lab_ds = _dataset(config, t.X_pool[pos], t.y_pool[pos])
            m = recalibrated(model, lab_ds, device)
            F_lab, F_test = features(m, lab_ds, device), features(m, test_ds, device)
            if shared_head:
                records.append(_record(t, n, "labeled", "shared", _logits(F_test, *shared),
                                       None))
            for head, logits, C in _fitted_heads(F_lab, t.y_pool[pos], F_test, starts,
                                                 n_classes, seed):
                records.append(_record(t, n, "labeled", head, logits, C))
    out = _summary(records, targets, ns, groups)
    if verbose:
        _print_summary(out)
    return out


def _client_dp(config) -> bool:
    return bool(getattr(config, "dp_enabled", False)) and \
        getattr(config, "dp_level", "record") == "client"


def probe_split(y: np.ndarray, n: int, seed: int,
                order: str = "random") -> Tuple[np.ndarray, np.ndarray]:
    """(labeled, scored) positions: n trials per class (at most all but one of a class),
    the first ones in recording order ('chronological') or drawn with `seed`
    ('random'), the rest scored."""
    rng = np.random.default_rng(seed)

    def first(c):
        pos = np.flatnonzero(y == c)
        k = min(n, max(1, len(pos) - 1))
        return pos[:k] if order == "chronological" else rng.choice(pos, k, replace=False)
    lab = np.concatenate([first(c) for c in np.unique(y)])
    return np.sort(lab), np.setdiff1d(np.arange(len(y)), lab)


def subject_validation(model, held: Sequence[Held], config, device) -> Dict[str, float]:
    """Validation loss, accuracy and F1 of `model` on the held-out subjects (module
    docstring, Validation): each subject's own statistics, a new head fitted on PROBE_N
    labeled trials per class (C = PROBE_C) on standardised features, scored on its
    other trials. The same
    criterion for every arm, with or without a shared head. Means over the subjects."""
    from rfl.utils.metrics import macro_f1
    has_bn = bool(config.has_batch_norm())
    n_classes = int(model.classifier.weight.shape[0])
    loss, acc, f1 = [], [], []
    for h in held:
        if h.ds is None:                 # the covariances and the draw, computed once
            h.ds = _dataset(config, h.X, h.y)
            h.probe = probe_split(np.asarray(h.y), PROBE_N, _cv_seed(config, h.subject),
                                  config.calibration_order)
        m = recalibrated(model, h.ds, device) if has_bn else model
        F, y = features(m, h.ds, device), np.asarray(h.y)
        # Features standardised on all the subject's trials (unlabeled), so that the
        # probe's loss does not follow the scale of the features.
        F = (F - F.mean(0)) / (F.std(0) + 1e-8)
        lab, scored = h.probe
        d = F.shape[1]
        W, b = fit_head(F[lab], y[lab], n_classes, np.zeros((n_classes, d)),
                        np.zeros(n_classes), PROBE_C)
        logits, y = _logits(F[scored], W, b), y[scored]
        loss.append(_loss(logits, y))
        acc.append(float((logits.argmax(1) == y).mean()))
        f1.append(float(macro_f1(y.tolist(), logits.argmax(1).tolist())))
    return {"loss": float(np.mean(loss)), "acc": float(np.mean(acc)),
            "f1": float(np.mean(f1))}


def _summary(records, targets, ns, groups=None) -> Dict[str, Any]:
    return {"ns": ns, "subjects": [t.subject for t in targets],
            "groups": groups or [[t.subject] for t in targets],
            "pool_sizes": {str(t.subject): int(len(t.y_pool)) for t in targets},
            "test_sizes": {str(t.subject): int(len(t.y_test)) for t in targets},
            "labeled_sizes": {str(t.subject): {str(n): int(len(p)) for n, p in t.labeled.items()}
                              for t in targets},
            "records": records}


def _print_summary(out: Dict[str, Any]) -> None:
    rows: Dict[tuple, List[float]] = {}
    for r in out["records"]:
        rows.setdefault((r["stats"], r["head"], r["n"]), []).append(r["acc"])
    print("[targets] mean test accuracy over the targets " + str(out["subjects"]))
    for (stats, head, n), v in sorted(rows.items()):
        print(f"  N={n:<3d} stats={stats:8s} head={head:10s} {np.mean(v):.4f}")


# --------------------------------------------------------------------------- #
#  TS+LR
# --------------------------------------------------------------------------- #
def tslr_targets(X_src: np.ndarray, y_src: np.ndarray, C: float,
                 targets: Sequence[Target], config, grid: Sequence[float] = C_GRID,
                 verbose: bool = True) -> Dict[str, Any]:
    """TS+LR on the targets (module docstring). (X_src, y_src): the re-centred tangent
    vectors of the sources' training trials, C: the C chosen on their validation."""
    from pyriemann.tangentspace import TangentSpace
    from sklearn.linear_model import LogisticRegression

    from rfl.experiments.run_tslr import _trace_normalise
    n_classes = int(y_src.max()) + 1

    def lr_fit(X, y, c):
        clf = LogisticRegression(C=c, max_iter=5000).fit(X, y)

        def logp(Z):                    # a class absent from y gets probability 0
            out = np.full((len(Z), n_classes), -np.inf)
            out[:, clf.classes_] = clf.predict_log_proba(Z)
            return out
        return logp

    pooled = lr_fit(X_src, y_src, C)
    ns = sorted(int(n) for n in config.target_ns)
    records: List[Dict[str, Any]] = []
    for t in targets:
        pool = _trace_normalise(_dataset(config, t.X_pool, t.y_pool).covs.astype(np.float64))
        test = _trace_normalise(_dataset(config, t.X_test, t.y_test).covs.astype(np.float64))
        seed = _cv_seed(config, t.subject)

        def recentred(ref):             # tangent vectors at the mean of `ref`
            ts = TangentSpace(metric="riemann").fit(ref)
            return ts.transform(pool), ts.transform(test)
        at_pool = recentred(pool)
        if 0 in ns:
            records.append(_record(t, 0, "pool", "pooled", pooled(at_pool[1]), C))
        for n in (n for n in ns if n > 0):
            pos = t.labeled[n]
            for stats, (V_pool, V_test) in (("pool", at_pool),
                                            ("labeled", recentred(pool[pos]))):
                if stats == "labeled":
                    records.append(_record(t, n, stats, "pooled", pooled(V_test), C))
                Vl, yl = V_pool[pos], t.y_pool[pos]
                both = lr_fit(np.concatenate([X_src, Vl]), np.concatenate([y_src, yl]), C)
                records.append(_record(t, n, stats, "pooled_plus", both(V_test), C))
                if len(np.unique(yl)) > 1:
                    c = choose_C(Vl, yl, lr_fit, grid, seed)
                    records.append(_record(t, n, stats, "local", lr_fit(Vl, yl, c)(V_test), c))
    out = _summary(records, targets, ns)
    if verbose:
        _print_summary(out)
    return out


def tslr_validation(X_src: np.ndarray, y_src: np.ndarray, C: float,
                    held: Sequence[Held], config) -> float:
    """Mean accuracy over the validation subjects of the pooled TS+LR model of C, each
    subject re-centred on the mean of its own trials (module docstring, TS+LR)."""
    from pyriemann.tangentspace import TangentSpace
    from sklearn.linear_model import LogisticRegression

    from rfl.experiments.run_tslr import _trace_normalise
    clf = LogisticRegression(C=C, max_iter=5000).fit(X_src, y_src)
    acc = []
    for h in held:
        covs = _trace_normalise(_dataset(config, h.X, h.y).covs.astype(np.float64))
        V = TangentSpace(metric="riemann").fit(covs).transform(covs)
        acc.append(float((clf.predict(V) == np.asarray(h.y)).mean()))
    return float(np.mean(acc))


# --------------------------------------------------------------------------- #
#  Plan building blocks (rfl/experiments/plans/mi_xsubj*.py)
# --------------------------------------------------------------------------- #
def validation_subjects(dataset: str, fold: int) -> List[int]:
    """The validation subjects of a fold: the targets of the next folds, as many folds
    as it takes to reach VAL_MIN subjects (one fold of groups, two of single subjects)."""
    f, out, j = folds(dataset), [], fold
    while len(out) < VAL_MIN:
        j = (j + 1) % len(f)
        out += f[j]
    return out


def fold_args(dataset: str, fold: int, floors: bool) -> Tuple[str, ...]:
    """The arguments of every run of a fold: the split per subject (the split of a
    client-level DP run, data_utils.split_by_subject), the calibration trials in
    recording order, its targets, its validation subjects and its own ReEig floors."""
    out = ("--split-mode", "subject", "--calibration-order", "chronological",
           "--target-subjects", *map(str, folds(dataset)[fold]),
           "--val-subjects", *map(str, validation_subjects(dataset, fold)))
    return out + (("--floors-file", floors_path(dataset, fold)) if floors else ())


def with_target_ns(jobs: Sequence[Any], ns: Sequence[int]) -> List[Any]:
    """The final runs adapt their model to the targets: --target-ns. The sweeps leave it
    out, since they are read for their validation only."""
    from rfl.experiments.grid import Job
    return [Job(arm=j.arm, entry=j.entry, seed=j.seed, hp=dict(j.hp),
                args=[*j.args, "--target-ns", *map(str, ns)]) for j in jobs]


# --------------------------------------------------------------------------- #
#  ReEig floors per fold
# --------------------------------------------------------------------------- #
def floors_dir(dataset: str, fold: int) -> str:
    """Folder of the floors file of one fold."""
    from rfl.experiments.grid import results_root
    return str(results_root() / "reeig_floors" / "xsubj" / f"{dataset}_f{fold}")


def floors_path(dataset: str, fold: int) -> str:
    from rfl.experiments.analyze_covariances import floors_file
    return floors_file(dataset, floors_dir(dataset, fold))


def floors_ready(dataset: str, architectures: Sequence[str],
                 tags: Sequence[str] = ()) -> bool:
    """Every fold has a floors file covering `architectures` (with the floors of each
    of `tags`, for example 'inbn'), computed without the targets and the validation
    subjects of the fold as they are now."""
    import json
    for k, targets in enumerate(folds(dataset)):
        path = Path(floors_path(dataset, k))
        if not path.exists():
            return False
        data = json.loads(path.read_text())
        archs = data.get("architectures", {})
        if (not all(a in archs and all(archs[a].get(t) for t in tags)
                    for a in architectures)
                or sorted(data.get("meta", {}).get("exclude_subjects", []))
                != sorted(targets + validation_subjects(dataset, k))):
            return False
    return True


def write_fold_floors(dataset: str, architectures: Sequence[str],
                      client_sizes: Sequence[int] = ()) -> None:
    """The floors file of each fold, without its targets and validation subjects
    (analyze_covariances)."""
    from rfl.experiments import analyze_covariances as AC
    for k, targets in enumerate(folds(dataset)):
        held = validation_subjects(dataset, k)
        print(f"fold {k}: targets {targets}, validation {held}")
        d = floors_dir(dataset, k)
        AC.main(["--datasets", dataset, "--max-subjects", "0",
                 "--exclude-subjects", *map(str, targets + held),
                 "--architectures", *architectures, "--floors-dir", d,
                 *(["--client-sizes", *map(str, client_sizes)] if client_sizes else []),
                 "--output-dir", os.path.join(d, "analysis")])


def main(argv: Optional[Sequence[str]] = None) -> None:
    p = argparse.ArgumentParser(description="Cross-subject folds and their ReEig floors.")
    sub = p.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("folds", help="print the target subjects of each fold")
    f.add_argument("--dataset", required=True)
    fl = sub.add_parser("floors", help="write the floors file of every fold")
    fl.add_argument("--dataset", required=True)
    fl.add_argument("--architectures", nargs="+", required=True)
    fl.add_argument("--client-sizes", type=int, nargs="+", default=[],
                    help="Input-batch-norm floors of clients of these sizes.")
    a = p.parse_args(argv)
    if a.cmd == "folds":
        for k, t in enumerate(folds(a.dataset)):
            print(f"f{k}: targets {' '.join(map(str, t))}, validation "
                  f"{' '.join(map(str, validation_subjects(a.dataset, k)))}")
    else:
        write_fold_floors(a.dataset, a.architectures, a.client_sizes)


if __name__ == "__main__":
    main()
