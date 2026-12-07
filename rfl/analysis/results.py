"""Load finished runs into a pandas DataFrame, one row per run.

Both runners write a JSON file that contains the full configuration of the run next to its
metrics: ``fl_results.json`` (rfl/experiments/run_federated_experiment.py) and
``centralized_results.json`` (rfl/experiments/run_centralized_experiment.py). The loader reads
the configuration from that file, never from the directory names, so it works with any
output layout.

Columns of the table returned by :func:`load_runs`:

Identification (see ``ID_COLUMNS``)
    ``kind`` (``centralized`` or ``federated``), ``dataset``, ``arch``, ``aggregation``,
    ``scope``, ``clients`` (``subject`` or ``iid``, the client partition of a
    federated run), ``participation``, ``eps``, ``accounting``, ``lr``, ``batch_size``,
    ``horizon`` (epochs or rounds), ``seed``.
Metrics
    ``test_acc``, ``test_f1``: the reported test metrics, at the round or epoch given by
    the run's ``report_rule``.
    ``last_test_acc``: test accuracy at the last round or epoch.
    ``val_acc``, ``val_loss``: validation metrics at the reported round or epoch.
    ``client_mean_acc``, ``client_min_acc``: mean and minimum over the clients of their
    own test accuracy (federated runs). ``test_acc`` pools the predictions, so a client
    with more test trials weighs more. ``client_mean_acc`` weighs every client (every
    subject, with one subject per client) equally, and ``client_min_acc`` is the worst
    client.
    ``subject_mean_acc``, ``subject_min_acc``: mean and minimum over the subjects of
    their own test accuracy, whatever the clients hold (federated runs of one or
    several subjects per client, pooled runs, centralised runs that recorded it). The
    estimand to compare arms with different clients (``--pooled``, K > 1). A
    centralised run's ``client_mean_acc`` is its ``subject_mean_acc``.
    ``refit_test_acc``, ``refit_test_f1``: test metrics after the head re-fit (NaN
    without re-fit), on the pooled test trials, as the run recorded them.
    ``reduced_val_acc``, ``reduced_test_acc``, ``reduced_refit_test_acc``: mean over the
    reduced clients (rfl/data/reduction.py) of their own accuracies; every client when
    none is reduced (federated runs). The re-fit keeps a client's head unless it raises
    its validation accuracy (``refit_client_accs``). With ``--reduced-subjects K`` these are the
    clients with little data. When clients hold several subjects (and the run recorded
    ``fl_info.reduced_subjects``), ``reduced_test_acc`` is the mean over the reduced
    subjects themselves. ``n_per_class`` (calibration trials per class, NaN: all)
    and ``reduced_subjects`` (0: all reduced) identify the data quantity.
DP (private federated runs only)
    ``C``, ``sigma``, ``mu0``, ``realized_eps``.
Other
    ``config_id``: hash of the full configuration without the seed and the output
    location. Two runs with the same ``config_id`` differ only by their seed, so a
    group of runs should hold each seed at most once (see ``duplicate_seeds``).
    ``agg_ms``: median aggregation time per round, in milliseconds.
    ``n_steps``: rounds or epochs actually run. ``sel_round``: the reported (selected)
    round of a federated run, ``hit_budget``: it ran out of rounds before early
    stopping. ``path``: directory of the run.

``arch`` names the architecture together with its normalisation: ``spdnet``,
``spdnet_<widths>_<floors>`` when the blocks are given explicitly, with ``_bn`` for the
SPD batch norm, ``eegnet_nobn`` (EEGNet without normalisation) or ``eegnet_bn``
(BatchNorm). A normalisation shared by the clients (``fl_fedbn`` false) adds
``shared``: ``eegnet_bnshared``, ``spdnet_bnshared``.

``scope`` names the personalisation of a federated run (``FLConfig.personalisation_name``):
``shared`` (trunk and head), ``fedper`` (personal head trained during the rounds),
``fedrep`` (personal head trained apart from the trunk), ``fedper_frozen`` (personal
head pinned during the rounds), ``ditto`` (personal models), ``local`` (nothing
shared) or ``central`` (``--pooled``: one client of every subject), with
``_hsubject`` for a head per subject (``_hclient`` per client in a pooled run),
``_fedbs``, ``_sam`` or ``_bstats`` for SAM and batch statistics at evaluation,
``_rnd`` when the trunk is frozen and ``+refit`` with a head re-fit. A batch norm per
subject adds ``subj`` to ``arch`` (``group``: per group of a pooled run). A
centralised run has no scope, or ``rnd`` when its trunk is frozen.
"""
from __future__ import annotations

import json
import math
import os
from typing import Any, Dict, Iterable, List, Optional

import numpy as np
import pandas as pd

RESULT_FILES = {"fl_results.json": "federated",
                "centralized_results.json": "centralized"}

ID_COLUMNS = ["kind", "dataset", "model", "arch", "aggregation", "scope", "clients",
              "n_per_class", "reduced_subjects", "participation", "eps",
              "accounting", "lr", "batch_size", "horizon", "hidden_dim", "clip_C",
              "weight_decay", "local_epochs", "arm", "seed"]
# Hyperparameters: their selected values differ from arm to arm in a final stage.
HP_COLUMNS = ("lr", "batch_size", "horizon", "hidden_dim", "clip_C", "weight_decay",
              "local_epochs")
METRIC_COLUMNS = ["test_acc", "test_f1", "last_test_acc", "val_acc", "val_loss",
                  "client_mean_acc", "client_min_acc", "subject_mean_acc",
                  "subject_min_acc", "refit_test_acc", "refit_test_f1",
                  "reduced_val_acc", "reduced_test_acc", "reduced_refit_test_acc",
                  "C", "sigma", "mu0", "realized_eps", "agg_ms", "n_steps", "sel_round"]


def _num(x: Any) -> float:
    """Float value of ``x``, NaN when missing or not a finite number."""
    try:
        v = float(x)
    except (TypeError, ValueError):
        return math.nan
    return v if math.isfinite(v) else math.nan


def arch_name(cfg: Dict[str, Any]) -> str:
    """Architecture label of a run from its configuration (see module docstring)."""
    model = str(cfg.get("model_type", "?")).lower()
    shared = "" if cfg.get("fl_fedbn", True) else "shared"
    bn_scope = cfg.get("fl_bn_scope")
    k = int(cfg.get("fl_subjects_per_client") or 1)
    if cfg.get("fl_pooled"):
        # The label of the federated counterpart: one batch norm for all ('shared', as
        # --no-fedbn), one per group of K subjects ('', as FedBN with clients of K),
        # one per subject ('' when K = 1, as FedBN; 'subj' for K > 1, as
        # --bn-scope subject). Statistics only per subject: 'stats'.
        bn = bn_scope or "shared"
        shared = ("subj" if bn == "subject" and k > 1
                  else "" if bn in ("client", "subject") else "shared")
        if cfg.get("fl_bn_per_subject") and bn != "subject":
            shared += "stats"
    elif bn_scope == "subject":
        shared = "subj"                      # one batch norm per subject of a client
    if model == "spdnet":
        name = "spdnet"
        if str(cfg.get("spdnet_hidden_dims") or "").strip():
            q, q2 = cfg.get("spdnet_reeig_percentile"), cfg.get("spdnet_reeig_percentile_2")
            if q is None:
                floors = str(cfg.get('spdnet_epsilons') or '').replace(' ', '')
            else:
                floors = f"q{float(q):g}" + (f"-{float(q2):g}" if q2 is not None
                                             and float(q2) != float(q) else "")
            name = f"spdnet_{str(cfg['spdnet_hidden_dims']).replace(' ', '')}_{floors}"
        if cfg.get("spdnet_use_batch_norm"):
            name += "_bn" + shared
        return name
    if model != "eegnet":
        return model
    norm = str(cfg.get("eegnet_norm_type", "none")).lower()
    name = "eegnet_" + {"batch": "bn", "none": "nobn"}.get(norm, norm)
    return name + shared if norm == "batch" else name


def scope_name(cfg: Dict[str, Any]) -> str:
    """Personalisation of a federated run from its configuration (module docstring)."""
    if str(cfg.get("model_type")) in ("tslr", "mdm"):  # rfl/experiments/run_tslr.py
        return str(cfg.get("tslr_mode", "local"))
    head = cfg.get("fl_head_scope") or ("client" if cfg.get("fl_local_fc") else "shared")
    if cfg.get("fl_pooled"):
        name = "central" + {"shared": "", "client": "_hclient",
                            "subject": "_hsubject"}[head]
    elif cfg.get("fl_local_only"):
        name = "local" + ("_hsubject" if head == "subject" else "")
    elif cfg.get("fl_ditto_lambda") is not None:
        name = "ditto"
    elif cfg.get("fl_local_fc"):
        frozen = str(cfg.get("fl_local_head_mode", "train")) == "frozen"
        name = ("fedrep" if cfg.get("fl_fedrep_head_epochs")
                else "fedper_frozen" if frozen else "fedper")
        if head == "subject":
            name += "_hsubject"
    else:
        name = "shared"
    sam = bool(cfg.get("fl_sam_rho"))
    batch = cfg.get("fl_bn_eval_stats", "running") == "batch"
    name += "_fedbs" if sam and batch else "_sam" if sam else "_bstats" if batch else ""
    if cfg.get("freeze_trunk"):
        name += "_rnd"
    if str(cfg.get("fl_head_refit_epochs") or "").strip().strip("0,; "):
        name += "+refit"
    return name


def subject_accs(res: Dict[str, Any]) -> Dict[int, float]:
    """subject -> test accuracy of a run: final_metrics.per_subject_test_acc (clients
    of several subjects), the clients of one subject, or test_metrics.per_subject_acc
    (centralised runs)."""
    def key(s):
        try:
            return int(s)
        except (TypeError, ValueError):
            return str(s)                  # synthetic clients

    if "test_metrics" in res and "final_metrics" not in res:
        per = (res.get("test_metrics") or {}).get("per_subject_acc") or {}
        return {key(k): float(v) for k, v in per.items() if v is not None}
    final = res.get("final_metrics") or {}
    out = {key(k): float(v) for k, v in (final.get("per_subject_test_acc") or {}).items()
           if v is not None}
    subjects = (res.get("fl_info") or {}).get("client_subjects") or []
    for i, a in enumerate(final.get("per_client_test_acc") or []):
        if a is not None and i < len(subjects) and len(subjects[i]) == 1:
            out[key(subjects[i][0])] = float(a)
    return out


def refit_client_accs(res: Dict[str, Any]) -> List[Optional[float]]:
    """Test accuracy of each client after the head re-fit, the client keeping its
    starting head unless the re-fit raises its validation accuracy
    (rfl/federated/personalization.py:keep_rule). Runs made before that rule recorded
    the re-fitted head in every case: the rule is applied here, from the validation and
    test accuracies of each client before and after. [] without re-fit."""
    from rfl.federated.personalization import keep_rule
    pers = res.get("personalized_metrics") or {}
    after = pers.get("personalized_per_client_test_acc") or []
    final = res.get("final_metrics") or {}
    vb, va = final.get("per_client_val_acc"), pers.get("personalized_per_client_val_acc")
    tb = final.get("per_client_test_acc")
    if not (vb and va and tb) or not len(vb) == len(va) == len(tb) == len(after):
        return list(after)
    return [a if a is None or b is None or keep_rule(v0, v1) else b
            for a, b, v0, v1 in zip(after, tb, vb, va)]


def _federated_row(r: Dict[str, Any]) -> Dict[str, Any]:
    cfg = r.get("config") or {}
    final = r.get("final_metrics") or {}
    last = r.get("last_round_metrics") or {}
    hist = r.get("round_history") or {}
    dp = r.get("dp_budget") or {}
    private = bool(cfg.get("dp_enabled"))
    pers = r.get("personalized_metrics") or {}
    per = [x for x in (final.get("per_client_test_acc") or []) if x is not None]
    info = r.get("fl_info") or {}
    red = info.get("reduced_clients") or list(range(len(per)))
    subj = {k: v for k, v in (final.get("per_subject_test_acc") or {}).items()
            if v is not None}

    def on_reduced(values) -> float:
        v = [values[i] for i in red if values and i < len(values) and values[i] is not None]
        return _num(np.mean(v)) if v else math.nan

    sacc = subject_accs(r)
    reduced_test = on_reduced(final.get("per_client_test_acc"))
    if ("reduced_subjects" in info and sacc
            and any(len(c) > 1 for c in info.get("client_subjects") or [])):
        # Clients of several subjects: the reduced subjects themselves.
        rs = [sacc[s] for s in (info["reduced_subjects"] or sacc) if s in sacc]
        reduced_test = _num(np.mean(rs)) if rs else math.nan

    row = {
        "kind": "federated",
        "aggregation": cfg.get("fl_aggregation"),
        "scope": scope_name(cfg),
        # 'pooled': every subject in one client, a batch norm per subject
        # (plans/mi_spdnet_bn_pooled.py).
        "clients": (None if cfg.get("data_path")
                    else "pooled" if cfg.get("fl_pooled") or (cfg.get("fl_bn_per_subject")
                    and len(info.get("client_subjects") or [0, 0]) == 1)
                    else cfg.get("fl_client_partition", "subject")),
        "participation": _num(cfg.get("fl_client_fraction", 1.0)),
        "eps": _num(cfg.get("dp_target_eps")) if private else math.nan,
        # Client-level runs get their own accounting label, so that they never share a
        # cell with record-level runs at the same eps.
        "accounting": ((("client-secagg" if cfg.get("dp_secure_aggregation") else "client")
                        + ("-adaptive" if cfg.get("dp_adaptive_clip") else "")
                        if cfg.get("dp_level") == "client" else cfg.get("dp_accounting"))
                       if private else None),
        "horizon": cfg.get("fl_rounds"),
        "test_acc": _num(final.get("global_test_acc")),
        "test_f1": _num(final.get("global_test_f1")),
        "last_test_acc": _num(last.get("global_test_acc")),
        "val_acc": _num(final.get("global_val_acc")),
        "val_loss": _num(final.get("global_val_loss")),
        # A single client of several subjects: the mean over its subjects.
        "client_mean_acc": (_num(np.mean(list(subj.values()))) if subj and len(per) == 1
                            else _num(np.mean(per)) if per else math.nan),
        "client_min_acc": _num(np.min(per)) if per else math.nan,
        "subject_mean_acc": _num(np.mean(list(sacc.values()))) if sacc else math.nan,
        "subject_min_acc": _num(np.min(list(sacc.values()))) if sacc else math.nan,
        "refit_test_acc": _num(pers.get("personalized_test_acc")),
        "refit_test_f1": _num(pers.get("personalized_test_f1")),
        "reduced_val_acc": on_reduced(final.get("per_client_val_acc")),
        "reduced_test_acc": reduced_test,
        "reduced_refit_test_acc": on_reduced(refit_client_accs(r)),
        "C": _num(dp.get("C")),
        "sigma": _num(dp.get("sigma")),
        "mu0": _num(dp.get("mu0")),
        "realized_eps": _num(dp.get("realized_eps")),
        "n_steps": len(hist.get("round") or []),
        "sel_round": _num((r.get("selection") or {}).get("round")),
        "hit_budget": bool((r.get("selection") or {}).get("hit_budget", False)),
    }
    agg = [x for x in (hist.get("agg_seconds") or []) if x is not None]
    row["agg_ms"] = 1000.0 * float(np.median(agg)) if agg else math.nan
    return row


def _centralized_row(r: Dict[str, Any]) -> Dict[str, Any]:
    cfg = r.get("config") or {}
    tr = r.get("training") or {}
    test = r.get("test_metrics") or {}
    last_rule = tr.get("report_rule") == "last"
    hist = tr.get("test_acc_history") or []
    sacc = subject_accs(r)
    smean = _num(np.mean(list(sacc.values()))) if sacc else math.nan
    return {
        "kind": "centralized",
        "aggregation": None,
        "scope": "rnd" if cfg.get("freeze_trunk") else None,
        "clients": None,
        "participation": math.nan,
        "eps": math.nan,
        "accounting": None,
        "horizon": cfg.get("epochs"),
        "test_acc": _num(test.get("accuracy")),
        "test_f1": _num(test.get("f1_macro")),
        "last_test_acc": _num(hist[-1]) if hist else math.nan,
        "val_acc": _num(tr.get("final_val_acc") if last_rule else tr.get("best_val_acc")),
        "val_loss": _num(tr.get("final_val_loss") if last_rule
                         else tr.get("best_val_loss")),
        "client_mean_acc": smean,
        "subject_mean_acc": smean,
        "subject_min_acc": _num(np.min(list(sacc.values()))) if sacc else math.nan,
        "n_steps": tr.get("final_epoch"),
    }


_NOT_CONFIG = ("seed", "data_split_seed", "run_name", "experiment_name", "save_root",
               "experiment_dir", "config_hash", "dp_sigma", "device", "description",
               "data_root")


def config_id(cfg: Dict[str, Any]) -> str:
    """8-character hash of a configuration without its seed and output location."""
    import hashlib
    kept = {k: v for k, v in cfg.items() if k not in _NOT_CONFIG}
    return hashlib.md5(json.dumps(kept, sort_keys=True, default=str).encode()).hexdigest()[:8]


def duplicate_seeds(df: pd.DataFrame, by: List[str]) -> pd.DataFrame:
    """Groups of ``by`` in which a seed appears more than once.

    Such a group mixes runs that differ in more than the seed (another learning rate,
    another option), so its mean and its paired tests are not meaningful. Returns one
    row per (group, seed) with the number of runs and of distinct configurations.
    """
    cols = list(by) + ["seed"]
    g = df.groupby(cols, dropna=False).agg(n_runs=("path", "size"),
                                           n_configs=("config_id", "nunique"))
    return g[g["n_runs"] > 1].reset_index()


def read_run(path: str) -> Optional[Dict[str, Any]]:
    """One table row from a result file, or None if the file cannot be read."""
    kind = RESULT_FILES.get(os.path.basename(path))
    try:
        with open(path) as f:
            r = json.load(f)
    except (OSError, json.JSONDecodeError) as e:
        print(f"[warn] skipping unreadable {path}: {e}")
        return None
    cfg = r.get("config") or {}
    row = _federated_row(r) if kind == "federated" else _centralized_row(r)
    n_cal = cfg.get("train_trials_per_class")
    row.update(dataset=cfg.get("dataset"), model=cfg.get("model_type"), arch=arch_name(cfg),
               n_per_class=_num(n_cal) if n_cal else math.nan,
               reduced_subjects=int(cfg.get("reduced_subjects") or 0),
               lr=_num(cfg.get("learning_rate")), batch_size=cfg.get("batch_size"),
               hidden_dim=(cfg.get("spdnet_hidden_dims") or cfg.get("spdnet_hidden_dim")
                           if cfg.get("model_type") == "spdnet" else None),
               clip_C=_num(cfg.get("dp_clip_C")) if cfg.get("dp_enabled") else math.nan,
               weight_decay=_num(cfg.get("weight_decay")),
               local_epochs=cfg.get("fl_local_epochs") if kind == "federated" else None,
               arm=_arm_of(path), seed=cfg.get("seed"), config_id=config_id(cfg),
               diverged=bool(r.get("diverged", False)),
               path=os.path.dirname(path))
    return row


def _arm_of(path: str) -> Optional[str]:
    """The plan arm of a run written by experiments/grid.py (.../<arm>/<hp>/seed<s>/)."""
    parts = os.path.normpath(os.path.dirname(path)).split(os.sep)
    return parts[-3] if len(parts) >= 3 and parts[-1].startswith("seed") else None


def find_result_files(roots: Iterable[str]) -> List[str]:
    """Every result file under the given directories, sorted."""
    found = []
    for root in roots:
        for dirpath, _, files in os.walk(root):
            found += [os.path.join(dirpath, f) for f in files if f in RESULT_FILES]
    return sorted(found)


def load_runs(*roots: str) -> pd.DataFrame:
    """Read every run under ``roots`` into a DataFrame with the columns described above.

    Raises:
        FileNotFoundError: if no result file is found.
    """
    rows = [row for p in find_result_files(roots) if (row := read_run(p)) is not None]
    if not rows:
        raise FileNotFoundError(f"no fl_results.json or centralized_results.json under "
                                f"{list(roots)}")
    df = pd.DataFrame(rows)
    return df.reindex(columns=ID_COLUMNS + METRIC_COLUMNS
                      + ["diverged", "hit_budget", "config_id", "path"])


def load_curve(path: str, key: str = "test_acc") -> np.ndarray:
    """Per-round (federated) or per-epoch (centralized) curve of one run.

    Args:
        path: run directory, as in the ``path`` column.
        key: ``'test_acc'``, ``'test_loss'``, ``'val_acc'`` or ``'val_loss'``. For a
            federated run the pooled ``global_<key>`` series of ``round_history`` is read,
            for a centralized run the ``<key>_history`` series.

    Returns:
        The curve as a float array, empty if the run did not record it.
    """
    for name, kind in RESULT_FILES.items():
        f = os.path.join(path, name)
        if os.path.exists(f):
            with open(f) as fh:
                r = json.load(fh)
            if kind == "federated":
                values = (r.get("round_history") or {}).get(f"global_{key}")
            else:
                values = (r.get("training") or {}).get(f"{key}_history")
            return np.asarray(values or [], dtype=float)
    raise FileNotFoundError(f"no result file in {path}")


def varying_columns(df: pd.DataFrame, exclude: Iterable[str] = ("seed",)) -> List[str]:
    """Identification columns that take more than one value in ``df``."""
    return [c for c in ID_COLUMNS
            if c not in set(exclude) and df[c].nunique(dropna=False) > 1]


def subject_rows(df: pd.DataFrame) -> pd.DataFrame:
    """One row per run of ``df`` and subject: the run's identification columns, the
    subject, its test accuracy (``acc``), that of its re-fitted head if any
    (``refit_acc``), and ``reduced`` (the subject's client is among the reduced clients
    of a data-quantity run).

    A federated or TS+LR run gives one row per client of one subject, and one per
    subject of a client of several subjects when the run recorded them
    (final_metrics.per_subject_test_acc). An IID client mixes subjects and gives none. A centralised run gives one row per
    subject when it recorded ``test_metrics.per_subject_acc`` (runs before that field:
    none). This is the unit of the paired tests over subjects (rfl/analysis/stats.py).
    """
    rows = []
    for _, r in df.iterrows():
        ident = {c: r[c] for c in ID_COLUMNS if c in r} | {"path": r["path"]}
        for name, kind in RESULT_FILES.items():
            f = os.path.join(r["path"], name)
            if os.path.exists(f):
                break
        else:
            continue
        with open(f) as fh:
            res = json.load(fh)
        if kind == "centralized":
            per = (res.get("test_metrics") or {}).get("per_subject_acc") or {}
            rows += [{**ident, "subject": int(s), "acc": a, "reduced": True}
                     for s, a in per.items() if a is not None]
            continue
        info = res.get("fl_info") or {}
        subjects = info.get("client_subjects") or []
        final = res.get("final_metrics") or {}
        acc = final.get("per_client_test_acc") or []
        # Clients of several subjects: the accuracy of each subject, when recorded.
        red_subs = info.get("reduced_subjects")
        rows += [{**ident, "subject": int(s), "acc": a, "refit_acc": None,
                  "reduced": (int(s) in red_subs) if red_subs else True}
                 for s, a in (final.get("per_subject_test_acc") or {}).items()
                 if a is not None]
        refit = refit_client_accs(res)
        red = set(info.get("reduced_clients") or range(len(acc)))
        for i, a in enumerate(acc):
            if a is None or i >= len(subjects) or len(subjects[i]) != 1:
                continue
            rows.append({**ident, "subject": int(subjects[i][0]), "acc": a,
                         "refit_acc": refit[i] if i < len(refit) else None,
                         "reduced": i in red})
    return pd.DataFrame(rows)
