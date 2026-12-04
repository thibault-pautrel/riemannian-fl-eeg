"""Federated learning client: local data, local model, local training and evaluation.

Some state never leaves the client:

* Local normalisation layers (FedBN). Their parameters and running statistics are left
  out of the aggregation (rfl/federated/aggregation.py) and are not overwritten on receive.
  Which layers are local is decided by rfl/federated/param_groups.py from module types and
  class names. `config.fl_fedbn=False` shares them instead.
* The classifier head, when `use_local_fc` is set (FedPer). It is stripped from the
  uploaded state dict, so each client keeps its own head.
* Parts kept below the client (rfl/federated/domains.py): a head per subject
  (`fl_head_scope='subject'`), a batch norm per subject (`fl_bn_scope='subject'`,
  parameters and statistics), the running statistics only per subject
  (`fl_bn_per_subject`, domain-specific batch norm, Kobler et al., NeurIPS 2022), and
  in a pooled run (`fl_pooled`, every subject in one client) one copy per group of
  subjects. A batch norm below the client needs batches of one domain: as in Kobler et
  al., a training step of about B trials then takes sub-batches of about
  max(SUB_MIN, B / s) trials (s units) from distinct units of the client (a unit is a
  subject, or a group, the level of the batch-norm parts), loads the copies of the unit
  before each sub-batch, and makes one optimiser step on the loss of the whole batch
  (`train_steps`). Evaluation loads the copies of the unit of each trial. A parameter
  kept per domain has one torch Parameter per domain, swapped into the module
  (`use_unit`), so that the gradient of a sub-batch reaches the copy of its domain
  only, and a copy absent from a step gets no gradient (Adam leaves it as it is).
  Statistics are copied in and out. A head finer than the unit needs no sub-batches:
  each trial of a (mixed) batch goes through the copy of its subject or group
  (`_route`), so that a head per subject leaves the batches, and the batch norm, as
  they are without it.

The key sets are computed once, in `set_model`, which also freezes the parameters that
do not train during the rounds: the trunk with `config.freeze_trunk`, and a personal
head with `config.fl_local_head_mode == 'frozen'`.

A non-private round of local training is `n_epochs` passes over a shuffled DataLoader
of batch size B, so ceil(m_i / B) steps per epoch, the last one on the remaining
m_i mod B records, with `config.optimizer` (Adam or SGD). Options of the round:
FedRep (`fl_fedrep_head_epochs`: head epochs with the trunk frozen, then trunk epochs
with the head frozen), SAM (`fl_sam_rho`, the gradient taken at w + rho g / ||g||),
Ditto (`fl_ditto_lambda`: a personal model trained first, towards the received global
model). Evaluation can use the statistics of each batch instead of the running ones
(`fl_bn_eval_stats='batch'`, FedBS). With --stiefel projection an
SPDNet step is followed by the polar projection of the BiMap weights
(`SPDNet.project_stiefel`). With --stiefel trivialization the weights stay orthonormal
by construction.
Training goes through `train_steps` and evaluation through `batches`. Both load the
statistics of the subject of each (sub-)batch in this mode, and iterate the
DataLoaders otherwise.
rfl/federated/privacy/dp_client.py subclasses this class and overrides `train_local` only.
"""

from __future__ import annotations

import contextlib
import copy
import logging
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm

from rfl.data.datasets import build_dataset, make_loader
from rfl.data.registry import DATASET_CONFIGS as _DATASET_META
from rfl.data.registry import get_sampling_rate
from rfl.utils.metrics import macro_f1

logger = logging.getLogger(__name__)

# Prefix of the per-subject running statistics in `local_state_dict`.
SUBJECT_KEY = "@subject/"
# Smallest sub-batch of one subject in a step with per-subject statistics: a batch-norm
# mean of two matrices whitens them to Z and Z^-1 (train_steps).
SUB_MIN = 8

# Native sampling rate (Hz) per dataset, from rfl/data/registry.py.
DATASET_SAMPLING_RATES = {name: cfg['sampling_rate']
                          for name, cfg in _DATASET_META.items()}


class FLClient:
    """One federated client: the data of a fixed group of subjects and a local model.

    Typical use: `prepare_data_from_splits`, then `set_model`, then once per round
    `receive_global_model`, `train_local` and `evaluate_global_model`.

    Args:
        client_id: unique identifier.
        subjects: subject IDs owned by this client.
        dataset_name: MOABB dataset name, or 'synthetic' for precomputed SPD data.
        config: an FLConfig (or any object exposing the same attributes).
        device: torch device.
        use_fedbn: keep local normalisation layers on the client, as decided by
            rfl/federated/param_groups.py (`FLConfig.fl_fedbn`, True by default). False
            shares them: the received global values overwrite them.
        use_local_fc: keep the classifier head local and out of the aggregation.
        groups: group of each subject in a pooled client (`fl_pooled`), None otherwise.
    """

    def __init__(self, client_id: int, subjects: List[Any], dataset_name: str,
                 config: Any, device: torch.device,
                 use_fedbn: bool = True, use_local_fc: bool = False,
                 groups: Optional[Dict[Any, Any]] = None):
        self.client_id = client_id
        self.subjects = subjects
        self.dataset_name = dataset_name
        self.config = config
        self.device = device
        self.use_fedbn = use_fedbn
        self.use_local_fc = use_local_fc

        # Local key sets, filled by set_model().
        self._bn_param_names: Set[str] = set()        # normalisation weight / bias
        self._bn_buffer_names: Set[str] = set()       # running_mean / running_var / count
        self._local_fc_param_names: Set[str] = set()  # classifier weight / bias

        self.train_loader = None
        self.val_loader = None
        self.test_loader = None
        self.n_samples = 0
        self.reduced = False          # fewer calibration trials (rfl/data/reduction.py)
        self._optimizer = None        # kept across rounds in local-only mode
        self.info: Dict[str, Any] = {}

        self.local_model: nn.Module | None = None

        # Parts below the client (rfl/federated/domains.py): the level of each part,
        # the unit of the sub-batches, the datasets of each unit, and the copies of
        # each domain (parameters: one Parameter per domain; statistics: tensors).
        from rfl.federated.domains import personal_levels, routes_head, unit_level
        self.levels = personal_levels(config)
        self.unit_level = unit_level(self.levels)
        self.per_unit = self.unit_level is not None
        # A head finer than the unit: each trial is routed to the copy of its domain.
        self.route_head = routes_head(self.levels)
        self._route: Optional[torch.Tensor] = None     # head copy of each trial
        self._route_owner: Optional[nn.Module] = None
        self._split_subjects: Dict[str, np.ndarray] = {}
        self._head_domains: List[Any] = []
        self._eval_order: List[np.ndarray] = []
        # Statistics below the client (bn_recalibration.recalibrate_clients).
        self.per_subject = self.levels["bn_stats"] is not None
        self.group_of: Dict[Any, Any] = dict(groups or {})
        self._unit_data: Dict[Any, Dict[str, Any]] = {}
        self._domain_buffers: Dict[Any, Dict[str, torch.Tensor]] = {}
        self._domain_params: Dict[str, Dict[Any, Dict[str, nn.Parameter]]] = {}
        self._owners: Dict[str, Tuple[nn.Module, str]] = {}
        self._swapped: Set[str] = set()           # parameter names kept per domain
        self._current_unit = None
        # Ditto: the personal model and its optimiser.
        self.personal_model: nn.Module | None = None
        self._personal_optimizer = None

    # ------------------------------------------------------------------ #
    #  Data
    # ------------------------------------------------------------------ #
    def prepare_data_from_splits(self, X_train, y_train, X_val, y_val,
                                 X_test, y_test, verbose: bool = True,
                                 subject_of: Sequence[Sequence[Any]] | None = None
                                 ) -> Dict[str, Any]:
        """Build the train, validation and test loaders from this client's arrays.

        The global split is made once by the server (`create_fl_clients_by_subject`).
        This method only wraps the arrays with `data.datasets.build_dataset`, using
        `config.data_type` ('raw', 'covariance' or 'spd'). With per-subject statistics,
        `subject_of` gives the subject of each trial of the three splits, and each
        subject gets its own datasets (the loaders then concatenate them).

        Returns:
            The `info` dict: n_channels, n_timepoints, n_classes, classes, n_train,
            n_val, n_test and sampling_rate (the rate after resampling, None for
            synthetic data).
        """
        from rfl.data.data_utils import resolve_resample

        # Rate the data was loaded at. EEGNet sizes its temporal kernels from it.
        sfreq = resolve_resample(self.config.resample,
                                 get_sampling_rate(self.dataset_name))

        kind = self.config.data_type.lower()
        ds_kwargs = dict(
            normalization_type=self.config.normalization_type,
            estimator=self.config.cov_estimator,
            shrinkage=self.config.cov_shrinkage,
            regularization=self.config.cov_regularization,
        )
        if (self.per_unit or self.route_head) and subject_of is None:
            raise ValueError("parts kept per subject or per group need the subject of "
                             "each trial")
        if subject_of is not None:
            self._split_subjects = {split: np.asarray(o) for split, o in
                                    zip(("train", "val", "test"), subject_of)}
        if self.per_unit:
            from torch.utils.data import ConcatDataset
            arrays = {"train": (X_train, y_train), "val": (X_val, y_val),
                      "test": (X_test, y_test)}
            subs = [np.asarray(o) for o in subject_of]
            units = [np.array([self.unit_of(x) for x in o.tolist()]) for o in subs]
            self._unit_data = {}
            for u in sorted({x for o in units for x in o.tolist()}):
                self._unit_data[u] = {
                    split: build_dataset(X[o == u], y[o == u], kind, **ds_kwargs)
                    for (split, (X, y)), o in zip(arrays.items(), units)}
                # The subject of each trial of the unit, in order.
                for split, o, uo in zip(("train", "val", "test"), subs, units):
                    self._unit_data[u][f"{split}_subjects"] = o[uo == u]
            train_ds, val_ds, test_ds = (
                ConcatDataset([d[split] for d in self._unit_data.values()])
                for split in ("train", "val", "test"))
            self.test_subjects = np.concatenate(
                [d["test_subjects"] for d in self._unit_data.values()])
            self.train_subjects = np.concatenate(
                [d["train_subjects"] for d in self._unit_data.values()])
        else:
            # The subject of each test trial, in the order of batches('test'), for the
            # per-subject accuracies of a client of several subjects.
            self.test_subjects = (np.asarray(subject_of[2]) if subject_of is not None
                                  else None)
            self.train_subjects = (np.asarray(subject_of[0]) if subject_of is not None
                                   else np.full(len(y_train), self.client_id))
            train_ds = build_dataset(X_train, y_train, kind, **ds_kwargs)
            val_ds = build_dataset(X_val, y_val, kind, **ds_kwargs)
            test_ds = build_dataset(X_test, y_test, kind, **ds_kwargs)

        bs = int(self.config.batch_size)
        # A batch of one record has no batch statistics (SPD batch norm), or noisy ones
        # (BatchNorm over the time axis only): dropped for both models alike.
        self.train_loader = make_loader(train_ds, bs, shuffle=True,
                                        avoid_single_batch=self.config.has_batch_norm())
        self.val_loader = make_loader(val_ds, bs, shuffle=False)
        self.test_loader = make_loader(test_ds, bs, shuffle=False)
        self.n_samples = len(train_ds)

        all_labels = (np.concatenate([y_train, y_val, y_test])
                      if len(y_train) else np.asarray(y_train))
        self.info = {
            'n_channels': X_train.shape[1] if len(X_train) else 0,
            'n_timepoints': X_train.shape[2] if len(X_train) else 0,
            'n_classes': len(np.unique(all_labels)) if len(all_labels) else 0,
            'classes': sorted(int(c) for c in np.unique(all_labels)) if len(all_labels) else [],
            'n_train': len(train_ds),
            'n_val': len(val_ds),
            'n_test': len(test_ds),
            'sampling_rate': sfreq,
        }
        if verbose:
            logger.info(f"[Client {self.client_id}] train={self.info['n_train']} "
                  f"val={self.info['n_val']} test={self.info['n_test']}")
        return self.info

    # ------------------------------------------------------------------ #
    #  Model
    # ------------------------------------------------------------------ #
    def set_model(self, model: nn.Module):
        """Store a deep copy of `model` as the local model and compute the local key sets."""
        from rfl.federated.param_groups import (
            identify_bn_buffer_names, identify_bn_param_names,
            identify_classifier_param_names,
        )

        from rfl.federated.param_groups import freeze_params, freeze_trunk

        self.local_model = copy.deepcopy(model).to(self.device)

        if self.use_fedbn:
            self._bn_param_names = identify_bn_param_names(self.local_model)
            self._bn_buffer_names = identify_bn_buffer_names(self.local_model)
        else:
            self._bn_param_names = set()
            self._bn_buffer_names = set()

        if self.use_local_fc:
            self._local_fc_param_names = identify_classifier_param_names(self.local_model)
            if self._local_fc_param_names:
                n = sum(p.numel() for k, p in self.local_model.named_parameters()
                        if k in self._local_fc_param_names)
                logger.info(f"  [Client {self.client_id}] local-FC: "
                      f"{sorted(self._local_fc_param_names)} ({n} scalars) kept local")
        else:
            self._local_fc_param_names = set()

        # Parameters that do not train during the rounds.
        if bool(getattr(self.config, "freeze_trunk", False)):
            freeze_trunk(self.local_model)
        if (self._local_fc_param_names
                and getattr(self.config, "fl_local_head_mode", "train") == "frozen"):
            freeze_params(self.local_model, self._local_fc_param_names)

        if any(self.levels.values()):
            self._make_domains()
        if getattr(self.config, "fl_ditto_lambda", None) is not None:
            # Ditto: the personal model starts from the initial global model.
            self.personal_model = copy.deepcopy(self.local_model)
            self._personal_optimizer = None

    # ------------------------------------------------------------------ #
    #  Units and domains (parts kept per subject or per group)
    # ------------------------------------------------------------------ #
    def unit_of(self, subject):
        """The unit of the sub-batches of `subject`: the subject, or its group."""
        return subject if self.unit_level == "subject" else self.group_of.get(subject, 0)

    def _domain(self, level: Optional[str], unit):
        """The domain of `unit` at `level` ('subject' or 'group')."""
        if level == self.unit_level:
            return unit
        return self.group_of.get(unit, 0)          # level 'group', unit a subject

    def head_domain_of(self, subject):
        """The head copy of the trials of `subject`: its own, or its group's."""
        return subject if self.levels["head"] == "subject" else self.group_of.get(subject, 0)

    def _ids(self, subjects) -> torch.Tensor:
        """Positions in `_head_domains` of the head copies of these trials."""
        pos = {d: i for i, d in enumerate(self._head_domains)}
        return torch.as_tensor([pos[self.head_domain_of(s)] for s in np.asarray(subjects)],
                               dtype=torch.long)

    def _route_head(self, module: nn.Module, inputs, output):
        """Forward hook of the head: with `_route` set, each trial goes through the
        head copy of its domain (`_route` gives its position in `_head_domains`)."""
        ids = self._route
        if ids is None or module is not self._route_owner:
            return None                          # no routing, or a copy of the model
        x = inputs[0]
        if len(ids) != x.shape[0]:
            raise RuntimeError(f"head routing: {len(ids)} domains for {x.shape[0]} trials")
        ids = ids.to(x.device)
        out = output.new_empty(output.shape)
        for i in torch.unique(ids).tolist():
            m = ids == i
            params = self._domain_params["head"][self._head_domains[i]]
            out[m] = nn.functional.linear(x[m], params[self._head_w],
                                          params.get(self._head_b))
        return out

    def _units_of_domain(self, level: str, domain) -> List[Any]:
        return [u for u in self._unit_data if self._domain(level, u) == domain]

    def _make_domains(self) -> None:
        """One copy per domain of each part below the client (module docstring).

        The parameters of a part get one Parameter per domain, each a copy of the
        initial value; the module's own Parameter is replaced. Statistics get a copy of
        their initial value per domain.
        """
        from rfl.federated.param_groups import (identify_bn_param_names,
                                                identify_classifier_param_names)
        model = self.local_model
        params = dict(model.named_parameters())
        parts = {"head": identify_classifier_param_names(model),
                 "bn_params": identify_bn_param_names(model)}
        if self.levels["head"] and not self._local_fc_param_names:
            raise ValueError("a head per subject or group must stay on the client "
                             "(use_local_fc)")
        if self.levels["bn_params"] and not self._bn_param_names:
            raise ValueError("a batch norm per subject or group must stay on the client "
                             "(FedBN)")
        self._domain_params = {}
        subjects = sorted({s for o in self._split_subjects.values() for s in o.tolist()})
        for part, names in parts.items():
            level = self.levels[part]
            if not level:
                continue
            domains = (sorted({self.head_domain_of(s) for s in subjects}) if part == "head"
                       else sorted({self._domain(level, u) for u in self._unit_data}))
            for n in names:
                mod, attr = n.rsplit(".", 1)
                self._owners[n] = (model.get_submodule(mod), attr)
                self._swapped.add(n)
            self._domain_params[part] = {
                d: {n: nn.Parameter(params[n].detach().clone(),
                                    requires_grad=params[n].requires_grad)
                    for n in sorted(names)}
                for d in domains}
        if self.levels["bn_stats"]:
            if not self._bn_buffer_names:
                raise ValueError("statistics per subject or group need a normalisation "
                                 "layer kept on the client (FedBN)")
            initial = self._buffers()
            level = self.levels["bn_stats"]
            self._domain_buffers = {
                d: {k: v.clone() for k, v in initial.items()}
                for d in sorted({self._domain(level, u) for u in self._unit_data})}
        if "head" in self._domain_params:
            self._head_domains = list(self._domain_params["head"])
            # The module holds the first copy (its state dict shows a real head).
            for n, p in self._domain_params["head"][self._head_domains[0]].items():
                owner, attr = self._owners[n]
                owner._parameters[attr] = p
            if self.route_head:
                head_names = sorted(self._domain_params["head"][self._head_domains[0]])
                owner, _ = self._owners[head_names[0]]
                self._head_w = next(n for n in head_names if n.endswith(".weight"))
                self._head_b = next((n for n in head_names if n.endswith(".bias")), None)
                router = self._route_head
                self._route_owner = owner
                owner.register_forward_hook(
                    lambda module, inputs, output: router(module, inputs, output))
        self._warn_idle()
        self._current_unit = None
        first = next(iter(self._unit_data), None)
        if first is not None:
            self.use_unit(first)

    def _warn_idle(self) -> None:
        """Warn about copies that never train but are evaluated: a head copy without
        training trials, a batch-norm unit with fewer than two (`train_steps`)."""
        train = self._split_subjects.get("train", np.array([]))
        idle = []
        if "head" in self._domain_params:
            idle += [f"head {d}" for d in self._head_domains
                     if not any(self.head_domain_of(s) == d for s in train.tolist())]
        if self.per_unit:
            idle += [f"{self.unit_level} {u}" for u, d in self._unit_data.items()
                     if len(d["train"]) < 2]
        if idle:
            logger.warning(f"[Client {self.client_id}] copies that keep their initial "
                           f"values (too few training trials): {', '.join(idle)}. Their "
                           "trials are still evaluated.")

    def use_unit(self, unit) -> None:
        """Load the copies of `unit`: swap in its parameters, copy in its statistics."""
        if unit == self._current_unit:
            return
        for part, by_domain in self._domain_params.items():
            if part == "head" and self.route_head:
                continue                         # routed trial by trial
            for n, p in by_domain[self._domain(self.levels[part], unit)].items():
                owner, attr = self._owners[n]
                owner._parameters[attr] = p
        if self._domain_buffers:
            bufs = dict(self.local_model.named_buffers())
            with torch.no_grad():
                for k, v in self._domain_buffers[
                        self._domain(self.levels["bn_stats"], unit)].items():
                    bufs[k].copy_(v)
        self._current_unit = unit

    def keep_unit(self, unit) -> None:
        """Store the statistics of the model as those of the domain of `unit`."""
        if self._domain_buffers:
            self._domain_buffers[self._domain(self.levels["bn_stats"], unit)] = \
                self._buffers()

    # The names of the per-subject statistics before the scopes.
    use_subject = use_unit
    keep_subject = keep_unit

    @property
    def _subject_data(self) -> Dict[Any, Dict[str, Any]]:
        return self._unit_data

    @property
    def _subject_buffers(self) -> Dict[Any, Dict[str, torch.Tensor]]:
        return self._domain_buffers

    def trainable_parameters(self) -> List[nn.Parameter]:
        """Every Parameter the local training updates, the copies of every domain
        included (in model order, then domain order)."""
        out = [p for n, p in self.local_model.named_parameters() if n not in self._swapped]
        for by_domain in self._domain_params.values():
            for d in by_domain.values():
                out.extend(d.values())
        return out

    def head_parameters(self) -> List[nn.Parameter]:
        """The Parameters of the personal head, the copies of every domain included."""
        if "head" in self._domain_params:
            return [p for d in self._domain_params["head"].values() for p in d.values()]
        return [p for n, p in self.local_model.named_parameters()
                if n in self._local_fc_param_names]

    def _apply_constraints(self, model: nn.Module) -> None:
        """The model constraints (EEGNet max-norm, also on every head copy)."""
        if not hasattr(model, "apply_constraints"):
            return
        heads = self._domain_params.get("head") if model is self.local_model else None
        if not heads:
            model.apply_constraints()
            return
        current = self._current_unit
        for params in list(heads.values()) + [heads[self._head_domains[0]]]:
            for n, p in params.items():
                owner, attr = self._owners[n]
                owner._parameters[attr] = p
            model.apply_constraints()
        self._current_unit = None
        if current is not None:
            self.use_unit(current)

    def _skip_keys(self) -> Set[str]:
        """State-dict keys that a received global state must not overwrite.

        These are the local normalisation parameters and buffers and, in local-FC mode,
        the head. The server's own copies of local keys are never updated, so loading
        them would reset the client.
        """
        return (self._local_fc_param_names
                | self._bn_param_names | self._bn_buffer_names)

    def _selective_load(self, global_state_dict: Dict[str, torch.Tensor]):
        """Load the global state, preserving the local keys."""
        skip = self._skip_keys()
        if not skip:
            self.local_model.load_state_dict(copy.deepcopy(global_state_dict), strict=True)
            return

        state = self.local_model.state_dict()
        for key, val in global_state_dict.items():
            if key not in skip:
                state[key] = copy.deepcopy(val)
        # strict=False because the aggregated dict may lack keys, e.g. the classifier
        # in local-FC mode.
        self.local_model.load_state_dict(state, strict=False)

    def local_state_dict(self) -> Dict[str, torch.Tensor]:
        """Copy of the keys that stay on the client (personal head, local normalisation).

        Copies kept per domain are saved under '@<level>/<domain>/<key>' (level
        'subject' or 'group': the statistics of each subject keep their former keys
        '@subject/<subject>/<key>'), the personal model of Ditto under '@ditto/<key>'.
        """
        state = self.local_model.state_dict()
        swapped_bufs = set(self._bn_buffer_names) if self._domain_buffers else set()
        out = {k: state[k].detach().clone() for k in self._skip_keys()
               if k in state and k not in self._swapped and k not in swapped_bufs}
        for part, by_domain in self._domain_params.items():
            for d, params in by_domain.items():
                out.update({f"@{self.levels[part]}/{d}/{n}": p.detach().clone()
                            for n, p in params.items()})
        for d, bufs in self._domain_buffers.items():
            out.update({f"@{self.levels['bn_stats']}/{d}/{k}": v.clone()
                        for k, v in bufs.items()})
        if self.personal_model is not None:
            out.update({f"@ditto/{k}": v.detach().clone()
                        for k, v in self.personal_model.state_dict().items()})
        return out

    def load_local_state(self, local_state: Dict[str, torch.Tensor]) -> None:
        """Restore keys saved by `local_state_dict`, leaving the shared keys as they are.

        Copies kept per domain are written in place, so that an optimiser that holds
        them keeps working."""
        plain, ditto, per_domain = {}, {}, []
        for k, v in local_state.items():
            if k.startswith("@ditto/"):
                ditto[k[len("@ditto/"):]] = v
            elif k.startswith("@"):
                level, dom, key = k[1:].split("/", 2)
                per_domain.append((level, dom, key, v))
            else:
                plain[k] = v
        state = self.local_model.state_dict()
        state.update({k: v.clone() for k, v in plain.items()})
        self.local_model.load_state_dict(state, strict=True)
        with torch.no_grad():
            for level, dom, key, v in per_domain:
                done = False
                for part, by_domain in self._domain_params.items():
                    if self.levels[part] != level:
                        continue
                    params = {str(d): d for d in by_domain}
                    if dom in params and key in by_domain[params[dom]]:
                        by_domain[params[dom]][key].copy_(v)
                        done = True
                if not done:
                    names = {str(d): d for d in self._domain_buffers}
                    self._domain_buffers[names[dom]][key] = v.clone()
        if ditto:
            self.personal_model.load_state_dict(ditto, strict=True)
        self._current_unit = None
        if self._unit_data and self.per_unit:
            self.use_unit(next(iter(self._unit_data)))

    def snapshot(self) -> Dict[str, Dict[str, torch.Tensor]]:
        """The whole state of the client: the model (without the copies kept per
        domain) and `local_state_dict`. `restore` puts it back."""
        state = self.local_model.state_dict()
        return {"model": {k: v.detach().clone() for k, v in state.items()
                          if k not in self._swapped},
                "local": self.local_state_dict()}

    def restore(self, snap: Dict[str, Dict[str, torch.Tensor]]) -> None:
        """Put back a `snapshot`."""
        state = self.local_model.state_dict()
        state.update({k: v.clone() for k, v in snap["model"].items()})
        self.local_model.load_state_dict(state, strict=True)
        self.load_local_state(snap["local"])

    # ------------------------------------------------------------------ #
    #  Batches, and the statistics of each subject
    # ------------------------------------------------------------------ #
    def _buffers(self) -> Dict[str, torch.Tensor]:
        """Copies of the running statistics of the local normalisation layers."""
        bufs = dict(self.local_model.named_buffers())
        return {k: bufs[k].detach().clone() for k in sorted(self._bn_buffer_names)}

    def batches(self, split: str, batch_size: Optional[int] = None):
        """(inputs, labels) of `split` ('train', 'val' or 'test'): the DataLoader of the
        split, or with parts kept per unit the batches of each unit in a fixed order,
        its copies loaded first. `batch_size`: evaluation batches of exactly that many
        trials (a last batch of one trial joins the one before), in place of the
        loaders' batches."""
        loaders = {'train': self.train_loader, 'val': self.val_loader,
                   'test': self.test_loader}
        if split not in loaders:
            raise ValueError(f"Unknown split {split!r} (expected train/val/test)")
        if not self.per_unit:                    # (the training loader shuffles)
            ds = loaders[split].dataset
            if batch_size is None:
                if not self.route_head:
                    yield from loaders[split]
                    return
                batches, subjects = (make_loader(ds, int(self.config.batch_size),
                                                 shuffle=False),
                                     self._split_subjects.get(split))
            else:
                order = self._eval_permutation(len(ds), 0)
                batches = _fixed_batches(ds, batch_size, order)
                subjects = (self._split_subjects[split][order] if self.route_head
                            else None)
            yield from (self._routed(batches, subjects) if self.route_head else batches)
            return
        bs = int(self.config.batch_size)
        offset = 0
        for unit, data in self._unit_data.items():
            self.use_unit(unit)
            subjects = data[f"{split}_subjects"]
            if batch_size is None:
                batches = make_loader(data[split], bs, shuffle=False)
            else:
                order = self._eval_permutation(len(data[split]), offset)
                batches = _fixed_batches(data[split], batch_size, order)
                subjects = subjects[order]
            offset += len(data[split])
            if self.route_head:
                yield from self._routed(batches, subjects)
            else:
                yield from batches

    def _eval_permutation(self, n: int, offset: int) -> np.ndarray:
        """Order of the evaluation batches with batch statistics: a fixed shuffle, so
        that no batch holds one class when a dataset stores its trials class by class
        (as Cho2017), as the code of FedBS shuffles its test batches. The positions,
        shifted by `offset`, are kept to put the predictions back in order."""
        order = np.random.RandomState(0).permutation(n)
        self._eval_order.append(order + offset)
        return order

    def _routed(self, batches, subjects):
        """The batches of an unshuffled split, `_route` set to the head copy of each of
        their trials before each one is yielded (`subjects`: the subject of each trial
        of the split, in order)."""
        start = 0
        try:
            for x, y in batches:
                self._route = self._ids(subjects[start:start + len(y)])
                start += len(y)
                yield x, y
        finally:
            self._route = None

    def train_steps(self):
        """The steps of one training epoch, each a list of (unit, inputs, labels).

        Without parts kept per unit, one part per step: a batch of the shuffled
        training DataLoader (unit None). With them (module docstring), each unit's
        trials (a unit is a subject, or a group of subjects) are shuffled and cut into
        runs of b trials, a last run shorter than min(SUB_MIN, b) joining the one
        before, with b = max(min(SUB_MIN, B), round(B / s)) for s units. The epoch is a
        series of passes: each pass takes one run of every unit with runs left, in
        random order, and splits them into round(len / D) balanced steps (at least
        one), D = max(1, round(B / b)) units each on average. A step thus holds about B trials of distinct
        units, and each trial is seen once per epoch. With a batch norm, a unit with
        fewer than two training trials is left out (batch statistics need two).
        """
        if not self.per_unit:
            if not self.route_head:
                for x, y in self.train_loader:
                    yield [(None, x, y)]
                return
            # Mixed batches, each trial routed to its head copy: the trials of the
            # shuffled loader carry their position.
            ds = self.train_loader.dataset
            loader = make_loader(_Indexed(ds), int(self.config.batch_size), shuffle=True,
                                 avoid_single_batch=self.config.has_batch_norm())
            subjects = self._split_subjects["train"]
            for x, y, i in loader:
                yield [(None, x, y, self._ids(subjects[i.numpy()]))]
            return
        from torch.utils.data import default_collate
        smallest = 2 if self.config.has_batch_norm() else 1
        subs = [s for s, d in self._unit_data.items() if len(d['train']) >= smallest]
        B = int(self.config.batch_size)
        b = max(min(SUB_MIN, B), round(B / max(1, len(subs))))
        D = max(1, round(B / b))
        runs = {}
        for s in subs:
            order = torch.randperm(len(self._unit_data[s]['train'])).tolist()
            cut = [order[i:i + b] for i in range(0, len(order), b)]
            if len(cut) > 1 and len(cut[-1]) < min(SUB_MIN, b):
                tail = cut.pop()
                cut[-1] = cut[-1] + tail
            runs[s] = cut
        while True:
            left = [s for s in subs if runs[s]]
            if not left:
                return
            left = [left[i] for i in torch.randperm(len(left)).tolist()]
            n_steps = max(1, round(len(left) / D))
            for group in (left[i::n_steps] for i in range(n_steps)):
                step = []
                for s in group:
                    ds = self._unit_data[s]['train']
                    run = runs[s].pop(0)
                    x, y = default_collate([ds[j] for j in run])
                    if self.route_head:
                        of = self._unit_data[s]["train_subjects"][run]
                        step.append((s, x, y, self._ids(of)))
                    else:
                        step.append((s, x, y))
                yield step

    def recalibrate_subjects(self, device) -> None:
        """Exact running statistics of each statistics domain (a subject, or a group)
        on its own training trials (rfl/models/bn_recalibration.py)."""
        from torch.utils.data import ConcatDataset, DataLoader

        from rfl.models.bn_recalibration import recalibrate
        level = self.levels["bn_stats"]
        for dom in list(self._domain_buffers):
            units = [u for u in self._units_of_domain(level, dom)
                     if len(self._unit_data[u]['train']) >= 2]    # trained (train_steps)
            if not units:
                continue
            self.use_unit(units[0])
            data = ConcatDataset([self._unit_data[u]['train'] for u in units])
            recalibrate(self.local_model, DataLoader(data, batch_size=256), device)
            self.keep_unit(units[0])
        self._current_unit = None

    def norm_states(self) -> List[Tuple[Dict[str, torch.Tensor], float]]:
        """(state dict, share) of each normalisation domain of the client: the model,
        or one per unit with its copies and its share of the training trials."""
        if not self.per_unit:
            return [(self.local_model.state_dict(), 1.0)]
        out = []
        for unit, data in self._unit_data.items():
            if len(data['train']) < 2:             # never trained (train_steps)
                continue
            self.use_unit(unit)
            out.append(({k: v.clone() for k, v in self.local_model.state_dict().items()},
                        len(data['train']) / max(1, self.n_samples)))
        return out

    def upload_state(self) -> Dict[str, torch.Tensor]:
        """Copy of the local state dict that is sent to the server.

        The personal head is removed in local-FC mode. Local normalisation keys are
        sent but left out by every aggregation rule (rfl/federated/aggregation.py).
        """
        state_dict = copy.deepcopy(self.local_model.state_dict())
        if self._local_fc_param_names:
            state_dict = {k: v for k, v in state_dict.items()
                          if k not in self._local_fc_param_names}
        return state_dict

    def receive_global_model(self, global_state_dict: Dict[str, torch.Tensor]):
        """Load the global weights, keeping the local keys (see `_skip_keys`)."""
        if self.local_model is None:
            raise RuntimeError("Local model not set. Call set_model() first.")
        self._selective_load(global_state_dict)

    # ------------------------------------------------------------------ #
    #  Local training
    # ------------------------------------------------------------------ #
    def train_local(self, n_epochs: int, criterion: nn.Module, learning_rate: float,
                    is_spdnet: bool = False, apply_constraints: bool = True,
                    verbose: bool = False) -> Tuple[Dict[str, torch.Tensor], Dict[str, float]]:
        """Train the local model for `n_epochs` with the configured optimiser.

        In federated mode the optimiser is rebuilt on every call (every round starts
        from the global model). In local-only mode it is kept, so its state carries over
        as in plain training. The learning rate of the round applies in both cases.
        After each step the model's `apply_constraints()` (EEGNet max-norm, if
        `apply_constraints`) and `project_stiefel()` (SPDNet polar re-projection) are
        called when they exist.

        Frozen parameters (see `set_model`) are not trained. If nothing is trainable,
        the round runs forward passes only, in eval mode, so that BatchNorm statistics
        do not move either.

        Args:
            n_epochs: number of local epochs.
            criterion: loss function.
            learning_rate: learning rate of this round.
            is_spdnet: not used by this class. The server passes it to every client class.
            apply_constraints: apply EEGNet's max-norm constraints after each step.
            verbose: show a progress bar.

        Returns:
            (state_dict, metrics). The state dict to upload has the local head removed
            in local-FC mode. metrics holds
            train_loss, train_acc (averages over all local steps) and n_samples.

        Raises:
            RuntimeError: if `set_model` or `prepare_data_from_splits` was not called.
        """
        if self.local_model is None:
            raise RuntimeError("Local model not set. Call set_model() first.")
        if self.train_loader is None:
            raise RuntimeError("Data not prepared. Call prepare_data_from_splits() first.")

        model = self.local_model
        config = self.config

        # Ditto: the personal model trains first, towards the received global model.
        if self.personal_model is not None:
            self._train_personal(criterion, learning_rate)

        params = self.trainable_parameters()
        # If nothing is trainable, backward() would fail and train() would still update
        # BatchNorm statistics, so the round runs in eval mode, forward only.
        trainable = any(p.requires_grad for p in params)
        model.train() if trainable else model.eval()

        from rfl.training.optim import make_optimizer
        if (bool(getattr(config, "fl_local_only", False))
                or bool(getattr(config, "fl_pooled", False))):
            # Local-only training is plain training on the client's data, and so is the
            # single client of a pooled run: the optimiser state (Adam moments, SGD
            # momentum) carries over from round to round, as in the centralised loop.
            # Only the learning rate follows the schedule.
            if self._optimizer is None:
                self._optimizer = make_optimizer(params, config, learning_rate)
            optimizer = self._optimizer
            for group in optimizer.param_groups:
                group["lr"] = learning_rate
        else:
            # Federated rounds: each round starts from the received global model with a
            # new optimiser, as in FedAvg.
            optimizer = make_optimizer(params, config, learning_rate)

        # FedRep: head epochs with the trunk frozen, then trunk epochs with the head
        # frozen, with the one optimiser of the round (Collins et al., 2021, code of
        # the paper). Otherwise one phase where everything trains.
        head_epochs = int(getattr(config, "fl_fedrep_head_epochs", 0) or 0)
        if head_epochs and trainable:
            head_ids = {id(p) for p in self.head_parameters()}
            phases = [(head_epochs, lambda p: id(p) in head_ids),
                      (n_epochs, lambda p: id(p) not in head_ids)]
        else:
            phases = [(n_epochs, None)]
        rho = float(getattr(config, "fl_sam_rho", 0.0) or 0.0)

        total_loss = 0.0
        total_correct = 0
        total_samples = 0

        flags = [(p, p.requires_grad) for p in params]
        try:
            for phase_epochs, selected in phases:
                if selected is not None:
                    for p, flag in flags:
                        p.requires_grad_(flag and selected(p))
                for epoch in range(phase_epochs):
                    steps = (self.train_steps() if trainable else
                             ([(None, x, y, self._route)] for x, y in self.batches('train')))
                    if verbose:
                        steps = tqdm(steps, leave=False, disable=None,   # off in job logs
                                     desc=f"Client {self.client_id} epoch "
                                          f"{epoch + 1}/{phase_epochs}")

                    for parts in steps:
                        optimizer.zero_grad(set_to_none=True)
                        loss_sum, correct, n = self._step_loss(parts, criterion, trainable)
                        total_correct += correct
                        total_samples += n
                        total_loss += loss_sum
                        if trainable:
                            if rho > 0:
                                self._sam_second_pass(parts, criterion, params, rho)
                            optimizer.step()

                        if apply_constraints:
                            self._apply_constraints(model)
                        if hasattr(model, 'project_stiefel'):
                            model.project_stiefel()
        finally:
            for p, flag in flags:
                p.requires_grad_(flag)

        metrics = {
            'train_loss': total_loss / total_samples if total_samples else 0.0,
            'train_acc': total_correct / total_samples if total_samples else 0.0,
            'n_samples': self.n_samples,
        }

        return self.upload_state(), metrics

    def _step_loss(self, parts, criterion: nn.Module, trainable: bool,
                   model: Optional[nn.Module] = None, keep: bool = True,
                   extra=None) -> Tuple[float, int, int]:
        """Forward (and backward when `trainable`) of one step, part by part: the
        gradient of the mean loss of the whole step. `extra(model)` adds a term to the
        loss of the step (Ditto). Returns (sum of the losses, correct, trials)."""
        model = self.local_model if model is None else model
        try:
            return self._step_parts(parts, criterion, trainable, model, keep, extra)
        finally:
            self._route = None

    def _step_parts(self, parts, criterion, trainable, model, keep, extra):
        n_step = sum(int(part[2].size(0)) for part in parts)
        loss_sum, correct = 0.0, 0
        for part in parts:
            unit, inputs, labels = part[:3]
            if unit is not None:
                self.use_unit(unit)
            # A part (unit, x, y, ids): each trial through the head copy ids[i].
            self._route = part[3] if len(part) > 3 else None
            inputs = inputs.to(self.device, non_blocking=True)
            labels = labels.to(self.device, non_blocking=True)
            if trainable:
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                # The gradient of the mean loss of the whole step.
                (loss if len(parts) == 1
                 else loss * (labels.size(0) / n_step)).backward()
            else:
                # Forward only, so that training metrics are still reported.
                with torch.no_grad():
                    outputs = model(inputs)
                    loss = criterion(outputs, labels)
            if unit is not None and keep:
                self.keep_unit(unit)
            correct += int(outputs.argmax(1).eq(labels).sum())
            loss_sum += float(loss.detach()) * labels.size(0)
        self._route = None
        if trainable and extra is not None:
            extra(model).backward()
        return loss_sum, correct, n_step

    def _sam_second_pass(self, parts, criterion: nn.Module, params, rho: float,
                         model: Optional[nn.Module] = None) -> None:
        """SAM (Foret et al., 2021, as in the code of FedBS): move every parameter
        with a gradient by rho g / ||g|| (g the gradient of the step, over all of
        them), recompute the gradient of the step there, and move back. The optimiser
        then steps from the original point with that gradient. The second forward
        leaves the running statistics as the first one left them."""
        model = self.local_model if model is None else model
        with_grad = [p for p in params if p.grad is not None]
        if not with_grad:
            return
        with torch.no_grad():
            norm = torch.norm(torch.stack([torch.norm(p.grad, p=2) for p in with_grad]),
                              p=2) + 1e-16
            eps = [p.grad * (rho / norm) for p in with_grad]
            for p, e in zip(with_grad, eps):
                p.add_(e)
            saved = {k: b.detach().clone() for k, b in model.named_buffers()}
            steps = _step_counters(model)
        for p in params:
            p.grad = None
        self._step_loss(parts, criterion, True, model=model, keep=False)
        with torch.no_grad():
            for p, e in zip(with_grad, eps):
                p.sub_(e)
            for k, b in model.named_buffers():
                b.copy_(saved[k])
        _restore_counters(steps)
        self._current_unit = None

    # ------------------------------------------------------------------ #
    #  Ditto
    # ------------------------------------------------------------------ #
    def _train_personal(self, criterion: nn.Module, learning_rate: float) -> None:
        """One round of the personal model of Ditto (Li et al., 2021, Algorithm 1):
        fl_ditto_epochs epochs (None: fl_local_epochs) on the client's loss plus
        lambda / 2 ||v - w||^2, w the received global model, over the keys the server
        aggregates. The optimiser keeps its state from round to round. SPDNet: the
        polar projection after each step, as for the global model."""
        from rfl.training.optim import make_optimizer
        v = self.personal_model
        lam = float(self.config.fl_ditto_lambda)
        skip = self._skip_keys()
        # The weights themselves (W of a parametrized BiMap, not its chart coordinates:
        # the received model and the personal one use different charts).
        w = {n: t.detach().clone()
             for n, (t, raw) in _effective_tensors(self.local_model).items()
             if not any(r in skip for r in raw)}

        def prox(model):
            eff = _effective_tensors(model)
            return 0.5 * lam * sum(((eff[n][0] - g) ** 2).sum() for n, g in w.items())

        params = [p for p in v.parameters() if p.requires_grad]
        if not params:
            return
        if self._personal_optimizer is None:
            self._personal_optimizer = make_optimizer(params, self.config, learning_rate)
        opt = self._personal_optimizer
        for group in opt.param_groups:
            group["lr"] = learning_rate
        v.train()
        epochs = self.config.fl_ditto_epochs or self.config.fl_local_epochs
        for _ in range(int(epochs)):
            for x, y in self.train_loader:
                opt.zero_grad(set_to_none=True)
                self._step_loss([(None, x, y)], criterion, True, model=v, extra=prox)
                opt.step()
                self._apply_constraints(v)
                if hasattr(v, "project_stiefel"):
                    v.project_stiefel()

    def evaluate_personal_model(self, criterion: nn.Module,
                                splits: Sequence[str] = ("val", "test")
                                ) -> Dict[str, Dict[str, Any]]:
        """Evaluate the personal model of Ditto (arguments of `evaluate_local_model`)."""
        main, self.local_model = self.local_model, self.personal_model
        try:
            return self.evaluate_local_model(criterion, splits)
        finally:
            self.local_model = main

    # ------------------------------------------------------------------ #
    #  Evaluation of the aggregated model
    # ------------------------------------------------------------------ #
    def evaluate_global_model(self, global_state_dict: Dict[str, torch.Tensor],
                              criterion: nn.Module,
                              splits: Sequence[str] = ("val", "test"),
                              ) -> Dict[str, Dict[str, Any]]:
        """Evaluate the global model, combined with this client's local keys.

        The global state is loaded into the local model once (keeping `_skip_keys`),
        so the evaluated model is the one this client would deploy. Side effect: the
        local model keeps the loaded weights.

        Args:
            global_state_dict: the aggregated state dict.
            criterion: loss function.
            splits: any of 'train', 'val', 'test'.

        Returns:
            {split: {loss, acc, f1_macro, n_samples, predictions, labels}}, where loss
            is the mean over the split. The server pools these by n_samples.

        Raises:
            RuntimeError: if `set_model` was not called.
            ValueError: for an unknown split name.
        """
        if self.local_model is None:
            raise RuntimeError("Local model not set. Call set_model() first.")
        self._selective_load(global_state_dict)
        return self.evaluate_local_model(criterion, splits)

    def evaluate_local_model(self, criterion: nn.Module,
                             splits: Sequence[str] = ("val", "test"),
                             ) -> Dict[str, Dict[str, Any]]:
        """Evaluate the local model as it is, without loading any global state.

        Used after the head re-fit (rfl/federated/personalization.py) and in local-only
        mode. Arguments and return value as in `evaluate_global_model`.
        """
        if self.local_model is None:
            raise RuntimeError("Local model not set. Call set_model() first.")
        self.local_model.eval()
        batch_stats = getattr(self.config, "fl_bn_eval_stats", "running") == "batch"
        bs = int(self.config.fl_bn_eval_batch_size) if batch_stats else None
        with (self._batch_statistics() if batch_stats else contextlib.nullcontext()):
            return self._evaluate(criterion, splits, bs)

    @contextlib.contextmanager
    def _batch_statistics(self):
        """The batch norms of the local model normalise each batch with its own
        statistics (FedBS), and the running statistics are left as they were."""
        from torch.nn.modules.batchnorm import _BatchNorm

        from rfl.models.bn_recalibration import _is_spd_bn
        model = self.local_model
        layers = [m for m in model.modules() if isinstance(m, _BatchNorm) or _is_spd_bn(m)]
        modes = [(m, m.training) for m in layers]
        saved = {k: b.detach().clone() for k, b in model.named_buffers()}
        steps = _step_counters(model)
        for m in layers:
            m.train()
        try:
            yield
        finally:
            for m, mode in modes:
                m.train(mode)
            _restore_counters(steps)
            with torch.no_grad():
                for k, b in model.named_buffers():
                    b.copy_(saved[k])
            self._current_unit = None

    def _evaluate(self, criterion: nn.Module, splits: Sequence[str],
                  batch_size: Optional[int]) -> Dict[str, Dict[str, Any]]:
        out: Dict[str, Dict[str, Any]] = {}

        for split in splits:
            total_loss = 0.0
            correct = 0
            total = 0
            preds: List[int] = []
            labels_all: List[int] = []
            self._eval_order = []

            with torch.no_grad():
                for inputs, labels in self.batches(split, batch_size):
                    inputs = inputs.to(self.device, non_blocking=True)
                    labels = labels.to(self.device, non_blocking=True)

                    outputs = self.local_model(inputs)
                    loss = criterion(outputs, labels)
                    predicted = outputs.argmax(1)

                    bs = labels.size(0)
                    correct += int(predicted.eq(labels).sum())
                    total += bs
                    total_loss += float(loss.detach()) * bs
                    preds.extend(predicted.cpu().numpy().tolist())
                    labels_all.extend(labels.cpu().numpy().tolist())
            if batch_size is not None and self._eval_order:
                # Shuffled batches (_eval_permutation): back to the order of the split.
                order = np.concatenate(self._eval_order)
                p_arr, l_arr = np.empty(total, dtype=int), np.empty(total, dtype=int)
                p_arr[order], l_arr[order] = preds, labels_all
                preds, labels_all = p_arr.tolist(), l_arr.tolist()

            out[split] = {
                'loss': total_loss / total if total else 0.0,
                'acc': correct / total if total else 0.0,
                'f1_macro': macro_f1(labels_all, preds) if total else 0.0,
                'n_samples': total,
                'predictions': preds,
                'labels': labels_all,
            }
        return out


def _fixed_batches(dataset, batch_size: int, order=None):
    """Batches of `batch_size` items of `dataset`, taken in `order` (default: in order),
    the last one joining the one before when it would hold a single item (no batch
    statistics on one trial)."""
    from torch.utils.data import default_collate
    n = len(dataset)
    order = np.arange(n) if order is None else np.asarray(order)
    starts = list(range(0, n, int(batch_size)))
    if len(starts) > 1 and n - starts[-1] == 1:
        starts.pop()
    for i, st in enumerate(starts):
        end = starts[i + 1] if i + 1 < len(starts) else n
        yield default_collate([dataset[int(j)] for j in order[st:end]])


def _step_counters(model: nn.Module) -> List[Tuple[nn.Module, int]]:
    """The step counters of the SPD batch norms (an attribute, not a buffer: it drives
    the momentum schedules), to put back after forwards that are not training steps."""
    return [(m, m.training_step) for m in model.modules()
            if isinstance(getattr(m, "training_step", None), int)]


def _restore_counters(steps: List[Tuple[nn.Module, int]]) -> None:
    for m, n in steps:
        m.training_step = n


def _effective_tensors(model: nn.Module) -> Dict[str, Tuple[torch.Tensor, List[str]]]:
    """name -> (tensor, names of its raw parameters) for every weight of `model`: a
    plain parameter, or the value of a parametrized one (W of a BiMap under the
    orthogonal parametrization), named as in the model's state dict."""
    from torch.nn.utils import parametrize
    out = {}
    for mname, mod in model.named_modules():
        if "parametrizations" in mname.split("."):
            continue                       # inside a parametrization
        pre = f"{mname}." if mname else ""
        if parametrize.is_parametrized(mod):
            for attr, plist in mod.parametrizations.items():
                raw = [f"{pre}parametrizations.{attr}.{n}"
                       for n, _ in plist.named_parameters()]
                out[pre + attr] = (getattr(mod, attr), raw)
        for n, p in mod._parameters.items():
            if p is not None:
                out[pre + n] = (p, [pre + n])
    return out


class _Indexed(torch.utils.data.Dataset):
    """`dataset` whose items also carry their position: (x, y, i)."""

    def __init__(self, dataset):
        self.dataset = dataset

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, i):
        x, y = self.dataset[i]
        return x, y, i
