"""Scopes of the personal parts of a model: shared, per client, per subject.

A client holds one or several subjects. Its classifier head and its batch norm can be

    shared    aggregated by the server like the trunk
    client    kept on the client (FedPer head, FedBN)
    subject   kept on the client, one copy per subject of the client

With `fl_pooled` the run is centralised: every source subject goes to one client, and
the groups of `fl_subjects_per_client` consecutive subjects (the clients of the
federated counterpart) become "groups" inside it. Scope 'client' then means one copy
per group: the centralised model is capacity-matched to the federated one.

`personal_levels` turns the configuration into the level of each personal part below
the client: None (the part is one per client, or shared), 'group' or 'subject'.

    part         head scope / bn scope   federated      pooled
    head         shared                  None           None
                 client                  None (FedPer)  'group'
                 subject                 'subject'      'subject'
    bn_params    shared, client          None           None, 'group'
                 subject                 'subject'      'subject'
    bn_stats     as bn_params, and 'subject' with fl_bn_per_subject (statistics only,
                 domain-specific batch norm of Kobler et al., NeurIPS 2022)

A batch norm below the client needs batches of one domain: the client then trains on
steps of sub-batches, one per unit (the finest level of its batch-norm parts), and
swaps in the copies of the unit before each sub-batch, as the domain-specific batch norm
of Kobler et al. A head needs no such batches: when it is finer than the unit (or the
batch norm is not below the client), each trial of a mixed batch goes through the head
of its own subject or group (rfl/federated/client.py). The batches are then those of a
model without personal head, so that a head per subject changes nothing else.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

LEVELS = ("group", "subject")
PARTS = ("head", "bn_params", "bn_stats")
SCOPES = ("shared", "client", "subject")


def head_scope(config: Any) -> str:
    """'shared', 'client' or 'subject': the head scope of `config`."""
    s = getattr(config, "fl_head_scope", None)
    if s:
        return str(s)
    return "client" if getattr(config, "fl_local_fc", False) else "shared"


def bn_scope(config: Any) -> str:
    """'shared', 'client' or 'subject': the batch-norm scope of `config`."""
    s = getattr(config, "fl_bn_scope", None)
    if s:
        return str(s)
    if getattr(config, "fl_pooled", False):
        return "shared"                   # the centralised model: one batch norm
    return "client" if getattr(config, "fl_fedbn", True) else "shared"


def personal_levels(config: Any) -> Dict[str, Optional[str]]:
    """Level of each personal part below the client (module docstring)."""
    pooled = bool(getattr(config, "fl_pooled", False))
    below = {"shared": None, "client": "group" if pooled else None, "subject": "subject"}
    head = below[head_scope(config)]
    has_bn = bool(config.has_batch_norm()) if hasattr(config, "has_batch_norm") else False
    bn = below[bn_scope(config)] if has_bn else None
    stats = bn
    if getattr(config, "fl_bn_per_subject", False) and has_bn:
        stats = "subject"
    return {"head": head, "bn_params": bn, "bn_stats": stats}


RANK = {None: 0, "group": 1, "subject": 2}


def unit_level(levels: Dict[str, Optional[str]]) -> Optional[str]:
    """The unit of the sub-batches: the finest level of the batch-norm parts (the head
    is routed trial by trial and needs none)."""
    used = {v for k, v in levels.items() if v and k != "head"}
    return "subject" if "subject" in used else ("group" if "group" in used else None)


def routes_head(levels: Dict[str, Optional[str]]) -> bool:
    """The head is finer than the unit: each trial goes through its own head copy."""
    return RANK[levels.get("head")] > RANK[unit_level(levels)]
