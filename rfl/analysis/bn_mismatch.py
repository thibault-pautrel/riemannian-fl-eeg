"""Distance of each subject to the population, and the loss of a shared batch norm.

A shared batch norm is evaluated with a combined running mean G, while each subject
trains on batches normalised by its own mean G_i. The loss of subject i should grow
with the distance between G_i and G. The federated runs keep no model, so the trunk
of the centralised SPDNet of the same seed (model.pt, trained on batches that mix all
subjects) stands in for it:

    d_bn     d(G, G_i) at the batch norm of the first block: G the running mean of the
             centralised model, G_i the mean of the subject's inputs to that layer
             (model in evaluation mode, rfl/models/bn_recalibration.py)
    d_input  the same distance between the mean input covariance of the subject and
             that of all subjects (trace-normalised as in SPDNet), without the trunk

d is the affine-invariant distance ||log(G^{-1/2} G_i G^{-1/2})||_F, and every mean is
the mean of the batch norm (GAH by default). Only forward passes: nothing is trained.

The loss of subject i is acc_fedbn - acc_shared, read in the fl_results.json of the two
federated arms (one subject per client). The script prints, per seed, the Spearman
correlation of each distance with this loss, and writes one CSV row per subject and
seed. --pdf writes the scatter plot to a file (no display needed).

    R=$RFL_RESULTS/mi_BNCI2014_001_bn/final
    python -m rfl.analysis.bn_mismatch \\
        --shared  $R/fed_spdnet_projavg_shared_bnshared \\
        --fedbn   $R/fed_spdnet_projavg_shared_bn \\
        --central $R/central_spdnet_bn \\
        --out bn_mismatch_BNCI2014_001.csv --pdf bn_mismatch_BNCI2014_001.pdf
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from scipy.stats import spearmanr

from rfl.experiments.run_federated_experiment import _build_global_model, _global_n_classes
from rfl.federated.fl_config import FLConfig
from rfl.models.bn_recalibration import layer_statistics, spd_batchnorm_layers
from rfl.models.spd_batchnorm import weighted_spd_mean


def runs_by_seed(root: str, result: str) -> Dict[int, Path]:
    """Run folders under `root` that hold `result`, keyed by seed."""
    out = {}
    for f in sorted(Path(root).rglob(result)):
        seed = int(json.loads((f.parent / "config.json").read_text())["seed"])
        if seed in out:
            raise ValueError(f"two runs with seed {seed} under {root}: pass one arm folder")
        out[seed] = f.parent
    return out


def client_accuracies(run: Path) -> List[float]:
    """Test accuracy of each client for the reported model, in client order."""
    res = json.loads((run / "fl_results.json").read_text())
    return [float(a) for a in res["final_metrics"]["per_client_test_acc"]]


def distance(G: torch.Tensor, Gi: torch.Tensor) -> float:
    """Affine-invariant distance between two SPD matrices, in float64."""
    lam, U = torch.linalg.eigh(G.double())
    G_isqrt = U @ torch.diag(lam.rsqrt()) @ U.T
    return float(torch.linalg.vector_norm(
        torch.linalg.eigvalsh(G_isqrt @ Gi.double() @ G_isqrt).log()))


def build_clients(config: FLConfig, device):
    """The clients of a federated run, rebuilt from its configuration (same split)."""
    from rfl.federated.server import create_fl_clients_and_targets
    clients, _, _ = create_fl_clients_and_targets(
        dataset_name=config.dataset, all_subjects=config.subjects,
        subjects_per_client=config.fl_subjects_per_client, config=config, device=device,
        verbose=False)
    return clients


def inputs(loader, trace_normalize: bool) -> torch.Tensor:
    """Every training input of a client, stacked, scaled as SPDNet scales them."""
    X = torch.cat([x for x, _ in loader]).double()
    if trace_normalize:
        X = X / X.diagonal(dim1=-2, dim2=-1).sum(-1)[:, None, None]
    return X


@torch.no_grad()
def subject_distances(shared_run: Path, central_run: Path, device) -> List[dict]:
    """d_bn and d_input of each client of `shared_run` (module docstring)."""
    clients = build_clients(FLConfig.load(str(shared_run)), device)
    config = FLConfig.load(str(central_run))
    model = _build_global_model(config, clients[0].info,
                                _global_n_classes(clients, verbose=False), device,
                                verbose=False)
    weights = next(f for f in ("model.pt", "model_recalibrated.pt")
                   if (central_run / f).exists())
    model.load_state_dict(torch.load(central_run / weights, map_location=device))
    model.eval()
    bn = next(m for n, m in spd_batchnorm_layers(model) if n != "batch_norm_in")
    G = bn.running_mean.detach().cpu()

    X = [inputs(c.train_loader, model.trace_normalize) for c in clients]
    G_in = [weighted_spd_mean(x, [1.0] * len(x), bn.mean_type) for x in X]
    G_all = weighted_spd_mean(torch.cat(X), [1.0] * sum(map(len, X)), bn.mean_type)
    rows = []
    for k, c in enumerate(clients):
        Gi = layer_statistics(model, bn, c.train_loader, device)["running_mean"].cpu()
        rows.append(dict(client=k, subjects=" ".join(map(str, c.subjects)),
                         d_bn=distance(G, Gi), d_input=distance(G_all, G_in[k])))
    return rows


def plot(rows: List[dict], path: str) -> None:
    """Loss of the shared batch norm against d_bn, one colour per seed."""
    import matplotlib
    matplotlib.use("Agg")                  # writes files, needs no display
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(4.5, 3.2))
    for seed in sorted({r["seed"] for r in rows}):
        pts = [(r["d_bn"], r["loss"]) for r in rows if r["seed"] == seed]
        ax.scatter(*zip(*pts), s=12, alpha=0.7)
    ax.set_xlabel(r"$d(G, G_i)$ at the batch norm")
    ax.set_ylabel("FedBN minus shared BN (acc.)")
    fig.tight_layout()
    fig.savefig(path)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--shared", required=True, help="arm folder, shared batch norm")
    p.add_argument("--fedbn", required=True, help="arm folder, FedBN")
    p.add_argument("--central", required=True, help="arm folder, centralised SPDNet")
    p.add_argument("--out", required=True, help="CSV file")
    p.add_argument("--pdf", help="scatter plot (PDF)")
    args = p.parse_args(argv)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    shared = runs_by_seed(args.shared, "fl_results.json")
    fedbn = runs_by_seed(args.fedbn, "fl_results.json")
    central = runs_by_seed(args.central, "centralized_results.json")
    rows = []
    for seed in sorted(set(shared) & set(fedbn) & set(central)):
        acc, acc_fedbn = client_accuracies(shared[seed]), client_accuracies(fedbn[seed])
        for r in subject_distances(shared[seed], central[seed], device):
            k = r["client"]
            rows.append(dict(seed=seed, **r, acc_shared=acc[k], acc_fedbn=acc_fedbn[k],
                             loss=acc_fedbn[k] - acc[k]))

    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    rho = {d: [] for d in ("d_bn", "d_input")}
    for seed in sorted({r["seed"] for r in rows}):
        sel = [r for r in rows if r["seed"] == seed]
        for d in rho:
            rho[d].append(spearmanr([r[d] for r in sel], [r["loss"] for r in sel])[0])
        print(f"seed {seed}: Spearman with the loss  d_bn {rho['d_bn'][-1]:+.2f}  "
              f"d_input {rho['d_input'][-1]:+.2f}  ({len(sel)} subjects)")
    print(f"mean over {len(rho['d_bn'])} seeds:   d_bn {np.mean(rho['d_bn']):+.2f}  "
          f"d_input {np.mean(rho['d_input']):+.2f}")
    if args.pdf:
        plot(rows, args.pdf)


if __name__ == "__main__":
    main()