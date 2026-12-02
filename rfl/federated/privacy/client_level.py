"""Client-level differential privacy: clipped and noised client updates.

Local training is plain (rfl/federated/client.py). In round t, with global state x_t and
k participants drawn by the server, each participant forms its update in the vector
space of the aggregation rule at x_t, clips its norm over all uploaded keys to C, adds
Gaussian noise and sends it. The server averages and maps back:

    u_i     = clip_C(lift_{x_t}(x_i)) + xi_i
    x_{t+1} = back_{x_t}((1/k) sum_i u_i)

    rule        lift(W_t, W_i)          back(W_t, V)     noise on the key
    projavg     W_i - W_t               uf(W_t + V)      ambient
    rlavg       P_{W_t}(W_i - W_t)      uf(W_t + V)      projected on T_{W_t}St
    retavg      R_{W_t}^{-1}(W_i)       R_{W_t}(V)       projected on T_{W_t}St
    pseavg      E_{W_t}^{-1}(W_i)       E_{W_t}(V)       projected on T_{W_t}St
    other keys  theta_i - theta_t       theta_t + V      ambient

The maps are those of rfl/federated/aggregation.py (AggregationRule.lift, .back): without
clipping and noise each line is the rule itself with uniform weights. When an update
is not defined (the inverse map of retavg or pseavg, a failed decomposition), not
finite, or when the client's local training failed (FLServer.run_round), its client
sends the zero vector, still within the ball of radius C: the run must not stop on a
condition that depends on the data of one client. For the same reason each client's
local training draws from a random stream of its own, seeded by (seed, round, client)
(FLServer._client_rng): one client's data never shifts the randomness of another. The lifts are
computed in float64 at W_t re-projected on the manifold, so that a tangent update is
tangent to machine precision. The keys that never
leave the client (FedBN layers, a FedPer head) are neither clipped nor noised, and need
not be: they are not released.

Noise. xi_i has std s per coordinate, projected on the tangent space for a tangent rule
(Lemma 1 of DP-RFedProj: the projection of an isotropic ambient Gaussian is the tangent
Gaussian). The simulation draws the sum of the k noises at once, a Gaussian of std
s sqrt(k): the server's mean has the same law. Two placements
(`FLConfig.dp_secure_aggregation`):

    False   s = sigma C            every upload is private against the server
    True    s = sigma C / sqrt(k)  secure aggregation: the server sees the sum only,
                                   whose noise has std sigma C

Guarantee. Adjacency: the dataset of one client replaced by any other (substitution),
the participation schedule public. In a round where client i takes part, the released
upload (or sum) is a Gaussian mechanism of sensitivity 2C (two clipped updates differ by
at most 2C) and noise std sigma C, so it is mu_r-GDP with mu_r = 2 / sigma. A round
without client i does not depend on its data. Adaptive composition over the N_i rounds
of client i gives sqrt(N_i) mu_r-GDP exactly (Dong et al., 2022, Cor. 2). The schedule
is a function of the run seed, drawn before training and independent of the data, so
N_max = max_i N_i is known in advance (`participation_counts`) and sigma is set for it
(`calibrate_sigma`): the guarantee holds for this schedule. Over every schedule a client
could face, N <= T: the budget records that bound too (eps_any_schedule), the convention
of the record-level accountant. No amplification by client sampling is claimed: the
server draws and sees the participants.

Adaptive clipping (`FLConfig.dp_adaptive_clip`, Andrew et al., NeurIPS 2021), with
secure aggregation only. C follows a target quantile gamma of the update norms. In round
t each participant also releases the bit b_i = 1[||lift_i|| <= C_t] (0 for an undefined
update), noised with std sigma_b / sqrt(k) under secure aggregation. The server forms the
noisy share b~ = (sum_i b_i + noise) / k and sets
C_{t+1} = C_t exp(-eta (b~ - gamma)) within [C_0 / 100, 100 C_0]: C shrinks when more
than a share gamma of the updates fit in the ball. C_t is a post-processing of the noisy
bits. Per round of a client: the update is (2/sigma)-GDP and the bit (sensitivity 1
under substitution) (1/sigma_b)-GDP, so the round is mu_r-GDP with
mu_r^2 = 4/sigma^2 + 1/sigma_b^2. A share rho of mu_r^2 (`dp_clip_budget`) goes to the
bit: sigma = 2 / (sqrt(1 - rho) mu_r), sigma_b = 1 / (sqrt(rho) mu_r). The share b~ has
noise std sigma_b / k (budget: bit_noise_std). C stays near its target when
eta * bit_noise_std is below about 0.15 (simulation, defaults eta 0.1, rho 0.2): with
50 clients above eps = 2, with 100 clients from eps = 1 (T = 300, delta = 1e-5). Below,
C is a random walk and a fixed C is better; setup_client_dp warns.

Simulation, not deployment. The noise comes from a generator seeded by the run seed,
which the result file records: anyone with the file can replay it. A deployment needs a
cryptographic generator on each client. Secure aggregation is idealised: continuous
noise (a real protocol works in a finite group, Kairouz et al. 2021, distributed
discrete Gaussian), no dropout, no collusion (c colluding clients leave a noise of std
sigma C sqrt((k - c) / k)).

What is private. The private transcript is the sequence of global iterates (the shared
keys) and, with adaptive clipping, the noisy shares dp_inside_share and the values of
dp_clip_C. Everything else written by a run is a log for the experimenter and is not
private: the client sizes in fl_info, the per-client and pooled train, validation and
test metrics, the round selected on the validation records (`selection`, the selected
state in global_model_final.pt), reeig_activity, agg_seconds, dp_clip_frac,
dp_update_norm, dp_lift_failed (raw counts and norms), and client_states.pt (the local
keys). None of them may set C or a reported hyperparameter. At client level the
validation and test records of a client belong to the protected unit: FLConfig refuses
the plateau schedule, early stopping and report_rule 'selected' unless validation
subjects (non-clients) drive them. The model given to new subjects combines the local
batch norms of the clients, which are not private: FLConfig refuses targets with a
batch norm. IID clients are refused: the protected unit is a subject's client.
"""

from __future__ import annotations

import logging
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from scipy.optimize import brentq

from rfl.federated.privacy.accountant import gaussian_profile
from rfl.geometry.stiefel import polar_projection, tangent_projection
from rfl.training.divergence import DIVERGENCE_ERRORS

# Failures of a lift: undefined inverse map, or a numerical failure (scipy, numpy).
LIFT_ERRORS = DIVERGENCE_ERRORS + (ValueError, RuntimeError, np.linalg.LinAlgError)

logger = logging.getLogger(__name__)

__all__ = ["draw_participants", "participation_counts", "round_mu", "epsilon_of_mu",
           "calibrate_sigma", "setup_client_dp", "private_aggregate", "update_clip",
           "noise_std"]


# --------------------------------------------------------------------------- #
#  Participation schedule
# --------------------------------------------------------------------------- #
def draw_participants(rng: np.random.Generator, n_clients: int,
                      fraction: float) -> Optional[np.ndarray]:
    """Indices of the participants of one round: ceil(fraction * n) clients without
    replacement, or None (every client, the generator untouched)."""
    n = max(1, math.ceil(n_clients * float(fraction)))
    if n >= n_clients:
        return None
    return rng.choice(n_clients, size=n, replace=False)


def participation_counts(n_clients: int, fraction: float, rounds: int,
                         seed: int) -> np.ndarray:
    """Rounds in which each client takes part, over `rounds` rounds, for the schedule
    of FLServer (generator seeded with seed + 9973, rfl/federated/server.py)."""
    rng = np.random.default_rng(int(seed) + 9_973)
    counts = np.zeros(n_clients, dtype=int)
    for _ in range(int(rounds)):
        idx = draw_participants(rng, n_clients, fraction)
        counts[np.arange(n_clients) if idx is None else idx] += 1
    return counts


# --------------------------------------------------------------------------- #
#  Accounting
# --------------------------------------------------------------------------- #
def round_mu(sigma: float, sigma_bit: Optional[float] = None) -> float:
    """GDP parameter of one round of one client: the update (sensitivity 2C, noise
    sigma C), and with adaptive clipping the bit (sensitivity 1, noise sigma_bit)."""
    if sigma <= 0 or (sigma_bit is not None and sigma_bit <= 0):
        return float("inf")
    return math.sqrt(4.0 / sigma ** 2 + (1.0 / sigma_bit ** 2 if sigma_bit else 0.0))


def epsilon_of_mu(mu: float, delta: float) -> float:
    """The smallest eps with delta_{G_mu}(eps) <= delta (exact for mu-GDP)."""
    if mu <= 0:
        return 0.0
    if gaussian_profile(0.0, mu) <= delta:
        return 0.0
    hi = 1.0
    while gaussian_profile(hi, mu) > delta:
        hi *= 2.0
    return float(brentq(lambda e: gaussian_profile(e, mu) - delta, 0.0, hi, xtol=1e-12))


def calibrate_sigma(target_eps: float, target_delta: float, n_rounds: int,
                    bit_share: float = 0.0) -> Tuple[float, Optional[float], float]:
    """(sigma, sigma_bit, mu): the noise multipliers for which a client of n_rounds
    rounds is mu-GDP with delta_{G_mu}(target_eps) = target_delta. A share `bit_share`
    of mu_r^2 goes to the clipping bit (adaptive clipping), else sigma_bit is None."""
    mu = float(brentq(lambda m: gaussian_profile(target_eps, m) - target_delta,
                      1e-8, 1e3, xtol=1e-12))
    mu_r = mu / math.sqrt(max(1, int(n_rounds)))
    if not bit_share:
        return 2.0 / mu_r, None, mu
    return (2.0 / (math.sqrt(1.0 - bit_share) * mu_r), 1.0 / (math.sqrt(bit_share) * mu_r),
            mu)


def setup_client_dp(config: Any, n_clients: int, verbose: bool = True) -> Dict[str, Any]:
    """Calibrate sigma for the run, write it onto `config` (dp_sigma, the noise
    multiplier) and return the budget saved in fl_results.json."""
    counts = participation_counts(n_clients, config.fl_client_fraction,
                                  config.fl_rounds, config.seed)
    n_max = int(counts.max())
    adaptive = bool(getattr(config, "dp_adaptive_clip", False))
    sigma, sigma_bit, mu = calibrate_sigma(
        float(config.dp_target_eps), float(config.dp_target_delta), n_max,
        float(config.dp_clip_budget) if adaptive else 0.0)
    config.dp_sigma = sigma
    config.dp_sigma_bit = sigma_bit or 0.0
    mu_r = round_mu(sigma, sigma_bit)
    eps = epsilon_of_mu(mu_r * math.sqrt(n_max), float(config.dp_target_delta))
    eps_any = epsilon_of_mu(mu_r * math.sqrt(int(config.fl_rounds)),
                            float(config.dp_target_delta))
    k = max(1, math.ceil(n_clients * float(config.fl_client_fraction)))
    if float(config.dp_target_delta) >= 1.0 / n_clients:
        logger.warning(f"[DP] delta={config.dp_target_delta:g} is not small against "
                       f"1/n_clients = {1 / n_clients:.3g}: a mechanism releasing one "
                       "client at random would meet it")
    bit_noise = sigma_bit / k if sigma_bit else None       # secure aggregation only
    if bit_noise and float(config.dp_clip_lr) * bit_noise > 0.15:
        logger.warning(f"[DP] adaptive clipping: the share of updates inside the ball has "
                       f"noise std {bit_noise:.3g}, so C follows a random walk "
                       f"(dp_clip_lr x std = {float(config.dp_clip_lr) * bit_noise:.2g} > "
                       "0.15). A fixed C is better here (client_level docstring).")
    budget = {
        "dp_enabled": True, "level": "client",
        "secure_aggregation": bool(config.dp_secure_aggregation),
        "C": float(config.dp_clip_C), "sigma": sigma, "mu_round": mu_r,
        "adaptive_clip": adaptive, "sigma_bit": sigma_bit, "bit_noise_std": bit_noise,
        "clip_quantile": float(config.dp_clip_quantile) if adaptive else None,
        "clip_lr": float(config.dp_clip_lr) if adaptive else None,
        "mu": mu, "n_clients": int(n_clients), "client_fraction":
            float(config.fl_client_fraction), "T": int(config.fl_rounds),
        "rounds_per_client_max": n_max,
        "rounds_per_client_mean": float(counts.mean()),
        "target_eps": float(config.dp_target_eps), "delta": float(config.dp_target_delta),
        "realized_eps": eps, "eps_any_schedule": eps_any,
        "accounting": (
            "client-level GDP, substitution of one client's dataset; per round of the "
            "client a Gaussian mechanism of sensitivity 2C and noise sigma C (on the "
            "upload, or on the sum under secure aggregation), so 2/sigma-GDP, and with "
            "adaptive clipping the clipping bit (sensitivity 1, noise sigma_bit), "
            "mu_r^2 = 4/sigma^2 + 1/sigma_bit^2; exact composition over the N_max rounds "
            "of the most frequent client, mu = sqrt(N_max) mu_r. The schedule is public: "
            "no amplification by client sampling. Keys that stay on the client are not "
            "released."),
    }
    if verbose:
        logger.info(f"[DP] client level: C={budget['C']:.4g} sigma={sigma:.4g} "
                    f"(noise multiplier), N_max={n_max} rounds -> mu={mu:.4g}, "
                    f"(eps={eps:.4g}, delta={config.dp_target_delta:.0e})"
                    + (", secure aggregation" if config.dp_secure_aggregation else "")
                    + (f", adaptive C: sigma_bit={sigma_bit:.4g}, noise of the share "
                       f"{bit_noise:.3g}" if adaptive else ""))
    return budget


# --------------------------------------------------------------------------- #
#  The mechanism
# --------------------------------------------------------------------------- #
def private_aggregate(rule, global_state: Dict[str, torch.Tensor],
                      client_state_dicts: List[Dict[str, torch.Tensor]],
                      client_stiefel: Optional[List[Dict[str, torch.Tensor]]],
                      C: float, noise_std: float, generator: torch.Generator,
                      fedbn: bool = True, failed_training: Sequence[int] = ()
                      ) -> Tuple[Dict[str, torch.Tensor], Dict[str, float], int]:
    """The private round of the module docstring.

    Args:
        rule: an AggregationRule (rfl/federated/aggregation.py).
        global_state: state dict of the global model (x_t).
        client_state_dicts: uploaded state dicts (their local keys are left out).
        client_stiefel: BiMap weights per client (SPDNet), else None.
        C: clip constant.
        noise_std: std s of the noise each client adds.
        generator: torch generator of the noise (CPU).
        fedbn: the normalisation keys stay on the clients.
        failed_training: positions of the clients whose local training failed: their
            update is undefined, so zero (FLServer.run_round).

    Returns:
        (aggregated state dict, diagnostics, number of updates inside the ball). The
        diagnostics are dp_clip_frac, the share of clipped updates, dp_update_norm, the
        median norm before clipping, and dp_lift_failed, the share of clients whose
        update was not defined or whose training failed (raw logs, not private). The
        number of updates inside the ball is raw too: only `update_clip` may read it,
        with its noise.
    """
    from rfl.federated.aggregation import identify_batchnorm_keys
    stiefel = set(client_stiefel[0]) if client_stiefel else set()
    if stiefel and rule.lift is None:
        raise ValueError("this aggregation rule declares no lift and back maps: it has "
                         "no client-level DP (rfl/federated/aggregation.py)")
    local = identify_batchnorm_keys(client_state_dicts[0]) if fedbn else set()
    keys = [k for k in client_state_dicts[0] if k not in local]
    bad = [k for k in keys if not client_state_dicts[0][k].is_floating_point()]
    if bad:
        raise ValueError(f"client-level DP cannot noise integer keys {bad}: keep them on "
                         "the client")
    dtype = {k: client_state_dicts[0][k].dtype for k in keys}
    # float64 throughout, and W_t re-projected on St(n, p): a tangent lift is then
    # tangent to machine precision, so that P(v + eps) = v + P eps holds exactly.
    base = {k: global_state[k].detach().double() for k in keys}
    for k in stiefel:
        base[k] = polar_projection(base[k])

    def lifted(i: int) -> Optional[Dict[str, torch.Tensor]]:
        """The update of client i, or None when it is not defined or not finite."""
        out = {}
        for k in keys:
            if k in stiefel:
                W = client_stiefel[i][k].double()
                if not torch.isfinite(W).all():
                    return None
                try:
                    v = rule.lift(base[k], W)
                except LIFT_ERRORS:
                    return None
                if rule.tangent:
                    v = tangent_projection(base[k], v)
            else:
                v = client_state_dicts[i][k].detach().double() - base[k]
            if not torch.isfinite(v).all():
                return None
            out[k] = v
        return out

    k_clients = len(client_state_dicts)
    total = {k: torch.zeros_like(base[k]) for k in keys}
    norms, failed, ok = [], 0, []
    for i in range(k_clients):
        v = None if i in failed_training else lifted(i)
        ok.append(v is not None)
        if v is None:                    # the zero update (module docstring)
            failed += 1
            norms.append(0.0)
            continue
        norm = math.sqrt(sum(float((x ** 2).sum()) for x in v.values()))
        norms.append(norm)
        scale = min(1.0, C / norm) if norm > 0 else 1.0
        for k in keys:
            total[k] += scale * v[k]
    # The k noises of std s sum to one Gaussian of std s sqrt(k): one draw per key has
    # the law of the sum the server averages.
    for k in keys:
        xi = torch.randn(base[k].shape, generator=generator, dtype=torch.float64)
        xi = xi.to(base[k].device) * (float(noise_std) * math.sqrt(k_clients))
        if k in stiefel and rule.tangent:
            xi = tangent_projection(base[k], xi)
        total[k] += xi
    agg = {}
    for k in keys:
        mean = total[k] / k_clients
        out = rule.back(base[k], mean) if k in stiefel else base[k] + mean
        agg[k] = out.to(dtype[k])
    diag = {"dp_clip_frac": float(np.mean([n > C for n in norms])),
            "dp_update_norm": float(np.median(norms)),
            "dp_lift_failed": failed / k_clients}
    # An undefined update is outside the ball for adaptive clipping (b = 0): many
    # failures then raise C instead of lowering it.
    return agg, diag, int(sum(n <= C for n, v in zip(norms, ok) if v))


CLIP_RANGE = math.log(100.0)        # adaptive C stays within 100 times C_0


def update_clip(C: float, n_inside: int, k: int, config: Any,
                generator: torch.Generator) -> Tuple[float, float]:
    """(C of the next round, noisy share of updates inside the ball): the geometric
    update of adaptive clipping (module docstring)."""
    s = float(config.dp_sigma_bit)
    s_sum = s if config.dp_secure_aggregation else s * math.sqrt(k)   # noise of the sum
    noise = float(torch.randn((), generator=generator, dtype=torch.float64)) * s_sum
    share = (n_inside + noise) / k
    # In log space, within [C_0 / 100, 100 C_0] (post-processing: no privacy cost).
    log_c0 = math.log(float(config.dp_clip_C))
    log_c = math.log(C) - float(config.dp_clip_lr) * (share - float(config.dp_clip_quantile))
    return math.exp(min(max(log_c, log_c0 - CLIP_RANGE), log_c0 + CLIP_RANGE)), share



def noise_std(config: Any, n_participants: int, C: Optional[float] = None) -> float:
    """Std of the noise one client adds to its update (module docstring, Noise), for the
    clip constant C of the round (default dp_clip_C)."""
    s = float(config.dp_sigma) * float(config.dp_clip_C if C is None else C)
    return s / math.sqrt(n_participants) if config.dp_secure_aggregation else s
