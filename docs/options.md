# Options and protocols

[Back to the README](../README.md). `--help` lists every option of a runner, and
`--print-config` prints the resolved configuration without running.

## Personalisation

| Option | Effect |
|---|---|
| `--local-fc` | personal head (FedPer), only the trunk is aggregated |
| `--local-head-mode frozen` | the personal head stays at its initialisation (use with a re-fit) |
| `--head-refit-epochs 25,50,100` | after training, each client re-fits its head, candidate chosen on its validation data |
| `--local-only` | no aggregation, each client trains alone |
| `--freeze-trunk` | the trunk stays at its random initialisation (random-feature control) |
| `--no-fedbn` | share the normalisation layers (default: kept on each client, FedBN) |
| `--client-partition iid` | trials dealt at random to the clients instead of one subject per client |
| `--subjects-per-client k` | clients of at most k consecutive subjects, sizes differing by at most one (96 subjects by 5: 16 clients of 5 and 4 of 4; versions before the cross-subject branch left a last client of 1) |
| `--bn-per-subject` | with k > 1 and FedBN: running statistics per subject, one sub-batch per subject at each step |

## Aggregation rules (SPDNet)

The server averages the BiMap weights W_i of the clients on the Stiefel manifold, with
W_t the current global weight:

| `--aggregation` | Rule |
|---|---|
| `projavg` (default) | polar factor of the mean, uf(sum_i w_i W_i) |
| `rlavg` | uf(W_t + sum_i w_i P_{W_t}(W_i - W_t)), first-order lifting at W_t |
| `retavg` | R_{W_t}(sum_i w_i R_{W_t}^{-1}(W_i)), exact inverse polar retraction (PriRFed) |
| `pseavg` | the same with the pseudo-exponential of L.-F. Marignier, where the subspace (Grassmann) and the rotation (O(p)) of W are separate |

`retavg` and `pseavg` need every client inside the domain of their inverse map at W_t.
A client outside it ends the run as diverged (too large a learning rate or too many
local epochs), and the selection then leaves its cell out.

## Deep SPDNet and ReEig floors

`--hidden-dims 32,16` stacks two blocks, each BiMap -> ReEig, with an SPD batch norm
after each ReEig under `--use-batch-norm`. `--reeig-percentile Q` sets every floor to
the Q-th percentile of the spectrum its ReEig acts on, from the floors file of
`analyze_covariances --architectures 32,16`. `--reeig-percentile-2 Q2` gives block 2
its own percentile (Q then sets block 1 only). It needs a floors file written with
`--per-block-percentiles`.

## Input batch norm and statistics per subject

`--input-batch-norm` (with `--use-batch-norm`) adds one more SPD batch norm on the input,
after the trace normalisation and before the first BiMap: [BN -> BiMap -> ReEig -> BN]
-> ... Its bias stays at the identity, so it only re-centres the covariances: on the
batch mean in training, on the running mean at evaluation (in the geometry of
`--bn-mean-type`). Under FedBN it stays on each client. The floor of block 1 then sees
whitened matrices, and depends on the domain the layer normalises. `analyze_covariances`
writes one tag per domain and the runners pick the right one: "inbn" (a subject: one
subject per client, or `--bn-per-subject`), "inbn_k<K>" (a client of K subjects, written
with `--client-sizes K`) and "inbn_all" (the centralised runner, IID clients).

With clients of several subjects, `--bn-per-subject` keeps the running statistics of
every batch norm per subject (domain-specific batch norm, Kobler et al., NeurIPS 2022).
As there, a step takes one sub-batch of about B / s trials from each of the s subjects
of the client, normalises each with the statistics of its subject, and makes one
optimiser step on their joint loss. Evaluation uses the statistics of the subject of
each trial. The SPD biases and the head stay per client. `client_states.pt` saves the
statistics of each subject under `@subject/<s>/<key>` (restored by
`FLClient.load_local_state`). It needs FedBN, subject clients and federated training.

## SPD batch norm

`--use-batch-norm` adds the SPD batch norm of Gallet et al. (*On batch normalization for
SPDnet*, Signal Processing, 2027) after each SPDNet block, from yetanotherspdnet. It
centres each batch on its mean G and moves it to a learned SPD bias Gamma. At test time
G is a running mean.

| Option | Default |
|---|---|
| `--bn-mean-type` | `geometric_arithmetic_harmonic`, or `affine_invariant`, `log_euclidean`, `arithmetic`, `harmonic`, ... |
| `--bn-momentum` | 0.1, update rate of the running statistics (also for EEGNet) |
| `--bn-recalibrate` | off. After training, set the running statistics to their exact value on the training data |

A shared batch norm (`--no-fedbn`) combines the client running means in the geometry of
the layer. Batch norm is refused under record-level DP, allowed under client-level DP
(it never leaves the client).

## Differential privacy

`--dp-enabled` privatises every local step: per-sample gradients projected on the
tangent space, clipped to `--dp-clip-C` (default 1), averaged, plus Gaussian noise.
sigma is calibrated before training for `--dp-target-eps` and `--dp-target-delta`
(default 10 and 1e-5). Every parameter that trains is covered, a personal head included.
The guarantee is record-level for the training records, the split taken as given.

`--dp-level client` protects whole clients instead
(`rfl/federated/privacy/client_level.py`). Local training is plain. Each participant
lifts its update to the vector space of the aggregation rule at the global point
(W_i - W_t for ProjAvg, the tangent lift of the other rules), clips the norm of every
uploaded key together to `--dp-clip-C`, in update units, and adds Gaussian noise, projected
on the tangent space for the tangent rules. The noise std is sigma C, or sigma C /
sqrt(k) with `--secure-aggregation` (the server sees the sum of the k uploads only). A
client in N rounds is 2 sqrt(N) / sigma -GDP, exactly, and sigma is set for the client
most often drawn by the participation schedule of the run (`eps_any_schedule` in the
budget gives the worst case over every schedule, N = T). Adjacency: substitution of a
client's whole dataset (sensitivity 2C). Local layers (FedBN, input batch norm,
statistics per subject, a FedPer head) never leave the client and are not noised.
Client weights must be uniform. A client whose update is not defined (RetAvg or PseAvg
outside the domain of the inverse map) or not finite sends the zero update
(`dp_lift_failed`), and a diverged client no longer stops the run.

`--dp-adaptive-clip` lets C follow a quantile of the update norms (Andrew et al.,
NeurIPS 2021): C starts at `--dp-clip-C`, each participant also sends the noised bit
"my update fits in the ball", and C is multiplied by exp(-eta (share - gamma)) with eta
`--dp-clip-lr` (0.2) and gamma `--dp-clip-quantile` (0.5). The bits cost a share
`--dp-clip-budget` (0.1) of the per-round privacy, accounted exactly with the updates
(mu_r^2 = 4 / sigma^2 + 1 / sigma_bit^2). The budget records `bit_noise_std`, the noise of
the share: it is small only with secure aggregation and enough clients per round. The
round history records `dp_clip_C` and the noisy share `dp_inside_share`.

What stays outside the guarantee. The validation and test records of a client belong
to the protected unit: when they drive the plateau schedule, early stopping or the
reported round, these choices leak them. The clean configuration is `--report last`,
no early stopping and the cosine schedule. The model given to target subjects combines
the clients' local batch norms, so targets with a batch norm are refused. The
diagnostics `dp_clip_frac` and `dp_update_norm` (raw update norms) are for the
experimenter only. The simulation is not a deployment: the noise comes from a generator
seeded by the run seed, and `--secure-aggregation` is idealised (continuous noise, no
dropout, no collusion). In the result tables, client-level runs have the accounting
`client` or `client-secagg`.

## Data quantity

| Option | Effect |
|---|---|
| `--train-trials-per-class N` | keep N calibration trials per class and subject (test trials unchanged) |
| `--reduced-subjects K` | reduce only K subjects, the others keep all their trials |
| `--calibration-val-fraction` | share of the N trials used for validation (default 0.2) |

Results then add `reduced_test_acc`, the mean accuracy of the reduced subjects.

## Inter-subject protocol

Every subject is a target once: BNCI2014_001 and Weibo2014 leave one subject out,
PhysionetMI, Cho2017 and Liu2024 one of 10 groups (`python -m rfl.experiments.loso folds --dataset <name>`).
The split is that of the within-subject runs, then the targets are set apart. A target
keeps its training and validation trials as a calibration pool, and its test trials as
a test set common to every arm and every N. Its N labeled trials per class are those
of the data-quantity study at the same seed (nested in N).

| Option | Effect |
|---|---|
| `--target-subjects S ...` | the targets: no client, no training, no validation, no selection |
| `--target-ns 0 5 10 20` | after training, adapt the reported model to each target, for each N |
| `--target-role local` | the targets are the only clients (local from scratch, with `--local-only --train-trials-per-class N`) |
| `--target-group-size k` | the targets form new clients of about k consecutive subjects: the adaptation adds the statistics of the whole new client (`client`) |

The adaptation (`rfl/experiments/loso.py`) crosses the batch-norm statistics of the
target (`none`: those of the sources, combined across clients with FedBN; `pool`:
recomputed on the unlabeled pool; `labeled`: on the N labeled trials) with the head
(`shared`: as trained; `shared_ft`: logistic regression on the frozen trunk, penalised
towards the shared head; `local`: the same towards 0). C is chosen by cross-validation
on the N trials. The results go to `target_metrics` in the result file, one record per
target, N, statistics and head. `run_tslr --mode loso` gives the TS+LR references.

The plans `mi_loso_calib`, `mi_loso`, `mi_loso_eegnet_calib`, `mi_loso_eegnet` and
`mi_loso_tslr` (`mi_loso_study` runs them all) compute ReEig floors, calibrate and
tune every fold on its sources only. `python -m rfl.analysis.paper <dataset>` then adds
the section "Inter-subject".

`--target-group-size k` (with `--target-role adapt`) groups the targets into new clients
of about k consecutive subjects: the adaptation then also recomputes the batch-norm
statistics on the unlabeled trials of the whole new client (`client`).

The plans `mi_xsubj_calib`, `mi_xsubj` and `mi_xsubj_tslr` (PhysionetMI, Cho2017,
Liu2024) train on source clients of 1 or 5 subjects, with or without the input batch
norm, with statistics per client or per subject, and adapt to new clients of about 5
subjects. References: the centralised SPDNet, the pooled sources with statistics per
subject, each target alone, and TS+LR with re-centring. Their fold floors live in
`$RFL_RESULTS/reeig_floors/xsubj/`, apart from those of `mi_loso`.
`RFL_XSUBJ_TUNE=first` (default) tunes on fold 0 and runs every fold with these values,
`fold` tunes every fold. `RFL_XSUBJ_K`, `RFL_XSUBJ_INPUT` and `RFL_XSUBJ_HEADS` select a
subset. `python -m rfl.analysis.xsubj` writes the tables and the paired tests.

## Data

Trials are band-pass filtered (8 to 32 Hz) and resampled to 128 Hz. SPDNet uses one
covariance matrix per trial, EEGNet the raw trials. The split (75/10/15, stratified by
label, seeded by `--seed`) is the same for centralised and federated runs. Liu2024 (40
trials per subject) stratifies it by subject and label (`split_by_subject` in the
registry), so that every subject has validation trials (at least 2 per class) and test
trials (at least 3 per class). The preprocessed trials are cached in `$MNE_DATA/rfl-cache` (`RFL_DATA_CACHE=off` disables it).

To add a dataset: an entry in `DATASET_CONFIGS` and `MNE_PATH_KEYS`
(`rfl/data/registry.py`), then its ReEig floor from
`python -m rfl.experiments.analyze_covariances --datasets <Name>`.

## Protocol

Defaults: one local epoch per round, cosine learning-rate schedule over a fixed horizon,
last round reported. Validation only chooses the hyperparameters, and final results use
other seeds. A plan sweeps, selects and runs the final arms:

```bash
python -m rfl.experiments.grid mi_protocol --stage sweep --check     # validate the runs
python -m rfl.experiments.grid mi_protocol --stage sweep --run --jobs 8
python -m rfl.experiments.grid mi_protocol --stage sweep --select
python -m rfl.experiments.grid mi_protocol --stage final --run --jobs 8
```

`python -m rfl.experiments.pipeline run <plan>` chains these steps with automatic grid
extension. To write a plan, copy `rfl/experiments/plans/template_new_dataset.py`.

## Outputs and analysis

A federated run writes `fl_results.json` (configuration, metrics, round history) and the
final models. `test_acc` pools the predictions of all clients, `client_mean_acc`
averages the clients.

```bash
python -m rfl.analysis.report results --by dataset arch scope --pivot eps
python -m rfl.analysis.report results --curves figures/
python -m rfl.analysis.stats results --factor scope --baseline shared --by dataset arch
```
