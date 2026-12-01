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
| `--subjects-per-client k` | clients of at most k consecutive subjects, sizes differing by at most one |
| `--bn-per-subject` | with k > 1 and FedBN: batches of one subject, running statistics per subject |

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
-> ... It centres each batch of covariances, as the re-centring of transfer learning
does. Under FedBN it stays on each client. Its ReEig floors are those of the tag "inbn"
of the floors file (each subject whitened by its own mean before block 1), which
`analyze_covariances` writes when it knows the subject of each matrix (always, from the
runners' data).

With clients of several subjects, `--bn-per-subject` keeps the running statistics of
every batch norm per subject (domain-specific batch norm, Kobler et al., NeurIPS 2022):
each batch holds the trials of one subject, normalised by the statistics of that
subject, and evaluation does the same. The SPD biases and the head stay per client.
`client_states.pt` saves the statistics of each subject under `@subject/<s>/<key>`.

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
most often drawn by the participation schedule of the run. Local layers (FedBN, input
batch norm, statistics per subject, a FedPer head) never leave the client and are not
noised. The round history records `dp_clip_frac` and `dp_update_norm` (to tune C) and
`dp_lift_failed` (RetAvg and PseAvg: a client outside the domain of the inverse map
sends the zero update). Client weights must be uniform.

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

The plans `mi_xsubj_calib` and `mi_xsubj` (PhysionetMI, Cho2017, Liu2024) train on source
clients of 1 or 5 subjects, with or without the input batch norm, with statistics per
client or per subject, and adapt to new clients of about 5 subjects
(`--target-group-size 5`). `RFL_XSUBJ_TUNE=first` (default) tunes on fold 0 and runs
every fold with these values, `fold` tunes every fold. `RFL_XSUBJ_K`, `RFL_XSUBJ_INPUT`
and `RFL_XSUBJ_HEADS` select a subset. `python -m rfl.analysis.xsubj` writes the tables
and the paired tests.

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
