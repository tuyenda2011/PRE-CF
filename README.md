# PRE-CF: Pair-Reliable Evidence for Inductive Short-History Collaborative Filtering

This repository contains the code and processed data for the paper *PRE-CF: Pair-Reliable Evidence for Inductive Short-History Collaborative Filtering*. It includes the proposed method, the four baselines, the diagnostic PEF-CF model, and the scripts that train, tune and evaluate all models and build the results tables.

## Overview

Many users of implicit-feedback catalogs have only a few interactions. PRE-CF is designed for these users. It keeps a shared inductive backbone and adds a bounded score computed from co-purchase counts between the user's history and each candidate item.

<p align="center">
  <img src="docs/architecture.png" alt="PRE-CF architecture: (a) a shared inductive backbone produces the base score; (b) co-purchase counts N_ui between the user's history and a candidate item pass through log shrinkage with scale kappa; (c) the base score, the pair evidence and an optional popularity prior are added and the full catalog is ranked." width="90%">
</p>

<p align="center"><em>(a) The shared inductive backbone produces the base score. (b) PRE-CF counts co-purchases between the user's history and each candidate item and shrinks them with a logarithm. (c) The scores are added and the full catalog is ranked.</em></p>

The score and the weighted co-purchase count are defined as:

$$
\hat{s}(u, i) = \mathrm{base}(u, i) + \gamma \log\left(1 + \frac{N_{ui}}{\kappa}\right) + \delta \log(1 + c_i)
$$

$$
N_{ui} = \sum_{j \in H_u} \sum_{v \in \mathcal{U}} X_{vj} X_{vi} \max(n_v - 1, 1)^{-a}
$$

| Symbol | Meaning |
|---|---|
| $\mathrm{base}(u, i)$ | score of the inductive backbone |
| $H_u$ | training history of user $u$ |
| $\mathcal{U}$ | set of training users |
| $X_{vj}$ | 1 if training user $v$ interacted with item $j$, otherwise 0 |
| $N_{ui}$ | weighted co-purchase count linking candidate $i$ to $H_u$ |
| $n_v$ | number of training interactions of user $v$ |
| $c_i$ | number of training users of item $i$ |
| $\gamma \ge 0$ | weight of the pair-evidence term |
| $\kappa > 0$ | shrinkage scale: links with $N_{ui} \ll \kappa$ contribute little |
| $a \ge 0$ | down-weights co-purchasers with long histories |
| $\delta \ge 0$ | optional popularity prior; validation may set $\delta = 0$ |

When $N_{ui} = 0$ the score reduces to the backbone score. The four scalars $\gamma$, $\kappa$, $a$ and $\delta$ are selected on the validation set and then frozen before the test set is scored. PRE-CF has no learned parameters of its own and does not retrain the backbone.

## Repository structure

```text
configs/
  precf.yaml          backbone, PRE-CF search grid, PEF-CF and training settings
  baselines.yaml      hyperparameter grids for FISM, Mult-VAE, LightGCN and LightCCF
  datasets.yaml       dataset settings (reference only)
data/                 processed train / validation / test splits
docs/                 architecture figure
results/              paper logs, checkpoints, validation grids, metrics, summary tables and figures
src/
  data/               data loading, density subsampling, zero-diagonal item graph
  models/
    backbone.py       shared inductive backbone
    precf.py          PRE-CF co-purchase counts and score
    pefcf.py          PEF-CF item-reliability model (diagnostic experiment)
    baselines/        FISM, Mult-VAE, LightGCN, LightCCF; MostPop (used only for MostPopOverlap@20)
  training/           trainer and checkpointing
  evaluation/         full-catalog evaluation, metrics, paired bootstrap
  utils/              seeding and I/O utilities
scripts/              experiment scripts; run_pipeline.py runs them in order
tests/test_smoke.py   unit and end-to-end tests on a small synthetic dataset
```

## Installation

Requirements: Python 3.10 or later (tested with Python 3.12). A CUDA GPU is recommended for training. The tests run on CPU.

```
pip install -r requirements.txt
```

## Data

The processed splits used in the paper are included in `data/`. No download is needed.

| Folder | Source | Users | Items |
|---|---|---|---|
| `data/amazon_electronics/` | Amazon Electronics 5-core (He and McAuley, 2016) | 124,895 | 44,843 |
| `data/amazon2023_video_games/` | Amazon Reviews 2023, Video Games (Hou et al., 2024) | 210,238 | 28,966 |

- **Format.** `train.parquet`, `val.parquet` and `test.parquet` have the columns `u_idx`, `i_idx` and `timestamp`.
- **Split.** For each user, the second-to-last interaction is the validation target and the last interaction is the test target.
- **Density levels.** The 25%, 50% and 75% levels of Electronics are not stored as files. They are sampled from the full training split at load time with `density_seed = 42`, so every run uses the same subsets.
- **Metadata.** `stats.json` contains the dataset statistics. In `amazon_electronics/`, `manifest.json` records how the split was built, including SHA-256 hashes of the raw files. `mappings.pkl` maps internal indices to the original user and item IDs and stores item metadata; the code does not need it.

To rebuild the Video Games split from the raw Amazon Reviews 2023 files, run `python scripts/prepare_datasets.py --category Video_Games`. Raw files are saved to `data/raw_amazon2023/`, which is excluded from version control.

The data are derived from public Amazon review datasets. Please cite the original dataset papers and follow their terms of use.

## Tests

From the repository root:

```
python -m pytest tests/test_smoke.py -v
```

The suite runs in a few seconds on a small synthetic dataset. It covers:

- the zero-diagonal item graph;
- the PRE-CF counts and score;
- training and checkpointing for every model;
- full-catalog evaluation;
- the complete PRE-CF pipeline.

It also checks that the configuration files match the settings of the paper runs. When `data/` is present, it checks that the dataset sizes match the paper. Test outputs go to a temporary directory, not to `results/`.

## Reproducing the experiments

### Experimental settings

The defaults in `configs/` are the settings used in the paper, so the commands below need no extra options.

| Setting | Value |
|---|---|
| Embedding size | 64 |
| Training | 300 epochs, batch size 8192, no early stopping |
| Model selection | checkpoint with the best validation NDCG@20 |
| Seeds | 42, 43, 44 |
| Baseline tuning | grid search on validation with seed 42 |
| Evaluation | full-catalog ranking in float32 |

The Video Games backbone uses its own learning rate and regularization, set under `backbone_dataset_overrides` in `configs/precf.yaml`. The override is applied automatically.

### Run the whole pipeline

Run all commands from the repository root. They work in Windows Command Prompt, PowerShell and Unix shells.

```
python scripts/run_pipeline.py
```

This runs every step below for both datasets, in order, with the paper settings. Useful options:

```
python scripts/run_pipeline.py --dry-run
python scripts/run_pipeline.py --datasets electronics
python scripts/run_pipeline.py --datasets games --steps precf rescore summary
```

- `--dry-run` prints the commands without running them.
- `--datasets` takes `electronics`, `games` or both (default: both).
- `--steps` takes any of `train`, `pefcf`, `precf`, `rescore` and `summary` (default: all).

Training all models takes many hours on a GPU.

### Pipeline steps

| Step | `--steps` name | Script | Trains models | Reads test |
|---|---|---|---|---|
| 1 | `train` | `train_models.py`: backbone and baselines | yes | evaluated after training |
| 2 | `pefcf` | `train_models.py --models pefcf`: diagnostic experiment | yes | evaluated after training |
| 3 | `precf` | `validate_precf.py`: score the PRE-CF grid | no | no |
| | | `evaluate_precf.py`: freeze the best setting, then score test once | no | yes |
| | | `run_ablation.py`: ablation variants and link coverage | no | yes |
| 4 | `rescore` | `rescore_fp32.py`: float32 rescoring | no | yes |
| 5 | `summary` | `summarize_results.py`: results tables | no | yes |

All outputs are written to `results/<dataset>/d<density>/`, for example `results/amazon_electronics/d050/`. Each step can also be run on its own with the commands below.

**Step 1. Train the backbone and the baselines** (3 seeds):

```
python scripts/train_models.py --dataset amazon_electronics --densities 0.25 0.5 0.75 1.0 --models backbone fism multvae lightgcn lightccf
python scripts/train_models.py --dataset amazon2023_video_games --densities 1.0 --models backbone fism multvae lightgcn lightccf
```

**Step 2. Diagnostic experiment with PEF-CF** (seed 42 only):

```
python scripts/train_models.py --dataset amazon_electronics --densities 0.25 0.5 --models pefcf --seeds 42
python scripts/train_models.py --dataset amazon2023_video_games --densities 1.0 --models pefcf --seeds 42
```

**Step 3. Select, freeze and evaluate PRE-CF** (for every dataset and density):

*Electronics, 25%*

```
python scripts/validate_precf.py --dataset amazon_electronics --densities 0.25 --base results/amazon_electronics/d025/backbone_zero_diag
python scripts/evaluate_precf.py --dataset amazon_electronics --densities 0.25 --base results/amazon_electronics/d025/backbone_zero_diag
python scripts/run_ablation.py --dataset amazon_electronics --densities 0.25 --base results/amazon_electronics/d025/backbone_zero_diag
```

*Electronics, 50%*

```
python scripts/validate_precf.py --dataset amazon_electronics --densities 0.5 --base results/amazon_electronics/d050/backbone_zero_diag
python scripts/evaluate_precf.py --dataset amazon_electronics --densities 0.5 --base results/amazon_electronics/d050/backbone_zero_diag
python scripts/run_ablation.py --dataset amazon_electronics --densities 0.5 --base results/amazon_electronics/d050/backbone_zero_diag
```

*Electronics, 75%*

```
python scripts/validate_precf.py --dataset amazon_electronics --densities 0.75 --base results/amazon_electronics/d075/backbone_zero_diag
python scripts/evaluate_precf.py --dataset amazon_electronics --densities 0.75 --base results/amazon_electronics/d075/backbone_zero_diag
python scripts/run_ablation.py --dataset amazon_electronics --densities 0.75 --base results/amazon_electronics/d075/backbone_zero_diag
```

*Electronics, 100%*

```
python scripts/validate_precf.py --dataset amazon_electronics --densities 1.0 --base results/amazon_electronics/d100/backbone_zero_diag
python scripts/evaluate_precf.py --dataset amazon_electronics --densities 1.0 --base results/amazon_electronics/d100/backbone_zero_diag
python scripts/run_ablation.py --dataset amazon_electronics --densities 1.0 --base results/amazon_electronics/d100/backbone_zero_diag
```

*Video Games*

```
python scripts/validate_precf.py --dataset amazon2023_video_games --densities 1.0 --base results/amazon2023_video_games/d100/backbone_zero_diag
python scripts/evaluate_precf.py --dataset amazon2023_video_games --densities 1.0 --base results/amazon2023_video_games/d100/backbone_zero_diag
python scripts/run_ablation.py --dataset amazon2023_video_games --densities 1.0 --base results/amazon2023_video_games/d100/backbone_zero_diag
```

`validate_precf.py` uses validation data only and scores 163 settings: the 160-point grid plus 3 popularity-only settings. `evaluate_precf.py` writes the selected setting to `precf/frozen.json` before it reads the test set. `run_ablation.py` applies the same rule to each ablation variant and writes the link coverage, the share of test targets with $N_{ui} > 0$. If a frozen setting already exists and differs from the new selection, `evaluate_precf.py` and `run_ablation.py` stop instead of overwriting it.

**Step 4. Re-score in float32.** During training, validation and test are scored with mixed precision on GPU (bfloat16 where supported). This step re-scores the backbone and the selected baseline runs in float32, the precision used for PRE-CF. Each baseline's selected trial is stored in `results/<dataset>/d<density>/<model>/selected_trial.json`. `run_pipeline.py` reads these files automatically. The trial numbers below are the ones selected in the paper runs. If you retrain, check them against your own `selected_trial.json` files.

*Electronics, 25%*

```
python scripts/rescore_fp32.py --dataset amazon_electronics --densities 0.25 --runs results/amazon_electronics/d025/backbone_zero_diag results/amazon_electronics/d025/fism/trial1 results/amazon_electronics/d025/multvae/trial0 results/amazon_electronics/d025/lightgcn/trial2 results/amazon_electronics/d025/lightccf/trial0
```

*Electronics, 50%*

```
python scripts/rescore_fp32.py --dataset amazon_electronics --densities 0.5 --runs results/amazon_electronics/d050/backbone_zero_diag results/amazon_electronics/d050/fism/trial0 results/amazon_electronics/d050/multvae/trial0 results/amazon_electronics/d050/lightgcn/trial2 results/amazon_electronics/d050/lightccf/trial1
```

*Electronics, 75%*

```
python scripts/rescore_fp32.py --dataset amazon_electronics --densities 0.75 --runs results/amazon_electronics/d075/backbone_zero_diag results/amazon_electronics/d075/fism/trial0 results/amazon_electronics/d075/multvae/trial2 results/amazon_electronics/d075/lightgcn/trial2 results/amazon_electronics/d075/lightccf/trial1
```

*Electronics, 100%*

```
python scripts/rescore_fp32.py --dataset amazon_electronics --densities 1.0 --runs results/amazon_electronics/d100/backbone_zero_diag results/amazon_electronics/d100/fism/trial0 results/amazon_electronics/d100/multvae/trial2 results/amazon_electronics/d100/lightgcn/trial2 results/amazon_electronics/d100/lightccf/trial1
```

*Video Games*

```
python scripts/rescore_fp32.py --dataset amazon2023_video_games --densities 1.0 --runs results/amazon2023_video_games/d100/backbone_zero_diag results/amazon2023_video_games/d100/fism/trial2 results/amazon2023_video_games/d100/multvae/trial0 results/amazon2023_video_games/d100/lightgcn/trial1 results/amazon2023_video_games/d100/lightccf/trial1
```

**Step 5. Build the tables** after steps 3 and 4 are complete for every density:

```
python scripts/summarize_results.py --dataset amazon_electronics --densities 0.25 0.5 0.75 1.0
python scripts/summarize_results.py --dataset amazon2023_video_games --densities 1.0
```

The tables are written to `results/summary/<dataset>/tables.md` and `results/summary/<dataset>/results.json`. They report the mean and standard deviation over three seeds for NDCG@10/20 and Recall@10/20, overall and by history length. Coverage@20 and MostPopOverlap@20 are reported for all users.

## Pre-computed results

The `results/` directory includes the full logs, best model checkpoints (`best.pt`), PRE-CF validation grids (`validation.npz`), per-seed JSON metrics, frozen PRE-CF/ablation settings, float32 rescore reports, summary tables, and paper figures/LaTeX tables (`results/summary/paper/`) from the paper runs. Regenerable `*.npy` prediction caches are excluded by `.gitignore`. You can rebuild the summary tables directly from the included JSON files using Step 5 above, or pass `--results-dir <other_dir>` to `run_pipeline.py` to run fresh experiments without overwriting the paper results.
