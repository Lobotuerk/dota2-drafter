# Dota 2 Draft Ingestion Pipeline

A Python pipeline for collecting Dota 2 Captains Mode drafts, training a role-aware draft policy, and estimating win probabilities from hero lineups.

See [research.md](research.md) for the experiment results, limitations, and benchmark commands.
See [Draft Room](ui/README.md) for the local browser assistant with live win probabilities and exact endgame recommendations.

## Recommended drafter

The default interactive policy combines patch- and phase-aware popularity with a small
set encoder trained on pro draft prefixes. Position frequencies are learned from STRATZ
labels, and exact matching gives each hero a distinct position. For the final pick, the
assistant recommends heroes with a historically supported assignment when one is available.
The win forecast uses a patch-conditioned model of hero strength, ally synergy, and counters,
with a 1.5× prior from up to the 500 most recent same-patch pubs and a sparse correction
learned from pro outcomes.
Pre-match ratings adjust the estimate when both rosters are usable. The model gives a
hero-only estimate when player history is unavailable.

```bash
python scripts/fetch_experiment_positions.py --output data/pro_positions.jsonl
python scripts/train_role_drafter.py --device cuda
python scripts/interactive_draft.py
```

Training reads saved pro drafts and eligible same-patch pubs and writes `models/role_drafter.pt`.
It uses a pro-only fit when the pub pool is empty. The optional `data/forecast_patch_audit.json`
applies corrections to historical cached labels when fitting the default model. Use
`--device cpu` for CPU training or `--before-match-id` to fit a chronological cutoff.
The interactive tool uses the latest patch in the patch catalog and falls back to the most
recent fitted patch when necessary. Pass `--rank-by-value` to rerank the top policy picks
using the hero-only ally/counter value. Supply five comma-separated account IDs per side
with `--radiant_players` and `--dire_players` to see the roster-aware forecast in
`scripts/interactive_draft.py` or `scripts/evaluate_draft.py`. For historical evaluation,
fit an earlier checkpoint with `--before-match-id` and pass `--match-id` to the evaluator.
Run `python scripts/train_role_drafter.py --refresh-forecast --device cuda` to refit the win
heads in an existing checkpoint while keeping its draft policy. Set `--output` to refresh
another checkpoint.

Use `--pub-before-match-id` to freeze the pub pool before a tournament while training on
later pro drafts. The trainer always respects the earlier of the pub and pro cutoffs.

New pro and pub match batches save STRATZ positions alongside the match tensors when STRATZ
provides them. The role-aware trainer also reads the JSONL caches for older batches and teams
without a complete assignment in the batch. To backfill those caches, run:

```bash
python scripts/fetch_experiment_positions.py --source pro --output data/pro_positions.jsonl
python scripts/fetch_experiment_positions.py --source pub --output data/pub_positions.jsonl
```

The fetcher checks both teams against the recorded hero lineups and reports how many matches
have all five distinct positions per team. Use `--audit` to check coverage locally,
`--retry-incomplete` to fetch incomplete records again, and `--require-complete` to fail a
coverage check if any match lacks a complete assignment.

The pub lineup-completion challenger can be trained and loaded separately.

```bash
python scripts/evaluate_pub_transfer.py --export-candidate --output models/role_drafter_pub_aux.pt
python scripts/interactive_draft.py --checkpoint_path models/role_drafter_pub_aux.pt
```

The graph, Transformer, and MCTS workflow below is available via `--legacy-mcts` or an
explicit `--checkpoint_dir` pointing to a legacy checkpoint.

## Table of Contents

- [Setup](#setup)
- [MCTS Library Installation](#mcts-library-installation)
- [Pipeline Overview](#pipeline-overview)
- [Stage 1: Data Gathering](#stage-1-data-gathering)
- [Stage 2: Hero Embeddings](#stage-2-hero-embeddings)
- [Stage 3: RGCN Training](#stage-3-rgcn-training)
- [Stage 4: Transformer Training](#stage-4-transformer-training)
- [Stage 5: Interactive Draft (MCTS)](#stage-5-interactive-draft-mcts)
- [Hyperparameter Tuning (Optuna)](#hyperparameter-tuning-optuna)

---

## Setup

### Install dependencies

```bash
pip install -e .
```

### Run the test suite

```bash
pytest tests/
```

### Environment Setup

```bash
cp .env.example .env
# Edit .env to set STRATZ_API_KEY
```

Obtain a STRATZ API key from [https://www.stratz.com/account/api](https://www.stratz.com/account/api).

---

## MCTS Library Installation

This project uses the `pymcts` C++ library (via pybind11) for high-performance Monte Carlo Tree Search. The library must be installed from source before running the interactive draft tool.

Rebuild `pymcts` from the updated source to get fractional time limits and candidate pruning.

### Install from source

```bash
# Clone the MCTS library (if not already cloned)
git clone https://github.com/Lobotuerk/MonteCarloTreeSearch.git
cd MonteCarloTreeSearch

# Install pymcts in development mode (editable)
pip install --no-build-isolation -e .
```

---

## Pipeline Overview

The architecture utilizes a state-of-the-art approach to Dota 2 drafting:

1. **Data Gathering** — Dual-API fetch (STRATZ/OpenDota) with automatic Historical Patch Tagging for pro matches, plus high-MMR (Immortal) Ranked All Pick matches.
2. **Hero Embeddings (Skip-Gram + DGI)** — Unsupervised deep graph infomax trained across pro and high-MMR pub matches to map the spatial topology of all 124+ heroes.
3. **Hero Embeddings (RGCN)** — Multi-relational GCN with a deep Link Prediction Decoder to encode synergies, counters, and required bans with patch-weighted Wilson Score pruning.
4. **Transformer Training (Two-Stage Decoupled Pipeline)**:
   - **Stage 1 (Value Head)**: Pre-trains permutation-invariant `SetTransformerHead` on high-MMR pub games, fine-tunes on pro draft games with sample weighting, and calibrates temperature $T$ (Platt scaling) via L-BFGS to minimize Brier score.
   - **Stage 2 (Policy Head)**: Freezes the calibrated Value Head and trains the sequential `TransformerDecoder` + `mlm_head` via Advantage-Weighted Masked Language Modeling (AW-MLM), evaluating on positive advantage drafting decisions ($\delta_t > 0$).
5. **MCTS Inference** — Real-time interactive drafting using PyMCTS, utilizing the MLM Policy Head for instant $O(B)$ PUCT priors and the calibrated SetTransformer Value Head for leaf evaluation.

---

## Stage 1: Data Gathering

Runs the ingestion pipeline to fetch pro and pub matches and produce PyTorch batch files.

```bash
# 1. Discover pro leagues
python scripts/01a_gather_leagues.py

# 2. (Optional) Edit data/leagues.json and set review=false for leagues you want to reject.

# 3. Gather pro draft matches from OpenDota/Stratz (generates data/hero_indexer.json & drafts_batch_*.pt)
python scripts/01b_gather_matches.py

# 4. Gather high-MMR pub matches (Ranked All Pick, Immortal rank; generates games_batch_*.pt)
python scripts/01f_gather_high_pubs.py \
    --config config.yaml \
    --limit 10000 \
    --min_rank 80 \
    --region europe \
    --output_dir data

# 5. Filter public matches to retain only high-signal games with >= 2 tournament pro players
python scripts/01g_filter_pro_pubs.py --min_pro_players 2

# 6. Clean unapproved leagues and mathematically re-chunk the dataset uniformly
python scripts/01e_cleanup_unapproved.py

# 7. Build player comfort vectors based on pro tournament matches
python scripts/01c_build_comfort.py
```

**Configuration:** See `config.yaml` to adjust the `cutoff_date` (determines how far back in patch history the scraper goes) and `chunk_size`.

---

## Stage 2: Hero Embeddings

Embedding and Transformer training share a match-level holdout. Validation uses the most recent drafts from the latest patch, and later pub matches are excluded from training. Regenerate existing embeddings and retrain checkpoints before comparing validation scores under this split.

Trains Skip-Gram + DGI unsupervised hero embeddings. By default, high-MMR pub games (`games_batch_*.pt`) are included alongside pro drafts (`--include_pubs`), ensuring dense co-occurrence data for all 124+ heroes.

```bash
python scripts/02_train_embeddings.py \
    --mode train \
    --data_dir data \
    --pub_data_dir data \
    --include_pubs \
    --dgi_epochs 300 \
    --skip_gram_epochs 10 \
    --dgi_lr 10e-3
```

---

## Stage 3: RGCN Training

Trains the Relational GNN over the multi-relational hero graph using a 3-layer deep MLP Link Prediction Decoder. High-MMR pub matches supply the necessary statistical sample size to clear the Wilson Score threshold for synergies and antagonist matchups.

```bash
python scripts/03_train_rgcn.py \
    --mode train \
    --data_dir data \
    --pub_data_dir data \
    --include_pubs \
    --frozen_embeddings_path models/skip_gram_dgi.pt \
    --output_file models/rgcn.pt \
    --d_model 64 \
    --rgcn_epochs 500 \
    --learning_rate 3e-4 \
    --wilson_threshold 0.52
```

---

## Stage 4: Transformer Training (Two-Stage Decoupled Pipeline)

Transformer training decouples the Value and Policy heads into two sequential stages:

### Step 4a: Stage 1 — Value Head Pre-training, Fine-Tuning & Calibration

Trains the `SetTransformerHead` win-probability estimator:
- **Phase 1 (Pub Pre-training)**: Learns permutation-invariant team compositions on high-MMR pub games (`games_batch_*.pt`). Automatically tracks validation Brier score and rolls back to the best pub weights before fine-tuning.
- **Phase 2 (Draft Fine-Tuning)**: Fine-tunes on pro tournament drafts (`drafts_batch_*.pt`) using sample weighting (`--draft_sample_weight 5.0`).
- **Temperature Calibration**: Optimizes temperature scalar $T$ using L-BFGS to minimize validation Brier score (Platt scaling).
- **Checkpoints**: Saved to `checkpoints/stage1_best_model.pt` and `checkpoints/best_model.pt`.

```bash
python scripts/04_train_transformer.py \
    --mode train \
    --stage 1 \
    --data_dir data \
    --pub_data_dir data \
    --rgcn_path models/rgcn.pt \
    --comfort_path data/player_comfort.pt \
    --checkpoint_dir checkpoints \
    --device cuda \
    --num_heroes 127 \
    --pub_epochs 20 \
    --num_epochs 30 \
    --draft_sample_weight 5.0 \
    --batch_size 64 \
    --dropout 0.1 \
    --dim_feedforward 128 \
    --lr_head 3e-4 \
    --wilson_threshold 0.52
```

### Step 4b: Stage 2 — Policy Head Advantage-Weighted MLM (AW-MLM)

Trains the `TransformerDecoder` and `SlotAttentionMLMProjection` policy heads:
- **Frozen Value Head**: Freezes `SetTransformerHead` and value projection weights from Stage 1.
- **Advantage-Weighted MLM**: Weights draft sequence tokens using signed advantage $w_t = \exp\left(\frac{\sigma(t) \cdot (V(s_t) - V(s_{t-1}))}{\tau}\right)$ from the calibrated Value Head.
- **Policy Validation**: Tracks and checkpoints on Top-5 accuracy conditioned strictly on positive advantage drafting decisions ($\delta_t > 0$).
- **Checkpoints**: Saves `checkpoints/stage2_best_model.pt` and updates `checkpoints/best_model.pt`.

```bash
python scripts/04_train_transformer.py \
    --mode train \
    --stage 2 \
    --data_dir data \
    --rgcn_path models/rgcn.pt \
    --comfort_path data/player_comfort.pt \
    --stage1_checkpoint checkpoints/stage1_best_model.pt \
    --checkpoint_dir checkpoints \
    --device cuda \
    --num_heroes 127 \
    --num_epochs 50 \
    --batch_size 64 \
    --dropout 0.1 \
    --dim_feedforward 128 \
    --lr_backbone 1e-4 \
    --lr_head 3e-4 \
    --wilson_threshold 0.52
```

> **Architecture Note & Future Reminder:**
> If the model fails to learn coherent 5-hero compositions and ends up suggesting all heroes according to win rate alone, an **auxiliary loss on role distribution** should be added to the policy head in the future. This will enforce explicit functional role coverage (e.g., pos 1–5 or core/support balance) rather than allowing unbounded candidate gating to dominate or flatten the policy logits.

---

## Stage 5: Live Interactive Drafting & Web UI

### Option A: Draft Room (Web UI - Recommended)
Launch the local web-based draft room powered by the **Hierarchical $\pi$KL Drafter** (`pikl`) with exact endgame minimax:
```bash
python -m ui.server --checkpoint models/role_drafter.pt
```
Open [http://127.0.0.1:8765/](http://127.0.0.1:8765/) in your browser. The default `pikl` engine combines policy-regularized Nash planning with Common Random Number (CRN) paired rollouts, switching to exact terminal minimax on turns 18–23. Use `--strategy mcts` for continuous MCTS tree search, or `--strategy endgame` for legacy 1-ply rollouts.

### Option B: Terminal CLI Assistant
Boot up the real-time CLI assistant to guide you through a draft from the terminal:
```bash
python scripts/interactive_draft.py \
    --num_heroes 127 \
    --max_iterations 15000 \
    --max_seconds 60 \
    --device cuda \
    --top_n 10 \
    --max_candidates 5
```

---

## Hyperparameter Tuning (Optuna)

To find the absolute best set of parameters for this AI architecture, you can use the multi-objective tuning script. Because the embedding size (`d_model`) dictates both the spatial embedding dimensions and downstream transformer dimensions, this script wraps all three training stages (**Skip-Gram + DGI pre-training**, **RGCN training**, and **Transformer training**) into a single, end-to-end objective function.

It utilizes Optuna's multi-objective search (NSGA-II) to find the Pareto front across two conflicting targets:
1. **Top-5 MLM Drafting Policy Accuracy** (the model's capacity to recommend the best contextual picks/bans).
2. **Win-rate ROC-AUC score** (the accuracy of win probability predictions).

### Installation

Ensure `optuna` is installed (it is already registered as a project dependency):
```bash
pip install optuna
```

### Usage

Execute the unified tuning pipeline:
```bash
python scripts/07_tune_pipeline.py \
    --data_dir data \
    --pub_data_dir data \
    --comfort_path data/player_comfort.pt \
    --include_pubs \
    --two_stage \
    --n_trials 20 \
    --skip_gram_epochs 5 \
    --dgi_epochs 10 \
    --rgcn_epochs 10 \
    --pub_epochs 10 \
    --transformer_epochs 20 \
    --draft_sample_weight 5.0
```

*Note: You can pass custom epochs or trials using the command line arguments to balance search depth with your available compute budget. When `--two_stage` is enabled (default), Optuna jointly optimizes the Pareto front of Stage 1 Value Head ROC-AUC / Brier score and Stage 2 Policy Head AW-MLM Top-5 accuracy.*

### Remote Storage & Parallelization (Optional)

You can persist study results to a SQLite database. This allows you to safely interrupt the study and resume it later, or run multiple parallel tuning workers concurrently:

```bash
# Save to a local database
python scripts/07_tune_pipeline.py --storage sqlite:///optuna_study.db
```

To monitor the search and visualize the Pareto front / hyperparameter importance in real-time:
```bash
pip install optuna-dashboard
optuna-dashboard sqlite:///optuna_study.db
```
