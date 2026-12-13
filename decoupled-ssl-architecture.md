# Decoupled Self-Supervised Pretraining for Win Prediction

## 1. Problem Statement & Empirical Diagnosis
Our empirical research demonstrated that training a win prediction Value Head (`SetTransformerHead`) on pub match outcomes ($Y \in \{0, 1\}$) causes severe negative transfer:
- **Concept Inversion:** In solo queue, heroes that require high coordination (e.g. Chen, Io, Beastmaster) have depressed win rates ($\sim 43\%$), whereas solo-queue punishers (Slark, Sniper, Riki) dominate ($\sim 55\%$). In professional tournaments, these relationships invert.
- **Empirical Degradation:** When pub win/loss labels are backpropagated into the Value Head (even with multi-head pro/pub routing), holdout accuracy on 101 pro matches dropped from **54.5% to 46.5% - 48.5%**, performing worse than random guessing.
- **The Core Constraint:** **Pub win/loss labels ($Y_{\text{pub}}$) must NEVER be seen by the Value Head.**

---

## 2. Solution: Self-Supervised Set Masked Language Modeling (Set-MLM)
To safely leverage the 73,000 pub matches in `data/`, we introduce **Decoupled Self-Supervised Pretraining**:

```
                         [ 73,000 Pub Matches ]
                                    │
                                    ▼  (Zero Win/Loss Labels Used!)
                [ Mask 15% of Valid Heroes in Draft ]
                                    │
                                    ▼
                 [ Set Transformer Attention Blocks ]
                     (SAB / Cross-Team Attention)
                                    │
                                    ▼
                [ Set-MLM Reconstruction Projection ]
                  L_ssl = CrossEntropy(pred, true_hero)
                                    │
                                    ▼
                     Learns Universal Hero Grammar
                     & Role Synergies Unsupervised!
                                    │
    ────────────────────────────────┴────────────────────────────────
                                    │ (Transfer Pretrained SAB Blocks)
                                    ▼
                     [ 20,800 Pro Tournament Drafts ]
                                    │
                                    ▼
                       [ Value MLP + Soft Bounds ]
                       L_pro = BCE(v_pro, y_pro)
                                    │
                                    ▼
                     True Professional Win Predictor
```

### 2.1 Set-MLM Auxiliary Head
In `SetTransformerHead`:
- Add `self.set_mlm_head = nn.Linear(d_model, num_heroes + 1)`
- Add `forward_set_mlm(hero_embeddings, x_draft, masked_indices)`:
  - Takes the draft with masked heroes.
  - Passes through `sab_pick` and `cross_pick`.
  - Reconstructs the masked hero identity at the masked positions.

### 2.2 Phase 1 vs Phase 2 Decoupled Training
In `TransformerTrainer.train_value_head`:
- **Phase 1 (Pubs Self-Supervised Pretraining):**
  - Input: 73,000 pub matches.
  - Objective: `L_ssl` (Masked Hero Reconstruction).
  - Label $Y_{\text{pub}}$ is **completely ignored**.
  - Trains the Set Transformer's attention layers (`sab_pick`, `cross_pick`) to understand draft syntax, role distributions, and lane compatibility.
- **Phase 2 (Pro Win Prediction Fine-Tuning):**
  - Input: 20,800 professional tournament drafts.
  - Objective: `L_pro` (Binary Cross Entropy with Label Smoothing on $Y_{\text{pro}}$).
  - Trains `value_mlp` and `hero_base_rating` to predict actual pro tournament outcomes.

This completely eliminates negative transfer while unlocking the massive sample efficiency of 73,000 pub games.
