# Hierarchical $\pi$KL Drafter: Design Specification

## 1. Overview & Theoretical Motivation

Empirical benchmarks in this codebase demonstrated that standard Monte Carlo Tree Search (PUCT, Gumbel MCTS) degraded performance relative to a 1-ply rollout baseline (1-ply achieved a **63.69%** mean win rate in head-to-head draft round robins, while PUCT MCTS achieved only 50.85%).

This phenomenon is known in game theory and reinforcement learning as **search pathology** or **maximization bias under noisy evaluators** (Jensen's inequality):
$$\mathbb{E}\left[\max_{a} \hat{Q}(s, a)\right] \ge \max_{a} \mathbb{E}\left[\hat{Q}(s, a)\right]$$

### Why Standard MCTS Degraded Performance:
1. **Compounding Overestimation Bias:** In a 24-step tree with a branching factor of $\sim 110$, deep minimax backups maximize over the statistical errors of the neural value function, selecting pathological lines that exploit the critic's blind spots.
2. **Out-of-Distribution (OOD) Draft Hallucination:** Deep unconstrained search branches into non-viable compositions (e.g. 4 hard carries) where the value network has zero training data and outputs chaotic predictions.
3. **Severe Under-Sampling ($110^{24}$ Branching Factor):** Under a 32–128 visit budget, deep nodes have visit count $N(s) \le 1$. Search devolves into an ungrounded random walk.
4. **Why 1-Ply Succeeded:** 1-ply restricted decisions to top candidate moves, used full terminal completions evaluated at $V(s_{24})$, and crucially used **Common Random Numbers (CRN)** across paired draws, which cancelled rollout variance:
   $$\text{Var}(\hat{V}_A - \hat{V}_B) = \text{Var}(\hat{V}_A) + \text{Var}(\hat{V}_B) - 2\,\mathbf{\text{Cov}(\hat{V}_A, \hat{V}_B)}$$

---

## 2. Core Pillars of the Hierarchical $\pi$KL Architecture

To surpass 1-ply rollouts with long-term strategic lookahead, the Hierarchical $\pi$KL Drafter combines three game-theoretic principles:

### Pillar 1: Policy-Regularized Nash Search ($\pi$KL-Hedge)
*(Literature: Jacob, Brown, et al., ICML 2022; Bakhtin et al., Science 2023 - Meta AI CICERO)*

Instead of unconstrained minimax that diverges into alien drafts, $\pi$KL regularizes both teams' search policies toward an **anchor policy** $\tau$ (the learned pro drafting model) using a Kullback–Leibler (KL) divergence penalty:
$$\max_{\pi_1} \left( \mathbb{E}_{a \sim (\pi_1, \pi_2)}[u_1(a)] - \lambda_1 \, D_{\mathrm{KL}}(\pi_1 \parallel \tau_1) \right)$$
$$\min_{\pi_2} \left( \mathbb{E}_{a \sim (\pi_1, \pi_2)}[u_1(a)] + \lambda_2 \, D_{\mathrm{KL}}(\pi_2 \parallel \tau_2) \right)$$

* **Guaranteed Feasibility:** The KL penalty mathematically prevents search from exploring unviable/OOD drafts ($\pi(a) \to 0$ if the pro prior $\tau(a) \approx 0$).
* **Unique Equilibrium:** Under KL regularization, the two-player zero-sum game possesses a unique **Regularized Nash Equilibrium (RNE)**.
* **Iterative Solver ($\pi$KL-Hedge):** At each iteration $t \in [1, T]$, policies are updated in closed form using mirror descent:
  $$\pi_i^t(a) \propto \exp\left( \frac{\bar{Q}_i^{t-1}(a) + \lambda_i \ln \tau_i(a)}{\kappa^{t-1} + \lambda_i} \right)$$
  where $\bar{Q}$ is the empirical counterfactual payoff and $\kappa$ is the learning rate schedule.

### Pillar 2: Macro-Phase Subgame Decomposition
Captains Mode is structured into three discrete phases:
* **Phase 1 (Opening):** 7 bans, 4 picks (Turns 0–10)
* **Phase 2 (Mid-Draft):** 6 bans, 4 picks (Turns 11–17)
* **Phase 3 (Endgame):** 4 bans, 2 picks (Turns 18–23)

Instead of searching 24 micro-steps, the engine constructs a phase-level normal-form subgame over candidate action sets, solving for the equilibrium distribution at each phase boundary.

### Pillar 3: Paired Common Random Numbers (CRN) Rollouts
All candidate actions are evaluated against synchronized pseudo-random continuation streams. Candidate action pairs share identical rollout disturbances, maximizing positive covariance and eliminating continuation variance.

### Pillar 4: Exact Endgame Minimax Handoff
From turn 18 onward (the final 4 bans and 2 picks), the search switches to exact backward induction (`ui/endgame.py`), solving the terminal bimatrix game without sampling error.

---

## 3. Algorithm Specification

```
Algorithm: Hierarchical \piKL Drafter (Decision-Time Planning)

Input: Current draft prefix s, active turn t, anchor policy \tau, value model V
Parameters: Candidate pool K=12, iterations T=30, KL regularization \lambda=0.15, rollouts N=64

1. Support Pruning:
   Query \tau(s, t). Mask already drafted/banned heroes.
   Select top K candidate actions A_1 = {a_1, ..., a_K}.
   Identify opponent candidate reply actions A_2 = {r_1, ..., r_K} from \tau(s \cup {a}, t+1).

2. If turn t >= 18:
   Execute exact terminal minimax backward induction via endgame.py table.
   Return optimal pure/mixed action.

3. Payoff Matrix Construction:
   For each candidate action a_i \in A_1 and opponent reply r_j \in A_2:
       Simulate N paired rollouts to turn 24 using shared random seeds:
           seed_k = H(t, i, j, k)
       Evaluate completed terminal lineups:
           u_1(a_i, r_j) = Mean_k V(Lineup_R^k, Lineup_D^k)

4. \piKL-Hedge Equilibrium Solver:
   Initialize CV_1(a) = 0, CV_2(r) = 0.
   For iteration m = 1 to T:
       \pi_1^m(a) \propto exp( (CV_1(a) / m + \lambda * ln \tau_1(a)) / (1/\eta_m + \lambda) )
       \pi_2^m(r) \propto exp( (-CV_2(r) / m + \lambda * ln \tau_2(r)) / (1/\eta_m + \lambda) )

       q_1(a) = \sum_r \pi_2^m(r) * u_1(a, r)
       q_2(r) = \sum_a \pi_1^m(a) * u_1(a, r)

       CV_1(a) += q_1(a)
       CV_2(r) += q_2(r)

5. Action Selection:
   Return \bar{\pi}_1 = (1/T) \sum_{m=1}^T \pi_1^m.
   Select argmax_a \bar{\pi}_1(a) or sample according to temperature.
```
