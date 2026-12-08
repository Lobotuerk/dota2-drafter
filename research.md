# Drafter research

## Current conclusions

- **Completed lineups.** The leading value model is Dense + Patch with signed hero, ally-pair, and enemy-pair effects, a 1.5× same-patch pub prior, a sparse correction learned from pro outcomes, and a pre-match roster-strength adjustment. Dense + Patch remains the reference model. The active value model uses neither DGI nor RGCN.
- **Partial lineups.** Use direct Dense + Patch as the early forecast reference. The sparse head was better late in the draft. Sampling completions provided a small additional late gain and made the early forecast worse on the tested policy.
- **Policy.** A patch- and phase-aware popularity prior with a learned set policy and constrained role assignment is the practical baseline. Evaluate next-action imitation, role feasibility, value-based recommendations, and simulated draft quality separately.
- **Pub data.** Match the patch first. The latest 500 eligible pubs before a tournament are a strong inexpensive rule to try. The best fixed pool size and selection rule varied across evaluation windows.

## Evaluation setup

- The older architecture ablations used five chronological pro holdouts from 7.41b through 7.41f. Embeddings, graphs, role tables, and history features were estimated from eligible training data within each fold. Temperature fitting used a separate calibration block when tested.
- The initial 7.42a experiments kept the latest 43 of the original 86 pro drafts reserved. The full-system comparison scored the latest 42, with the first reserved row still excluded from training. All 42 came from DreamLeague Season 30.
- The expanded cache had 135 current-patch pro drafts. The volume and pub-selection experiments fit on the first 34 plus eligible older pro data and scored the latest 101. Nine of these 101 had been used for earlier setting selection. The 49 newly ingested DreamLeague games provide a separate check on that overlap.
- Lower log loss and Brier score are better. Accuracy counts the winner picked at the 50% threshold. Paired bootstrap intervals resample the same games for both arms. These small, repeatedly used and tournament-concentrated samples support comparisons within a benchmark, with limited evidence of repeatability across tournaments.

## Hero representations and relations

| Test | Finding |
|---|---|
| Standalone Skip-Gram | Chronological next-pick top-five was 17.07% with native Skip-Gram scoring, versus 18.44% for direct co-occurrence. The frozen Skip-Gram win probe scored 0.68335 log loss versus 0.67986 for one-hot features. |
| Trainable initialization | Fresh Skip-Gram improved pick top-five over random initialization (21.61% vs. 17.20%) and win log loss (0.69614 vs. 0.70920). The simpler same-turn co-occurrence and ally/counter baselines still led their respective tasks. |
| DGI | With the evaluation budget and initial embeddings matched, real-graph DGI, shuffled-graph DGI, and Skip-Gram alone scored 21.70%, 21.70%, and 21.61% pick top-five. Win log loss was 0.69998, 0.70094, and 0.69614 respectively. This provided little evidence that the graph added useful outcome signal. |
| RGCN over DGI | In the separate matched RGCN run, win log loss improved from 0.70156 to 0.68752 and Brier from 0.25403 to 0.24711. Pick top-five dropped from 22.78% to 19.63%. The simpler ally/counter value model remained stronger at 0.67875 log loss. |
| Relation removal | Dropping synergy recovered 0.71 points of pick top-five with little win effect. Dropping counters raised win log loss by 0.00447, with an interval spanning zero. Ban edges helped pick log loss. Their win effect was inconclusive. No single removal recovered DGI's pick performance. |
| Graph alternatives | Typed masked graph learning failed to improve on the shuffled control. Adding a graph-derived residual to the dense value model moved win log loss from 0.67875 to 0.67818 in that run, a small change. |

## Roles, policy, and roster information

- Learned position frequencies came from STRATZ match records. Exact matching enforces one hero per position and gives a separate feasibility indicator. The pro-only expanded cache raised exact five-position assignment from about 70.73% to 71.78% and slightly improved pick log loss. The original snapshot contained about 7,000 games. Expanded pub labels were tested for both smoothing and auxiliary role training, with no clear reason to replace the all-pro role baseline.
- On the older policy comparison, legal popularity by patch and phase beat the tested orderless, sequence, advantage-weighted, role-feature, and comfort-feature classifiers on overall next-action log loss. Popularity needs explicit lineup feasibility when generating five picks. Learning from masked pub lineups modestly helped pro pick log loss, with little top-five improvement across confirmation seeds and some role-feasibility tradeoff. The pub auxiliary checkpoint is a separate supported option.
- A pre-match player strength prior provided a meaningful forecast signal. On the paired historical comparison, strength-only log loss averaged 0.64810 across prefixes. Adding hero pairs reduced it to 0.64484 overall and 0.64040 at the completed lineup.
- Inferred hero-by-role and lane matchup corrections failed to improve Dense + Patch on the five historical folds. Hero-by-role also hurt pick rankings under both judges. Using recorded roles made the hero-by-role forecast worse and gave the lane model only an uncertain small improvement.
- Player–hero familiarity and past performance added no clear win forecast benefit and no ban benefit. The combined comfort model improved simulated pick scores by 0.10–0.24 percentage points depending on the judge. Profiles used available earlier-patch and lower-ID training games because the cached tensors lack exact match start times.

### Player comfort on the frozen 7.42a pro holdout

The GPU benchmark matched the 101 archived holdout IDs and outcomes exactly. It used 20,686 earlier pro drafts for training, including the same first 34 from 7.42a. Comfort features used prior matches only, ordered by match ID, and used frozen histories throughout the holdout. History corrections were tuned on the last 500 training drafts with the development baseline fit on the preceding drafts. The primary task covered all 1,010 pick decisions with a shared legal-candidate mask. The roster-conditioned models learned player role preferences from earlier STRATZ labels and considered distinct assignments of observed picks and the candidate to the five players.

| Pick policy | Log loss ↓ | Top-five hit rate ↑ |
|---|---:|---:|
| Legal popularity by patch and phase | 4.03932 | 29.01% |
| Role-aware baseline | 3.92248 | 28.22% |
| Career pro history, pooled | 3.93752 | 27.82% |
| Recent pro history, pooled | 3.90863 | 26.53% |
| Recent pub history, pooled | 3.92312 | 28.02% |
| Low-rank recent history | 3.89541 | 28.32% |
| Time-aware attention over recent history | 3.90217 | 29.41% |
| Roster assignment with recent pro history | 3.83983 | 29.70% |
| Roster assignment with recent pro and pub history | 3.81021 | 33.37% |

Pro plus pub history with roster assignment improved log loss by 0.11227 versus the role-aware baseline, with a paired match-bootstrap 95% interval of [0.06823, 0.15691]. It recovered 337 of 1,010 picks in the top five, up from 285. Shuffling the roster histories raised its log loss to 3.98574 and lowered top-five to 24.95%. The pro-only assignment also improved log loss, with a gain of 0.08265 and interval [0.02732, 0.13721]. Time-aware attention showed no roster-specific gain under the shuffle control.

Malr1ne's teams contributed 45 decisions across nine matches. Top-five hits rose from 9/45 to 20/45 with pro-only assignment and to 18/45 with pro plus pub assignment. This slice counts all picks made by his team. The pub profile drew from 42,594 pre-cutoff matches with player overlap and covered 964 of 1,010 held-out player slots. Match ID differences served as a recency proxy because older tensors lack start times. The experiment evaluated next-pick prediction with a fixed win model. It did not score MCTS recommendations or win forecasts.

The history variants were motivated by [DraftRec](https://arxiv.org/abs/2204.12750), [time-interval-aware sequential recommendation](https://doi.org/10.1145/3336191.3371786), and [champion collaborative filtering](https://arxiv.org/abs/2006.10191). Raw results and the runnable benchmark are in `.research-archive/player_comfort_742a_results.json` and `.research-archive/player_comfort_benchmark.py`.

The MCTS replay used the same 1,010 recorded pick prefixes and independent PyMCTS trees. The sparse win head and roster-strength prior were refitted on the earlier pro drafts and the archived 500-pub shortlist, then shared by all search variants. The main replay compared ordinary and comfort-adjusted tree priors with identical role-aware rollout policies.

| Pick ranking method | Top five at 32 visits | Top five at 128 visits |
|---|---:|---:|
| Role-aware policy alone | 285/1,010 (28.22%) | 285/1,010 (28.22%) |
| Comfort policy alone | 337/1,010 (33.37%) | 337/1,010 (33.37%) |
| MCTS with ordinary priors | 304/1,010 (30.10%) | 301/1,010 (29.80%) |
| MCTS with comfort priors | 311/1,010 (30.79%) | 299/1,010 (29.60%) |

Relative to the comfort policy alone, MCTS with comfort lost 2.57 percentage points at 32 visits (paired match-bootstrap 95% interval −4.75 to −0.50) and 3.76 at 128 visits (−6.04 to −1.39). Adding comfort priors to MCTS changed the hit count by +7 and −2 at the respective visit budgets, with both paired intervals spanning zero. These are pick imitation results. The replay held the evaluator fixed and measured observed picks.

The deeper replay used the first, fifth, and tenth picks from 24 randomly selected held-out matches, for 72 decisions. The comfort policy hit 26/72. Ordinary MCTS also hit 26/72 at both 512 and 2,048 visits. Comfort priors alone hit 22/72 and 20/72, respectively. Using comfort in both priors and rollout choices hit 22/72 and 23/72. Neither comfort search variant improved on the comfort policy in this subset, and the deeper paired intervals included zero. All budgets were fixed visit counts per independent tree. The runner and per-decision records are in `.research-archive/comfort_mcts_benchmark.py`, `.research-archive/comfort_mcts_742a_results.json`, and `.research-archive/comfort_mcts_742a_results_deep.json`.

#### Winning-team picks only

We rescored the saved predictions for all 505 picks made by the eventual winners of the 101 matches. The full draft prefix remained the input, and the outcome was used only to choose which decisions to score.

| Pick ranking method | 32 visits | 128 visits |
|---|---:|---:|
| Role-aware policy alone | 137/505 (27.13%) | 137/505 (27.13%) |
| Comfort policy alone | 174/505 (34.46%) | 174/505 (34.46%) |
| MCTS with ordinary priors | 144/505 (28.51%) | 146/505 (28.91%) |
| MCTS with comfort priors | 163/505 (32.28%) | 161/505 (31.88%) |

Comfort improved the observed MCTS hit rate by 3.76 and 2.97 percentage points at the two budgets. The paired match-bootstrap 95% intervals were −0.20 to +7.92 and −1.58 to +7.72 percentage points, respectively. The comfort policy alone had the highest observed hit rate. In the deeper replay's 34 winning-side decisions, it hit 10/34. At 512 and 2,048 visits, ordinary MCTS hit 10/34 and 8/34, comfort priors hit 9/34 at both budgets, and comfort in both priors and rollouts hit 10/34 at both. Results and scoring code are in `.research-archive/comfort_mcts_742a_winners.json` and `.research-archive/score_comfort_mcts_winners.py`.

## Value models and patch carryover

- The broad value ablation favored simple additive or regularized pair baselines over the tested Set Transformer variants. Bans, pub pretraining, and separate temperature calibration did not produce a consistent win forecast improvement in those runs.
- On 1,860 historical pro games with a fixed roster prior, Dense + Patch achieved 0.63876 log loss and 0.22423 Brier. Dense scored 0.63908 log loss. Strongly regularized pair factorization nearly matched Dense + Patch at 0.63880, while weaker shrinkage regressed. The patch feature in that comparison adjusted individual hero strength.
- Patch-dependent synergy and counter residuals both together improved launch-window log loss from 0.62499 to 0.62029 on the original patch splits. A rerun excluded 210 out-of-order 7.41e labels and reduced the launch gain to 0.00060. The 50- and 100-match windows showed no clear benefit. On a separate 7.42a test of 150 new Captain's Mode league games, the gains at 0 and 100 matches were uncertain and the 50-match result was tied. All 150 were amateur games, with 130 from one league.
- Patch IDs come from the shared patch catalog during ingestion. The 7.42 and 7.42a release dates are November 18 and 24, 2026. The 7.42a audit verified older cached games by start time against the announcement timestamp. It recovered 86 games previously labeled 7.41f. The next batch added 49 DreamLeague matches, 39 independently verified by start time. The other 10 have consistent stored labels, league records, and later match IDs, bringing the working total to 135.

## Pub transfer on 7.42a

- Historical all-pub pooling, importance weighting, and pub parameter priors produced little forecast gain. On the initial 43-game DreamLeague split, Dense + Patch, the all-pub prior, and the 7.42a-only prior scored 0.51171, 0.51410, and 0.50714 log loss at the original 0.5× prior scale. Tuning on 30 chronological training-only games selected 1.5×, which reached 0.50447 on the same 43. All improvement intervals reached zero.
- Tuning separate transfer scales for hero strength, synergy and counters selected 1.5×, 1.5× and zero on earlier validation. That model scored 0.52584 on the 42-game test, versus 0.51500 for the uniform 1.5× prior. There was no development benefit to dropping counter transfer wholesale.
- The sparse pro correction lowered 42-game log loss from 0.51500 to 0.50136 and Brier from 0.17523 to 0.16814. It got 32/42 winners right, versus 29/42 for Dense + Patch. Selective borrowing from older pubs scored 0.51488 log loss. Gradient-aligned pub reweighting scored 0.52208. The sparse correction's advantage over either baseline still had a paired interval reaching zero.
- On the expanded 34-train / 101-test split, the sparse model scored 68/101, 0.58787 log loss and 0.20588 Brier at the fixed settings. Dense + Patch scored 63/101, 0.59633 and 0.20994. On the 49 newly added games the uniform pub prior led at 28/49 and 0.69833 log loss. The sparse model scored 27/49 and 0.70493.

| Same-patch pubs with sparse correction | Accuracy on 101 ↑ | Log loss on 101 ↓ | Brier on 101 ↓ | Log loss on new 49 ↓ |
|---:|---:|---:|---:|---:|
| 0 | 64.4% | 0.59206 | 0.20776 | 0.70376 |
| 500 | 69.0% | 0.59028 | 0.20435 | 0.67339 |
| 1,000 | 66.7% | 0.58633 | 0.20403 | 0.69182 |
| 2,000 | 67.3% | 0.59210 | 0.20749 | 0.71176 |
| 4,000 | 66.7% | 0.58259 | 0.20361 | 0.69704 |
| 6,308 | 67.3% | 0.58788 | 0.20589 | 0.70494 |

Intermediate sizes average three nested random draws from the same pre-cutoff window. The 4,000-pub gain over the full pool was uncertain.

| Pre-DreamLeague pool selection | Log loss on 101 ↓ | Brier on 101 ↓ | Log loss on new 49 ↓ |
|---|---:|---:|---:|
| 500 most recent | 0.57919 | 0.20110 | 0.71463 |
| 500 random, three draws | 0.59368 | 0.20699 | 0.71329 |
| 500 most similar hero picks | 0.61074 | 0.21383 | 0.74034 |
| 500 most similar ally and enemy pairs | 0.60032 | 0.20939 | 0.70114 |
| 500 best role fits | 0.62836 | 0.22033 | 0.72828 |
| 500 ranked by combined similarity | 0.60006 | 0.20923 | 0.69237 |
| All 6,252 eligible pubs before the tournament | 0.58666 | 0.20537 | 0.70400 |

Recency was selected on 18 pro games before the tournament and led overall. The combined filter led on the newest 49. Role fit raised supported five-role assignments on both teams from 48.3% in the eligible pool to 99.2% in the shortlist, yet produced the worst forecast scores. The sparse pro fit used the same first 34 eligible current-patch pro games in every arm, including five early DreamLeague games. The shortlist itself used only pre-tournament information.

## Partial drafts and search

| Observed actions | Observed picks | Direct Dense + Patch log loss / Brier | Sampled sparse log loss / Brier |
|---:|---:|---:|---:|
| 0 | 0 | 0.52539 / 0.17931 | 0.54498 / 0.18705 |
| 6 | 0 | 0.52539 / 0.17931 | 0.54720 / 0.18763 |
| 12 | 2 | 0.53499 / 0.18336 | 0.54712 / 0.18840 |
| 18 | 8 | 0.52642 / 0.17886 | 0.51350 / 0.17264 |
| 24 | 10 | 0.52186 / 0.17739 | 0.50136 / 0.16814 |

The 512-sample and 64-sample runs gave the same ordering by stage. Direct sparse value at eight picks already scored 0.51490 log loss. Dense + Patch worsened on the same sampled lineups, indicating that most of the late gain came from the sparse head.

- Early MCTS depth and action-replay studies compared popularity, one-ply value ranking, and search, including a 30-second decision budget. Search did not reliably improve one-ply rankings. Narrower candidate sets can improve depth. Evaluating expected completed lineups costs more than scoring partial states. Bans change the available continuations, which gives a pick-only terminal model a way to evaluate them.
- The full GPU drafter test retrained the shared role-aware policy for 960 updates, fit the value heads, and reloaded all checkpoints. It used 20,546 pro drafts and 6,511 same-patch pubs. On 126 held-out pick decisions the sparse head's one-ply recommendations scored 1.03–1.04 percentage points lower than Dense + Patch under separate judges. Its 84 ban decisions were essentially tied with Dense + Patch.
- In 16 zero-sum full drafts over four observed schedules with seats swapped, the sparse head was rated 54.24–54.44% versus Dense + Patch and 51.79–51.85% versus the uniform pub prior. The median draft took about 25 seconds. Each move used 128 iterations, four sampled completions per leaf, and a 30-second ceiling. All 384 actions were legal, all 32 lineups were role-feasible, and there were zero fallbacks. The older-pub judges scored about 0.714 log loss on played pro games, so their preference is a weak proxy for pro-match wins.

### Search algorithm ablation

We tested Gumbel root sampling with sequential halving, paired rollout draws across candidate actions, opponent replies sampled from the roster-aware comfort policy, and a distilled prefix value head. The opponent ablation also tested mixing sampled replies with adversarial replies at a 75/25 ratio. All methods used the frozen sparse pub-prior evaluator, trained on the original pre-holdout data, and the same 12 held-out roster and draft-order fixtures with sides swapped. Each method played 24 complete drafts against one-ply, with 32 leaf evaluations or root-action evaluations per move. Ordinary leaf evaluation used four sampled completions. Two pro-only judges fit independently of the search head scored 0.65750 and 0.65796 log loss on the 101 played holdout games.

| Method | Dense + Patch judge Δ vs one-ply | Neural judge Δ vs one-ply |
|---|---:|---:|
| Ordinary PUCT | −7.72 pp | −10.19 pp |
| Gumbel root search | −6.66 pp | −7.40 pp |
| PUCT with paired rollouts | −4.62 pp | −6.33 pp |
| PUCT with sampled opponent replies | −4.06 pp | −5.65 pp |
| PUCT with mixed opponent replies | −5.40 pp | −7.95 pp |
| PUCT with distilled leaf values | −4.70 pp | −5.91 pp |

All six search variants had negative paired 95% intervals against one-ply under both judges in the full-draft test. The distilled model used 6,000 training-only prefixes with 24 teacher completions each. Its mean absolute error against 128-completion teacher estimates was 2.31 percentage points at the 12-action stage on the 12 test fixtures. The batch of 24 head-to-head drafts ran in 3.01 seconds with distilled leaves, compared with 19.60 seconds for ordinary PUCT and 1.35 seconds for one-ply against itself.

The 30-second experiment batched the same 12 fixtures per method at the opening ban and at action 13. Each proposed move was followed by the same deterministic role-aware continuation policy. These are decision-level scores under that continuation.

| Method | Opening Δ vs one-ply (dense / neural) | Action 13 Δ vs one-ply (dense / neural) |
|---|---:|---:|
| Ordinary PUCT | +5.62 / +7.44 pp | +0.08 / +0.06 pp |
| Gumbel root search | +4.34 / +6.62 pp | +0.45 / −0.66 pp |
| PUCT with paired rollouts | +5.62 / +7.44 pp | −0.07 / −0.01 pp |
| PUCT with sampled opponent replies | +5.62 / +7.44 pp | −1.35 / −2.12 pp |
| PUCT with mixed opponent replies | +5.62 / +7.44 pp | −0.42 / −1.77 pp |
| PUCT with distilled leaf values | +5.12 / +7.11 pp | −0.86 / −1.49 pp |

Several search methods converged on the same opening results under the fixed continuation. At action 13, no variant improved on one-ply under both judges with a paired interval excluding zero. Distillation increased opening visits from 767 to 14,649 and action-13 visits from 1,332 to 7,332, with lower judge scores than ordinary PUCT at both positions. The limited opening scenarios and deterministic opponent continuation constrain the interpretation of the opening gain. The one-ply baseline led the full-draft comparisons at the 32-evaluation budget. The runner and the scores by fixture are in `.research-archive/mcts_ideas_benchmark.py` and `.research-archive/mcts_ideas_results.json`.

### Full-draft algorithm round robin

The shared policy and sparse win head were retrained on 20,787 eligible pro drafts, including all 101 games from the former holdout. The value head used the 500 most recent eligible pre-tournament pubs from 7.42a, the strongest archived configuration by log loss. The tournament generated every draft from an empty board. One randomly drawn Radiant roster and one randomly drawn Dire roster from different pro games were held fixed. Every pair played four drafts, covering both Radiant and Dire with first and second pick. Each method received 128 leaf or root-action evaluations per action. The retrained win model chose the favored lineup in each completed draft.

The GPU tournament completed 84 drafts and 2,016 legal actions in 432.2 seconds. The two roster source matches were `8548588842` for Radiant and `8757529698` for Dire. The published position model found a complete role assignment for 161 of 168 lineups. The win model favored Dire in 81 of 84 drafts and favored first pick in 41 of 84. We used mean win probability across all four seats and draft orders alongside the 50% winner threshold, since the roster gap made most hard-win series split 2–2.

Each cell below is the number of model-awarded wins for the row method against the column method. Every series has four drafts.

| Method | One-ply | PUCT | Gumbel | Paired | Sampled replies | Mixed replies | Distilled | Record | Mean win probability |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| One-ply | — | 2 | 4 | 2 | 2 | 2 | 2 | 14–10 | 63.69% |
| PUCT | 2 | — | 2 | 2 | 2 | 2 | 2 | 12–12 | 50.85% |
| Gumbel | 0 | 2 | — | 1 | 2 | 2 | 2 | 9–15 | 36.91% |
| Paired rollouts | 2 | 2 | 3 | — | 2 | 2 | 2 | 13–11 | 53.91% |
| Sampled comfort-aware replies | 2 | 2 | 2 | 2 | — | 2 | 2 | 12–12 | 49.10% |
| Mixed opponent replies | 2 | 2 | 2 | 2 | 2 | — | 2 | 12–12 | 51.30% |
| Distilled leaf value | 2 | 2 | 2 | 2 | 2 | 2 | — | 12–12 | 44.25% |

One-ply led in every head-to-head mean. It averaged 62.81% against ordinary PUCT and 53.89% against paired rollouts, the closest search variant. The order of the top two methods was unchanged when comparing mean log odds across the balanced seats, which cancels the fixed roster adjustment. This is a single roster matchup under the same win model that guided the methods. The runnable tournament and per-draft results are in `.research-archive/mcts_self_play_round_robin.py` and `.research-archive/mcts_self_play_results.json`.

#### Balanced rosters and two MCTS time budgets

One-ply at 128 candidate evaluations played native PUCT with nominal 30-second and 120-second budgets per pick or ban. The three pairs each played four full drafts, with every combination of seat and first pick. All 12 drafts started empty. The chosen rosters were five Radiant players from match `8205211360` and five Dire players from `8333593935`. Their roster-only win estimate was 50.70% Radiant to 49.30% Dire. The same win model and full training cohort were used as in the earlier round robin. All 288 actions were legal, and all 24 lineups passed the role assignment check.

| Algorithm | Model-awarded wins–losses | Mean win probability | Median time per decision | Median tree visits |
|---|---:|---:|---:|---:|
| MCTS, 30 seconds | 5–3 | 52.02% | 30.36 s | 897 |
| MCTS, 120 seconds | 3–5 | 51.28% | 121.67 s | 4,369 |
| One-ply | 4–4 | 46.70% | 0.22 s | — |

The 30-second variant won the direct series 3–1, with 50.97% mean predicted win probability. One of those three wins was 50.10%. Both timed variants split 2–2 with one-ply, averaging 53.08% and 53.53%, respectively. Against the nominal limits, 13 of 96 shorter decisions and 24 of 96 longer decisions overran by more than five seconds during concurrent play. One shorter decision produced no scored child by its deadline and was replayed from the saved prefix. The maximum elapsed times were 148.67 and 279.25 seconds. The sample and timing overruns limit conclusions about a strict live clock. The runner and recorded drafts are in `.research-archive/mcts_timed_round_robin.py` and `.research-archive/mcts_timed_balanced_results.json`.

#### Paired rollouts at 30 seconds

Paired-rollout PUCT played eight new complete drafts on the same balanced rosters, four per opponent. Each pair used both first-pick orders and swapped seats. Paired rollouts reused the same random draws by continuation number, future action, and hero across root candidates. Both MCTS methods used the last ranking completed within 30 seconds. Three paired-rollout decisions fell back to the policy because no ranking was available at the cutoff. The shared GPU sometimes delayed the response after the last eligible ranking.

| Matchup | Model-awarded record | Paired-rollout mean win probability |
|---|---:|---:|
| Paired rollouts vs one-ply | 2–2 | 51.73% |
| Paired rollouts vs ordinary PUCT, both 30 seconds | 3–1 | 54.76% |

Reusing the preceding one-ply versus ordinary PUCT series gives aggregate records of 5–3 for paired rollouts, 4–4 for one-ply, and 3–5 for ordinary PUCT. Both new series used one sampled roster matchup and the same win model as judge. The runner is `.research-archive/mcts_paired_timed.py`; the per-game and per-action results are in `.research-archive/mcts_paired_balanced_results.json`.

## Code and evidence

The role-aware serving and training commands are in the [README](README.md). The separate legacy Transformer and graph commands still have their own documented workflow. The research benchmarks exercise frozen splits and do not install a live checkpoint.

Earlier engineering reviews added regression coverage before fixing MCTS concurrency, scheduler isolation, search budgets, and Python bindings in the sibling repository. The drafter fixes covered training and inference data handling, including the shared patch catalog, draft chronology, and ingesting STRATZ roles. The regression suites remain with their respective packages.

The local `.research-archive/drafter-research-before-cleanup.zip` holds the organized benchmark runners under `scripts/research/`, the manual experiment at `tests/test_manual_ablation.py`, the original experimental scripts, 51 saved results, and the audited match IDs and timestamps used for the cutoffs. `SHA256.json` covers every archived file.

To rerun the benchmarks, extract the archive into a staging directory, then copy only `scripts/research/` from that directory into the repository's `scripts/` folder. For the optional manual experiment, copy its test file into `tests/` and run `pytest tests/test_manual_ablation.py -m manual -s`.

The win sweep below uses the fixed 34-train / 101-test design on the corresponding batch snapshot. Later additions can change a size-based holdout.

```powershell
$archiveStaging = '.research-archive/restored'
python scripts/research/evaluate_latest_patch_pub_value.py `
  --source (Join-Path $archiveStaging 'inputs/patch-date-audit.json') `
  --settings (Join-Path $archiveStaging 'results/codex-patch-interaction-filtered.json') `
  --holdout 101 --sparse-win --sparse-pub-sizes 500 1000 2000 4000 `
  --output pub-volume.json
```

For the pre-tournament selector, replace `--sparse-pub-sizes 500 1000 2000 4000` with `--tournament-first-match-id 9114258253`. The resulting report records the actual selected pub IDs. The independent league confirmation requires the full fresh match payload from `fetch_untouched_patch_matches.py`.

Scientific references that motivated follow-up experiments include [paired comparisons with skew-symmetric latent effects](https://www.jmlr.org/beta/papers/v27/25-0217.html), [dynamic Bradley–Terry](https://proceedings.mlr.press/v108/bong20a.html), [higher-order factorization machines](https://proceedings.neurips.cc/paper/2016/hash/158fc2ddd52ec2cf54d3c161f2dd6517-Abstract.html), [high-dimensional GLM transfer](https://pmc.ncbi.nlm.nih.gov/articles/PMC10982637/), [adaptive historical borrowing](https://onlinelibrary.wiley.com/doi/full/10.1111/j.1541-0420.2011.01564.x), and [gradient-based sample reweighting](https://proceedings.mlr.press/v80/ren18a.html). Explicit three-hero effects and general tabular challengers were research directions, with no confirmed result on this drafter.
