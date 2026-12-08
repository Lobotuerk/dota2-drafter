# Draft Room

Run from the repository root with the drafter's Python environment and PyMCTS installed.

```sh
python -m ui.server
```

Open [Draft Room](http://127.0.0.1:8765/). The backend loads `models/role_drafter.pt` and uses CUDA when available. `--device cpu`, `--checkpoint`, `--port`, `--iterations`, and `--seconds` override the defaults.

Choose the first-pick side, then record picks and bans from the recommendations or the searchable hero pool. Undo the previous action or reset the draft from the toolbar. Player account IDs are optional. They stay in the browser's local draft state and are sent to the local backend for roster-aware estimates.

The default strategy (`pikl`) ranks actions with policy-regularized Nash equilibrium ($\pi$KL) planning using paired Common Random Number (CRN) rollouts, then switches to exact minimax for the last four bans and two picks. The analysis returns the $\pi$KL recommendations if exact search reaches its time cutoff. The status beneath the recommendations shows the method (`pikl` or `exact_endgame`), number of evaluations, and elapsed time.

The board estimates current Radiant and Dire win probabilities from sampled draft endings. Recommendation deltas compare that forecast with the action's rollout or minimax value. Picks show the acting team's change and bans show the rival's change, so a negative ban delta favors the team making the ban.

Use `--strategy endgame` for legacy 1-ply averaging, or `--strategy mcts` for continuous tree search with branch reuse and live visit counts. In this mode, `--iterations` and `--seconds` limit each streamed update.

Portrait identifiers come from [Valve's hero metadata](https://www.dota2.com/datafeed/herolist?language=english), and portraits load from Valve's CDN. The application shows hero initials if portraits are unavailable.
