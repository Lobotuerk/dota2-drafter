"""Zero-sum search and paired win estimates for a live Captains Mode prefix."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import pymcts
import torch

from dota2drafter.models.role_drafter import DRAFT_LENGTH, RoleAwareDrafter, teams_from_drafts
from dota2drafter.models.roster_forecast import roster_tensor
from dota2drafter.processor.draft_schedule import get_draft_schedule
from dota2drafter.processor.patch_catalog import LATEST_PATCH_ID
from ui import endgame


@dataclass(frozen=True)
class Move:
    hero: int

    def sprint(self) -> str:
        return str(self.hero)


class Node:
    def __init__(self, search: DraftSearch, history: tuple[int, ...]):
        self.search = search
        self.history = history
        used = set(history)
        self.moves = [] if self.is_terminal() else [m for m in search.moves if m.hero not in used]

    def actions_to_try(self):
        return self.moves

    def next_state(self, move):
        return Node(self.search, (*self.history, move.hero))

    def clone(self):
        return self

    def is_terminal(self):
        return len(self.history) == DRAFT_LENGTH

    def is_self_side_turn(self):
        return self.is_terminal() or self.search.schedule[len(self.history)][1] == 0

    def rollout(self):
        return self.search.values([self.history])[0]

    def evaluate_batch(self, states):
        return self.search.evaluate(states)


class DraftSearch:
    def __init__(self, model, moves, side, rosters, root_turn):
        self.model, self.moves, self.rosters = model, moves, rosters
        self.device = model.value.weights.device
        self.schedule = get_draft_schedule(side)
        self.template = torch.tensor([(action == "pick", team, -1, turn)
                                      for turn, (action, team) in enumerate(self.schedule)],
                                     dtype=torch.float32, device=self.device)
        self.root_turn = root_turn
        self.generator = torch.Generator(device=self.device).manual_seed(41 + side)
        self.patch = LATEST_PATCH_ID

    def drafts(self, histories):
        states = self.template.expand(len(histories), -1, -1).clone()
        for draft, history in zip(states, histories, strict=True):
            draft[:len(history), 2] = torch.as_tensor(history, device=self.device)
        return states

    def sample_noise(self, samples):
        uniform = torch.rand((DRAFT_LENGTH, samples, 5), device=self.device, generator=self.generator)
        return -(-uniform.clamp_min(1e-6).log()).log()

    @torch.inference_mode()
    def values(self, histories, *, samples=4, noise=None, drafts=None, seeds=None):
        """Average legal continuations; reuse random draws for counterfactual actions."""
        if drafts is None:
            drafts = self.drafts(histories)
        states = drafts.repeat_interleave(samples, dim=0)
        starts = torch.tensor([len(history) for history in histories], device=self.device)
        at_row = starts.repeat_interleave(samples)
        if noise is None and seeds is None:
            noise = self.sample_noise(samples)
        for step in range(min(map(len, histories)), DRAFT_LENGTH):
            active = (at_row <= step).nonzero().flatten()
            turns = torch.full_like(active, step)
            logits, heroes = self.model.policy_logits(states[active], turns, self.patch).topk(5, dim=1)
            if seeds is None:
                disturbance = noise[step, active % samples]
            else:
                key = seeds[active // samples] + active % samples * 1923239
                key = key[:, None] + step * 1103515245 + heroes * 179424673
                key = (key ^ (key >> 16)) * 0x45D9F3B
                key = (key ^ (key >> 16)) * 0x45D9F3B
                uniform = (((key ^ (key >> 16)) & 0xFFFFFF).float() + .5) / 16777216
                disturbance = -(-uniform.clamp(1e-7, 1 - 1e-7).log()).log()
            best = (logits + disturbance).argmax(dim=1, keepdim=True)
            states[active, step, 2] = heroes.gather(1, best).flatten().to(states.dtype)
        probabilities = self.model.forecast(teams_from_drafts(states), self.rosters)
        return probabilities.reshape(len(histories), samples).mean(dim=1).tolist()

    @torch.inference_mode()
    def evaluate(self, nodes):
        histories = [node.history for node in nodes]
        drafts = self.drafts(histories)
        values = self.values(histories, drafts=drafts)
        live = [i for i, node in enumerate(nodes) if not node.is_terminal()]
        policy = [{} for _ in nodes]
        if live:
            turns = torch.tensor([len(histories[i]) for i in live], device=self.device)
            logits = self.model.policy_logits(drafts[live], turns, self.patch)
            for row, scores in zip(live, logits, strict=True):
                limit = 12 if len(histories[row]) == self.root_turn else 8
                top, heroes = scores.topk(limit)
                policy[row] = dict(zip(heroes.tolist(), top.softmax(0).tolist(), strict=True))
        return [(p, [weights.get(move.hero) or -1.0 for move in node.moves])
                for p, weights, node in zip(values, policy, nodes, strict=True)]


class DraftEngine:
    def __init__(self, path: Path, hero_names: dict, device: str, iterations: int, seconds: float,
                 *, strategy: str = "pikl"):
        self.device = torch.device(device)
        checkpoint = torch.load(path, weights_only=True, map_location=self.device)
        self.model = RoleAwareDrafter.from_checkpoint(checkpoint, sorted(map(int, hero_names)), self.device)
        self.model.requires_grad_(False)
        self.names = hero_names
        self.index = {api: i + 1 for i, api in enumerate(self.model.hero_api_ids)}
        self.moves = [Move(i) for i in self.index.values()]
        self.iterations, self.seconds = iterations, seconds
        self.strategy = strategy

    def analyze(self, picks: list[int], first: int, roster_ids: list[list[int]]) -> dict:
        return self.start(picks, first, roster_ids).advance()

    def start(self, picks: list[int], first: int, roster_ids: list[list[int]],
              previous: DraftAnalysis | EndgameAnalysis | None = None) -> DraftAnalysis | EndgameAnalysis:
        if type(first) is not int or first not in (0, 1):
            raise ValueError("Choose a valid first-pick team")
        if (len(picks) > DRAFT_LENGTH or any(type(pick) is not int or pick not in self.index for pick in picks)
                or len(set(picks)) != len(picks)):
            raise ValueError("Draft actions must use distinct, known hero IDs")
        if len(roster_ids) != 2 or any(not isinstance(team, list) for team in roster_ids):
            raise ValueError("Provide one roster for each team")
        if any(type(player) is not int or not 0 <= player < 2**63 for team in roster_ids for player in team):
            raise ValueError("Account IDs must be non-negative integers")
        roster = roster_tensor(*roster_ids, self.device)
        history = tuple(self.index[hero] for hero in picks)
        context = (first, tuple(map(tuple, roster_ids)))
        if previous is not None and previous.promote(history, context):
            return previous
        search = DraftSearch(self.model, self.moves, first, roster, len(history))
        roster_used = (roster is not None and self.model.roster_forecast is not None
                       and bool(self.model.roster_forecast.gap(roster)[1]))
        if self.strategy == "mcts":
            return DraftAnalysis(search, history, context, self.iterations, self.seconds, roster_used)
        return EndgameAnalysis(search, history, roster_used)


class EndgameAnalysis:
    def __init__(self, search, history, roster_used):
        self.search, self.history, self.roster_used = search, history, roster_used
        self.finished = False

    def promote(self, history, context):
        return False

    @torch.inference_mode()
    def advance(self):
        started = time.perf_counter()
        search, history = self.search, self.history
        turn = len(history)
        radiant = search.values([history], samples=48 if turn < DRAFT_LENGTH else 1)[0]
        recommendations = []
        method, evaluated = "final", 0
        if turn < DRAFT_LENGTH:
            action, team = search.schedule[turn]
            perspective = team if action == "pick" else 1 - team
            turns = torch.tensor([turn], device=search.device)
            logits = search.model.policy_logits(search.drafts([history]), turns, search.patch)[0]
            scores, heroes = logits.topk(min(12, len(search.moves)))
            candidates = heroes[scores.isfinite()].tolist()
            # Use the benchmark's equal allocation and shared hero-specific draws.
            paths = [(*history, candidates[i % len(candidates)]) for i in range(128)]
            seeds = torch.tensor([144 + turn * 313 + search.schedule[7][1] * 5134721
                                  + i // len(candidates) * 7237 for i in range(128)], device=search.device)
            sampled = search.values(paths, seeds=seeds)
            pairs = []
            for i, hero in enumerate(candidates):
                candidate_samples = sampled[i::len(candidates)]
                pairs.append((hero, sum(candidate_samples) / len(candidate_samples)))
            method, evaluated = "one_ply", len(paths)
            if turn >= 18:
                exact = endgame.scores(search, history, started + 29.5)
                if exact is not None and time.perf_counter() <= started + 29.5:
                    heroes, values, evaluated = exact
                    pairs = list(zip(heroes.tolist(), values.tolist(), strict=True))
                    method = "exact_endgame"
                    pairs.sort(key=lambda entry: entry[1], reverse=team == 0)

            if method != "exact_endgame":
                # Policy-regularized Nash Equilibrium (piKL):
                # Combines paired rollout lookahead with pro anchor policy prior
                import numpy as np
                tau = scores[scores.isfinite()].softmax(0).cpu().numpy()
                q_arr = np.array([p[1] if team == 0 else (1.0 - p[1]) for p in pairs])
                q_centered = q_arr - np.dot(tau, q_arr)
                lam = 0.08  # KL regularization parameter
                log_pi = (q_centered / lam) + np.log(tau + 1e-8)
                pi_star = np.exp(log_pi - np.max(log_pi))
                pi_star /= np.sum(pi_star)

                pairs_pikl = [(cand, q_val, prob) for (cand, q_val), prob in zip(pairs, pi_star)]
                pairs_pikl.sort(key=lambda entry: entry[2], reverse=True)
                pairs = [(cand, q_val) for cand, q_val, prob in pairs_pikl]
                method = "pikl"
            base = radiant if perspective == 0 else 1 - radiant
            for hero, probability in pairs[:10]:
                after = probability if perspective == 0 else 1 - probability
                recommendations.append({"hero": search.model.hero_api_ids[hero - 1], "visits": 0,
                                        "team": perspective, "after": after, "delta_pp": 100 * (after - base)})
        self.finished = True
        return {"radiant": radiant, "dire": 1 - radiant, "recommendations": recommendations, "visits": 0,
                "visits_added": 0, "inherited_visits": 0, "method": method, "evaluated": evaluated,
                "seconds": time.perf_counter() - started, "roster_used": bool(self.roster_used)}


class DraftAnalysis:
    def __init__(self, search, history, context, iterations, seconds, roster_used):
        self.search, self.history = search, history
        self.context = context
        self.iterations, self.seconds = iterations, seconds
        self.started = time.perf_counter()
        self.roster_used = bool(roster_used)
        self.inherited_visits = 0
        self.tree = None
        self.estimates = {}
        self.samples = 48
        if len(history) < DRAFT_LENGTH:
            self.tree = pymcts.MCTS_tree(pymcts.SerializedPythonState(Node(search, history)))
            self.tree.batch_size = 8
            self.tree.num_search_threads = 1
            self.noise = search.sample_noise(self.samples)

    @property
    def finished(self):
        return self.tree is None

    def promote(self, history, context):
        if (self.finished or context != self.context or len(history) == DRAFT_LENGTH
                or len(history) != len(self.history) + 1 or history[:-1] != self.history):
            return False
        hero = history[-1]
        for child in self.tree.root.get_children():
            move = child.get_move()
            if int(move.sprint()) != hero:
                continue
            self.tree.advance_tree(move)
            self.history = history
            self.search.root_turn = len(history)
            self.inherited_visits = self.tree.root.visit_count
            self.estimates = {None: self.estimates[hero]} if hero in self.estimates else {}
            self.started = time.perf_counter()
            return True
        return False

    def advance(self):
        search, history, tree = self.search, self.history, self.tree
        if self.finished:
            return self.result(search.values([history], samples=1)[0], [], 0, 0)

        previous = tree.root.visit_count
        tree.grow_tree(self.iterations, self.seconds, c=1.414)
        action, team = search.schedule[len(history)]
        perspective = team if action == "pick" else 1 - team
        children = [child for child in tree.root.get_children() if child.visit_count]
        direction = 1 if team == 0 else -1
        ranked = sorted(children, key=lambda child: (child.visit_count, direction * child.score / child.visit_count,
                                                     child.prior_probability), reverse=True)
        choices = [(int(child.get_move().sprint()), child.visit_count) for child in ranked[:10]]
        if len(choices) < 10:
            with torch.inference_mode():
                turn = torch.tensor([len(history)], device=search.device)
                scores, heroes = search.model.policy_logits(search.drafts([history]), turn, search.patch).topk(
                    min(10, len(search.moves)))
                chosen = {hero for hero, _ in choices}
                choices.extend((hero, 0) for hero, score in zip(heroes[0].tolist(), scores[0].tolist(), strict=True)
                               if hero not in chosen and score != float("-inf"))
                choices = choices[:10]
        unseen = [hero for hero in [None, *(hero for hero, _ in choices)] if hero not in self.estimates]
        if unseen:
            continuations = [history if hero is None else (*history, hero) for hero in unseen]
            values = search.values(continuations, samples=self.samples, noise=self.noise)
            self.estimates.update(zip(unseen, values, strict=True))
        radiant = self.estimates[None]
        recommendations = []
        for hero, visits in choices:
            probability = self.estimates[hero]
            base = radiant if perspective == 0 else 1 - radiant
            after = probability if perspective == 0 else 1 - probability
            recommendations.append({"hero": search.model.hero_api_ids[hero - 1], "visits": visits,
                                    "team": perspective, "after": after, "delta_pp": 100 * (after - base)})
        visits = tree.root.visit_count
        return self.result(radiant, recommendations, visits, visits - previous)

    def result(self, radiant, recommendations, visits, added):
        return {"radiant": radiant, "dire": 1 - radiant, "recommendations": recommendations, "visits": visits,
                "visits_added": added, "seconds": time.perf_counter() - self.started,
                "inherited_visits": self.inherited_visits, "roster_used": self.roster_used}
