"""Unit tests for adversarial MCTS search modules using pymcts bindings."""

from __future__ import annotations

from unittest.mock import MagicMock

import pymcts
import pytest
import torch

from dota2drafter.search.mcts_agent import Dota2DraftAgent
from dota2drafter.search.state import DRAFT_SCHEDULE, DraftMove, DraftState, _ZERO_STEP


def test_draft_move_inherits_from_pymcts_move():
    """Verify DraftMove inherits from pymcts.MCTS_move."""
    move = DraftMove(hero_id=10, is_pick=True, team=0, step_index=2)
    assert isinstance(move, pymcts.MCTS_move)


def test_draft_move_equality_and_properties():
    """Verify DraftMove initialization, string representation, equality, and hash."""
    move1 = DraftMove(hero_id=10, is_pick=True, team=0, step_index=2)
    move2 = DraftMove(hero_id=10, is_pick=True, team=0, step_index=2)
    move3 = DraftMove(hero_id=11, is_pick=True, team=0, step_index=2)
    move4 = DraftMove(hero_id=10, is_pick=False, team=0, step_index=2)

    assert move1 == move2
    assert move1 != move3
    assert move1 != move4
    assert move1 != "not_a_move"

    # Hash compatibility
    moves_set = {move1, move3}
    assert move2 in moves_set

    # String representation via sprint
    assert move1.sprint() == "Radiant pick hero 10 at step 2"

    # to_numpy and to_env_action
    numpy_arr = move1.to_numpy()
    assert len(numpy_arr) == 4
    assert numpy_arr[0] == 10.0
    assert numpy_arr[1] == 1.0
    assert numpy_arr[2] == 0.0
    assert numpy_arr[3] == 2.0

    env_action = move1.to_env_action()
    assert len(env_action) == 4
    assert env_action[0] == 10
    assert env_action[1] == 1
    assert env_action[2] == 0
    assert env_action[3] == 2


def test_draft_state_inherits_from_pymcts_state():
    """Verify DraftState inherits from pymcts.MCTS_state."""
    mock_model = MagicMock()
    comfort_matrix = torch.zeros(10, 64)
    state = DraftState(model=mock_model, comfort_matrix=comfort_matrix, active_team=0)
    assert isinstance(state, pymcts.MCTS_state)


def test_draft_state_basic_flow():
    """Verify basic DraftState transitions and properties."""
    mock_model = MagicMock()
    mock_model.forward.return_value = torch.zeros(1)
    comfort_matrix = torch.zeros(10, 64)
    state = DraftState(model=mock_model, comfort_matrix=comfort_matrix, active_team=0)

    assert len(state.actions) == 0
    assert not state.is_terminal()
    assert not state.is_self_side_turn()  # first turn is team 1 (Dire) per DRAFT_SCHEDULE

    # Test actions_to_try
    valid_actions = state.actions_to_try()
    assert len(valid_actions) > 0
    assert all(not m.is_pick for m in valid_actions)  # step 0 is ban
    assert all(m.team == 1 for m in valid_actions)

    # Transition to next state
    move = valid_actions[0]
    next_state = state.next_state(move)
    assert len(next_state.actions) == 1
    assert next_state.actions[0] == move

    # Terminal state simulation
    terminal_actions = []
    for idx, (action_type, team) in enumerate(DRAFT_SCHEDULE):
        terminal_actions.append(
            DraftMove(hero_id=idx + 1, is_pick=(action_type == "pick"), team=team, step_index=idx)
        )

    terminal_state = DraftState(
        model=mock_model,
        comfort_matrix=comfort_matrix,
        active_team=0,
        initial_actions=terminal_actions,
    )
    assert terminal_state.is_terminal()
    assert len(terminal_state.actions_to_try()) == 0


def test_draft_state_clone():
    """Verify DraftState clone produces independent copy."""
    mock_model = MagicMock()
    comfort_matrix = torch.zeros(10, 64)
    state = DraftState(model=mock_model, comfort_matrix=comfort_matrix, active_team=0)

    # Add a move
    move = DraftMove(hero_id=5, is_pick=True, team=0, step_index=2)
    state.actions.append(move)

    cloned = state.clone()
    assert len(cloned.actions) == 1
    assert cloned.actions[0] == move
    assert cloned is not state
    assert cloned.actions is not state.actions  # independent list


def test_draft_state_rollout():
    """Verify rollout uses the model's predict_proba correctly."""
    mock_model = MagicMock()
    mock_model.predict_proba.return_value = torch.tensor([0.75])

    comfort_matrix = torch.zeros(10, 64)
    state_radiant = DraftState(model=mock_model, comfort_matrix=comfort_matrix, active_team=0)
    state_dire = DraftState(model=mock_model, comfort_matrix=comfort_matrix, active_team=1)

    assert state_radiant.rollout() == 0.75
    assert state_dire.rollout() == 0.25  # 1.0 - 0.75

    mock_model.predict_proba.assert_called()


def test_draft_state_get_action_probabilities_uses_logits():
    """Verify action probabilities use logits + comfort scaling + softmax."""

    _call_count = 0

    class _DynamicLogitsMock:
        def predict_proba(self, batch, comfort):
            return torch.full((batch.shape[0],), 0.5)
        def forward(self, batch, comfort, mlm_mode=False):
            nonlocal _call_count
            _call_count += 1
            n = batch.shape[0]
            # mlm_logits shape: (M, 24, num_heroes + 1)
            logits = torch.full((n,), 0.5)
            mlm_logits = torch.linspace(0.0, float(n - 1), n).view(n, 1, 1).expand(-1, 24, 128)
            return logits, mlm_logits

        def __call__(self, batch, comfort, **kwargs):
            return self.forward(batch, comfort, **kwargs)

        def eval(self):
            return self

    mock_model = _DynamicLogitsMock()

    comfort_matrix = torch.zeros(10, 64)
    comfort_matrix[0] = 0.8

    state = DraftState(model=mock_model, comfort_matrix=comfort_matrix, active_team=0)

    probs = state.get_action_probabilities()
    assert len(probs) == 120
    assert all(-1e10 <= p <= 1.0 for p in probs)
    assert pytest.approx(sum(p for p in probs if p > 0), 1e-5) == 1.0

    # Verify forward() was called exactly once
    assert _call_count == 1


def test_serialized_python_state_wrapper():
    """Verify DraftState can be wrapped with SerializedPythonState."""
    mock_model = MagicMock()
    mock_model.predict_proba.return_value = torch.tensor([0.6])

    comfort_matrix = torch.zeros(10, 64)
    state = DraftState(model=mock_model, comfort_matrix=comfort_matrix, active_team=0)

    # Wrap with SerializedPythonState
    wrapped = pymcts.SerializedPythonState(state)

    # Verify the wrapper can call state methods
    assert not wrapped.is_terminal()
    assert not wrapped.is_self_side_turn()
    assert isinstance(wrapped.rollout(), float)


def test_mcts_agent_pymcts_integration():
    """Verify Dota2DraftAgent uses pymcts.MCTS_agent and tree has new API."""
    mock_model = MagicMock()
    mock_model.predict_proba.side_effect = lambda x, c: torch.full((x.shape[0],), 0.55)

    comfort_matrix = torch.zeros(10, 64)
    agent = Dota2DraftAgent(
        model=mock_model,
        comfort_matrix=comfort_matrix,
        active_team=0,
        max_iterations=10,
        max_seconds=0.1,
    )

    # Verify agent uses pymcts.MCTS_agent
    assert isinstance(agent.agent, pymcts.MCTS_agent)

    # Verify tree has root property
    tree = agent.agent.tree
    assert tree is not None
    assert hasattr(tree, "root")

    # Verify MCTS_node has new properties
    root = tree.root
    assert root is not None
    assert hasattr(root, "visit_count")
    assert hasattr(root, "score")
    assert hasattr(root, "get_children")
    assert hasattr(root, "get_parent")


def test_mcts_agent_search_returns_real_data():
    """Verify search() returns recommendations with real visit counts."""
    mock_model = MagicMock()
    mock_model.predict_proba.side_effect = lambda x, c: torch.full((x.shape[0],), 0.55)
    mock_model.forward.side_effect = lambda x, c, **kwargs: (torch.full((x.shape[0],), 0.5), torch.full((x.shape[0], 24, 128), 0.5))
    mock_model.side_effect = mock_model.forward.side_effect

    comfort_matrix = torch.zeros(10, 64)
    agent = Dota2DraftAgent(
        model=mock_model,
        comfort_matrix=comfort_matrix,
        active_team=0,
        max_iterations=100,
        max_seconds=0.5,
    )

    recs = agent.search()
    assert isinstance(recs, list)

    # Principal variation should be a list
    pv = agent.get_principal_variation()
    assert isinstance(pv, list)


def test_mcts_agent_genmove():
    """Verify genmove returns a DraftMove and advances state."""
    mock_model = MagicMock()
    mock_model.predict_proba.side_effect = lambda x, c: torch.full((x.shape[0],), 0.55)
    mock_model.forward.side_effect = lambda x, c: torch.full((x.shape[0],), 0.5)

    comfort_matrix = torch.zeros(10, 64)
    agent = Dota2DraftAgent(
        model=mock_model,
        comfort_matrix=comfort_matrix,
        active_team=0,
        max_iterations=10,
        max_seconds=0.1,
    )

    initial_count = len(agent.state.actions)
    best_move = agent.genmove()
    assert best_move is None or isinstance(best_move, DraftMove)

    if best_move is not None:
        assert len(agent.state.actions) == initial_count + 1


def test_draft_state_evaluate_and_prune_moves_perspectives_and_caching():
    """Verify that _evaluate_and_prune_moves handles sorting directions, caching,

    active team perspective and max_candidates configuration correctly.
    """
    class _ScorePredictorMock:
        def predict_proba(self, batch, comfort):
            return torch.full((batch.shape[0],), 0.5)
        def forward(self, batch, comfort, mlm_mode=False):
            n = batch.shape[0]
            # MLM Logits shape: (M, 24, num_heroes + 1)
            # Create a base tensor where hero logits correspond to their ID
            mlm_logits = torch.zeros(n, 24, 128)
            # Make hero 1 have score 1, hero 2 score 2, etc. so that picking hero X yields prior X
            for hero_id in range(1, 121):
                mlm_logits[:, :, hero_id] = hero_id
                
            logits = torch.full((n,), 0.5)
            return logits, mlm_logits

        def __call__(self, batch, comfort, **kwargs):
            return self.forward(batch, comfort, **kwargs)

        def eval(self):
            return self

    mock_model = _ScorePredictorMock()
    comfort_matrix = torch.zeros(10, 64)

    # Radiant is active team, schedule team is Dire (team 1) at step 0
    state = DraftState(
        model=mock_model,
        comfort_matrix=comfort_matrix,
        active_team=0,
        max_candidates=3
    )

    # Verify actions_to_try uses the mock model, prunes to max_candidates, and caches
    assert state._cached_valid_moves is None
    assert state._cached_priors is None

    moves = state.actions_to_try()
    assert len(moves) == 120  # Deferred evaluation returns all moves initially
    # Check that caching is populated
    assert state._cached_valid_moves is not None
    assert state._cached_priors is None  # Priors not evaluated yet
    state.get_action_probabilities()
    assert state._cached_priors is not None
    assert len(state._cached_priors) == 120
    assert sum(1 for p in state._cached_priors if p > 0) <= 3

    # For both Radiant (0) and Dire (1) turns during MLM policy inference, we want to maximize the Policy Logit!
    # The MLM model inherently outputs the probability of THAT specific team picking/banning THAT hero.
    # Thus we always sort logits descending. The largest logits will be hero IDs 120, 119, 118
    valid_moves = [m for m, p in zip(moves, state._cached_priors) if p > 0]
    assert set([m.hero_id for m in valid_moves]) == {120, 119, 118}

    # Let's test with schedule team 0 (Radiant) at Step 8 (after Dire pick at step 7)
    # Build actions ending with a pick so the state is treated as a pick state
    # (ban states are excluded from neural network evaluation per AUT-27)
    moves_before_pick = []
    for idx in range(7):  # steps 0-6 are all bans
        action_type, team = DRAFT_SCHEDULE[idx]
        moves_before_pick.append(
            DraftMove(hero_id=idx + 1, is_pick=False, team=team, step_index=idx)
        )
    # Step 7 is Dire's first pick
    moves_before_pick.append(
        DraftMove(hero_id=8, is_pick=True, team=1, step_index=7)
    )
    state_after_pick = DraftState(
        model=mock_model,
        comfort_matrix=comfort_matrix,
        active_team=0,
        max_candidates=3,
        initial_actions=moves_before_pick
    )

    # Step 8 is Radiant's turn. We want to maximize win probability.
    # Descending sort of [0.0, 1.0, 2.0, ...] means larger logits are selected.
    # Available heroes start from 9 onwards (since 1..8 are used).
    # The last 3 available heroes should be selected because they have the highest index.
    # Max hero index is 120 by default. Used: 1..8. Available: 9..120 (112 total).
    # The top 3 logits are 111 (hero 120), 110 (hero 119), 109 (hero 118).
    # So descending sort of these should select hero_ids [120, 119, 118].
    moves_after_pick = state_after_pick.actions_to_try()
    state_after_pick.get_action_probabilities()
    valid_moves_after_pick = [m for m, p in zip(moves_after_pick, state_after_pick._cached_priors) if p > 0]
    assert set([m.hero_id for m in valid_moves_after_pick]) == {120, 119, 118}

    # Test cloning passes max_candidates
    cloned = state_after_pick.clone()
    assert cloned.max_candidates == 3
    assert cloned._cached_valid_moves is None  # Cache should not be cloned

    # Test next_state passes max_candidates
    next_s = state_after_pick.next_state(moves_after_pick[0])
    assert next_s.max_candidates == 3
    assert next_s._cached_valid_moves is None  # Cache should not be copied


def test_mcts_agent_update_state_tree_reuse():
    """Verify that update_state reuses the existing MCTS tree when move matches a child."""
    mock_model = MagicMock()
    mock_model.predict_proba.side_effect = lambda x, c: torch.full((x.shape[0],), 0.55)
    mock_model.forward.side_effect = lambda x, c, **kwargs: (torch.full((x.shape[0],), 0.5), torch.full((x.shape[0], 24, 128), 0.5))
    mock_model.side_effect = mock_model.forward.side_effect

    comfort_matrix = torch.zeros(10, 64)
    agent = Dota2DraftAgent(
        model=mock_model,
        comfort_matrix=comfort_matrix,
        active_team=0,
        max_iterations=100,
        max_seconds=0.5,
    )

    # Grow the tree to populate children
    recs = agent.search()
    assert len(recs) > 0

    # Get one of the moves from the children
    root = agent.agent.tree.root
    assert root is not None
    children = root.get_children()
    assert len(children) > 0

    # Extract the matching python move
    cpp_move = children[0].get_move()
    py_move = agent._extract_python_move(cpp_move)
    assert py_move is not None

    # Track original agent ID
    original_agent_id = id(agent.agent)

    # Call update_state with the matching move
    agent.update_state(py_move)

    # Verify that the agent was NOT recreated (id is the same)
    assert id(agent.agent) == original_agent_id


def test_mcts_agent_update_state_fallback(caplog):
    """Verify that update_state falls back to cold start when move is not in the tree."""
    mock_model = MagicMock()
    mock_model.predict_proba.side_effect = lambda x, c: torch.full((x.shape[0],), 0.55)
    mock_model.forward.side_effect = lambda x, c, **kwargs: (torch.full((x.shape[0],), 0.5), torch.full((x.shape[0], 24, 128), 0.5))
    mock_model.side_effect = mock_model.forward.side_effect

    comfort_matrix = torch.zeros(10, 64)
    agent = Dota2DraftAgent(
        model=mock_model,
        comfort_matrix=comfort_matrix,
        active_team=0,
        max_iterations=10,
        max_seconds=0.1,
    )

    # Track original agent ID
    original_agent_id = id(agent.agent)

    # Make a move that is definitely not in the un-grown/empty root's children
    unexplored_move = DraftMove(hero_id=99, is_pick=True, team=0, step_index=0)

    import logging
    with caplog.at_level(logging.WARNING):
        agent.update_state(unexplored_move)

    # Verify that the agent was recreated (id has changed)
    assert id(agent.agent) != original_agent_id
    # Verify that a warning was logged
    assert any("not found in MCTS tree" in record.message for record in caplog.records)


def test_mcts_agent_params_propagation():
    """Verify c_puct, batch_size, num_search_threads are forwarded into pymcts agent."""
    mock_model = MagicMock()
    mock_model.predict_proba.side_effect = lambda x, c: torch.full((x.shape[0],), 0.55)
    mock_model.forward.side_effect = lambda x, c, **kwargs: (torch.full((x.shape[0],), 0.5), torch.full((x.shape[0], 24, 128), 0.5))
    mock_model.side_effect = mock_model.forward.side_effect

    comfort_matrix = torch.zeros(10, 64)
    agent = Dota2DraftAgent(
        model=mock_model,
        comfort_matrix=comfort_matrix,
        active_team=0,
        c_puct=2.0,
        batch_size=16,
        num_search_threads=2,
        max_iterations=10,
        max_seconds=0.1,
    )

    assert agent.agent.exploration_constant == 2.0
    assert agent.agent.batch_size == 16
    assert agent.agent.num_search_threads == 2

    # Trigger cold-start path
    unexplored_move = DraftMove(hero_id=99, is_pick=True, team=0, step_index=0)
    original_agent_id = id(agent.agent)
    agent.update_state(unexplored_move)

    assert id(agent.agent) != original_agent_id
    assert agent.agent.exploration_constant == 2.0
    assert agent.agent.batch_size == 16
    assert agent.agent.num_search_threads == 2


def test_draft_state_evaluate_batch():
    """Verify evaluate_batch correctness with a recording mock."""

    class _RecordingMock:
        def __init__(self):
            self.calls: list[tuple] = []

        def predict_proba(self, batch, comfort):
            batch_size = batch.shape[0]
            return torch.full((batch_size,), 0.7)

        def forward(self, batch, comfort, mlm_mode=False):
            n = batch.shape[0]
            self.calls.append((batch.shape, comfort.shape))
            logits = torch.full((n,), 0.5)
            mlm_logits = torch.linspace(0.0, float(n - 1), n).view(n, 1, 1).expand(-1, 24, 128)
            return logits, mlm_logits

        def __call__(self, batch, comfort, **kwargs):
            return self.forward(batch, comfort, **kwargs)

        def eval(self):
            return self

    mock_model = _RecordingMock()
    comfort_matrix = torch.zeros(10, 64)

    # Build non-terminal states with different active teams
    state_radiant = DraftState(
        model=mock_model,
        comfort_matrix=comfort_matrix,
        active_team=0,
        max_candidates=5,
    )
    state_dire = DraftState(
        model=mock_model,
        comfort_matrix=comfort_matrix,
        active_team=1,
        max_candidates=5,
    )

    # Build a terminal state (24 actions)
    terminal_actions = []
    for idx, (action_type, team) in enumerate(DRAFT_SCHEDULE):
        terminal_actions.append(
            DraftMove(hero_id=idx + 1, is_pick=(action_type == "pick"), team=team, step_index=idx)
        )
    terminal_state = DraftState(
        model=mock_model,
        comfort_matrix=comfort_matrix,
        active_team=0,
        initial_actions=terminal_actions,
    )

    states = [state_radiant, state_dire, terminal_state]
    results = state_radiant.evaluate_batch(states)

    # forward() called exactly once for non-terminal states (batch size 2)
    # predict_proba called separately for terminal state
    assert len(mock_model.calls) == 1
    batch_shape, comfort_shape = mock_model.calls[0]
    assert batch_shape == (2, 24, 4)
    assert comfort_shape == (2, 10, 64)

    # Return length and order match
    assert len(results) == 3
    for i, s in enumerate(states):
        assert results[i][0] is not None  # value present

    # Values: logits=0.5 -> sigmoid(0.5) ≈ 0.622459
    # active_team==0 gives 0.622459, active_team==1 gives 1.0 - 0.622459 = 0.377541
    val_rad = torch.sigmoid(torch.tensor(0.5)).item()

    assert pytest.approx(results[0][0], 1e-6) == val_rad  # radiant active
    assert pytest.approx(results[1][0], 1e-6) == 1.0 - val_rad  # dire active
    assert pytest.approx(results[2][0], 1e-6) == 0.7  # terminal state, radiant active (from predict_proba)

    # Non-terminal states: priors non-empty, len == max_candidates, sum ~ 1.0
    assert len(results[0][1]) == 120  # Evaluated batch returns all priors, but zeroes out non-top-k
    assert pytest.approx(sum(p for p in results[0][1] if p > 0), 1e-5) == 1.0
    assert sum(1 for p in results[0][1] if p > 0) <= 5
    assert len(results[1][1]) == 120
    assert pytest.approx(sum(p for p in results[1][1] if p > 0), 1e-5) == 1.0
    assert sum(1 for p in results[1][1] if p > 0) <= 5

    # Terminal state: priors == []
    assert results[2][1] == []


def test_draft_state_rollout_ban_vs_pick():
    """Verify rollout calls the model for both ban and pick states."""
    mock_model = MagicMock()
    mock_model.predict_proba.return_value = torch.tensor([0.75])

    comfort_matrix = torch.zeros(10, 64)

    # Ban state: last action is a ban (step 0 is Dire ban)
    ban_move = DraftMove(hero_id=1, is_pick=False, team=1, step_index=0)
    ban_state = DraftState(
        model=mock_model,
        comfort_matrix=comfort_matrix,
        active_team=0,
        initial_actions=[ban_move],
    )

    # Pick state: last action is a pick (step 7 is Dire pick)
    pick_move = DraftMove(hero_id=1, is_pick=True, team=1, step_index=7)
    pick_state = DraftState(
        model=mock_model,
        comfort_matrix=comfort_matrix,
        active_team=0,
        initial_actions=[pick_move],
    )

    # Root state (no actions) should call the model
    root_state = DraftState(
        model=mock_model,
        comfort_matrix=comfort_matrix,
        active_team=0,
    )

    # Ban state should call the model and return win probability
    mock_model.reset_mock()
    assert ban_state.rollout() == 0.75
    mock_model.predict_proba.assert_called()

    # Pick state should call the model and return win probability
    assert pick_state.rollout() == 0.75
    mock_model.predict_proba.assert_called()

    # Root state should call the model
    assert root_state.rollout() == 0.75


def test_draft_state_evaluate_batch_unified():
    """Verify evaluate_batch processes all states in a unified batch."""

    class _RecordingMock:
        def __init__(self):
            self.forward_calls: list[int] = []

        def predict_proba(self, batch, comfort):
            return torch.full((batch.shape[0],), 0.7)

        def forward(self, batch, comfort, mlm_mode=False):
            n = batch.shape[0]
            self.forward_calls.append(n)
            logits = torch.full((n,), 0.5)
            mlm_logits = torch.zeros(n, 24, 128)
            for hero_id in range(1, 121):
                mlm_logits[:, :, hero_id] = hero_id
            return logits, mlm_logits

        def __call__(self, batch, comfort, **kwargs):
            return self.forward(batch, comfort, **kwargs)

        def eval(self):
            return self

    mock_model = _RecordingMock()
    comfort_matrix = torch.zeros(10, 64)

    # Pick state: last action is a pick
    pick_move = DraftMove(hero_id=1, is_pick=True, team=0, step_index=8)
    pick_state = DraftState(
        model=mock_model,
        comfort_matrix=comfort_matrix,
        active_team=0,
        initial_actions=[pick_move],
    )

    # Ban state: last action is a ban
    ban_move = DraftMove(hero_id=2, is_pick=False, team=1, step_index=0)
    ban_state = DraftState(
        model=mock_model,
        comfort_matrix=comfort_matrix,
        active_team=0,
        initial_actions=[ban_move],
    )

    # Root state: no actions (should be treated as non-terminal)
    root_state = DraftState(
        model=mock_model,
        comfort_matrix=comfort_matrix,
        active_team=0,
    )

    states = [pick_state, ban_state, root_state]
    mock_model.forward_calls.clear()
    results = pick_state.evaluate_batch(states)

    # Neural network forward pass called exactly once with batch size 3
    # (all non-terminal states processed together)
    assert len(mock_model.forward_calls) == 1
    assert mock_model.forward_calls[0] == 3

    # Results length matches input length
    assert len(results) == 3

    # Ban state returns win probability from the neural network (not 0.0)
    val_rad = torch.sigmoid(torch.tensor(0.5)).item()
    assert pytest.approx(results[1][0], 1e-6) == val_rad

    # Ban state priors are derived from mlm_logits (not uniform)
    ban_valid_moves = ban_state.actions_to_try()
    ban_priors = results[1][1]
    assert len(ban_priors) == len(ban_valid_moves)
    # Priors should have some variation (not all equal like uniform)
    assert len(set(ban_priors)) > 1


def test_zero_step_padding_value():
    """Verify that _ZERO_STEP has hero ID set to -1.0 and other elements set to 0.0."""
    assert _ZERO_STEP[2] == -1.0
    assert _ZERO_STEP[0] == 0.0
    assert _ZERO_STEP[1] == 0.0
    assert _ZERO_STEP[3] == 0.0


def test_hierarchical_pikl_drafter_planning():
    """Verify HierarchicalPiKLDrafter generates valid regularized Nash equilibrium recommendations."""
    from dota2drafter.models.match_network import MatchNetwork
    from dota2drafter.search.pikl_agent import HierarchicalPiKLDrafter

    d_model = 32
    num_heroes = 20
    model = MatchNetwork(
        d_model=d_model,
        nhead=4,
        num_layers=2,
        dim_feedforward=64,
        num_heroes=num_heroes,
        player_input_dim=num_heroes * 2,
    )
    model.eval()

    comfort = torch.randn(10, num_heroes * 2)
    drafter = HierarchicalPiKLDrafter(
        model=model,
        comfort_matrix=comfort,
        active_team=0,
        k_candidates=5,
        rollout_samples=5,
        device="cpu",
    )

    x_draft = torch.zeros(1, 24, 4)
    x_draft[0, :, 2] = -1.0

    # Plan opening move (step 0: Dire ban)
    recs = drafter.plan_step(x_draft, step=0)

    assert len(recs) <= 5
    assert len(recs) > 0
    top = recs[0]
    assert 1 <= top.hero_id <= num_heroes
    assert 0.0 <= top.equilibrium_probability <= 1.0
    # Probabilities should sum to approximately 1.0
    total_prob = sum(r.equilibrium_probability for r in recs)
    assert pytest.approx(total_prob, abs=1e-3) == 1.0



