"""Regression coverage for draft inference, validation, and persistence."""

import importlib
import json
import sys
from unittest.mock import AsyncMock, Mock

import pytest
import torch

from dota2drafter.config import OutputConfig, PipelineConfig
from dota2drafter.dataset.builder import DatasetBuilder
from dota2drafter.embeddings.data_extractor import DataExtractor
from dota2drafter.embeddings.pretrainer import train_embeddings
from dota2drafter.embeddings.train_rgcn import train_rgcn
from dota2drafter.main import _process_match, _process_pending_matches
from dota2drafter.models.match_network import MatchNetwork
from dota2drafter.processor.tensor_transformer import ProcessedMatch
from dota2drafter.search.mcts_agent import Dota2DraftAgent
from dota2drafter.search.state import DRAFT_SCHEDULE, DraftMove, DraftState
from dota2drafter.state import StateDatabase
from dota2drafter.training.transformer_trainer import (
    PlayerComfortDataset,
    TrainingConfig,
    TransformerTrainer,
)
from scripts import evaluate_draft, interactive_draft


def make_model(num_heroes=120, nhead=2, num_patches=30):
    return MatchNetwork(
        d_model=8, nhead=nhead, num_layers=1, dim_feedforward=16, dropout=0.0,
        num_heroes=num_heroes, player_input_dim=10, num_patches=num_patches,
    ).eval()


class FixedModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.policy_inputs = []

    def forward(self, drafts, comfort):
        self.policy_inputs.append(drafts.clone())
        scores = torch.arange(121, dtype=torch.float32).expand(len(drafts), 24, -1)
        return torch.zeros(len(drafts)), scores

    def predict_proba(self, drafts, comfort):
        return torch.full((len(drafts),), 0.5)


def test_search_encodes_the_next_policy_action():
    model = FixedModel()
    moves = [DraftMove(i + 1, kind == "pick", team, i)
             for i, (kind, team) in enumerate(DRAFT_SCHEDULE[:7])]
    state = DraftState(model, torch.zeros(10, 10), initial_actions=moves)
    state.get_action_probabilities()
    assert model.policy_inputs[0][0, 7].tolist() == [1.0, 1.0, -1.0, 7.0]


def test_policy_can_attend_to_beginning_of_empty_draft(monkeypatch):
    model = make_model()
    decoder = model.match_network.transformer_decoder
    original = decoder.forward
    masks = []

    def capture(*args, **kwargs):
        masks.append(kwargs["tgt_key_padding_mask"])
        return original(*args, **kwargs)

    monkeypatch.setattr(decoder, "forward", capture)
    state = DraftState(model, torch.zeros(10, 10))
    priors = state.get_action_probabilities()
    assert not masks[0][0, 0]
    assert sum(p for p in priors if p > 0) == pytest.approx(1.0)


def test_candidate_cap_prunes_the_native_tree_but_keeps_other_moves_legal():
    agent = Dota2DraftAgent(FixedModel(), torch.zeros(10, 10), max_iterations=2,
                            max_seconds=2, max_candidates=3)
    agent.search()
    assert len(agent.agent.tree.root.get_children()) == 3
    manual = agent.state.actions_to_try()[0]
    agent.update_state(manual)
    assert agent.state.actions == [manual]


def test_recommendation_search_uses_requested_batch_threads_and_fractional_time():
    model = FixedModel()
    agent = Dota2DraftAgent(model, torch.zeros(10, 10), max_iterations=4, max_seconds=0.75,
                            batch_size=1, num_search_threads=2, max_candidates=4)
    assert agent.search()
    assert agent.agent.tree.num_search_threads == 2
    assert agent.agent.tree.batch_size == 1
    assert max(len(batch) for batch in model.policy_inputs) == 1


def test_unvisited_recommendations_show_no_win_estimate_and_follow_priors():
    agent = Dota2DraftAgent(FixedModel(), torch.zeros(10, 10), max_iterations=1,
                            max_seconds=2, max_candidates=3)
    recommendations = agent.search()
    assert [rec.move.hero_id for rec in recommendations] == [120, 119, 118]
    assert all(rec.win_probability is None for rec in recommendations)
    assert agent.get_principal_variation()[0] == recommendations[0].move
    fresh_agent = Dota2DraftAgent(FixedModel(), torch.zeros(10, 10), max_iterations=1,
                                  max_seconds=2, max_candidates=3)
    assert fresh_agent.genmove() == recommendations[0].move


def test_draft_rejects_duplicate_and_out_of_turn_moves():
    state = DraftState(FixedModel(), torch.zeros(10, 10))
    first = state.actions_to_try()[0]
    next_state = state.next_state(first)
    duplicate = DraftMove(first.hero_id, False, 1, 1)
    with pytest.raises(ValueError):
        next_state.next_state(duplicate)
    with pytest.raises(ValueError):
        state.next_state(DraftMove(2, False, 0, 0))


def test_draft_supports_either_first_pick_side():
    state = DraftState(FixedModel(), torch.zeros(10, 10), first_pick_team=0)
    assert state.actions_to_try()[0].team == 0
    assert state.clone().next_state(state.actions_to_try()[0]).actions_to_try()[0].team == 0


def test_calibration_applies_to_direct_and_batched_probabilities(monkeypatch):
    model = make_model()
    model.match_network.temperature = 2.0
    monkeypatch.setattr(model.match_network, "forward", lambda x, *_a, **_kw: (
        torch.full((len(x),), 2.0), torch.zeros(len(x), 24, 121),
    ))
    state = DraftState(model, torch.zeros(10, 10))
    expected = torch.sigmoid(torch.tensor(1.0)).item()
    assert state.rollout() == pytest.approx(expected)
    assert state.evaluate_batch([state])[0][0] == pytest.approx(expected)


def test_best_model_checkpoint_loads_without_an_optimizer(tmp_path):
    model = make_model()
    checkpoint = tmp_path / "best_model.pt"
    torch.save({"model_state": model.state_dict(), "temperature": 2.0}, checkpoint)
    trainer = TransformerTrainer(make_model(), TrainingConfig(device="cpu"))
    trainer.load_checkpoint(checkpoint)
    assert trainer.model.match_network.temperature == 2.0


def test_standalone_evaluator_restores_head_count_and_calibration(tmp_path, monkeypatch):
    model = make_model(12, nhead=2)
    torch.save({"model_state": model.state_dict(), "temperature": 2.0,
                "model_config": {"nhead": 2}}, tmp_path / "best.pt")
    mapping = {str(i): f"Hero {i}" for i in range(1, 13)}
    (tmp_path / "hero_indexer.json").write_text(json.dumps(mapping), encoding="utf-8")
    (tmp_path / "heroes.json").write_text(json.dumps(mapping), encoding="utf-8")
    torch.save({1: torch.zeros(10)}, tmp_path / "comfort.pt")
    observed = []

    def probability(self, drafts, comfort, patch_ids=None):
        observed.append((self.match_network.transformer_decoder.layers[0].self_attn.num_heads,
                         getattr(self.match_network, "temperature", 1.0), patch_ids.item()))
        return torch.full((len(drafts),), 0.5)

    monkeypatch.setattr(MatchNetwork, "predict_proba", probability)
    evaluate_draft.evaluate_draft(
        list(range(1, 6)), list(range(6, 11)), data_dir=str(tmp_path),
        checkpoint_path=str(tmp_path / "best.pt"), hero_mapping_path=str(tmp_path / "heroes.json"),
        comfort_path=str(tmp_path / "comfort.pt"), device="cpu",
    )
    assert observed == [(2, 2.0, 24)]


def sample_draft():
    return torch.tensor([[kind == "pick", team, i + 1, i]
                         for i, (kind, team) in enumerate(DRAFT_SCHEDULE)], dtype=torch.float32)


@pytest.mark.parametrize("mode", ["interactive", "predict"])
def test_cli_serves_checkpoint_without_rebuilding_its_graph(mode, tmp_path, monkeypatch):
    model = make_model()
    torch.save({"model_state": model.state_dict(), "model_config": {"nhead": 2}},
               tmp_path / "best_model.pt")
    mapping = {str(i): f"Hero {i}" for i in range(1, 121)}
    (tmp_path / "hero_indexer.json").write_text(json.dumps(mapping), encoding="utf-8")
    (tmp_path / "heroes.json").write_text(json.dumps(mapping), encoding="utf-8")
    torch.save({1: torch.zeros(10)}, tmp_path / "comfort.pt")
    torch.save({"x": sample_draft().unsqueeze(0), "y": torch.ones(1), "match_ids": ["400"],
                "radiant_players": [[0] * 5], "dire_players": [[0] * 5]},
               tmp_path / "drafts_batch_00001.pt")
    args = ["draft", "--device", "cpu", "--checkpoint_dir", str(tmp_path), "--data_dir",
            str(tmp_path), "--rgcn_path", str(tmp_path / "missing-rgcn.pt"), "--comfort_path",
            str(tmp_path / "comfort.pt"), "--d_model", "8", "--num_layers", "1",
            "--dim_feedforward", "16", "--num_heroes", "120", "--nhead", "2"]
    if mode == "interactive":
        args += ["--hero_mapping", str(tmp_path / "heroes.json"), "--max_iterations", "1"]
        monkeypatch.setattr(sys, "argv", args)
        monkeypatch.setattr(interactive_draft.console, "input", Mock(side_effect=["2", "0", "n", "q"]))
        original_forward = MatchNetwork.forward
        observed_patches = []

        def record_patch(self, drafts, comfort, patch_ids=None):
            observed_patches.extend(patch_ids.tolist())
            return original_forward(self, drafts, comfort, patch_ids=patch_ids)

        monkeypatch.setattr(MatchNetwork, "forward", record_patch)
        with pytest.raises(SystemExit) as stopped:
            interactive_draft.main()
        assert stopped.value.code == 0
        assert observed_patches and set(observed_patches) == {24}
    else:
        monkeypatch.setattr(sys, "argv", args + ["--mode", "predict"])
        importlib.import_module("scripts.04_train_transformer").main()


def test_stage_two_freezes_the_shared_critic_patch_embedding(tmp_path, monkeypatch):
    monkeypatch.setattr("dota2drafter.training.transformer_trainer._get_wandb", lambda: None)
    model = make_model()
    trainer = TransformerTrainer(model, TrainingConfig(
        device="cpu", num_epochs=1, batch_size=4, checkpoint_dir=tmp_path, augment=False,
    ))
    table = model.match_network.joint_embedding.w_patch.weight
    before = table.detach().clone()
    trainer.train_stage_2([sample_draft()] * 4, [torch.tensor([0.0])] * 4,
                          [[0] * 5] * 4, [[0] * 5] * 4,
                          patch_ids=[torch.tensor(1)] * 4)
    assert not table.requires_grad
    torch.testing.assert_close(table, before, atol=0, rtol=0)


def test_missing_historical_comfort_does_not_use_career_statistics():
    dataset = PlayerComfortDataset(
        [sample_draft()], [torch.tensor([1.0])], [[1] * 5], [[1] * 5],
        player_comfort_map={1: torch.ones(10)}, player_input_dim=10, match_ids=["400"],
    )
    comfort = dataset[0][1]
    torch.testing.assert_close(comfort[:, :5], torch.zeros(10, 5))
    torch.testing.assert_close(comfort[:, 5:], torch.full((10, 5), 0.5))


@pytest.mark.parametrize("train", [train_embeddings, train_rgcn])
def test_embedding_training_excludes_held_out_matches_and_later_pubs(tmp_path, monkeypatch, train):
    torch.save({"x": sample_draft().repeat(5, 1, 1), "y": torch.ones(5),
                "match_ids": ["100", "200", "300", "400", "500"],
                "patch_ids": torch.ones(5, dtype=torch.long)}, tmp_path / "drafts_batch_00001.pt")
    torch.save({"x": sample_draft().repeat(2, 1, 1), "y": torch.ones(2),
                "match_ids": ["350", "450"],
                "patch_ids": torch.ones(2, dtype=torch.long)}, tmp_path / "games_batch_00001.pt")

    class GraphReached(Exception):
        pass

    def inspect_graph(self, batches, **kwargs):
        ids = {mid for batch in batches for mid in batch["match_ids"]}
        assert ids == {"100", "200", "300", "350"}
        raise GraphReached

    monkeypatch.setattr(DataExtractor, "build_pruned_hero_graph", inspect_graph)
    kwargs = {"frozen_embeddings_path": tmp_path / "frozen.pt"} if train is train_rgcn else {}
    with pytest.raises(GraphReached):
        train(tmp_path, output_file=tmp_path / "output.pt", device="cpu", **kwargs)


@pytest.mark.asyncio
async def test_ingestion_keeps_buffered_matches_pending(tmp_path):
    state = StateDatabase(tmp_path / "state.db")
    state.upsert_matches([("400", "pending", None)])
    builder = DatasetBuilder(OutputConfig(directory=str(tmp_path), chunk_size=20),
                             on_commit=state.mark_completed_batch)
    match = ProcessedMatch(sample_draft(), torch.tensor([1.0]), "400")
    stratz = Mock(fetch_match_details=AsyncMock(return_value={"draft": {"picksBans": []},
                                                              "radiantWin": True}))
    transformer = Mock(transform=Mock(return_value=match))
    assert await _process_match("400", stratz, Mock(), transformer, state, builder) == "processed"
    assert not list(tmp_path.glob("drafts_batch_*.pt"))
    assert state.get_pending_count() == 1
    builder.flush()
    assert state.get_stats()["completed"] == 1


@pytest.mark.asyncio
async def test_ingestion_recovers_a_published_batch_without_fetching_again(tmp_path):
    config = PipelineConfig(output=OutputConfig(directory=str(tmp_path), chunk_size=2))
    state = StateDatabase(tmp_path / "state.db")
    state.upsert_matches([("400", "pending", None)])
    interrupted = DatasetBuilder(config.output)
    interrupted.add(ProcessedMatch(sample_draft(), torch.tensor([1.0]), "400"))
    interrupted.flush()

    restarted = DatasetBuilder(config.output, on_commit=state.mark_completed_batch)
    stratz = Mock(fetch_match_details=AsyncMock(return_value=None))
    opendota = Mock(fetch_match=AsyncMock(return_value=None))
    await _process_pending_matches(stratz, opendota, state, Mock(), restarted, config)
    stratz.fetch_match_details.assert_not_called()
    assert state.get_stats()["completed"] == 1
    assert len(list(tmp_path.glob("drafts_batch_*.pt"))) == 1


def test_failed_batch_write_does_not_publish_a_partial_file(tmp_path, monkeypatch):
    builder = DatasetBuilder(OutputConfig(directory=str(tmp_path), chunk_size=2))
    builder.add(ProcessedMatch(sample_draft(), torch.tensor([1.0]), "400"))

    def fail_save(dataset, destination):
        if hasattr(destination, "write"):
            destination.write(b"partial batch")
        else:
            with open(destination, "wb") as file:
                file.write(b"partial batch")
        raise OSError("storage failure")

    monkeypatch.setattr(torch, "save", fail_save)
    with pytest.raises(OSError, match="storage failure"):
        builder.flush()
    assert not list(tmp_path.glob("drafts_batch_*.pt"))
    assert builder.get_stats()["buffer_size"] == 1
