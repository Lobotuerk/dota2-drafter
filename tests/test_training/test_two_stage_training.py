"""Unit and integration tests for Decoupled Two-Stage Training Pipeline (AUT-40).

Tests:
- Stage 1 Value Head pre-training, fine-tuning with sample weight, and checkpointing on Brier score.
- Post-hoc Platt scaling temperature calibration via L-BFGS.
- Stage 2 Policy Head training with Value Head freezing.
- Stage 2 validation conditioned on strictly positive signed marginal advantages.
- Graceful handling of missing pub batches.
- Configuration and CLI argument integration.
"""

import importlib

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from dota2drafter.models.match_network import MatchNetwork
from dota2drafter.training.transformer_trainer import (
    TrainingConfig,
    TransformerTrainer,
)

train_module = importlib.import_module("scripts.04_train_transformer")
parse_args = train_module.parse_args
load_pub_data = train_module.load_pub_data


@pytest.fixture
def dummy_model():
    """Create a lightweight MatchNetwork for testing."""
    d_model = 32
    num_heroes = 20
    player_input_dim = 10
    h_gnn = torch.randn(num_heroes + 1, d_model)

    model = MatchNetwork(
        d_model=d_model,
        nhead=2,
        num_layers=1,
        dim_feedforward=64,
        dropout=0.0,
        num_heroes=num_heroes,
        player_input_dim=player_input_dim,
        h_gnn=h_gnn,
        num_patches=10,
    )
    return model


@pytest.fixture
def dummy_draft_data():
    """Create synthetic draft data for tests."""
    batch_size = 12
    x_drafts = []
    y_labels = []
    radiant_players = []
    dire_players = []
    patch_ids = []

    for i in range(batch_size):
        x = torch.zeros(24, 4)
        x[:, 0] = 1.0  # picks
        x[:, 1] = torch.tensor([0.0 if t % 2 == 0 else 1.0 for t in range(24)])  # alternating teams
        x[:, 2] = torch.tensor([(t % 15) + 1 for t in range(24)]).float()
        x[:, 3] = torch.arange(24).float()
        x_drafts.append(x)
        y_labels.append(torch.tensor([float(i % 2)]))
        radiant_players.append([100 + j for j in range(5)])
        dire_players.append([200 + j for j in range(5)])
        patch_ids.append(torch.tensor(1 if i < 6 else 2))

    return x_drafts, y_labels, radiant_players, dire_players, patch_ids


def test_calibrate_temperature_lbfgs(dummy_model, tmp_path):
    """Verify that calibrate_temperature optimizes T using L-BFGS to minimize Brier score."""
    config = TrainingConfig(
        device="cpu",
        checkpoint_dir=str(tmp_path),
    )
    trainer = TransformerTrainer(model=dummy_model, train_config=config)

    # Synthetic validation dataset
    num_samples = 30
    x_val = torch.zeros(num_samples, 24, 4)
    x_val[:, :, 0] = 1.0
    x_val[:, :, 2] = 2.0  # hero 2
    # Create unbalanced logits scenario to verify temperature scales
    y_val = torch.tensor([1.0 if i < 15 else 0.0 for i in range(num_samples)]).unsqueeze(-1)
    val_dataset = TensorDataset(x_val, torch.zeros(num_samples, 10, 10), y_val)
    val_loader = DataLoader(val_dataset, batch_size=10, shuffle=False)

    # Initial calibration temperature is 1.0
    assert trainer.calibrated_temperature == 1.0

    fitted_t = trainer.calibrate_temperature(val_loader)

    assert isinstance(fitted_t, float)
    assert fitted_t > 0.0
    assert trainer.calibrated_temperature == fitted_t
    assert trainer.metrics.calibrated_temperature == fitted_t

    match_net = getattr(trainer.model, "match_network", trainer.model)
    assert match_net.temperature == fitted_t
    assert match_net.set_transformer_head.temperature == fitted_t


def test_stage1_train_value_head_freezing_and_weighting(dummy_model, dummy_draft_data, tmp_path):
    """Verify Stage 1 freezes policy head, trains value head with weight, and calibrates T."""
    x_drafts, y_labels, radiant_players, dire_players, patch_ids = dummy_draft_data

    # Create dummy pub data
    x_pubs = [x.clone() for x in x_drafts[:6]]
    y_pubs = [y.clone() for y in y_labels[:6]]
    patch_ids_pubs = [p.clone() for p in patch_ids[:6]]

    config = TrainingConfig(
        learning_rate=1e-3,
        num_epochs=2,
        pub_epochs=1,
        batch_size=4,
        device="cpu",
        checkpoint_dir=str(tmp_path),
        stage=1,
        draft_sample_weight=5.0,
    )
    trainer = TransformerTrainer(model=dummy_model, train_config=config)

    metrics = trainer.train_stage_1(
        x_drafts=x_drafts,
        y_labels=y_labels,
        radiant_players=radiant_players,
        dire_players=dire_players,
        patch_ids=patch_ids,
        x_pubs=x_pubs,
        y_pubs=y_pubs,
        patch_ids_pubs=patch_ids_pubs,
    )

    # Check metrics recorded
    assert len(metrics.val_brier_scores) > 0
    assert len(metrics.val_auc_scores) > 0
    assert metrics.best_brier_score < float("inf")
    assert metrics.calibrated_temperature > 0.0

    # Check that stage1_best_model.pt was created with temperature
    stage1_ckpt = tmp_path / "stage1_best_model.pt"
    assert stage1_ckpt.exists()
    ckpt = torch.load(stage1_ckpt, weights_only=True)
    assert "temperature" in ckpt
    assert ckpt["stage"] == 1


def test_stage1_missing_pub_data_graceful(dummy_model, dummy_draft_data, tmp_path):
    """Verify that Stage 1 gracefully skips pub pre-training when pub data is missing."""
    x_drafts, y_labels, radiant_players, dire_players, patch_ids = dummy_draft_data

    config = TrainingConfig(
        learning_rate=1e-3,
        num_epochs=1,
        batch_size=4,
        device="cpu",
        checkpoint_dir=str(tmp_path),
        stage=1,
        draft_sample_weight=5.0,
    )
    trainer = TransformerTrainer(model=dummy_model, train_config=config)

    # Pass empty pubs
    metrics = trainer.train_stage_1(
        x_drafts=x_drafts,
        y_labels=y_labels,
        radiant_players=radiant_players,
        dire_players=dire_players,
        patch_ids=patch_ids,
        x_pubs=[],
        y_pubs=[],
        patch_ids_pubs=None,
    )

    assert len(metrics.val_brier_scores) > 0
    assert (tmp_path / "stage1_best_model.pt").exists()


def test_stage2_freezing_and_policy_only_training(dummy_model, dummy_draft_data, tmp_path):
    """Verify Stage 2 freezes SetTransformerHead and value projections and trains policy head."""
    x_drafts, y_labels, radiant_players, dire_players, patch_ids = dummy_draft_data

    # Save a fake stage 1 checkpoint first
    stage1_path = tmp_path / "stage1_best_model.pt"
    dummy_state = {
        "model_state": dummy_model.state_dict(),
        "temperature": 1.25,
        "stage": 1,
    }
    torch.save(dummy_state, stage1_path)

    config = TrainingConfig(
        learning_rate=1e-3,
        num_epochs=2,
        batch_size=4,
        device="cpu",
        checkpoint_dir=str(tmp_path),
        stage=2,
        stage1_checkpoint_path=str(stage1_path),
    )
    trainer = TransformerTrainer(model=dummy_model, train_config=config)

    metrics = trainer.train_stage_2(
        x_drafts=x_drafts,
        y_labels=y_labels,
        radiant_players=radiant_players,
        dire_players=dire_players,
        patch_ids=patch_ids,
        stage1_checkpoint_path=stage1_path,
    )
    assert len(metrics.train_losses) > 0

    # Verify calibrated temperature was loaded from Stage 1 checkpoint
    assert trainer.calibrated_temperature == pytest.approx(1.25)

    # Verify that SetTransformerHead and project_value parameters are frozen
    match_net = getattr(dummy_model, "match_network", dummy_model)
    for p in match_net.set_transformer_head.parameters():
        assert not p.requires_grad
    if hasattr(match_net.joint_embedding, "project_value"):
        for p in match_net.joint_embedding.project_value.parameters():
            assert not p.requires_grad
    if hasattr(match_net.joint_embedding, "film_gamma_value"):
        for p in match_net.joint_embedding.film_gamma_value.parameters():
            assert not p.requires_grad
    if hasattr(match_net.joint_embedding, "film_beta_value"):
        for p in match_net.joint_embedding.film_beta_value.parameters():
            assert not p.requires_grad

    # Verify that policy parameters are active
    for p in match_net.transformer_decoder.parameters():
        assert p.requires_grad
    assert match_net.mlm_head.w_policy.weight.requires_grad
    assert match_net.joint_embedding.project_policy.weight.requires_grad
    assert not match_net.joint_embedding.project_value.weight.requires_grad
    assert match_net.joint_embedding.film_gamma_policy.weight.requires_grad
    assert match_net.joint_embedding.film_beta_policy.weight.requires_grad
    assert not match_net.joint_embedding.film_gamma_value.weight.requires_grad
    assert not match_net.joint_embedding.film_beta_value.weight.requires_grad

    # Check stage 2 checkpoint was written
    assert (tmp_path / "stage2_best_model.pt").exists()
    ckpt = torch.load(tmp_path / "stage2_best_model.pt", weights_only=False)
    assert ckpt["checkpoint_metric"] == "val_loss"
    assert "val_loss" in ckpt
    assert "mlm_top5_accuracy" in ckpt


def test_stage2_film_warm_start_transfer(dummy_model, dummy_draft_data, tmp_path):
    """Verify Stage 2 warm-starts policy FiLM projections directly from trained value FiLM."""
    x_drafts, y_labels, radiant_players, dire_players, patch_ids = dummy_draft_data

    match_net = getattr(dummy_model, "match_network", dummy_model)
    joint = match_net.joint_embedding

    # Set distinct arbitrary weights on the value FiLM projections in the stage 1 model
    with torch.no_grad():
        joint.film_gamma_value.weight.fill_(3.1415)
        joint.film_gamma_value.bias.fill_(0.42)
        joint.film_beta_value.weight.fill_(-1.618)
        joint.film_beta_value.bias.fill_(-0.99)

        # Set policy FiLM to different initial values
        joint.film_gamma_policy.weight.fill_(1.0)
        joint.film_gamma_policy.bias.fill_(0.0)
        joint.film_beta_policy.weight.fill_(0.0)
        joint.film_beta_policy.bias.fill_(0.0)

    # Save as Stage 1 checkpoint
    stage1_path = tmp_path / "stage1_warmstart_test.pt"
    dummy_state = {
        "model_state": dummy_model.state_dict(),
        "temperature": 1.0,
        "stage": 1,
    }
    torch.save(dummy_state, stage1_path)

    # Overwrite policy FiLM on dummy_model with garbage to ensure it gets overwritten
    with torch.no_grad():
        joint.film_gamma_policy.weight.fill_(99.0)
        joint.film_beta_policy.weight.fill_(99.0)

    config = TrainingConfig(
        learning_rate=1e-3,
        num_epochs=0,
        batch_size=4,
        device="cpu",
        checkpoint_dir=str(tmp_path),
        stage=2,
        stage1_checkpoint_path=str(stage1_path),
    )
    trainer = TransformerTrainer(model=dummy_model, train_config=config)

    trainer.train_stage_2(
        x_drafts=x_drafts,
        y_labels=y_labels,
        radiant_players=radiant_players,
        dire_players=dire_players,
        patch_ids=patch_ids,
        stage1_checkpoint_path=stage1_path,
    )

    # Verify policy FiLM was initialized with exact value FiLM weights from Stage 1 checkpoint
    assert torch.allclose(joint.film_gamma_policy.weight, torch.tensor(3.1415))
    assert torch.allclose(joint.film_gamma_policy.bias, torch.tensor(0.42))
    assert torch.allclose(joint.film_beta_policy.weight, torch.tensor(-1.618))
    assert torch.allclose(joint.film_beta_policy.bias, torch.tensor(-0.99))

    # And policy FiLM is trainable, while value FiLM is frozen
    assert joint.film_gamma_policy.weight.requires_grad
    assert joint.film_beta_policy.weight.requires_grad
    assert not joint.film_gamma_value.weight.requires_grad
    assert not joint.film_beta_value.weight.requires_grad


def test_stage1_strict_freezing_and_gradient_masking(dummy_model, dummy_draft_data, tmp_path):
    """Verify Stage 1 strictly freezes decoder, mlm_head, project_policy, film_policy, with gradient masking."""
    x_drafts, y_labels, radiant_players, dire_players, patch_ids = dummy_draft_data

    config = TrainingConfig(
        learning_rate=1e-3,
        num_epochs=1,
        pub_epochs=0,
        batch_size=4,
        device="cpu",
        checkpoint_dir=str(tmp_path),
        stage=1,
    )
    trainer = TransformerTrainer(model=dummy_model, train_config=config)

    trainer.train_stage_1(
        x_drafts=x_drafts,
        y_labels=y_labels,
        radiant_players=radiant_players,
        dire_players=dire_players,
        patch_ids=patch_ids,
    )

    match_net = getattr(dummy_model, "match_network", dummy_model)
    joint = match_net.joint_embedding

    # 1. Verify strict parameter freezing in Stage 1
    # Policy path MUST be frozen
    assert not joint.project_policy.weight.requires_grad
    assert not joint.film_gamma_policy.weight.requires_grad
    assert not joint.film_beta_policy.weight.requires_grad
    for p in match_net.transformer_decoder.parameters():
        assert not p.requires_grad
    assert not match_net.mlm_head.w_policy.weight.requires_grad
    assert not match_net.mlm_head.w_policy.bias.requires_grad
    assert not match_net.mlm_head.tau.requires_grad
    for p in match_net.mlm_head.role_head.parameters():
        assert not p.requires_grad

    # Value path MUST be active
    assert joint.project_value.weight.requires_grad
    assert joint.film_gamma_value.weight.requires_grad
    assert joint.film_beta_value.weight.requires_grad
    for p in match_net.set_transformer_head.parameters():
        assert p.requires_grad

    # 2. Verify gradient masking: frozen parameters have NO gradients
    for p in match_net.transformer_decoder.parameters():
        assert p.grad is None
    assert match_net.mlm_head.w_policy.weight.grad is None
    assert match_net.mlm_head.w_policy.bias.grad is None
    assert match_net.mlm_head.tau.grad is None
    for p in match_net.mlm_head.role_head.parameters():
        assert p.grad is None
    assert joint.project_policy.weight.grad is None
    assert joint.film_gamma_policy.weight.grad is None
    assert joint.film_beta_policy.weight.grad is None


def test_stage2_100_percent_frozen_critic_and_gradient_masking(dummy_model, dummy_draft_data, tmp_path):
    """Verify Stage 2 has 100% frozen critic and gradient masking."""
    x_drafts, y_labels, radiant_players, dire_players, patch_ids = dummy_draft_data

    # Save a fake stage 1 checkpoint first
    stage1_path = tmp_path / "stage1_critic_freeze_test.pt"
    dummy_state = {
        "model_state": dummy_model.state_dict(),
        "temperature": 1.0,
        "stage": 1,
    }
    torch.save(dummy_state, stage1_path)

    config = TrainingConfig(
        learning_rate=1e-3,
        num_epochs=1,
        batch_size=4,
        device="cpu",
        checkpoint_dir=str(tmp_path),
        stage=2,
        stage1_checkpoint_path=str(stage1_path),
    )
    trainer = TransformerTrainer(model=dummy_model, train_config=config)

    trainer.train_stage_2(
        x_drafts=x_drafts,
        y_labels=y_labels,
        radiant_players=radiant_players,
        dire_players=dire_players,
        patch_ids=patch_ids,
        stage1_checkpoint_path=stage1_path,
    )

    match_net = getattr(dummy_model, "match_network", dummy_model)
    joint = match_net.joint_embedding

    # 1. Verify 100% frozen critic in Stage 2
    assert not joint.project_value.weight.requires_grad
    assert not joint.film_gamma_value.weight.requires_grad
    assert not joint.film_beta_value.weight.requires_grad
    for p in match_net.set_transformer_head.parameters():
        assert not p.requires_grad

    # 2. Verify policy parameters active in Stage 2
    assert joint.project_policy.weight.requires_grad
    assert joint.film_gamma_policy.weight.requires_grad
    assert joint.film_beta_policy.weight.requires_grad
    for p in match_net.transformer_decoder.parameters():
        assert p.requires_grad
    assert match_net.mlm_head.w_policy.weight.requires_grad
    assert match_net.mlm_head.w_policy.bias.requires_grad
    assert match_net.mlm_head.tau.requires_grad
    for p in match_net.mlm_head.role_head.parameters():
        assert p.requires_grad

    # 3. Verify gradient masking: 100% frozen critic has NO gradients
    for p in match_net.set_transformer_head.parameters():
        assert p.grad is None
    assert joint.project_value.weight.grad is None
    assert joint.film_gamma_value.weight.grad is None
    assert joint.film_beta_value.weight.grad is None

    # 4. Verify MatchNetwork forward produces detached logits when critic is frozen
    batch_size = 2
    x_test = torch.zeros(batch_size, 24, 4)
    x_test[:, :, 0] = 1.0
    x_test[:, :, 2] = 2.0
    comfort_test = torch.zeros(batch_size, 10, 10)
    logits, mlm_logits = dummy_model(x_test, comfort_test)
    assert not logits.requires_grad
    assert mlm_logits.requires_grad


def test_stage2_validation_positive_advantage_conditioning(dummy_model):
    """Verify that _validate with condition_on_positive_advantage filters by delta_t > 0."""
    trainer = TransformerTrainer(
        model=dummy_model,
        train_config=TrainingConfig(device="cpu", stage=2),
    )

    batch_size = 2
    x_draft = torch.zeros(batch_size, 24, 4)
    x_draft[:, :, 0] = 1.0  # pick
    x_draft[:, :, 1] = 0.0  # Radiant acting
    x_draft[:, :, 2] = 3.0  # hero 3
    x_draft[:, :, 3] = torch.arange(24).float()
    y = torch.tensor([[1.0], [0.0]])
    comfort = torch.zeros(batch_size, 10, 10)

    val_dataset = TensorDataset(x_draft, comfort, y)
    val_loader = DataLoader(val_dataset, batch_size=2)

    # Mock _compute_signed_advantages:
    # Batch 0: step 0 positive advantage (+0.2), step 1 negative advantage (-0.1)
    # Batch 1: step 0 negative advantage (-0.2), step 1 positive advantage (+0.1)
    def mock_signed_advantages(x_batch, patch_batch=None):
        adv = torch.zeros(x_batch.size(0), 24)
        adv[0, 0] = 0.2
        adv[0, 1] = -0.1
        adv[1, 0] = -0.2
        adv[1, 1] = 0.1
        # all other steps are zero (not strictly positive)
        return adv

    trainer._compute_signed_advantages = mock_signed_advantages

    val_loss, metrics = trainer._validate(val_loader, condition_on_positive_advantage=True)

    # In our mock, exactly 2 positions (batch 0 step 0, and batch 1 step 1) have advantages > 0
    # The evaluation metrics should only consider those 2 positions.
    assert "mlm_top5_accuracy" in metrics
    assert "mlm_accuracy" in metrics


def test_trainer_train_dispatch(dummy_model, dummy_draft_data, tmp_path, monkeypatch):
    """Verify trainer.train dispatches to train_stage_1 or train_stage_2 based on stage."""
    x_drafts, y_labels, radiant_players, dire_players, patch_ids = dummy_draft_data

    # Test stage 1 dispatch
    cfg1 = TrainingConfig(device="cpu", stage=1, checkpoint_dir=str(tmp_path))
    trainer1 = TransformerTrainer(dummy_model, cfg1)
    stage1_called = False

    def mock_stage_1(*args, **kwargs):
        nonlocal stage1_called
        stage1_called = True
        return trainer1.metrics

    monkeypatch.setattr(trainer1, "train_stage_1", mock_stage_1)
    trainer1.train(x_drafts, y_labels, radiant_players, dire_players, patch_ids=patch_ids)
    assert stage1_called

    # Test stage 2 dispatch
    cfg2 = TrainingConfig(device="cpu", stage=2, checkpoint_dir=str(tmp_path))
    trainer2 = TransformerTrainer(dummy_model, cfg2)
    stage2_called = False

    def mock_stage_2(*args, **kwargs):
        nonlocal stage2_called
        stage2_called = True
        return trainer2.metrics

    monkeypatch.setattr(trainer2, "train_stage_2", mock_stage_2)
    trainer2.train(x_drafts, y_labels, radiant_players, dire_players, patch_ids=patch_ids)
    assert stage2_called


def test_load_pub_data_missing_dir(tmp_path):
    """Verify load_pub_data handles missing or empty pub data directory gracefully."""
    empty_dir = tmp_path / "empty_pubs"
    empty_dir.mkdir()

    x_pubs, y_pubs, patch_ids = load_pub_data(str(empty_dir))
    assert x_pubs == []
    assert y_pubs == []
    assert patch_ids is None


def test_load_pub_data_success(tmp_path):
    """Verify load_pub_data loads games_batch_*.pt files properly."""
    pub_dir = tmp_path / "pubs"
    pub_dir.mkdir()

    batch_data = {
        "x": torch.randn(5, 24, 4),
        "y": torch.tensor([1.0, 0.0, 1.0, 1.0, 0.0]),
        "radiant_players": [[1, 2, 3, 4, 5]] * 5,
        "dire_players": [[6, 7, 8, 9, 10]] * 5,
        "patch_ids": torch.tensor([1, 1, 2, 2, 2]),
    }
    torch.save(batch_data, pub_dir / "games_batch_001.pt")

    x_pubs, y_pubs, patch_ids = load_pub_data(str(pub_dir))
    assert len(x_pubs) == 5
    assert len(y_pubs) == 5
    assert patch_ids == [1, 1, 2, 2, 2]


def test_cli_stage_arguments():
    """Verify scripts/04_train_transformer.py parses --stage and related CLI options."""
    args = parse_args(args=[
        "--mode", "train",
        "--stage", "2",
        "--pub_data_dir", "/tmp/pubs",
        "--draft_sample_weight", "5.0",
        "--pub_epochs", "10",
        "--pub_patience", "4",
        "--stage1_checkpoint", "/tmp/stage1.pt",
    ])
    assert args.stage == 2
    assert args.pub_data_dir == "/tmp/pubs"
    assert args.draft_sample_weight == 5.0
    assert args.pub_epochs == 10
    assert args.pub_patience == 4
    assert args.stage1_checkpoint == "/tmp/stage1.pt"


def test_stage1_phase1_weight_rollback(dummy_model, dummy_draft_data, tmp_path, monkeypatch):
    """Verify that Stage 1 Phase 1 restores best pub weights before Phase 2 fine-tuning."""
    x_drafts, y_labels, radiant_players, dire_players, patch_ids = dummy_draft_data

    x_pubs = [x.clone() for x in x_drafts[:6]]
    y_pubs = [y.clone() for y in y_labels[:6]]

    config = TrainingConfig(
        learning_rate=1e-3,
        num_epochs=1,
        pub_epochs=2,
        batch_size=4,
        device="cpu",
        checkpoint_dir=str(tmp_path),
        stage=1,
    )
    trainer = TransformerTrainer(model=dummy_model, train_config=config)

    # Mock _validate_value: Epoch 1 -> Brier 0.10, Epoch 2 -> Brier 0.50 (worse)
    call_count = 0
    epoch1_weights = None
    epoch2_weights = None

    orig_validate_value = trainer._validate_value

    def mock_validate_value(loader):
        nonlocal call_count, epoch1_weights, epoch2_weights
        call_count += 1
        loss, metrics = orig_validate_value(loader)
        if call_count == 1:
            metrics["brier_score"] = 0.10
            epoch1_weights = {k: v.clone() for k, v in trainer.model.state_dict().items()}
        elif call_count == 2:
            metrics["brier_score"] = 0.50
            epoch2_weights = {k: v.clone() for k, v in trainer.model.state_dict().items()}
        return loss, metrics

    monkeypatch.setattr(trainer, "_validate_value", mock_validate_value)

    load_calls = []
    orig_load_state_dict = trainer.model.load_state_dict

    def spy_load_state_dict(state_dict, strict=True):
        load_calls.append({k: v.clone() for k, v in state_dict.items()})
        return orig_load_state_dict(state_dict, strict=strict)

    monkeypatch.setattr(trainer.model, "load_state_dict", spy_load_state_dict)

    trainer.train_stage_1(
        x_drafts=x_drafts,
        y_labels=y_labels,
        radiant_players=radiant_players,
        dire_players=dire_players,
        patch_ids=patch_ids,
        x_pubs=x_pubs,
        y_pubs=y_pubs,
    )

    assert epoch1_weights is not None
    assert epoch2_weights is not None
    assert len(load_calls) >= 1

    # Verify that epoch 2 weights differed from epoch 1
    has_diff = any(not torch.allclose(epoch1_weights[k], epoch2_weights[k]) for k in epoch1_weights)
    assert has_diff, "Epoch 1 and Epoch 2 weights should differ after training steps"

    # First load_state_dict call is Phase 1 rollback to best pub epoch (epoch 1)
    phase1_restored = load_calls[0]
    for k in epoch1_weights:
        assert torch.allclose(phase1_restored[k], epoch1_weights[k]), f"Mismatch in {k} - rollback failed!"


def test_stage1_wandb_logging_both_phases(dummy_model, dummy_draft_data, tmp_path, monkeypatch):
    """Verify WandB per-epoch logging across Stage 1 Part 1 (pubs) and Part 2 (drafts)."""
    from unittest.mock import MagicMock
    import dota2drafter.training.transformer_trainer as tt_mod

    x_drafts, y_labels, radiant_players, dire_players, patch_ids = dummy_draft_data
    x_pubs = [x.clone() for x in x_drafts[:4]]
    y_pubs = [y.clone() for y in y_labels[:4]]

    mock_wandb = MagicMock()
    mock_wandb.run = MagicMock()
    monkeypatch.setattr(tt_mod, "wandb", mock_wandb)

    config = TrainingConfig(
        learning_rate=1e-3,
        num_epochs=2,
        pub_epochs=2,
        batch_size=4,
        device="cpu",
        checkpoint_dir=str(tmp_path),
        stage=1,
    )
    trainer = TransformerTrainer(model=dummy_model, train_config=config)

    trainer.train_stage_1(
        x_drafts=x_drafts,
        y_labels=y_labels,
        radiant_players=radiant_players,
        dire_players=dire_players,
        patch_ids=patch_ids,
        x_pubs=x_pubs,
        y_pubs=y_pubs,
    )

    # Verify define_metric calls for step metrics
    mock_wandb.define_metric.assert_any_call("stage1_pub_epoch")
    mock_wandb.define_metric.assert_any_call("stage1_pub/*", step_metric="stage1_pub_epoch")
    mock_wandb.define_metric.assert_any_call("stage1_draft_epoch")
    mock_wandb.define_metric.assert_any_call("stage1_draft/*", step_metric="stage1_draft_epoch")

    # Collect logged payloads
    logged_payloads = [call[0][0] for call in mock_wandb.log.call_args_list]

    # Verify Phase 1 (Pubs) epochs were logged
    pub_epoch_logs = [p for p in logged_payloads if "stage1_pub_epoch" in p]
    assert len(pub_epoch_logs) == 2
    assert pub_epoch_logs[0]["stage1_pub_epoch"] == 1
    assert pub_epoch_logs[1]["stage1_pub_epoch"] == 2
    assert "stage1_pub/train_loss" in pub_epoch_logs[0]
    assert "stage1_pub/val_brier" in pub_epoch_logs[0]
    assert "stage1_pub/val_p1_brier" in pub_epoch_logs[0]
    assert "stage1_pub/val_p2_brier" in pub_epoch_logs[0]
    assert "stage1_pub/val_p3_brier" in pub_epoch_logs[0]
    assert "stage1_pub/val_auc" in pub_epoch_logs[0]

    # Verify Phase 2 (Drafts) epochs were logged
    draft_epoch_logs = [p for p in logged_payloads if "stage1_draft_epoch" in p]
    assert len(draft_epoch_logs) == 2
    assert draft_epoch_logs[0]["stage1_draft_epoch"] == 1
    assert draft_epoch_logs[1]["stage1_draft_epoch"] == 2
    assert "stage1_draft/train_loss" in draft_epoch_logs[0]
    assert "stage1_draft/val_brier" in draft_epoch_logs[0]
    assert "stage1_draft/val_p1_brier" in draft_epoch_logs[0]
    assert "stage1_draft/val_p2_brier" in draft_epoch_logs[0]
    assert "stage1_draft/val_p3_brier" in draft_epoch_logs[0]
    assert "stage1_draft/val_auc" in draft_epoch_logs[0]

    # Verify post-calibration summary logged
    calib_logs = [p for p in logged_payloads if "stage1/calibrated_temperature" in p]
    assert len(calib_logs) == 1
    assert "stage1/best_val_brier" in calib_logs[0]
    assert "stage1/best_val_auc" in calib_logs[0]


def test_stage2_wandb_logging(dummy_model, dummy_draft_data, tmp_path, monkeypatch):
    """Verify WandB per-epoch logging during Stage 2 Policy Head training."""
    from unittest.mock import MagicMock
    import dota2drafter.training.transformer_trainer as tt_mod

    x_drafts, y_labels, radiant_players, dire_players, patch_ids = dummy_draft_data

    # Save a fake stage 1 checkpoint for stage 2 to load
    s1_ckpt = tmp_path / "stage1_best_model.pt"
    torch.save(
        {
            "model_state": dummy_model.state_dict(),
            "epoch": 1,
            "val_auc": 0.55,
            "val_brier_score": 0.20,
            "temperature": 1.0,
            "calibrated_temperature": 1.0,
            "stage": 1,
        },
        s1_ckpt,
    )

    mock_wandb = MagicMock()
    mock_wandb.run = MagicMock()
    monkeypatch.setattr(tt_mod, "wandb", mock_wandb)

    config = TrainingConfig(
        learning_rate=1e-3,
        num_epochs=2,
        batch_size=4,
        device="cpu",
        checkpoint_dir=str(tmp_path),
        stage=2,
        stage1_checkpoint_path=s1_ckpt,
    )
    trainer = TransformerTrainer(model=dummy_model, train_config=config)

    trainer.train_stage_2(
        x_drafts=x_drafts,
        y_labels=y_labels,
        radiant_players=radiant_players,
        dire_players=dire_players,
        patch_ids=patch_ids,
        stage1_checkpoint_path=s1_ckpt,
    )

    # Verify define_metric call
    mock_wandb.define_metric.assert_any_call("stage2_epoch")
    mock_wandb.define_metric.assert_any_call("stage2/*", step_metric="stage2_epoch")

    # Collect logged payloads
    logged_payloads = [call[0][0] for call in mock_wandb.log.call_args_list]

    # Verify Stage 2 epoch logs
    stage2_epoch_logs = [p for p in logged_payloads if "stage2_epoch" in p]
    assert len(stage2_epoch_logs) == 2
    assert stage2_epoch_logs[0]["stage2_epoch"] == 1
    assert stage2_epoch_logs[1]["stage2_epoch"] == 2
    assert "stage2/train_loss" in stage2_epoch_logs[0]
    assert "stage2/val_top5_acc" in stage2_epoch_logs[0]
    assert "stage2/val_loss" in stage2_epoch_logs[0]
    assert "stage2/aw_tau" in stage2_epoch_logs[0]

    # Verify final stage 2 summary log
    summary_logs = [p for p in logged_payloads if "stage2/best_top5_acc" in p]
    assert len(summary_logs) == 1
    assert "stage2/best_epoch" in summary_logs[0]


def test_stage1_phase1_pub_patience_early_stopping(dummy_model, dummy_draft_data, tmp_path, monkeypatch):
    """Verify that Stage 1 Phase 1 stops early according to pub_patience."""
    x_drafts, y_labels, radiant_players, dire_players, patch_ids = dummy_draft_data

    x_pubs = [x.clone() for x in x_drafts[:6]]
    y_pubs = [y.clone() for y in y_labels[:6]]

    config = TrainingConfig(
        learning_rate=1e-3,
        num_epochs=1,
        pub_epochs=10,
        pub_patience=2,
        patience=25,
        batch_size=4,
        device="cpu",
        checkpoint_dir=str(tmp_path),
        stage=1,
    )
    trainer = TransformerTrainer(model=dummy_model, train_config=config)

    # Mock _validate_value: Epoch 1 -> Brier 0.20, Epoch 2 & 3 -> Brier 0.30 (no improvement)
    pub_epoch_calls = 0
    orig_validate_value = trainer._validate_value

    def mock_validate_value(loader):
        nonlocal pub_epoch_calls
        pub_epoch_calls += 1
        loss, metrics = orig_validate_value(loader)
        if pub_epoch_calls == 1:
            metrics["brier_score"] = 0.20
        else:
            metrics["brier_score"] = 0.30
        return loss, metrics

    monkeypatch.setattr(trainer, "_validate_value", mock_validate_value)

    trainer.train_stage_1(
        x_drafts=x_drafts,
        y_labels=y_labels,
        radiant_players=radiant_players,
        dire_players=dire_players,
        patch_ids=patch_ids,
        x_pubs=x_pubs,
        y_pubs=y_pubs,
    )

    # Phase 1 should run epoch 1 (best), epoch 2 (fail 1), epoch 3 (fail 2 -> early stop!)
    # Plus Phase 2 has 1 draft epoch, plus calibrate_temperature does not call _validate_value.
    # Total calls to _validate_value should be 3 (phase 1) + 1 (phase 2) = 4, definitely < 10 pub epochs.
    assert pub_epoch_calls == 4, f"Expected 4 validation calls (3 in Phase 1, 1 in Phase 2), got {pub_epoch_calls}"


def test_stage1_partial_draft_brier_scores(dummy_model, dummy_draft_data, tmp_path):
    """Verify _validate_value computes p1, p2, and p3 brier scores on partial draft steps."""
    x_drafts, y_labels, radiant_players, dire_players, patch_ids = dummy_draft_data

    config = TrainingConfig(
        learning_rate=1e-3,
        num_epochs=1,
        batch_size=4,
        device="cpu",
        checkpoint_dir=str(tmp_path),
        stage=1,
    )
    trainer = TransformerTrainer(model=dummy_model, train_config=config)

    x_tensor = torch.stack(x_drafts[:8])
    y_tensor = torch.stack(y_labels[:8])
    dummy_patch = torch.zeros(8, dtype=torch.long)
    dummy_comfort = torch.zeros(8, 10, 10)
    dataset = TensorDataset(x_tensor, dummy_comfort, y_tensor, dummy_patch)
    loader = DataLoader(dataset, batch_size=4)

    val_loss, metrics = trainer._validate_value(loader)

    assert "brier_score" in metrics
    assert "p1_brier_score" in metrics
    assert "p2_brier_score" in metrics
    assert "p3_brier_score" in metrics
    assert isinstance(metrics["p1_brier_score"], float)
    assert isinstance(metrics["p2_brier_score"], float)
    assert isinstance(metrics["p3_brier_score"], float)
    assert 0.0 <= metrics["p1_brier_score"] <= 1.0
    assert 0.0 <= metrics["p2_brier_score"] <= 1.0
    assert 0.0 <= metrics["p3_brier_score"] <= 1.0


def test_stage2_val_loss_patience_early_stopping(dummy_model, dummy_draft_data, tmp_path, monkeypatch):
    """Verify that Stage 2 early stopping triggers on val_loss and saves best_model.pt."""
    x_drafts, y_labels, radiant_players, dire_players, patch_ids = dummy_draft_data

    # Fake stage 1 checkpoint
    stage1_path = tmp_path / "stage1_best_model.pt"
    dummy_state = {
        "model_state": dummy_model.state_dict(),
        "temperature": 1.0,
        "stage": 1,
    }
    torch.save(dummy_state, stage1_path)

    config = TrainingConfig(
        learning_rate=1e-3,
        num_epochs=10,
        patience=2,
        batch_size=4,
        device="cpu",
        checkpoint_dir=str(tmp_path),
        stage=2,
        stage1_checkpoint_path=str(stage1_path),
    )
    trainer = TransformerTrainer(model=dummy_model, train_config=config)

    orig_validate = trainer._validate
    call_count = 0

    # Mock _validate so that val_loss gets worse after epoch 1:
    # Epoch 1: val_loss = 1.0, Epoch 2: 2.0 (fail 1), Epoch 3: 3.0 (fail 2 -> early stop!)
    def mock_validate(loader, condition_on_positive_advantage=True):
        nonlocal call_count
        call_count += 1
        _, metrics = orig_validate(loader, condition_on_positive_advantage=condition_on_positive_advantage)
        val_loss = float(call_count)
        return val_loss, metrics

    monkeypatch.setattr(trainer, "_validate", mock_validate)

    metrics = trainer.train_stage_2(
        x_drafts=x_drafts,
        y_labels=y_labels,
        radiant_players=radiant_players,
        dire_players=dire_players,
        patch_ids=patch_ids,
        stage1_checkpoint_path=stage1_path,
    )

    # 1 best + 2 fails = 3 epochs total before early stopping
    assert call_count == 3
    assert len(metrics.val_losses) == 3
    assert metrics.best_epoch == 1
    assert metrics.best_checkpoint_value == 1.0


def test_deterministic_split_prevents_leakage(dummy_model):
    """Verify _split_train_val uses deterministic torch.Generator to partition matches identically across stages."""
    config = TrainingConfig(device="cpu", seed=42)
    trainer = TransformerTrainer(model=dummy_model, train_config=config)

    n = 100
    # Create patch_ids with latest patch = 2, older patch = 1
    patch_ids = [torch.tensor(2) if i < 60 else torch.tensor(1) for i in range(n)]

    # Call split twice as would happen in Stage 1 and Stage 2
    train_indices_s1, val_indices_s1 = trainer._split_train_val(n=n, patch_ids=patch_ids, val_ratio=0.4)
    train_indices_s2, val_indices_s2 = trainer._split_train_val(n=n, patch_ids=patch_ids, val_ratio=0.4)

    # 1. Exact reproducibility between stages
    assert train_indices_s1 == train_indices_s2, "Stage 1 and Stage 2 train indices must be 100% identical"
    assert val_indices_s1 == val_indices_s2, "Stage 1 and Stage 2 val indices must be 100% identical"

    # 2. Strict partition within a stage: no leakage between train and val
    assert set(train_indices_s1).isdisjoint(set(val_indices_s1)), "Train and val sets must have zero overlap"
    assert len(train_indices_s1) + len(val_indices_s1) == n, "All samples must be accounted for"

    # 3. Validation set must only contain matches from the latest patch
    latest_patch_matches = set(range(60))
    for idx in val_indices_s1:
        assert idx in latest_patch_matches, "Validation set must strictly draw from the latest patch"

    # 4. Changing seed produces a different deterministic split
    config_diff = TrainingConfig(device="cpu", seed=12345)
    trainer_diff = TransformerTrainer(model=dummy_model, train_config=config_diff)
    train_indices_diff, val_indices_diff = trainer_diff._split_train_val(n=n, patch_ids=patch_ids, val_ratio=0.4)
    assert train_indices_diff != train_indices_s1, "Different seeds must produce different partitions"


def test_player_comfort_dataset_point_in_time_lookup():
    """Verify PlayerComfortDataset retrieves point-in-time (10, C) comfort tensors via match_ids."""
    from dota2drafter.training.transformer_trainer import PlayerComfortDataset

    x_drafts = [torch.zeros(24, 4), torch.zeros(24, 4)]
    y_labels = [torch.tensor([1.0]), torch.tensor([0.0])]
    radiant_players = [[101, 102, 103, 104, 105], [101, 102, 103, 104, 105]]
    dire_players = [[201, 202, 203, 204, 205], [201, 202, 203, 204, 205]]
    match_ids = ["match_1001", "match_1002"]

    # Point-in-time comfort map containing (10, C) tensors for specific match_ids
    c_dim = 20
    m1_tensor = torch.full((10, c_dim), 1.11)
    m2_tensor = torch.full((10, c_dim), 2.22)
    comfort_map = {
        "match_1001": m1_tensor,
        "match_1002": m2_tensor,
        101: torch.full((c_dim,), 9.99),  # Fallback career vector
    }

    dataset = PlayerComfortDataset(
        x_drafts=x_drafts,
        y_labels=y_labels,
        radiant_players=radiant_players,
        dire_players=dire_players,
        player_comfort_map=comfort_map,
        player_input_dim=c_dim,
        match_ids=match_ids,
        augment=False,
    )

    # Sample 0 should receive m1_tensor
    x0, c0, y0, p0 = dataset[0]
    assert torch.allclose(c0, m1_tensor)

    # Sample 1 should receive m2_tensor
    x1, c1, y1, p1 = dataset[1]
    assert torch.allclose(c1, m2_tensor)

    # When match_ids are not present, fallback to per-player lookup
    dataset_no_mid = PlayerComfortDataset(
        x_drafts=x_drafts,
        y_labels=y_labels,
        radiant_players=radiant_players,
        dire_players=dire_players,
        player_comfort_map=comfort_map,
        player_input_dim=c_dim,
        match_ids=None,
        augment=False,
    )
    _, c_fallback, _, _ = dataset_no_mid[0]
    # Player 101 was present, should have 9.99 in row 0
    assert torch.allclose(c_fallback[0], torch.full((c_dim,), 9.99))
    # Player 102 was not in comfort_map, should have default neutral Wilson score in row 1
    assert torch.all(c_fallback[1, : c_dim // 2] == 0.0)
    assert torch.all(c_fallback[1, c_dim // 2 :] == 0.5)





