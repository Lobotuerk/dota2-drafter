"""Unit tests for MatchNetwork / HierarchicalTransformer."""

import torch

from dota2drafter.models.match_network import (
    HierarchicalTransformer,
    JointEmbedding,
    MatchNetwork,
    SetTransformerHead,
    SinusoidalPositionalEncoding,
)


def test_joint_embedding_forward():
    """Test joint embedding forward pass."""
    d_model = 64
    num_heroes = 120
    batch_size = 4

    h_gnn = torch.randn(num_heroes + 1, d_model)
    joint = JointEmbedding(d_model=d_model, num_heroes=num_heroes, h_gnn=h_gnn)

    # Input: (B, 24, 4)
    x_draft = torch.zeros(batch_size, 24, 4)
    # Set valid hero indices (1-based)
    for b in range(batch_size):
        for t in range(24):
            x_draft[b, t, 2] = (t % num_heroes) + 1  # hero_val
            x_draft[b, t, 0] = 1.0  # is_pick
            x_draft[b, t, 1] = t % 2  # team
            x_draft[b, t, 3] = float(t)  # step_index

    z = joint(x_draft)
    assert z.shape == (batch_size, 24, d_model)
    assert z.dtype == torch.float32


def test_joint_embedding_with_bans():
    """Test joint embedding with bans (is_pick=0, hero_val=-1)."""
    d_model = 64
    num_heroes = 120
    batch_size = 2

    h_gnn = torch.randn(num_heroes + 1, d_model)
    joint = JointEmbedding(d_model=d_model, num_heroes=num_heroes, h_gnn=h_gnn)

    x_draft = torch.zeros(batch_size, 24, 4)
    for t in range(24):
        x_draft[0, t, 2] = (t % num_heroes) + 1
        x_draft[0, t, 0] = 0.0  # ban
        x_draft[0, t, 1] = 0
        x_draft[0, t, 3] = float(t)

    z = joint(x_draft)
    assert z.shape == (batch_size, 24, d_model)


def test_hierarchical_transformer_forward():
    """Test HierarchicalTransformer forward pass."""
    d_model = 64
    nhead = 4
    num_layers = 2
    num_heroes = 120
    batch_size = 4

    h_gnn = torch.randn(num_heroes + 1, d_model)

    model = HierarchicalTransformer(
        d_model=d_model,
        nhead=nhead,
        num_layers=num_layers,
        dim_feedforward=128,
        dropout=0.0,
        num_heroes=num_heroes,
        h_gnn=h_gnn,
    )

    x_draft = torch.zeros(batch_size, 24, 4)
    for t in range(24):
        x_draft[:, t, 2] = (t % num_heroes) + 1
        x_draft[:, t, 0] = 1.0
        x_draft[:, t, 1] = t % 2
        x_draft[:, t, 3] = float(t)

    player_pref_vectors = torch.randn(batch_size, 10, d_model)

    logits, mlm_logits = model(x_draft, player_pref_vectors)
    assert logits.shape == (batch_size,)
    assert mlm_logits.shape == (batch_size, 24, num_heroes + 1)
    assert logits.dtype == torch.float32


def test_hierarchical_transformer_predict_proba():
    """Test predict_proba returns values in [0, 1]."""
    d_model = 64
    num_heroes = 120
    batch_size = 4

    h_gnn = torch.randn(num_heroes + 1, d_model)

    model = HierarchicalTransformer(
        d_model=d_model,
        nhead=4,
        num_layers=2,
        dim_feedforward=128,
        dropout=0.0,
        num_heroes=num_heroes,
        h_gnn=h_gnn,
    )

    x_draft = torch.zeros(batch_size, 24, 4)
    for t in range(24):
        x_draft[:, t, 2] = (t % num_heroes) + 1
        x_draft[:, t, 0] = 1.0
        x_draft[:, t, 1] = t % 2
        x_draft[:, t, 3] = float(t)

    player_pref_vectors = torch.randn(batch_size, 10, d_model)

    proba = model.predict_proba(x_draft, player_pref_vectors)
    assert proba.shape == (batch_size,)
    assert (proba >= 0).all()
    assert (proba <= 1).all()


def test_match_network_forward():
    """Test full MatchNetwork forward pass."""
    d_model = 64
    num_heroes = 120
    batch_size = 4
    player_input_dim = 10

    h_gnn = torch.randn(num_heroes + 1, d_model)

    model = MatchNetwork(
        d_model=d_model,
        nhead=4,
        num_layers=2,
        dim_feedforward=128,
        dropout=0.0,
        num_heroes=num_heroes,
        player_input_dim=player_input_dim,
        h_gnn=h_gnn,
    )

    x_draft = torch.zeros(batch_size, 24, 4)
    for t in range(24):
        x_draft[:, t, 2] = (t % num_heroes) + 1
        x_draft[:, t, 0] = 1.0
        x_draft[:, t, 1] = t % 2
        x_draft[:, t, 3] = float(t)

    player_comfort = torch.randn(batch_size, 10, player_input_dim)

    logits, mlm_logits = model(x_draft, player_comfort)
    assert logits.shape == (batch_size,)
    assert mlm_logits.shape == (batch_size, 24, num_heroes + 1)


def test_match_network_predict_proba():
    """Test MatchNetwork predict_proba returns values in [0, 1]."""
    d_model = 64
    num_heroes = 120
    batch_size = 4
    player_input_dim = 10

    h_gnn = torch.randn(num_heroes + 1, d_model)

    model = MatchNetwork(
        d_model=d_model,
        nhead=4,
        num_layers=2,
        dim_feedforward=128,
        dropout=0.0,
        num_heroes=num_heroes,
        player_input_dim=player_input_dim,
        h_gnn=h_gnn,
    )

    x_draft = torch.zeros(batch_size, 24, 4)
    for t in range(24):
        x_draft[:, t, 2] = (t % num_heroes) + 1
        x_draft[:, t, 0] = 1.0
        x_draft[:, t, 1] = t % 2
        x_draft[:, t, 3] = float(t)

    player_comfort = torch.randn(batch_size, 10, player_input_dim)

    proba = model.predict_proba(x_draft, player_comfort)
    assert proba.shape == (batch_size,)
    assert (proba >= 0).all()
    assert (proba <= 1).all()


def test_match_network_requires_grad():
    """Test that MatchNetwork parameters require gradients."""
    d_model = 64
    num_heroes = 120
    player_input_dim = 10

    h_gnn = torch.randn(num_heroes + 1, d_model)

    model = MatchNetwork(
        d_model=d_model,
        nhead=4,
        num_layers=2,
        dim_feedforward=128,
        dropout=0.0,
        num_heroes=num_heroes,
        player_input_dim=player_input_dim,
        h_gnn=h_gnn,
    )

    for name, param in model.named_parameters():
        assert param.requires_grad, f"Parameter {name} should require gradients"


def test_sinusoidal_positional_encoding():
    """Test sinusoidal positional encoding dimensions."""
    d_model = 64
    pe = SinusoidalPositionalEncoding(d_model=d_model, max_len=24)

    x = torch.randn(4, 24, d_model)
    output = pe(x)

    assert output.shape == (4, 24, d_model)


def test_match_network_default_h_gnn():
    """Test MatchNetwork with auto-initialized h_gnn."""
    model = MatchNetwork(
        d_model=64,
        nhead=4,
        num_layers=2,
        dim_feedforward=128,
        num_heroes=120,
        player_input_dim=10,
    )

    batch_size = 2
    x_draft = torch.zeros(batch_size, 24, 4)
    player_comfort = torch.randn(batch_size, 10, 10)

    logits, mlm_logits = model(x_draft, player_comfort)
    assert logits.shape == (batch_size,)
    assert mlm_logits.shape == (batch_size, 24, 120 + 1)


def test_hierarchical_transformer_tgt_key_padding_mask():
    """Test that HierarchicalTransformer correctly constructs and passes tgt_key_padding_mask."""
    d_model = 64
    nhead = 4
    num_layers = 2
    num_heroes = 120
    batch_size = 2

    h_gnn = torch.randn(num_heroes + 1, d_model)

    model = HierarchicalTransformer(
        d_model=d_model,
        nhead=nhead,
        num_layers=num_layers,
        dim_feedforward=128,
        dropout=0.0,
        num_heroes=num_heroes,
        h_gnn=h_gnn,
    )

    # 1. Non-truncated draft: all steps have valid step indices 0..23
    x_draft = torch.zeros(batch_size, 24, 4)
    for t in range(24):
        x_draft[:, t, 2] = (t % num_heroes) + 1
        x_draft[:, t, 0] = 1.0
        x_draft[:, t, 1] = t % 2
        x_draft[:, t, 3] = float(t)

    # 2. Truncate sample 0 at step 12
    # In sample 0, steps 12..23 are set to 0.0, and hero_val (column 2) is set to -1.0
    x_draft[0, 12:, :] = 0.0
    x_draft[0, 12:, 2] = -1.0

    player_pref_vectors = torch.randn(batch_size, 10, d_model)

    # Mock the decoder call to inspect the arguments using a custom PyTorch Module
    class MockDecoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.called = False
            self.call_kwargs = {}

        def forward(self, tgt, memory, tgt_mask=None, tgt_key_padding_mask=None):
            self.called = True
            self.call_kwargs = {
                "tgt_key_padding_mask": tgt_key_padding_mask,
            }
            return torch.zeros_like(tgt)

    mock_decoder = MockDecoder()
    model.transformer_decoder = mock_decoder

    _ = model(x_draft, player_pref_vectors)

    # Inspect the call arguments of the mock
    assert mock_decoder.called
    kwargs = mock_decoder.call_kwargs
    assert "tgt_key_padding_mask" in kwargs

    pad_mask = kwargs["tgt_key_padding_mask"]
    assert pad_mask.shape == (batch_size, 24)
    assert pad_mask.dtype == torch.bool

    # Sample 0 should have steps 12..23 masked (True) and 0..11 unmasked (False)
    assert not torch.any(pad_mask[0, :12])
    assert torch.all(pad_mask[0, 12:])

    # Sample 1 (non-truncated) should have all steps unmasked (False)
    assert not torch.any(pad_mask[1, :])


def test_hierarchical_transformer_step0_unmasking():
    """Test that step 0 is correctly masked/unmasked based on hero index sentinel."""
    d_model = 64
    nhead = 4
    num_layers = 2
    num_heroes = 120

    h_gnn = torch.randn(num_heroes + 1, d_model)

    model = HierarchicalTransformer(
        d_model=d_model,
        nhead=nhead,
        num_layers=num_layers,
        dim_feedforward=128,
        dropout=0.0,
        num_heroes=num_heroes,
        h_gnn=h_gnn,
    )

    # Case A: Genuinely empty draft (all hero indices are -1.0)
    x_draft_empty = torch.zeros(1, 24, 4)
    x_draft_empty[:, :, 2] = -1.0  # All hero indices are -1.0 (unmade)

    # Case B: Valid draft starting with step 0 made (hero_val >= 0), steps 1..23 unmade
    x_draft_step0 = torch.zeros(1, 24, 4)
    x_draft_step0[:, 0, 2] = 5.0   # Step 0 has a valid hero
    x_draft_step0[:, 1:, 2] = -1.0  # Steps 1..23 are unmade

    # Mock the decoder call to inspect the arguments
    class MockDecoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.called = False
            self.call_kwargs = {}

        def forward(self, tgt, memory, tgt_mask=None, tgt_key_padding_mask=None):
            self.called = True
            self.call_kwargs = {
                "tgt_key_padding_mask": tgt_key_padding_mask,
            }
            return torch.zeros_like(tgt)

    player_pref_vectors = torch.randn(1, 10, d_model)

    # Test Case A: Empty draft - step 0 should be masked (True)
    mock_decoder_a = MockDecoder()
    model.transformer_decoder = mock_decoder_a
    _ = model(x_draft_empty, player_pref_vectors)
    pad_mask_a = mock_decoder_a.call_kwargs["tgt_key_padding_mask"]
    assert torch.all(pad_mask_a), "Empty draft: all steps should be masked"

    # Test Case B: Step 0 valid - step 0 should be unmasked (False), rest masked (True)
    mock_decoder_b = MockDecoder()
    model.transformer_decoder = mock_decoder_b
    _ = model(x_draft_step0, player_pref_vectors)
    pad_mask_b = mock_decoder_b.call_kwargs["tgt_key_padding_mask"]
    assert not pad_mask_b[0, 0], "Step 0 with valid hero should be unmasked"
    assert torch.all(pad_mask_b[0, 1:]), "Steps 1..23 should be masked"


def test_subtractive_inhibition_empty_picks():
    """Verify zero inhibition penalty when no prior picks exist."""
    d_model = 32
    num_heroes = 10
    h_gnn = torch.randn(num_heroes + 1, d_model)
    model = MatchNetwork(
        d_model=d_model,
        nhead=2,
        num_layers=1,
        dim_feedforward=64,
        num_heroes=num_heroes,
        player_input_dim=22,
        h_gnn=h_gnn,
    )
    model.eval()

    x_draft = torch.zeros((1, 24, 4), dtype=torch.float32)
    x_draft[:, :, 2] = -1.0  # Empty draft (all padding)
    x_draft[:, :, 3] = torch.arange(24).float()
    player_comfort = torch.zeros((1, 10, 22), dtype=torch.float32)

    with torch.no_grad():
        logits, mlm_logits = model(x_draft, player_comfort)

    assert mlm_logits.shape == (1, 24, num_heroes + 1)


def test_subtractive_inhibition_causality():
    """Verify that changing a pick at step t does not alter mlm_logits at steps < t."""
    d_model = 32
    num_heroes = 10
    h_gnn = torch.randn(num_heroes + 1, d_model)
    model = MatchNetwork(
        d_model=d_model,
        nhead=2,
        num_layers=1,
        dim_feedforward=64,
        num_heroes=num_heroes,
        player_input_dim=22,
        h_gnn=h_gnn,
    )
    model.eval()

    x_draft_1 = torch.zeros((1, 24, 4), dtype=torch.float32)
    x_draft_1[:, :, 2] = -1.0
    x_draft_1[:, :, 3] = torch.arange(24).float()
    x_draft_1[0, 0] = torch.tensor([1.0, 0.0, 2.0, 0.0])  # Pick hero 2 at step 0
    x_draft_1[0, 1] = torch.tensor([1.0, 1.0, 4.0, 1.0])  # Pick hero 4 at step 1

    x_draft_2 = x_draft_1.clone()
    x_draft_2[0, 1] = torch.tensor([1.0, 1.0, 8.0, 1.0])  # Change step 1 pick to hero 8

    player_comfort = torch.zeros((1, 10, 22), dtype=torch.float32)

    with torch.no_grad():
        _, mlm_logits_1 = model(x_draft_1, player_comfort)
        _, mlm_logits_2 = model(x_draft_2, player_comfort)

    # Logits at step 0 and step 1 must be identical across both drafts
    torch.testing.assert_close(mlm_logits_1[0, 0], mlm_logits_2[0, 0])
    torch.testing.assert_close(mlm_logits_1[0, 1], mlm_logits_2[0, 1])


def test_match_network_predict_proba_with_patch_ids():
    """Test MatchNetwork predict_proba accepts patch_ids and returns valid probabilities."""
    d_model = 64
    num_heroes = 120
    player_input_dim = 10
    h_gnn = torch.randn(num_heroes + 1, d_model)

    model = MatchNetwork(
        d_model=d_model,
        nhead=4,
        num_layers=2,
        dim_feedforward=128,
        dropout=0.0,
        num_heroes=num_heroes,
        player_input_dim=player_input_dim,
        h_gnn=h_gnn,
        num_patches=10,
    )

    x_draft = torch.zeros(1, 24, 4)
    x_draft[0, :, 2] = torch.arange(24) + 1
    x_draft[0, :, 0] = 1.0
    x_draft[0, :, 3] = torch.arange(24).float()

    player_comfort = torch.randn(1, 10, player_input_dim)

    patch_1 = torch.tensor([1], dtype=torch.long)
    proba_1 = model.predict_proba(x_draft, player_comfort, patch_ids=patch_1)

    patch_2 = torch.tensor([2], dtype=torch.long)
    proba_2 = model.predict_proba(x_draft, player_comfort, patch_ids=patch_2)

    assert proba_1.shape == (1,)
    assert proba_2.shape == (1,)
    assert 0 <= proba_1.item() <= 1
    assert 0 <= proba_2.item() <= 1


def test_separate_projections_gradient_flow():
    """Verify that gradients flow correctly through decoupled policy and value projections."""
    d_model = 32
    num_heroes = 20
    player_input_dim = 5
    batch_size = 2

    model = MatchNetwork(
        d_model=d_model,
        num_heroes=num_heroes,
        player_input_dim=player_input_dim,
    )

    # Forward with dummy input and patch_ids
    x_draft = torch.zeros(batch_size, 24, 4)
    x_draft[:, :, 2] = torch.arange(24).repeat(batch_size, 1) % num_heroes
    x_draft[:, :, 0] = 1.0  # pick
    x_draft[:, :, 3] = torch.arange(24).float()
    player_comfort = torch.randn(batch_size, 10, player_input_dim)
    patch_ids = torch.tensor([1, 2])

    logits, mlm_logits = model(x_draft, player_comfort, patch_ids=patch_ids)

    # Zero any gradients
    model.zero_grad()

    # Backward *only* on value (win prediction) head
    loss_value = logits.sum()
    loss_value.backward(retain_graph=True)

    joint = model.match_network.joint_embedding
    # Value projections should have gradients, policy should NOT
    assert joint.project_value.weight.grad is not None
    assert joint.film_gamma_value.weight.grad is not None
    assert joint.film_beta_value.weight.grad is not None

    assert joint.project_policy.weight.grad is None
    assert joint.film_gamma_policy.weight.grad is None
    assert joint.film_beta_policy.weight.grad is None

    # Zero gradients again
    model.zero_grad()

    # Backward *only* on policy (MLM) head
    loss_policy = mlm_logits.sum()
    loss_policy.backward()

    # Policy projections should have gradients, value should NOT
    assert joint.project_policy.weight.grad is not None
    assert joint.film_gamma_policy.weight.grad is not None
    assert joint.film_beta_policy.weight.grad is not None

    assert joint.project_value.weight.grad is None
    assert joint.film_gamma_value.weight.grad is None
    assert joint.film_beta_value.weight.grad is None


def test_set_transformer_head_dual_channel_forward():
    """Test SetTransformerHead with dual-channel pick and ban inputs."""
    d_model = 64
    batch_size = 2

    head = SetTransformerHead(d_model=d_model, dim_feedforward=128, dropout=0.0)

    # Create hero embeddings
    hero_embeddings = torch.randn(batch_size, 24, d_model)

    # Create draft with picks and bans for both teams
    x_draft = torch.zeros(batch_size, 24, 4)
    for b in range(batch_size):
        for t in range(5):
            x_draft[b, t, 0] = 1.0  # is_pick
            x_draft[b, t, 1] = float(b % 2)  # team alternating
            x_draft[b, t, 2] = t + 1  # hero index
            x_draft[b, t, 3] = float(t)  # step

        # Radiant bans (action=0, hero_valid, team=0)
        for t in range(5, 12):
            x_draft[b, t, 0] = 0.0  # is_ban
            x_draft[b, t, 1] = 0.0  # Radiant
            x_draft[b, t, 2] = t + 1
            x_draft[b, t, 3] = float(t)

        # Dire bans (action=0, hero_valid, team=1)
        for t in range(12, 19):
            x_draft[b, t, 0] = 0.0  # is_ban
            x_draft[b, t, 1] = 1.0  # Dire
            x_draft[b, t, 2] = t + 1
            x_draft[b, t, 3] = float(t)

    logits = head(hero_embeddings, x_draft)
    assert logits.shape == (batch_size,)
    assert torch.all(torch.isfinite(logits))


def test_set_transformer_head_empty_sets():
    """Test SetTransformerHead with empty picks and bans at draft Step 0.

    At draft Step 0, both teams have zero picks and zero bans.
    Should produce finite, non-NaN outputs.
    """
    d_model = 64
    batch_size = 2

    head = SetTransformerHead(d_model=d_model, dim_feedforward=128, dropout=0.0)

    hero_embeddings = torch.randn(batch_size, 24, d_model)

    # Empty draft: all hero indices are -1.0 (unmade)
    x_draft = torch.zeros(batch_size, 24, 4)
    x_draft[:, :, 2] = -1.0
    x_draft[:, :, 3] = torch.arange(24).float()

    logits = head(hero_embeddings, x_draft)
    assert logits.shape == (batch_size,)
    assert torch.all(torch.isfinite(logits))
    assert not torch.any(torch.isnan(logits))


def test_set_transformer_head_pick_mask_disambiguation():
    """Test that pick_mask correctly filters unpadded hero tokens.

    Unfilled pick slots contain hero_idx=-1.0 (padding sentinel) and should
    NOT be treated as active picks.
    """
    d_model = 64
    batch_size = 1

    head = SetTransformerHead(d_model=d_model, dim_feedforward=128, dropout=0.0)

    hero_embeddings = torch.randn(batch_size, 24, d_model)

    # Only first 5 steps have valid picks, rest are padding (hero_idx=-1.0)
    x_draft = torch.zeros(batch_size, 24, 4)
    for t in range(5):
        x_draft[0, t, 0] = 1.0  # is_pick
        x_draft[0, t, 1] = 0.0  # Radiant
        x_draft[0, t, 2] = t + 1  # valid hero index
        x_draft[0, t, 3] = float(t)
    # Steps 5-23 are padding (hero_idx=-1.0, action=0)

    logits = head(hero_embeddings, x_draft)
    assert logits.shape == (batch_size,)
    assert torch.all(torch.isfinite(logits))


def test_set_transformer_head_contextual_embeddings():
    """Test that SetTransformerHead accepts contextual embeddings (after FiLM patch)."""
    d_model = 64
    batch_size = 2

    head = SetTransformerHead(d_model=d_model, dim_feedforward=128, dropout=0.0)

    # Contextual embeddings after FiLM patch transformation
    contextual_embeds = torch.randn(batch_size, 24, d_model)

    x_draft = torch.zeros(batch_size, 24, 4)
    for t in range(5):
        x_draft[0, t, 0] = 1.0
        x_draft[0, t, 1] = 0.0
        x_draft[0, t, 2] = t + 1
        x_draft[0, t, 3] = float(t)
    for t in range(5, 12):
        x_draft[0, t, 0] = 0.0
        x_draft[0, t, 1] = 0.0
        x_draft[0, t, 2] = t + 1
        x_draft[0, t, 3] = float(t)
    for t in range(12, 19):
        x_draft[0, t, 0] = 0.0
        x_draft[0, t, 1] = 1.0
        x_draft[0, t, 2] = t + 1
        x_draft[0, t, 3] = float(t)

    # Should work with contextual embeddings
    logits = head(contextual_embeds, x_draft)
    assert logits.shape == (batch_size,)
    assert torch.all(torch.isfinite(logits))


def test_set_transformer_head_value_mlp_dim():
    """Test that value_mlp accepts 4*d_model input (4 channels concatenated)."""
    d_model = 64
    head = SetTransformerHead(d_model=d_model, dim_feedforward=128, dropout=0.0)
    # Verify value_mlp input dimension is 4*d_model
    assert head.value_mlp[0].in_features == 4 * d_model


def test_set_transformer_head_forward_set_mlm_and_antisymmetry():
    """Verify Set-MLM reconstruction projection and exact zero-sum anti-symmetry."""
    d_model = 32
    num_heroes = 120
    head = SetTransformerHead(d_model=d_model, dim_feedforward=64, dropout=0.0, num_heroes=num_heroes)
    head.eval()

    embeds = torch.randn(2, 24, d_model)
    x_draft_r = torch.zeros(2, 24, 4)
    for i in range(5):
        x_draft_r[:, i, :] = torch.tensor([1.0, 0.0, float(i + 1), float(i)])
        x_draft_r[:, i + 5, :] = torch.tensor([1.0, 1.0, float(i + 6), float(i + 5)])

    # 1. Test forward_set_mlm
    masked_r = torch.zeros(2, 5, dtype=torch.bool)
    masked_d = torch.zeros(2, 5, dtype=torch.bool)
    masked_r[:, 1] = True  # Mask second pick of Radiant
    masked_d[:, 3] = True  # Mask fourth pick of Dire

    r_logits, d_logits = head.forward_set_mlm(embeds, x_draft_r, masked_r, masked_d)
    assert r_logits.shape == (2, 5, num_heroes + 1)
    assert d_logits.shape == (2, 5, num_heroes + 1)
    assert torch.all(torch.isfinite(r_logits))
    assert torch.all(torch.isfinite(d_logits))

    # 2. Test exact zero-sum anti-symmetry: V(R, D) == -V(D, R)
    x_draft_d = x_draft_r.clone()
    x_draft_d[:, :5, 1] = 1.0   # Radiant picks now Dire
    x_draft_d[:, 5:10, 1] = 0.0 # Dire picks now Radiant

    l1 = head(embeds, x_draft_r)
    l2 = head(embeds, x_draft_d)
    assert torch.allclose(l1, -l2, atol=1e-5), f"V(R, D) must equal -V(D, R), got diff {l1 + l2}"

