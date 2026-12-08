"""Integration tests for the role-aware training and serving paths."""

import json

import pytest
import torch

from dota2drafter.models.lineup import label_positions
from dota2drafter.models.role_drafter import RoleAwareDrafter, teams_from_drafts
from dota2drafter.models.roster_forecast import RosterWinForecast, roster_tensor
from dota2drafter.processor.draft_schedule import get_draft_schedule
from dota2drafter.training.pub_value import load_same_patch_pubs
from dota2drafter.training.roster_forecast import fit_roster_forecast
from scripts import evaluate_draft, train_role_drafter


def sample_draft():
    return torch.tensor(
        [[kind == "pick", team, index + 1, index]
         for index, (kind, team) in enumerate(get_draft_schedule())],
        dtype=torch.float32,
    ).unsqueeze(0)


def test_pub_prior_uses_latest_500_eligible_matches(tmp_path):
    match_ids = list(range(506, 0, -1)) + [501]
    patches = [23 if mid in (503, 505) else 24 for mid in match_ids]
    torch.save({"x": sample_draft().repeat(len(match_ids), 1, 1),
                "y": torch.tensor([mid % 2 for mid in match_ids]),
                "match_ids": match_ids, "patch_ids": patches}, tmp_path / "games_batch_00001.pt")

    _, outcomes, ids = load_same_patch_pubs(tmp_path, 24, [504], 506, {503: 24}, 30, torch.device("cpu"))

    assert ids == list(range(4, 504))
    assert outcomes.tolist() == [mid % 2 for mid in ids]


def test_position_cache_retries_keep_complete_teams(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend("scripts")
    from fetch_experiment_positions import PositionCoverage

    path = tmp_path / "positions.jsonl"
    teams = [[[1, 2, 3, 4, 5], [6, 7, 8, 9, 10]]]
    indexer = {hero: hero for hero in range(1, 11)}
    coverage = PositionCoverage(path, {1: teams[0], 2: teams[0]}, indexer)
    missing = {"id": 1, "players": []}
    radiant = [{"heroId": hero, "isRadiant": True, "position": f"POSITION_{hero}"}
               for hero in range(1, 6)]
    dire = [{"heroId": hero, "isRadiant": False, "position": f"POSITION_{hero - 5}"}
            for hero in range(6, 11)]
    rows = [missing, {"id": 1, "players": radiant}, {"id": 1, "players": dire}]
    for row in rows:
        assert coverage.record(row)
    assert not coverage.record(missing)
    assert coverage.report()["both_teams"] == 1
    assert coverage.report()["not_fetched"] == 1

    path.write_text("\n".join(map(json.dumps, [*rows, missing])), encoding="utf-8")
    assert PositionCoverage(path, {1: teams[0], 2: teams[0]}, indexer).report() == coverage.report()
    labels = label_positions(path, [1], torch.tensor(teams), indexer)
    torch.testing.assert_close(labels, torch.arange(5).expand(1, 2, 5))
    historical = label_positions(path, [1], torch.tensor(teams), indexer, cache_limit=2)
    torch.testing.assert_close(historical, torch.tensor([[[0, 1, 2, 3, 4], [-1] * 5]]))


def test_prefix_mask_and_final_role_constraint():
    model = RoleAwareDrafter(list(range(1, 31)), 25)
    model.seen_patches[22] = True
    draft = sample_draft()
    turn = torch.tensor([23])
    own = teams_from_drafts(draft, turn)[0, 0, :4]
    model.credible_roles[22, own, torch.arange(4)] = True
    model.credible_roles[22, 30, 4] = True
    logits = model.policy_logits(draft, turn)
    assert torch.where(logits[0].isfinite())[0].tolist() == [30]
    draft[0, 23, 2] = 29
    torch.testing.assert_close(model.policy_logits(draft, turn), logits)

    model.credible_roles.zero_()
    fallback = model.policy_logits(draft, turn)
    assert fallback[0, 29].isfinite()
    assert not fallback[0, :24].isfinite().any()


@pytest.mark.parametrize("inline_positions", [False, True])
def test_train_reload_and_evaluate_with_no_legacy_artifacts(tmp_path, inline_positions):
    ids = list(range(1, 31))
    names = {i: f"Hero {i}" for i in ids}
    (tmp_path / "hero_indexer.json").write_text(json.dumps(names), encoding="utf-8")
    draft = sample_draft()
    teams = teams_from_drafts(draft)[0]
    batch = {"x": draft, "y": torch.ones(1), "match_ids": ["100"], "patch_ids": [22]}
    cache = tmp_path / "positions.jsonl"
    if inline_positions:
        batch["positions"] = torch.arange(5).expand(1, 2, 5)
    else:
        cache.write_text(json.dumps({
            "id": 100, "players": [
                {"heroId": int(hero), "position": f"POSITION_{i + 1}", "isRadiant": side == 0}
                for side, team in enumerate(teams) for i, hero in enumerate(team)
            ]
        }) + "\n", encoding="utf-8")
    torch.save(batch, tmp_path / "drafts_batch_00001.pt")
    if inline_positions:
        torch.save({"x": draft.repeat(4, 1, 1), "y": torch.tensor([1, 0, 0, 0]),
                    "match_ids": ["99", "100", "101", "98"], "patch_ids": [22, 22, 22, 21]},
                   tmp_path / "games_batch_00001.pt")
    model = train_role_drafter.train_role_drafter(
        tmp_path, cache, device=torch.device("cpu"), updates=1, batch_size=2,
    )
    path = tmp_path / "role.pt"
    train_role_drafter.save_checkpoint(model, path)
    checkpoint = torch.load(path, weights_only=True)
    restored = RoleAwareDrafter.from_checkpoint(checkpoint, ids, "cpu")
    assert restored.value_training["architecture"] == "dense_patch_pub_sparse"
    assert restored.value_training["pub_matches"] == int(inline_positions)
    torch.testing.assert_close(restored.roster_forecast.weights.double(), restored.value.weights)
    with pytest.raises(ValueError, match="hero mapping"):
        RoleAwareDrafter.from_checkpoint(checkpoint, sorted([*ids[:-1], 999]), "cpu")
    torch.testing.assert_close(restored.predict_proba(draft), model.predict_proba(draft))
    both = evaluate_draft.evaluate_draft(
        teams[0].tolist(), teams[1].tolist(), data_dir=str(tmp_path),
        hero_mapping_path=str(tmp_path / "hero_indexer.json"), checkpoint_path=str(path),
        device="cpu",
    )
    assert both[0] == pytest.approx(model.predict_proba(draft).item())
    assert sum(both) == pytest.approx(1)


def test_roster_forecast_round_trip_and_hero_only_ranking():
    heroes = list(range(1, 31))
    model = RoleAwareDrafter(heroes, 25)
    model.seen_patches[22] = True
    draft = sample_draft()
    hero_only = model.predict_proba(draft)
    model.roster_forecast = RosterWinForecast(len(heroes), 10)
    with torch.no_grad():
        model.roster_forecast.account_ids.copy_(torch.arange(1, 11))
        model.roster_forecast.ratings.copy_(torch.linspace(1, -1, 10))
        model.roster_forecast.strength_coef.fill_(1)
        model.roster_forecast.last_match_id.fill_(100)
    restored = RoleAwareDrafter.from_checkpoint(model.checkpoint(), heroes, "cpu")
    teams = teams_from_drafts(draft)
    roster = roster_tensor(list(range(1, 6)), list(range(6, 11)), torch.device("cpu"))
    assert restored.forecast(teams, roster, match_id=101) > hero_only
    with pytest.raises(ValueError, match="snapshot includes"):
        restored.forecast(teams, roster, match_id=100)
    torch.testing.assert_close(restored.predict_proba(draft), hero_only)
    roster[0, 0] = 0
    torch.testing.assert_close(restored.forecast(teams, roster), hero_only)


def test_calibration_labels_do_not_train_roster_coefficients():
    draft = sample_draft().repeat(10, 1, 1)
    roster = torch.arange(1, 11).reshape(1, 2, 5).repeat(10, 1, 1)
    ids = list(range(100, 110))
    patches = torch.full((10,), 22)
    y = torch.tensor([1, 0, 1, 0, 1, 0, 1, 0, 1, 0], dtype=torch.float32)
    first = fit_roster_forecast(draft, y, roster, ids, patches, 30)
    changed = y.clone()
    changed[-2:] = 1 - changed[-2:]
    second = fit_roster_forecast(draft, changed, roster, ids, patches, 30)
    torch.testing.assert_close(first.weights, second.weights)
    torch.testing.assert_close(first.strength_coef, second.strength_coef)
