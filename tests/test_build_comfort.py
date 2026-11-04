"""Tests for the 01c_build_comfort.py script."""

from __future__ import annotations

import subprocess
import sys
import math
from pathlib import Path
import pytest
import torch


def wilson_score(wins: int, n: int, z: float = 1.96) -> float:
    if n == 0:
        return 0.5
    p = wins / n
    denominator = 1 + z**2 / n
    center = p + z**2 / (2 * n)
    spread = z * math.sqrt((p * (1 - p) / n) + z**2 / (4 * n**2))
    return (center - spread) / denominator


def test_build_comfort_functional(tmp_path: Path) -> None:
    """Verify that 01c_build_comfort.py correctly builds the Hybrid Player Comfort Matrix."""
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    output_file = tmp_path / "player_comfort.pt"

    # Create mock batch data
    # Match 1: Radiant wins (y = 1.0)
    # Radiant players: 101 (hero 5), 102 (hero 12), 0 (anonymous), 104 (hero 20), 105 (hero 3)
    # Dire players: 201 (hero 8), 202 (hero -1), 203 (hero 45), 204 (hero 6), 205 (hero 77)
    #
    # Match 2: Radiant loses (y = 0.0) -> Dire wins
    # Radiant players: 101 (hero 5), 103 (hero 1), 104 (hero 20), 105 (hero 3), 106 (hero 14)
    # Dire players: 201 (hero 8), 202 (hero 15), 203 (hero 45), 204 (hero 6), 205 (hero 77)

    x_dummy = torch.randn(2, 24, 4)
    y_dummy = torch.tensor([1.0, 0.0])
    match_ids = ["match_1", "match_2"]

    radiant_players = [
        [101, 102, 0, 104, 105],
        [101, 103, 104, 105, 106],
    ]
    dire_players = [
        [201, 202, 203, 204, 205],
        [201, 202, 203, 204, 205],
    ]
    radiant_heroes = [
        [5, 12, -1, 20, 3],
        [5, 1, 20, 3, 14],
    ]
    dire_heroes = [
        [8, -1, 45, 6, 77],
        [8, 15, 45, 6, 77],
    ]

    mock_batch = {
        "x": x_dummy,
        "y": y_dummy,
        "match_ids": match_ids,
        "radiant_players": radiant_players,
        "dire_players": dire_players,
        "radiant_heroes": radiant_heroes,
        "dire_heroes": dire_heroes,
    }

    # Save mock batch
    torch.save(mock_batch, data_dir / "drafts_batch_00001.pt")

    # Run the script
    script_path = Path("scripts") / "01c_build_comfort.py"
    result = subprocess.run(
        [
            sys.executable,
            str(script_path),
            "--data_dir",
            str(data_dir),
            "--output",
            str(output_file),
        ],
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, f"Script failed: {result.stderr}"

    # Load results
    assert output_file.exists()
    comfort_map = torch.load(output_file, weights_only=True)

    vocab_size = 127  # default

    # Player 102: only hero 12, radiant win (+1). Total games = 1.
    assert 102 in comfort_map
    vec_102 = comfort_map[102]
    assert vec_102.shape == (vocab_size * 2,)
    # hero 12 -> 0-indexed as index 11
    assert torch.isclose(vec_102[11], torch.tensor(1.0))
    assert torch.isclose(vec_102[vocab_size + 11], torch.tensor(wilson_score(1, 1)))
    # Other affinities should be 0.0, other Wilson scores should be 0.5
    for i in range(vocab_size):
        if i != 11:
            assert vec_102[i] == 0.0
            assert vec_102[vocab_size + i] == 0.5

    # Player 202: in match 1 hero -1 (ignored). In match 2 hero 15, dire win (+1). Total games = 1.
    assert 202 in comfort_map
    vec_202 = comfort_map[202]
    assert vec_202.shape == (vocab_size * 2,)
    # hero 15 -> 0-indexed as index 14
    assert torch.isclose(vec_202[14], torch.tensor(1.0))
    assert torch.isclose(vec_202[vocab_size + 14], torch.tensor(wilson_score(1, 1)))
    for i in range(vocab_size):
        if i != 14:
            assert vec_202[i] == 0.0
            assert vec_202[vocab_size + i] == 0.5

    # Player 101: hero 5 played in win (+1) and loss (-1). Total games = 2.
    assert 101 in comfort_map
    vec_101 = comfort_map[101]
    assert vec_101.shape == (vocab_size * 2,)
    # hero 5 -> index 4. Affinity = 2/2 = 1.0. Wins = 1. Wilson score = wilson_score(1, 2)
    assert torch.isclose(vec_101[4], torch.tensor(1.0))
    assert torch.isclose(vec_101[vocab_size + 4], torch.tensor(wilson_score(1, 2)))
    for i in range(vocab_size):
        if i != 4:
            assert vec_101[i] == 0.0
            assert vec_101[vocab_size + i] == 0.5

    # Anonymous player 0 should NOT be in the map
    assert 0 not in comfort_map

    # Verify Point-in-Time per-match comfort tensors
    assert "match_1" in comfort_map
    assert "match_2" in comfort_map

    m1_comfort = comfort_map["match_1"]
    m2_comfort = comfort_map["match_2"]
    assert m1_comfort.shape == (10, vocab_size * 2)
    assert m2_comfort.shape == (10, vocab_size * 2)

    # In match 1 (first chronological game), player 101 (row 0) had 0 prior games:
    # All affinities 0.0, Wilson scores 0.5
    assert torch.all(m1_comfort[0, :vocab_size] == 0.0)
    assert torch.all(m1_comfort[0, vocab_size:] == 0.5)

    # In match 2 (second chronological game), player 101 (row 0) had 1 prior game (hero 5 win in match 1):
    # Affinity on hero 5 = 1.0, Wilson score = wilson_score(1, 1).
    # Crucially, player 101's loss on match 2 is NOT present in m2_comfort!
    assert torch.isclose(m2_comfort[0, 4], torch.tensor(1.0))
    assert torch.isclose(m2_comfort[0, vocab_size + 4], torch.tensor(wilson_score(1, 1)))


def test_build_comfort_with_pub_matches(tmp_path: Path) -> None:
    """Verify 01c_build_comfort.py incorporates high-MMR pub matches strictly for players seen in drafts."""
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    output_file = tmp_path / "player_comfort.pt"

    # Match 1 (Pro draft, ID: 100):
    # Pro player 501 plays hero 10 and wins (y=1.0)
    draft_batch = {
        "x": torch.randn(2, 24, 4),
        "y": torch.tensor([1.0, 0.0]),
        "match_ids": ["100", "300"],
        "patch_ids": [1, 1],
        "radiant_players": [
            [501, 502, 503, 504, 505],
            [501, 502, 503, 504, 505],
        ],
        "dire_players": [
            [601, 602, 603, 604, 605],
            [601, 602, 603, 604, 605],
        ],
        "radiant_heroes": [
            [10, 20, 30, 40, 50],
            [10, 20, 30, 40, 50],
        ],
        "dire_heroes": [
            [11, 21, 31, 41, 51],
            [11, 21, 31, 41, 51],
        ],
    }
    torch.save(draft_batch, data_dir / "drafts_batch_00001.pt")

    # Match 2 (Pub game, ID: 200 - played between match 100 and match 300):
    # Pro player 501 plays hero 7 in a pub and wins (y=1.0)
    # Match 4 (Pub game, ID: 250 - only random pub players, no pro players):
    # Random player 999 plays hero 3 and wins
    pub_batch = {
        "x": torch.randn(2, 24, 4),
        "y": torch.tensor([1.0, 1.0]),
        "match_ids": ["200", "250"],
        "patch_ids": [1, 1],
        "radiant_players": [
            [501, 888, 889, 890, 891],
            [990, 991, 992, 993, 994],
        ],
        "dire_players": [
            [892, 893, 894, 895, 896],
            [995, 996, 997, 998, 999],
        ],
        "radiant_heroes": [
            [7, 15, 25, 35, 45],
            [1, 2, 3, 4, 5],
        ],
        "dire_heroes": [
            [8, 16, 26, 36, 46],
            [6, 7, 8, 9, 10],
        ],
    }
    torch.save(pub_batch, data_dir / "games_batch_00001.pt")

    # Run script
    script_path = Path("scripts") / "01c_build_comfort.py"
    result = subprocess.run(
        [
            sys.executable,
            str(script_path),
            "--data_dir",
            str(data_dir),
            "--output",
            str(output_file),
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, f"Script failed: {result.stderr}"

    comfort_map = torch.load(output_file, weights_only=True)
    vocab_size = 127

    # 1. Random pub player 999 must NOT be in comfort_map (never played in a draft)
    assert 999 not in comfort_map
    assert 888 not in comfort_map

    # 2. Pro player 501 must be in comfort_map
    assert 501 in comfort_map

    # 3. Check point-in-time comfort for pro draft match 100:
    # Occurs before pub match 200, so player 501 has 0 prior games
    m100_comfort = comfort_map["100"]
    assert torch.all(m100_comfort[0, :vocab_size] == 0.0)
    assert torch.all(m100_comfort[0, vocab_size:] == 0.5)

    # 4. Check point-in-time comfort for pro draft match 300:
    # Occurs AFTER pub match 200 and pro draft match 100!
    # Player 501 has 2 prior games:
    # - Hero 10 (from match 100): 1 win, total = 2 games -> affinity = 0.5
    # - Hero 7 (from pub match 200): 1 win, total = 2 games -> affinity = 0.5
    m300_comfort = comfort_map["300"]
    # hero 10 -> index 9, hero 7 -> index 6
    assert torch.isclose(m300_comfort[0, 9], torch.tensor(0.5))
    assert torch.isclose(m300_comfort[0, 6], torch.tensor(0.5))
    assert torch.isclose(m300_comfort[0, vocab_size + 9], torch.tensor(wilson_score(1, 1)))
    assert torch.isclose(m300_comfort[0, vocab_size + 6], torch.tensor(wilson_score(1, 1)))

    # 5. Career vector for 501 reflects matches 100, 200, and 300 (total 3 games)
    vec_501 = comfort_map[501]
    # hero 10 played twice (matches 100 and 300), won 1 (match 100), lost 1 (match 300)
    # hero 7 played once (pub match 200), won 1
    assert torch.isclose(vec_501[9], torch.tensor(2.0 / 3.0))
    assert torch.isclose(vec_501[6], torch.tensor(1.0 / 3.0))
    assert torch.isclose(vec_501[vocab_size + 9], torch.tensor(wilson_score(1, 2)))
    assert torch.isclose(vec_501[vocab_size + 6], torch.tensor(wilson_score(1, 1)))


def test_build_comfort_with_players_file_not_in_drafts(tmp_path: Path) -> None:
    """Verify players listed in players.txt have comfort vectors generated even when not in drafts."""
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    output_file = tmp_path / "player_comfort.pt"
    players_file = tmp_path / "players.txt"

    # Write players.txt with player 777 (has pub games) and player 999999 (0 games)
    players_file.write_text(
        "Team Test:\nhttps://www.dotabuff.com/players/777\n999999\n",
        encoding="utf-8",
    )

    # Draft match only has player 501
    draft_batch = {
        "x": torch.randn(1, 24, 4),
        "y": torch.tensor([1.0]),
        "match_ids": ["100"],
        "patch_ids": [1],
        "radiant_players": [[501, 502, 503, 504, 505]],
        "dire_players": [[601, 602, 603, 604, 605]],
        "radiant_heroes": [[10, 20, 30, 40, 50]],
        "dire_heroes": [[11, 21, 31, 41, 51]],
    }
    torch.save(draft_batch, data_dir / "drafts_batch_00001.pt")

    # Pub match has player 777 (from players.txt, not in draft!) playing hero 15 and winning
    # Also includes casual pub player 888 (neither in drafts nor in players.txt)
    pub_batch = {
        "x": torch.randn(1, 24, 4),
        "y": torch.tensor([1.0]),
        "match_ids": ["200"],
        "patch_ids": [1],
        "radiant_players": [[777, 888, 889, 890, 891]],
        "dire_players": [[892, 893, 894, 895, 896]],
        "radiant_heroes": [[15, 2, 3, 4, 5]],
        "dire_heroes": [[6, 7, 8, 9, 10]],
    }
    torch.save(pub_batch, data_dir / "games_batch_00001.pt")

    # Run script
    script_path = Path("scripts") / "01c_build_comfort.py"
    result = subprocess.run(
        [
            sys.executable,
            str(script_path),
            "--data_dir",
            str(data_dir),
            "--players_file",
            str(players_file),
            "--output",
            str(output_file),
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, f"Script failed: {result.stderr}"

    comfort_map = torch.load(output_file, weights_only=True)
    vocab_size = 127

    # 1. Player 777 (from players.txt) MUST be in comfort_map
    assert 777 in comfort_map
    vec_777 = comfort_map[777]
    assert vec_777.shape == (vocab_size * 2,)
    # hero 15 -> index 14, 1 win out of 1 game
    assert torch.isclose(vec_777[14], torch.tensor(1.0))
    assert torch.isclose(vec_777[vocab_size + 14], torch.tensor(wilson_score(1, 1)))

    # 2. Player 999999 (from players.txt with 0 games) MUST be in comfort_map with neutral prior
    assert 999999 in comfort_map
    vec_zero = comfort_map[999999]
    assert torch.all(vec_zero[:vocab_size] == 0.0)
    assert torch.all(vec_zero[vocab_size:] == 0.5)

    # 3. Casual pub player 888 MUST NOT be in comfort_map
    assert 888 not in comfort_map
