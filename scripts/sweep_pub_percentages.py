#!/usr/bin/env python3
"""Systematic sweep of pub data volume and patch alignment on 107 DreamLeague Season 30 matches.

Evaluates:
Part 1: Same-Patch Pub Scaling (Patch 7.42a only: 0%, 10%, 25%, 50%, 100% of 1,730 current-patch pubs)
Part 2: All-Patch Volume Sweep (0%, 5%, 10%, 25%, 50%, 100% of all 28,590 pubs)
Tested on both:
- Decoupled SSL (Set-MLM hero reconstruction)
- Reference Prior (pub_value.py linear prior)

Test set: 107 DreamLeague Season 30 matches (Patch 7.42a).
"""

from __future__ import annotations

import argparse
import glob
import sqlite3
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from rich.console import Console
from rich.table import Table

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dota2drafter.models.match_network import SetTransformerHead
from dota2drafter.models.role_drafter import teams_from_drafts
from dota2drafter.processor.patch_catalog import LATEST_PATCH_ID
from dota2drafter.training.pub_value import fit_pub_value

console = Console()


def load_dataset(data_dir: Path):
    """Load pro matches and split into 21,037 train and 107 DL30 test matches."""
    db_path = Path("state.db")
    dl30_mids = set()
    if db_path.exists():
        conn = sqlite3.connect(str(db_path))
        cursor = conn.cursor()
        cursor.execute('SELECT match_id FROM matches WHERE league_id = 20635 AND status = "completed"')
        dl30_mids = set(str(r[0]) for r in cursor.fetchall())

    draft_files = sorted(data_dir.glob("drafts_batch_*.pt"))
    train_x, train_y, train_p, train_ids, train_r = [], [], [], [], []
    test_x, test_y, test_p, test_ids, test_r = [], [], [], [], []

    for f in draft_files:
        data = torch.load(f, weights_only=False)
        pids = data.get("patch_ids", [])
        mids = data.get("match_ids", [])
        y = data.get("y", [])
        x = data.get("x", [])
        r_players = data.get("radiant_players", [])
        d_players = data.get("dire_players", [])

        for i, m in enumerate(mids):
            sm = str(m)
            p = pids[i].item() if hasattr(pids[i], "item") else pids[i]
            y_val = y[i].float() if hasattr(y[i], "float") else float(y[i])
            is_dl30_742a = (sm in dl30_mids) and (p == 24)

            roster_row = [
                [int(p) for p in r_players[i]],
                [int(p) for p in d_players[i]],
            ]
            numeric_id = int(sm) if sm.isdigit() else i

            if is_dl30_742a:
                test_x.append(x[i])
                test_y.append(y_val)
                test_p.append(p)
                test_ids.append(numeric_id)
                test_r.append(roster_row)
            else:
                train_x.append(x[i])
                train_y.append(y_val)
                train_p.append(p)
                train_ids.append(numeric_id)
                train_r.append(roster_row)

    train_pro_x = torch.stack(train_x)
    train_pro_y = torch.tensor(train_y)
    train_pro_p = torch.tensor(train_p, dtype=torch.long)
    train_pro_ids = torch.tensor(train_ids, dtype=torch.long)
    train_pro_r = torch.tensor(train_r, dtype=torch.long)

    test_pro_x = torch.stack(test_x)
    test_pro_y = torch.tensor(test_y)
    test_pro_p = torch.tensor(test_p, dtype=torch.long)
    test_pro_ids = torch.tensor(test_ids, dtype=torch.long)
    test_pro_r = torch.tensor(test_r, dtype=torch.long)

    # Load ALL pro-mimetic pub games and categorize by patch
    pub_files = sorted(data_dir.glob("games_batch_*.pt"))
    all_pubs_x, all_pubs_y, all_pubs_p = [], [], []
    for f in pub_files:
        data = torch.load(f, weights_only=False)
        all_pubs_x.append(data["x"])
        all_pubs_y.append(data["y"].float())
        all_pubs_p.append(data.get("patch_ids", torch.zeros(len(data["y"]), dtype=torch.long)))

    x_pubs = torch.cat(all_pubs_x, dim=0)
    y_pubs = torch.cat(all_pubs_y, dim=0)
    p_pubs = torch.cat(all_pubs_p, dim=0)

    # Separate same-patch (7.42a, patch 24) pubs vs all pubs
    mask_742a = (p_pubs == 24)
    x_pubs_742a = x_pubs[mask_742a]
    y_pubs_742a = y_pubs[mask_742a]

    return (
        (train_pro_x, train_pro_y, train_pro_p, train_pro_ids, train_pro_r),
        (test_pro_x, test_pro_y, test_pro_p, test_pro_ids, test_pro_r),
        (x_pubs_742a, y_pubs_742a),
        (x_pubs, y_pubs),
    )


def train_and_eval_neural_ssl(
    train_pro: tuple,
    test_pro: tuple,
    pub_subset_x: torch.Tensor | None,
    device: torch.device,
    epochs: int = 10,
    seed: int = 42,
) -> dict[str, float]:
    """Train SetTransformerHead under SSL pretraining on pub_subset_x then pro fine-tuning."""
    torch.manual_seed(seed)
    num_heroes = 127
    d_model = 128

    head = SetTransformerHead(
        d_model=d_model,
        dim_feedforward=256,
        dropout=0.1,
        num_heroes=num_heroes,
    ).to(device)

    # Load pre-trained RGCN embeddings
    rgcn_path = Path("models/rgcn.pt")
    h_gnn = torch.load(rgcn_path, weights_only=True)["embedding.weight"].to(device)
    embed_table = torch.nn.Embedding.from_pretrained(h_gnn, freeze=False)

    train_px, train_py = train_pro[0].to(device), train_pro[1].to(device)
    test_px, test_py = test_pro[0].to(device), test_pro[1].to(device)

    # 1. Phase 1: Self-Supervised Set-MLM Pretraining (if pub data provided)
    if pub_subset_x is not None and len(pub_subset_x) > 0:
        pub_x = pub_subset_x.to(device)
        ssl_optimizer = torch.optim.AdamW(
            list(head.sab_pick.parameters()) + list(head.cross_pick.parameters()) +
            list(head.set_mlm_head.parameters()) + [head.mask_token] + list(embed_table.parameters()),
            lr=3e-4,
            weight_decay=1e-2,
        )

        batch_size = 64
        head.train()
        for epoch in range(epochs):
            perm = torch.randperm(len(pub_x), device=device)
            for i in range(0, min(len(pub_x), 4096), batch_size):
                batch_idx = perm[i : i + batch_size]
                bx = pub_x[batch_idx]
                b_size = bx.size(0)

                # Random 25% masking on picks
                masked_r = (torch.rand(b_size, 5, device=device) < 0.25)
                masked_d = (torch.rand(b_size, 5, device=device) < 0.25)
                empty_mask = (~masked_r.any(dim=-1)) & (~masked_d.any(dim=-1))
                if empty_mask.any():
                    masked_r[empty_mask, 0] = True

                h_indices = bx[:, :, 2].clamp(min=0).long()
                h_embeds = embed_table(h_indices)

                action_mask = (bx[:, :, 0] == 1.0) & (bx[:, :, 2] > 0.0)
                team = bx[:, :, 1]
                set_masks = head._get_set_pad_masks(action_mask, action_mask & False, team)

                true_r = head._extract_set(set_masks["r_pick_valid"], h_indices.unsqueeze(-1).float(), 5).squeeze(-1).long()
                true_d = head._extract_set(set_masks["d_pick_valid"], h_indices.unsqueeze(-1).float(), 5).squeeze(-1).long()

                eval_r = masked_r & (~set_masks["r_pick"])
                eval_d = masked_d & (~set_masks["d_pick"])

                r_logits, d_logits = head.forward_set_mlm(h_embeds, bx, eval_r, eval_d)

                loss = torch.tensor(0.0, device=device)
                terms = 0
                if eval_r.any():
                    loss = loss + F.cross_entropy(r_logits[eval_r], true_r[eval_r])
                    terms += 1
                if eval_d.any():
                    loss = loss + F.cross_entropy(d_logits[eval_d], true_d[eval_d])
                    terms += 1
                if terms > 0:
                    loss = loss / terms

                ssl_optimizer.zero_grad()
                loss.backward()
                ssl_optimizer.step()

    # 2. Phase 2: Pro Fine-Tuning on 21,037 Pro Matches
    optimizer = torch.optim.AdamW(
        list(head.parameters()) + list(embed_table.parameters()),
        lr=3e-4,
        weight_decay=1e-2,
    )

    batch_size = 64
    head.train()
    for epoch in range(epochs):
        perm_pro = torch.randperm(len(train_px), device=device)
        for i in range(0, len(train_px), batch_size):
            batch_idx = perm_pro[i : i + batch_size]
            bx, by = train_px[batch_idx], train_py[batch_idx]
            h_indices = bx[:, :, 2].clamp(min=0).long()
            h_embeds = embed_table(h_indices)

            logits = head(h_embeds, bx)
            eps_smooth = 0.10
            y_smooth = by * (1.0 - 2.0 * eps_smooth) + eps_smooth
            loss = F.binary_cross_entropy_with_logits(logits, y_smooth)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    # Evaluation on 107-match DreamLeague Season 30 holdout
    head.eval()
    with torch.no_grad():
        test_h = test_px[:, :, 2].clamp(min=0).long()
        test_embeds = embed_table(test_h)
        logits = head(test_embeds, test_px)
        probs = torch.sigmoid(logits)

        y_true = test_py.cpu().numpy()
        y_pred = probs.cpu().numpy()

        acc = float(((y_pred >= 0.5) == y_true).mean())
        bce = float(F.binary_cross_entropy(probs, test_py).item())
        brier = float(np.mean((y_pred - y_true) ** 2))

    return {
        "accuracy": acc * 100.0,
        "log_loss": bce,
        "brier_score": brier,
    }


def eval_linear_pub_value(
    train_pro: tuple,
    test_pro: tuple,
    pub_teams: torch.Tensor | None,
    pub_outcomes: torch.Tensor | None,
    num_heroes: int = 127,
) -> dict[str, float]:
    """Train and evaluate reference pub_value.py linear model with pub prior."""
    train_x, train_y, train_p, train_ids, train_r = train_pro
    test_x, test_y, test_p, test_ids, test_r = test_pro

    t_teams = teams_from_drafts(train_x)
    v_teams = teams_from_drafts(test_x)
    patch_count = max(LATEST_PATCH_ID, int(train_p.max())) + 1

    value_model, _, _ = fit_pub_value(
        num_heroes, t_teams, train_y, train_p, train_ids, train_r,
        pub_teams, pub_outcomes, patch_count
    )

    with torch.no_grad():
        preds = value_model(v_teams).sigmoid().cpu().numpy()
        y_true = test_y.cpu().numpy()

        acc = float(((preds >= 0.5) == y_true).mean())
        bce = float(F.binary_cross_entropy(torch.tensor(preds, dtype=torch.double), test_y.double()).item())
        brier = float(np.mean((preds - y_true) ** 2))

    return {
        "accuracy": acc * 100.0,
        "log_loss": bce,
        "brier_score": brier,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data_dir", type=Path, default=Path("data"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--epochs", type=int, default=10)
    args = parser.parse_args()

    console.rule("[bold cyan]Systematic Pub Data Percentage & Patch Sweep on 107 DL30 Matches[/bold cyan]")
    device = torch.device(args.device)

    console.print("Loading dataset splits...")
    train_pro, test_pro, (x_742a, y_742a), (x_all, y_all) = load_dataset(args.data_dir)
    console.print(f"Pro Matches: [cyan]{len(train_pro[0]):,}[/cyan] Train, [cyan]{len(test_pro[0])}[/cyan] Test (DreamLeague S30, Patch 7.42a)")
    console.print(f"Same-Patch Pubs (7.42a): [green]{len(x_742a):,}[/green]")
    console.print(f"All Pro-Mimetic Pubs (All Patches): [cyan]{len(x_all):,}[/cyan]")

    # --- PART 1: SAME-PATCH (7.42a) PERCENTAGE SWEEP ---
    console.rule("[bold magenta]Part 1: Current Patch (7.42a) Pub Data Scaling[/bold magenta]")
    percentages_742a = [0, 10, 25, 50, 100]
    results_part1_ssl = []
    results_part1_linear = []

    for pct in percentages_742a:
        count = int(len(x_742a) * (pct / 100.0))
        sub_x = x_742a[:count] if count > 0 else None
        sub_y = y_742a[:count] if count > 0 else None
        sub_teams = teams_from_drafts(sub_x) if sub_x is not None else None

        console.print(f"  Testing [yellow]{pct}% of 7.42a pubs ({count:,} matches)[/yellow]...")
        # 1. Neural SSL
        m_ssl = train_and_eval_neural_ssl(train_pro, test_pro, sub_x, device=device, epochs=args.epochs)
        results_part1_ssl.append((f"{pct}% ({count:,} pubs)", m_ssl))

        # 2. Linear Model with Pub Prior
        m_lin = eval_linear_pub_value(train_pro, test_pro, sub_teams, sub_y, num_heroes=127)
        results_part1_linear.append((f"{pct}% ({count:,} pubs)", m_lin))

    # --- PART 2: ALL-PATCHES PERCENTAGE SWEEP ---
    console.rule("[bold magenta]Part 2: All-Patch Pub Database Scaling (0% to 100%)[/bold magenta]")
    percentages_all = [0, 5, 10, 25, 50, 100]
    results_part2_ssl = []

    for pct in percentages_all:
        count = int(len(x_all) * (pct / 100.0))
        sub_x = x_all[:count] if count > 0 else None

        console.print(f"  Testing [yellow]{pct}% of all pubs ({count:,} matches)[/yellow]...")
        m_ssl = train_and_eval_neural_ssl(train_pro, test_pro, sub_x, device=device, epochs=args.epochs)
        results_part2_ssl.append((f"{pct}% ({count:,} pubs)", m_ssl))

    # Display Part 1 Table: Neural SSL
    t1_ssl = Table(title="Part 1A: Neural Set Transformer (SSL) on Current Patch (7.42a) Pubs", header_style="bold green")
    t1_ssl.add_column("7.42a Pub Data Volume", style="bold")
    t1_ssl.add_column("Accuracy (107) ↑", justify="right")
    t1_ssl.add_column("Log Loss (107) ↓", justify="right")
    t1_ssl.add_column("Brier Score (107) ↓", justify="right")
    for label, m in results_part1_ssl:
        t1_ssl.add_row(label, f"{m['accuracy']:.1f}%", f"{m['log_loss']:.5f}", f"{m['brier_score']:.5f}")
    console.print("\n")
    console.print(t1_ssl)

    # Display Part 1 Table: Linear pub_value.py
    t1_lin = Table(title="Part 1B: Linear Reference Model (pub_value.py) on Current Patch (7.42a) Pubs", header_style="bold cyan")
    t1_lin.add_column("7.42a Pub Data Volume", style="bold")
    t1_lin.add_column("Accuracy (107) ↑", justify="right")
    t1_lin.add_column("Log Loss (107) ↓", justify="right")
    t1_lin.add_column("Brier Score (107) ↓", justify="right")
    for label, m in results_part1_linear:
        t1_lin.add_row(label, f"{m['accuracy']:.1f}%", f"{m['log_loss']:.5f}", f"{m['brier_score']:.5f}")
    console.print("\n")
    console.print(t1_lin)

    # Display Part 2 Table: All-Patch Neural SSL
    t2_ssl = Table(title="Part 2: Neural Set Transformer (SSL) on All-Patch Pub Database (28.5k Pubs)", header_style="bold yellow")
    t2_ssl.add_column("All-Patch Pub Data Volume", style="bold")
    t2_ssl.add_column("Accuracy (107) ↑", justify="right")
    t2_ssl.add_column("Log Loss (107) ↓", justify="right")
    t2_ssl.add_column("Brier Score (107) ↓", justify="right")
    for label, m in results_part2_ssl:
        t2_ssl.add_row(label, f"{m['accuracy']:.1f}%", f"{m['log_loss']:.5f}", f"{m['brier_score']:.5f}")
    console.print("\n")
    console.print(t2_ssl)


if __name__ == "__main__":
    main()
