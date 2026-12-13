#!/usr/bin/env python3
"""Benchmark and evaluate Decoupled Self-Supervised Pretraining (Set-MLM) vs Pro-Only baseline.

Evaluation set:
    107 matches from DreamLeague Season 30 played on the current patch 7.42a.

Models compared:
    1. Reference Linear Model: Dense + Patch baseline (pub_value.py)
    2. Pro-Only Baseline: Neural SetTransformerHead trained exclusively on 21,037 pro matches (0 pubs)
    3. Decoupled SSL Model: Set-MLM self-supervised pretraining on pro-mimetic pub compositions
       (zero win/loss labels used!), followed by pro fine-tuning on 21,037 pro matches.

Usage:
    python scripts/evaluate_decoupled_ssl.py --device cuda --epochs 10
"""

from __future__ import annotations

import argparse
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


def load_dataset_splits(data_dir: Path):
    """Load tournament draft matches with DreamLeague Season 30 (Patch 7.42a, 107 matches) as holdout."""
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

    # Load pro-mimetic pub matches for SSL
    game_files = sorted(data_dir.glob("games_batch_*.pt"))[:10]  # Up to 10,000 matches
    all_pubs_x = []
    for f in game_files:
        data = torch.load(f, weights_only=False)
        all_pubs_x.append(data["x"])

    x_pubs = torch.cat(all_pubs_x, dim=0)
    return (
        (train_pro_x, train_pro_y, train_pro_p, train_pro_ids, train_pro_r),
        (test_pro_x, test_pro_y, test_pro_p, test_pro_ids, test_pro_r),
        x_pubs,
    )


def evaluate_linear_reference(train_pro: tuple, test_pro: tuple, num_heroes: int) -> dict[str, float]:
    """Train and evaluate the reference Dense + Patch linear model from pub_value.py."""
    train_x, train_y, train_p, train_ids, train_r = train_pro
    test_x, test_y, test_p, test_ids, test_r = test_pro

    train_teams = teams_from_drafts(train_x)
    test_teams = teams_from_drafts(test_x)
    patch_count = max(LATEST_PATCH_ID, int(train_p.max())) + 1

    value_model, _, _ = fit_pub_value(
        num_heroes, train_teams, train_y, train_p, train_ids, train_r,
        None, None, patch_count
    )

    with torch.no_grad():
        preds = value_model(test_teams).sigmoid().cpu().numpy()
        y_true = test_y.cpu().numpy()

        acc = float(((preds >= 0.5) == y_true).mean())
        bce = float(F.binary_cross_entropy(torch.tensor(preds, dtype=torch.double), test_y.double()).item())
        brier = float(np.mean((preds - y_true) ** 2))

    return {
        "accuracy": acc * 100.0,
        "log_loss": bce,
        "brier_score": brier,
    }


def train_and_evaluate(
    mode: str,
    train_pro: tuple,
    test_pro: tuple,
    x_pubs: torch.Tensor,
    device: torch.device,
    epochs: int = 10,
) -> dict[str, float]:
    """Train Neural Value Head under Pro-Only vs Decoupled SSL and evaluate on DreamLeague holdout."""
    torch.manual_seed(42)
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
    all_pub_x = x_pubs.to(device)

    # 1. Phase 1: Self-Supervised Pretraining on Pubs (Set-MLM, zero win-labels used!)
    if mode == "decoupled_ssl":
        console.print("  [SSL Pretraining] Pretraining SAB attention layers on pub compositions (Set-MLM)...")
        ssl_optimizer = torch.optim.AdamW(
            list(head.sab_pick.parameters()) + list(head.cross_pick.parameters()) +
            list(head.set_mlm_head.parameters()) + [head.mask_token] + list(embed_table.parameters()),
            lr=3e-4,
            weight_decay=1e-2,
        )

        batch_size = 64
        head.train()
        for epoch in range(epochs):
            perm = torch.randperm(len(all_pub_x), device=device)
            ssl_loss_epoch = 0.0
            batches = 0
            for i in range(0, min(len(all_pub_x), 4096), batch_size):
                batch_idx = perm[i : i + batch_size]
                bx = all_pub_x[batch_idx]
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
                ssl_loss_epoch += loss.item()
                batches += 1

    # 2. Phase 2: Pro Fine-Tuning on Tournament Matches
    console.print("  [Pro Fine-Tuning] Training Value MLP on 21,037 pro tournament matches...")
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data_dir", type=Path, default=Path("data"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--epochs", type=int, default=10)
    args = parser.parse_args()

    console.rule("[bold cyan]DreamLeague Season 30 (Patch 7.42a) Benchmark: Decoupled SSL vs Pro-Only[/bold cyan]")
    device = torch.device(args.device)

    console.print("Loading dataset splits...")
    train_pro, test_pro, x_pubs = load_dataset_splits(args.data_dir)
    console.print(f"Pro Matches: [cyan]{len(train_pro[0]):,}[/cyan] Train, [cyan]{len(test_pro[0])}[/cyan] Test (DreamLeague S30, Patch 7.42a)")
    console.print(f"Pub Matches for SSL Pretraining: [cyan]{len(x_pubs):,}[/cyan]")

    results = []

    # 1. Linear Reference Model
    console.print("\nEvaluating: [bold yellow]Reference Linear Model (pub_value.py Dense + Patch)[/bold yellow]...")
    metrics_linear = evaluate_linear_reference(train_pro, test_pro, num_heroes=127)
    results.append(("Reference Linear Model (pub_value.py)", metrics_linear))

    # 2. Neural Pro-Only Baseline
    console.print("\nEvaluating: [bold yellow]Neural Pro-Only Baseline (0 Pubs)[/bold yellow]...")
    metrics_pro = train_and_evaluate(
        mode="pro_only",
        train_pro=train_pro,
        test_pro=test_pro,
        x_pubs=x_pubs,
        device=device,
        epochs=args.epochs,
    )
    results.append(("Neural Pro-Only Baseline (0 Pubs)", metrics_pro))

    # 3. Decoupled SSL Model
    console.print("\nEvaluating: [bold yellow]Decoupled SSL (Pub Set-MLM + Pro Value)[/bold yellow]...")
    metrics_ssl = train_and_evaluate(
        mode="decoupled_ssl",
        train_pro=train_pro,
        test_pro=test_pro,
        x_pubs=x_pubs,
        device=device,
        epochs=args.epochs,
    )
    results.append(("Decoupled SSL (Pub Set-MLM + Pro Value)", metrics_ssl))

    # Display results table
    table = Table(title="Performance on 107 DreamLeague Season 30 Matches (Patch 7.42a)", header_style="bold magenta")
    table.add_column("Architecture Configuration", style="bold")
    table.add_column("Holdout Accuracy (107) ↑", justify="right")
    table.add_column("Log Loss (107) ↓", justify="right")
    table.add_column("Brier Score (107) ↓", justify="right")

    for label, m in results:
        table.add_row(
            label,
            f"{m['accuracy']:.1f}%",
            f"{m['log_loss']:.5f}",
            f"{m['brier_score']:.5f}",
        )

    console.print("\n")
    console.print(table)


if __name__ == "__main__":
    main()
