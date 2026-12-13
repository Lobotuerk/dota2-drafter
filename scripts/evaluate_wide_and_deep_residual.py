#!/usr/bin/env python3
"""Benchmark of the Wide & Deep Res-SetNet (Linear Anchor + Neural SSL Residual).

Literature Foundation:
1. Cheng et al. (Google, 2016) - Wide & Deep Learning for Recommender Systems
2. Gorishniy et al. (NeurIPS 2021) - Revisiting Deep Learning Models for Tabular Data
3. Hodge et al. (IEEE Trans. Games 2019) - Win Prediction in Multiplayer Esports
4. Chen et al. (2024) - DAWN: Domain-Aware Win-rate Networks in MOBAs

Evaluates on the 107 DreamLeague Season 30 matches (Patch 7.42a) across multiple random seeds.
"""

from __future__ import annotations

import argparse
import glob
import sqlite3
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from rich.console import Console
from rich.table import Table

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dota2drafter.models.match_network import SetTransformerHead
from dota2drafter.models.role_drafter import teams_from_drafts
from dota2drafter.processor.patch_catalog import LATEST_PATCH_ID
from dota2drafter.training.pub_value import fit_pub_value
from scripts.sweep_pub_percentages import load_dataset

console = Console()


def extract_curated_modern_core_pubs(data_dir: Path, min_appearances: int = 20) -> torch.Tensor:
    """Extract pub matches with >= 2 core pro players on modern patches (>= 7.41e)."""
    draft_files = sorted(data_dir.glob("drafts_batch_*.pt"))
    pro_counts = Counter()
    for f in draft_files:
        d = torch.load(f, weights_only=False)
        for p in d["radiant_players"]:
            for x in p:
                val = x.item() if hasattr(x, "item") else x
                if val > 0: pro_counts[int(val)] += 1
        for p in d["dire_players"]:
            for x in p:
                val = x.item() if hasattr(x, "item") else x
                if val > 0: pro_counts[int(val)] += 1

    core_pros = {pid for pid, c in pro_counts.items() if c >= min_appearances}

    pub_files = sorted(data_dir.glob("games_batch_*.pt"))
    all_x = []
    for f in pub_files:
        d = torch.load(f, weights_only=False)
        x = d["x"]
        pids = d.get("patch_ids", [])
        rp = d.get("radiant_players", [])
        dp = d.get("dire_players", [])
        for i in range(len(d["y"])):
            p = pids[i].item() if hasattr(pids[i], "item") else pids[i]
            if p < 21:  # Only modern patches (7.41e, 7.41f, 7.42a)
                continue
            pids_match = set()
            for v in rp[i]:
                val = v.item() if hasattr(v, "item") else v
                if val > 0: pids_match.add(int(val))
            for v in dp[i]:
                val = v.item() if hasattr(v, "item") else v
                if val > 0: pids_match.add(int(val))

            if len(pids_match & core_pros) >= 2:
                all_x.append(x[i])

    return torch.stack(all_x)


def train_and_eval_hybrid(
    train_pro: tuple,
    test_pro: tuple,
    linear_train_logits: torch.Tensor,
    linear_test_logits: torch.Tensor,
    modern_core_pub_x: torch.Tensor,
    alpha_scale: float = 0.15,
    device: torch.device = torch.device("cpu"),
    epochs: int = 10,
    seed: int = 42,
) -> dict[str, float]:
    """Train Wide & Deep Hybrid: Linear Prior + Neural Set-MLM Residual."""
    torch.manual_seed(seed)
    num_heroes = 127
    d_model = 128

    head = SetTransformerHead(d_model=d_model, dim_feedforward=256, dropout=0.1, num_heroes=num_heroes).to(device)
    rgcn_path = Path("models/rgcn.pt")
    h_gnn = torch.load(rgcn_path, weights_only=True)["embedding.weight"].to(device)
    embed_table = torch.nn.Embedding.from_pretrained(h_gnn, freeze=False)

    # 1. Phase 1: Decoupled Set-MLM Pretraining on Curated Pubs (Zero win-labels used)
    ssl_optimizer = torch.optim.AdamW(
        list(head.sab_pick.parameters()) + list(head.cross_pick.parameters()) +
        list(head.set_mlm_head.parameters()) + [head.mask_token] + list(embed_table.parameters()),
        lr=3e-4, weight_decay=1e-2,
    )

    batch_size = 64
    pub_x = modern_core_pub_x.to(device)
    head.train()
    for epoch in range(epochs):
        perm = torch.randperm(len(pub_x), device=device)
        for i in range(0, min(len(pub_x), 4096), batch_size):
            bx = pub_x[perm[i : i + batch_size]]
            b_size = bx.size(0)
            masked_r = (torch.rand(b_size, 5, device=device) < 0.25)
            masked_d = (torch.rand(b_size, 5, device=device) < 0.25)
            h_indices = bx[:, :, 2].clamp(min=0).long()
            h_embeds = embed_table(h_indices)
            action_mask = (bx[:, :, 0] == 1.0) & (bx[:, :, 2] > 0.0)
            set_masks = head._get_set_pad_masks(action_mask, action_mask & False, bx[:, :, 1])
            true_r = head._extract_set(set_masks["r_pick_valid"], h_indices.unsqueeze(-1).float(), 5).squeeze(-1).long()
            true_d = head._extract_set(set_masks["d_pick_valid"], h_indices.unsqueeze(-1).float(), 5).squeeze(-1).long()
            eval_r = masked_r & (~set_masks["r_pick"])
            eval_d = masked_d & (~set_masks["d_pick"])
            r_logits, d_logits = head.forward_set_mlm(h_embeds, bx, eval_r, eval_d)
            loss = torch.tensor(0.0, device=device)
            terms = 0
            if eval_r.any(): loss = loss + F.cross_entropy(r_logits[eval_r], true_r[eval_r]); terms += 1
            if eval_d.any(): loss = loss + F.cross_entropy(d_logits[eval_d], true_d[eval_d]); terms += 1
            if terms > 0:
                loss = loss / terms
                ssl_optimizer.zero_grad()
                loss.backward()
                ssl_optimizer.step()

    # 2. Phase 2: Pro Fine-Tuning - Learns non-linear residual over linear anchor
    train_x, train_y = train_pro[0].to(device), train_pro[1].to(device)
    lin_train = linear_train_logits.detach().to(device)
    optimizer = torch.optim.AdamW(list(head.parameters()) + list(embed_table.parameters()), lr=3e-4, weight_decay=1e-2)

    head.train()
    for epoch in range(epochs):
        perm_pro = torch.randperm(len(train_x), device=device)
        for i in range(0, len(train_x), batch_size):
            b_idx = perm_pro[i : i + batch_size]
            bx, by, blin = train_x[b_idx], train_y[b_idx], lin_train[b_idx]
            h_indices = bx[:, :, 2].clamp(min=0).long()
            h_embeds = embed_table(h_indices)
            neural_res = head(h_embeds, bx)
            total_logits = blin + alpha_scale * neural_res
            eps_smooth = 0.10
            y_smooth = by * (1.0 - 2.0 * eps_smooth) + eps_smooth
            loss = F.binary_cross_entropy_with_logits(total_logits, y_smooth)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    # 3. Evaluation on test set
    test_x, test_y = test_pro[0].to(device), test_pro[1].to(device)
    head.eval()
    with torch.no_grad():
        test_h = test_x[:, :, 2].clamp(min=0).long()
        test_embeds = embed_table(test_h)
        neural_test = head(test_embeds, test_x)
        total_test = linear_test_logits.to(device) + alpha_scale * neural_test
        probs = torch.sigmoid(total_test).cpu().numpy()
        y_true = test_y.cpu().numpy()

        acc = float(((probs >= 0.5) == y_true).mean())
        bce = float(F.binary_cross_entropy(torch.tensor(probs, dtype=torch.double), test_y.cpu().double()).item())
        brier = float(np.mean((probs - y_true) ** 2))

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
    parser.add_argument("--alpha", type=float, default=0.15)
    args = parser.parse_args()

    console.rule("[bold cyan]Wide & Deep Res-SetNet Benchmark on 107 DreamLeague Season 30 Matches[/bold cyan]")
    device = torch.device(args.device)

    console.print("Loading dataset splits...")
    train_pro, test_pro, (x_742a, y_742a), (x_all, y_all) = load_dataset(args.data_dir)
    console.print(f"Pro Matches: [cyan]{len(train_pro[0]):,}[/cyan] Train, [cyan]{len(test_pro[0])}[/cyan] Test (DL30, Patch 7.42a)")

    console.print("Extracting curated modern core pub dataset (>=7.41e, >=2 core pros)...")
    modern_core_pubs = extract_curated_modern_core_pubs(args.data_dir, min_appearances=20)
    console.print(f"Curated Modern Core Pubs: [green]{len(modern_core_pubs):,}[/green] matches")

    # Fit linear reference model with same-patch pub prior
    console.print("\nFitting Linear Same-Patch Reference Anchor (pub_value.py)...")
    train_x, train_y, train_p, train_ids, train_r = train_pro
    test_x, test_y, test_p, test_ids, test_r = test_pro

    train_teams = teams_from_drafts(train_x)
    test_teams = teams_from_drafts(test_x)
    patch_count = max(LATEST_PATCH_ID, int(train_p.max())) + 1
    sub_teams = teams_from_drafts(x_742a[:1730])
    sub_y = y_742a[:1730]

    value_linear, _, _ = fit_pub_value(
        127, train_teams, train_y, train_p, train_ids, train_r,
        sub_teams, sub_y, patch_count
    )

    with torch.no_grad():
        linear_train_logits = value_linear(train_teams).float()
        linear_test_logits = value_linear(test_teams).float()
        y_true = test_y.cpu().numpy()
        probs_lin = linear_test_logits.sigmoid().cpu().numpy()
        acc_lin = float(((probs_lin >= 0.5) == y_true).mean()) * 100.0
        bce_lin = float(F.binary_cross_entropy(torch.tensor(probs_lin, dtype=torch.double), test_y.double()).item())
        brier_lin = float(np.mean((probs_lin - y_true) ** 2))

    seeds = [42, 123, 456]
    results = []

    for s in seeds:
        console.print(f"\nTraining Wide & Deep Res-SetNet (Seed {s})...")
        m = train_and_eval_hybrid(
            train_pro=train_pro,
            test_pro=test_pro,
            linear_train_logits=linear_train_logits,
            linear_test_logits=linear_test_logits,
            modern_core_pub_x=modern_core_pubs,
            alpha_scale=args.alpha,
            device=device,
            epochs=args.epochs,
            seed=s,
        )
        results.append((f"Res-SetNet (Seed {s})", m))

    # Display comparison table
    table = Table(title="Wide & Deep Res-SetNet vs Linear Anchor (107 DL30 Matches)", header_style="bold magenta")
    table.add_column("Architecture Configuration", style="bold")
    table.add_column("Holdout Accuracy (107) ↑", justify="right")
    table.add_column("Log Loss (107) ↓", justify="right")
    table.add_column("Brier Score (107) ↓", justify="right")

    table.add_row(
        "Linear Same-Patch Anchor (pub_value.py)",
        f"{acc_lin:.1f}%",
        f"{bce_lin:.5f}",
        f"{brier_lin:.5f}",
    )

    for label, m in results:
        table.add_row(
            label,
            f"{m['accuracy']:.1f}%",
            f"{m['log_loss']:.5f}",
            f"{m['brier_score']:.5f}",
        )

    mean_acc = np.mean([m["accuracy"] for _, m in results])
    mean_bce = np.mean([m["log_loss"] for _, m in results])
    mean_brier = np.mean([m["brier_score"] for _, m in results])

    table.add_section()
    table.add_row(
        "[bold green]Res-SetNet Cross-Seed Mean[/bold green]",
        f"[bold green]{mean_acc:.1f}%[/bold green]",
        f"[bold green]{mean_bce:.5f}[/bold green]",
        f"[bold green]{mean_brier:.5f}[/bold green]",
    )

    console.print("\n")
    console.print(table)


if __name__ == "__main__":
    main()
