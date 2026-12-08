"""Fit and export the supported role-aware pub auxiliary checkpoint."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from research_data import ROOT, load_matches, team_picks
from train_role_drafter import load_training_drafts, prefix_policy_loss, save_checkpoint

from dota2drafter.models.lineup import SLOTS, frequencies, label_positions, logged_queries
from dota2drafter.models.role_drafter import RoleAwareDrafter
from dota2drafter.processor.patch_catalog import LATEST_PATCH_ID
from dota2drafter.training.roster_forecast import fit_roster_forecast


PRO_ONLY = "pro_only"


def train_policy(mode, hero_ids, patches, draft, pro_patch, counts, queries, pub, weights,
                 seed, updates, *, pub_role_weight=0.25):
    device = draft.device
    torch.manual_seed(seed + 5800)
    model = RoleAwareDrafter(hero_ids, patches).to(device)
    model.set_statistics(draft, pro_patch, counts)
    pro_rng = torch.Generator(device=device).manual_seed(seed + 7840)
    pub_rng = torch.Generator(device=device).manual_seed(seed + 1600)
    aux_bias = nn.Parameter(torch.zeros(len(hero_ids) + 1, device=device))
    params = list(model.policy.parameters()) + ([aux_bias] if mode not in (PRO_ONLY, "pub_roles") else [])
    optimizer = torch.optim.AdamW(params, lr=0.0015, weight_decay=0.01)
    pub_teams, pub_patch, pub_roles = pub
    if mode != PRO_ONLY:
        if mode == "weighted_aux":
            pub_order = torch.multinomial(weights, 128 * updates, replacement=True,
                                          generator=pub_rng).reshape(updates, 128)
        else:
            pub_order = torch.randint(len(pub_teams), (updates, 128), generator=pub_rng,
                                      device=device)
    for step in range(updates):
        rows = torch.randint(len(queries[0]), (256,), generator=pro_rng, device=device)
        pick, role = prefix_policy_loss(model.policy, (field[rows] for field in queries))
        loss = pick + 0.20 * role
        if mode != PRO_ONLY:
            own, enemy, patch, turn, legal, target, position = masked_rows(
                pub_teams, pub_patch, pub_roles, pub_order[step], pub_rng, len(hero_ids),
            )
            logits, roles = model.policy(own, enemy, patch, turn)
            if mode == "pub_roles":
                row = torch.arange(len(target), device=device)
                pub_role = F.cross_entropy(roles[row, target], position, ignore_index=-1,
                                           reduction="sum") / (position >= 0).sum().clamp_min(1)
                loss = pick + 0.20 * (role + pub_role_weight * pub_role) / (1 + pub_role_weight)
            else:
                aux = F.cross_entropy((logits + aux_bias).masked_fill(~legal, -torch.inf), target)
                loss = loss + 0.20 * aux
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    return model.eval()


def masked_rows(teams, patches, roles, rows, rng, hero_count):
    n = len(rows)
    device = teams.device
    b = torch.arange(n, device=device)
    who = torch.randint(2, (n,), device=device, generator=rng)
    slot = torch.randint(SLOTS, (n,), device=device, generator=rng)
    full = teams[rows, who]
    own = full.clone()
    own[b, slot] = 0
    enemy = teams[rows, 1 - who]
    available = torch.ones((n, hero_count + 1), device=device, dtype=torch.bool)
    available.scatter_(1, own, False)
    available.scatter_(1, enemy, False)
    return own, enemy, patches[rows], torch.full_like(rows, 24), available, full[b, slot], roles[rows, who, slot]


def export_candidate(args):
    if not torch.cuda.is_available():
        raise RuntimeError("The pub transfer experiment requires CUDA")
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    gpu = torch.device("cuda")
    data = ROOT / "data"
    h = sorted(map(int, json.loads((data / "hero_indexer.json").read_text(encoding="utf-8"))))
    indexer = {a: i + 1 for i, a in enumerate(h)}
    n = len(h)
    px, y, ids, patches = load_matches(data, "drafts_batch_*.pt")
    bx, _, b_ids, b_patches = load_matches(data, "games_batch_*.pt")
    pro_cpu, pub_cpu = team_picks(px, n), team_picks(bx, n)
    pos = label_positions(args.positions, ids, pro_cpu, indexer,
                          batches=sorted(data.glob("drafts_batch_*.pt"))).to(gpu)
    pub_roles = label_positions(args.pub_positions or data / "pub_positions.jsonl", b_ids, pub_cpu,
                                indexer, batches=sorted(data.glob("games_batch_*.pt"))).to(gpu)
    assert not np.intersect1d(ids, b_ids).size
    x, y, pro = px.to(gpu), y.to(gpu), pro_cpu.to(gpu)
    pub = pub_cpu.to(gpu)
    pt, bt = (torch.as_tensor(a, device=gpu) for a in (patches, b_patches))
    patch_count = max(LATEST_PATCH_ID, int(patches.max()), int(b_patches.max())) + 1
    eligible = np.flatnonzero(b_ids <= ids.max())
    if not len(eligible):
        raise ValueError("No pub matches precede the latest pro training match")
    counts = frequencies(pro, pos, pt, n, patch_count)
    queries = logged_queries(x, pt, pro, pos, n)
    source = pub[eligible], bt[eligible], pub_roles[eligible]
    model = train_policy("pub_aux", h, patch_count, x, pt, counts, queries, source,
                         None, args.seed, args.updates)
    model.value.fit(pro, y)
    _, _, _, _, forecast_ids, rosters = load_training_drafts(data)
    if forecast_ids != ids.tolist():
        raise ValueError("Roster metadata does not align with the pro training rows")
    model.roster_forecast = fit_roster_forecast(x, y, rosters, forecast_ids, pt, n)
    save_checkpoint(model, args.output)
    print(f"Saved candidate for {len(x)} pro and {len(eligible)} pub matches to "
          f"{args.output.resolve()}")


def main(*, require_export_flag=False):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--positions", type=Path, default=ROOT / "data/pro_positions.jsonl")
    parser.add_argument("--pub-positions", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--updates", type=int, default=960)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--export-candidate", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if require_export_flag and not args.export_candidate:
        parser.error("Use --export-candidate to export a checkpoint. See research.md for benchmark commands.")
    if args.updates < 1:
        parser.error("Updates must be positive")
    export_candidate(args)


if __name__ == "__main__":
    main()
