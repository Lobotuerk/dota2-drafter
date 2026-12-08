"""Match-level holdout shared by representation learning and transformer training."""

from collections.abc import Sequence

import torch


def split_match_indices(
    n: int,
    patch_ids: Sequence | None = None,
    match_ids: Sequence | None = None,
    *,
    val_ratio: float = 0.4,
    seed: int = 42,
) -> tuple[list[int], list[int]]:
    if n < 2 or val_ratio <= 0:
        return list(range(n)), []
    patches = [int(patch) for patch in patch_ids] if patch_ids is not None else [0] * n
    latest = max(patches)
    eligible = [i for i, patch in enumerate(patches) if patch == latest]
    if match_ids is not None and all(str(match_ids[i]).isdigit() for i in eligible):
        eligible.sort(key=lambda i: int(match_ids[i]))
    count = min(n - 1, max(1, int(len(eligible) * val_ratio)))
    validation = eligible[-count:]
    held_out = set(validation)
    training = [i for i in range(n) if i not in held_out]
    order = torch.randperm(len(training), generator=torch.Generator().manual_seed(seed)).tolist()
    return [training[i] for i in order], validation


def match_count(batch: dict) -> int:
    return batch["x"].size(0) if batch["x"].ndim == 3 else 1


def batch_patch_ids(batch: dict) -> list[int]:
    values = batch.get("patch_ids")
    size = match_count(batch)
    return [int(values[i]) if values is not None and i < len(values) else 0 for i in range(size)]


def batch_match_ids(batch: dict) -> list[str | None]:
    values = batch.get("match_ids")
    return [str(values[i]) if values is not None and i < len(values) else None
            for i in range(match_count(batch))]


def holdout_rows(drafts: list[dict]) -> tuple[set[int], tuple[int, int | None] | None]:
    patches = [patch for batch in drafts for patch in batch_patch_ids(batch)]
    match_ids = [match for batch in drafts for match in batch_match_ids(batch)]
    return validation_holdout(len(patches), patches, match_ids)


def validation_holdout(n, patches, match_ids) -> tuple[set[int], tuple[int, int | None] | None]:
    _, validation = split_match_indices(n, patches, match_ids)
    if not validation:
        return set(), None
    first = validation[0]
    match_id = match_ids[first] if match_ids is not None else None
    patch = int(patches[first]) if patches is not None else 0
    return set(validation), (patch, int(match_id) if str(match_id).isdigit() else None)


def training_pub_rows(batch: dict, cutoff: tuple[int, int | None] | None) -> list[int]:
    if cutoff is None:
        return list(range(match_count(batch)))
    cutoff_patch, cutoff_match = cutoff
    return [
        i for i, (patch, match_id) in enumerate(zip(batch_patch_ids(batch), batch_match_ids(batch)))
        if ((cutoff_match is not None and str(match_id).isdigit() and int(match_id) < cutoff_match)
            or ((cutoff_match is None or not str(match_id).isdigit())
                and batch.get("patch_ids") is not None and patch < cutoff_patch))
    ]


def select_batch_rows(batch: dict, rows: list[int]) -> dict:
    size = match_count(batch)
    if rows == list(range(size)):
        return batch
    return {
        key: (value[rows] if isinstance(value, torch.Tensor) else [value[i] for i in rows])
        if ((isinstance(value, torch.Tensor) and value.ndim > 0) or isinstance(value, (list, tuple)))
        and len(value) == size else value
        for key, value in batch.items()
    }
