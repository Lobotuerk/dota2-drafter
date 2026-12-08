"""Dataset builder - aggregates processed matches and saves as .pt files."""

from __future__ import annotations

import logging
import os
from collections.abc import Callable
from pathlib import Path
from pickle import UnpicklingError
from tempfile import NamedTemporaryFile
from typing import Any

import torch

from dota2drafter.config import OutputConfig
from dota2drafter.processor.tensor_transformer import ProcessedMatch

logger = logging.getLogger(__name__)


class DatasetBuilder:
    """Aggregates processed matches and saves them as PyTorch .pt files."""

    def __init__(
        self, config: OutputConfig, prefix: str = "drafts_batch_", *,
        on_commit: Callable[[list[tuple[str, bool]]], None] | None = None,
    ) -> None:
        self._config = config
        self._prefix = prefix
        self._output_dir = Path(config.directory)
        self._output_dir.mkdir(parents=True, exist_ok=True)
        self._buffer: list[ProcessedMatch] = []
        self._on_commit = on_commit
        
        # Dynamically find the highest existing batch number in the directory
        existing_batches = list(self._output_dir.glob(f"{self._prefix}*.pt"))
        if existing_batches:
            batch_nums = []
            for path in existing_batches:
                try:
                    num = int(path.stem.split(self._prefix)[1])
                    batch_nums.append(num)
                except (IndexError, ValueError):
                    pass
            self._batch_count = max(batch_nums) if batch_nums else 0
        else:
            self._batch_count = 0

    def add(self, processed: ProcessedMatch) -> None:
        """Add a processed match to the buffer."""
        self._buffer.append(processed)

        if len(self._buffer) >= self._config.chunk_size:
            self._flush()

    def flush(self) -> None:
        """Flush any remaining matches in the buffer."""
        if self._buffer:
            self._flush()

    def saved_match_results(self, *, strict: bool = False) -> list[tuple[str, bool]]:
        """Read matches whose files may have been committed before their database updates."""
        results = {}
        for path in sorted(self._output_dir.glob(f"{self._prefix}*.pt")):
            try:
                batch = torch.load(path, weights_only=True, map_location="cpu")
            except (OSError, RuntimeError, EOFError, UnpicklingError) as exc:
                if strict:
                    raise RuntimeError(f"Cannot reconcile matches: unreadable batch {path}") from exc
                logger.warning("Ignoring unreadable batch %s during recovery: %s", path, exc)
                continue
            results.update(
                (str(mid), bool(label))
                for mid, label in zip(batch.get("match_ids", []), batch["y"])
            )
        return list(results.items())

    def _flush(self) -> None:
        """Write the current buffer to a .pt file."""
        if not self._buffer:
            return

        match_ids = [m.match_id for m in self._buffer]
        x_tensors = [m.x_tensor for m in self._buffer]
        y_tensors = [m.y_tensor for m in self._buffer]

        # Stack into batched tensors
        x_batch = torch.stack(x_tensors)  # (N, 24, 4)
        y_batch = torch.cat(y_tensors)  # (N,)
        positions = torch.stack([
            match.positions if match.positions is not None else torch.full((2, 5), -1)
            for match in self._buffer
        ])

        # Collect player and patch data
        radiant_players = []
        dire_players = []
        radiant_heroes = []
        dire_heroes = []
        patch_ids = []
        for m in self._buffer:
            radiant_players.append(m.radiant_players)
            dire_players.append(m.dire_players)
            radiant_heroes.append(m.radiant_heroes)
            dire_heroes.append(m.dire_heroes)
            patch_ids.append(m.patch_id)

        dataset: dict[str, Any] = {
            "x": x_batch,
            "y": y_batch,
            "match_ids": match_ids,
            "patch_ids": torch.tensor(patch_ids, dtype=torch.long),
            "positions": positions,
            "radiant_players": radiant_players,
            "dire_players": dire_players,
            "radiant_heroes": radiant_heroes,
            "dire_heroes": dire_heroes,
        }

        output_path = self._output_dir / f"{self._prefix}{self._batch_count + 1:05d}.pt"
        file = NamedTemporaryFile(dir=self._output_dir, suffix=".tmp", delete=False)
        temp_path = Path(file.name)
        try:
            with file:
                torch.save(dataset, file)
                file.flush()
                os.fsync(file.fileno())
            temp_path.replace(output_path)
        finally:
            temp_path.unlink(missing_ok=True)
        self._batch_count += 1

        logger.info(
            "Saved batch %d: %d matches -> %s",
            self._batch_count,
            len(self._buffer),
            output_path,
        )

        self._buffer.clear()
        if self._on_commit is not None:
            self._on_commit([(str(mid), bool(label)) for mid, label in zip(match_ids, y_batch)])

    def get_stats(self) -> dict[str, Any]:
        """Get dataset builder statistics."""
        return {
            "batches_saved": self._batch_count,
            "buffer_size": len(self._buffer),
            "output_dir": str(self._output_dir),
        }
