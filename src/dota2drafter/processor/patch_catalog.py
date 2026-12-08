"""Shared patch dates for match ingestion and live inference."""

import json
from datetime import datetime, timezone
from importlib.resources import files


_records = json.loads(
    files(__package__).joinpath("patch_dates.json").read_text(encoding="utf-8")
)
_patch_dates = sorted(
    (datetime.fromisoformat(record["effective_utc"]).replace(tzinfo=timezone.utc).timestamp(),
     record["id"])
    for record in _records
)
LATEST_PATCH_ID = _patch_dates[-1][1]


def get_patch_id(timestamp: int | None) -> int:
    """Return the patch active at a Unix timestamp, or the latest if unknown."""
    if not timestamp:
        return LATEST_PATCH_ID
    for effective_at, patch_id in reversed(_patch_dates):
        if timestamp >= effective_at:
            return patch_id
    return _patch_dates[0][1]
