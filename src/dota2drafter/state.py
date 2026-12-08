"""State management using SQLite for incremental pipeline execution."""

from __future__ import annotations

import sqlite3
from collections.abc import Generator
from contextlib import contextmanager
from enum import StrEnum
from pathlib import Path


class MatchStatus(StrEnum):
    PENDING = "pending"
    COMPLETED = "completed"
    FAILED = "failed"
    INVALID = "invalid"
    TEMP_FAILED = "temp_failed"


class StateDatabase:
    """SQLite-backed state tracker for pipeline progress."""

    def __init__(self, db_path: str | Path) -> None:
        self._db_path = Path(db_path)
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _init_db(self) -> None:
        with self._connection() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS leagues (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    tier INTEGER NOT NULL,
                    ended INTEGER NOT NULL DEFAULT 0
                )
            """)
            try:
                conn.execute("ALTER TABLE leagues ADD COLUMN ended INTEGER NOT NULL DEFAULT 0")
            except sqlite3.OperationalError:
                pass  # Column already exists
            try:
                conn.execute("ALTER TABLE leagues DROP COLUMN patch")
            except sqlite3.OperationalError:
                pass  # Column did not exist
            conn.execute("""
                CREATE TABLE IF NOT EXISTS matches (
                    match_id TEXT PRIMARY KEY,
                    status TEXT NOT NULL DEFAULT 'pending',
                    league_id TEXT,
                    radiant_win INTEGER,
                    error TEXT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (league_id) REFERENCES leagues(id)
                )
            """)
            conn.execute("CREATE INDEX IF NOT EXISTS matches_status_created ON matches(status, created_at)")
            conn.execute("CREATE TABLE IF NOT EXISTS discovery_cache (league_id TEXT PRIMARY KEY, checked_at REAL NOT NULL, cutoff TEXT NOT NULL)")
            conn.commit()

    @contextmanager
    def _connection(self) -> Generator[sqlite3.Connection, None, None]:
        conn = sqlite3.connect(self._db_path)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def insert_league(self, league_id: str, name: str, tier: int, ended: int = 0) -> None:
        """Insert or update a league record."""
        with self._connection() as conn:
            conn.execute(
                """INSERT OR REPLACE INTO leagues (id, name, tier, ended)
                   VALUES (?, ?, ?, ?)""",
                (league_id, name, tier, ended),
            )

    def get_ended_league_ids(self) -> set[str]:
        """Get the set of all league IDs that are marked as ended."""
        with self._connection() as conn:
            cursor = conn.execute("SELECT id FROM leagues WHERE ended = 1")
            return {row["id"] for row in cursor.fetchall()}

    def get_completed_matches_by_league(self) -> list[tuple[str, str | None]]:
        """Return (match_id, league_id) for every completed match."""
        with self._connection() as conn:
            cursor = conn.execute(
                "SELECT match_id, league_id FROM matches WHERE status = 'completed'"
            )
            return [(row["match_id"], row["league_id"]) for row in cursor.fetchall()]

    def delete_matches(self, match_ids: list[str]) -> int:
        """Delete the given matches, returning how many rows were removed."""
        if not match_ids:
            return 0
        placeholders = ",".join("?" for _ in match_ids)
        with self._connection() as conn:
            cursor = conn.execute(
                f"DELETE FROM matches WHERE match_id IN ({placeholders})",
                match_ids,
            )
            return cursor.rowcount

    def upsert_matches(self, matches: list[tuple[str, str, str | None]]) -> int:
        """Insert multiple match records if they do not already exist.

        Each tuple is (match_id, status, league_id).
        """
        with self._connection() as conn:
            conn.executemany(
                """INSERT OR IGNORE INTO matches (match_id, status, league_id)
                   VALUES (?, ?, ?)""",
                matches,
            )
            return conn.total_changes

    def insert_leagues(self, leagues: list[dict]) -> None:
        with self._connection() as conn:
            conn.executemany(
                "INSERT OR IGNORE INTO leagues (id, name, tier) VALUES (?, ?, ?)",
                [(str(item['id']), item.get('name', ''), item.get('tier', 2)) for item in leagues],
            )

    def cached_discoveries(self, cutoff: str) -> dict[str, float]:
        with self._connection() as conn:
            return {r['league_id']: r['checked_at'] for r in conn.execute(
                'SELECT league_id, checked_at FROM discovery_cache WHERE cutoff = ?', (cutoff,))}

    def record_discovery(self, league_id: str, cutoff: str, checked_at: float) -> None:
        with self._connection() as conn:
            conn.execute('INSERT OR REPLACE INTO discovery_cache VALUES (?, ?, ?)',
                         (str(league_id), checked_at, cutoff))

    def get_pending_matches(self, limit: int = 100) -> list[tuple[str, str]]:
        """Get pending matches for processing.

        Returns list of (match_id, league_id) tuples.
        """
        with self._connection() as conn:
            cursor = conn.execute(
                """SELECT match_id, league_id FROM matches
                   WHERE status = 'pending'
                   ORDER BY created_at
                   LIMIT ?""",
                (limit,),
            )
            return [(row["match_id"], row["league_id"]) for row in cursor.fetchall()]

    def mark_completed(self, match_id: str, radiant_win: bool | None = None) -> None:
        """Mark a match as completed."""
        with self._connection() as conn:
            updates = {"status": "completed", "updated_at": "CURRENT_TIMESTAMP"}
            if radiant_win is not None:
                updates["radiant_win"] = 1 if radiant_win else 0
            sets = ", ".join(f"{k} = ?" for k in updates)
            values = list(updates.values()) + [match_id]
            conn.execute(
                f"UPDATE matches SET {sets} WHERE match_id = ?",
                values,
            )

    def mark_completed_batch(self, matches: list[tuple[str, bool]]) -> None:
        """Mark multiple matches as completed in a single transaction."""
        with self._connection() as conn:
            for match_id, radiant_win in matches:
                win_val = 1 if radiant_win else 0
                conn.execute(
                    "UPDATE matches SET status = 'completed', radiant_win = ?, "
                    "updated_at = CURRENT_TIMESTAMP WHERE match_id = ?",
                    (win_val, match_id),
                )

    def requeue_unsaved(self, saved_ids: set[str]) -> int:
        """Requeue completed records whose draft is absent from saved batches."""
        with self._connection() as conn:
            completed = conn.execute("SELECT match_id FROM matches WHERE status = 'completed'")
            missing = [(row['match_id'],) for row in completed if row['match_id'] not in saved_ids]
            conn.executemany("UPDATE matches SET status = 'pending' WHERE match_id = ?", missing)
            return len(missing)

    def mark_failed(self, match_id: str, error: str) -> None:
        """Mark a match as failed with an error message."""
        with self._connection() as conn:
            conn.execute(
                """UPDATE matches SET status = 'failed', error = ?,
                   updated_at = CURRENT_TIMESTAMP WHERE match_id = ?""",
                (error, match_id),
            )

    def mark_invalid(self, match_id: str) -> None:
        """Mark a match as invalid (failed validation)."""
        with self._connection() as conn:
            conn.execute(
                """UPDATE matches SET status = 'invalid',
                   updated_at = CURRENT_TIMESTAMP WHERE match_id = ?""",
                (match_id,),
            )

    def mark_temp_failed(self, match_id: str) -> None:
        """Mark a match as temporarily failed so it is not retried in the same run."""
        with self._connection() as conn:
            conn.execute(
                """UPDATE matches SET status = 'temp_failed',
                   updated_at = CURRENT_TIMESTAMP WHERE match_id = ?""",
                (match_id,),
            )

    def reset_temp_failures(self) -> None:
        """Reset all temporarily failed matches back to pending status."""
        with self._connection() as conn:
            conn.execute(
                """UPDATE matches SET status = 'pending',
                   updated_at = CURRENT_TIMESTAMP WHERE status = 'temp_failed'"""
            )

    def get_stats(self) -> dict[str, int]:
        """Get processing statistics."""
        with self._connection() as conn:
            cursor = conn.execute(
                """SELECT status, COUNT(*) as count FROM matches GROUP BY status"""
            )
            return {row["status"]: row["count"] for row in cursor.fetchall()}

    def get_pending_count(self) -> int:
        """Get the count of pending matches."""
        with self._connection() as conn:
            cursor = conn.execute(
                "SELECT COUNT(*) as cnt FROM matches WHERE status = 'pending'"
            )
            return cursor.fetchone()["cnt"]
