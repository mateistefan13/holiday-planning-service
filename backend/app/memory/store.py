"""Long-term memory: per-user preference store backed by SQLite."""

import json
import sqlite3
import threading
from datetime import datetime, timezone


class PreferenceStore:
    def __init__(self, path: str):
        self._conn = sqlite3.connect(path, check_same_thread=False)
        self._lock = threading.Lock()
        self._conn.execute(
            "CREATE TABLE IF NOT EXISTS preferences "
            "(user_id TEXT PRIMARY KEY, prefs TEXT NOT NULL)"
        )
        self._conn.commit()

    def get(self, user_id: str) -> list[str]:
        row = self._conn.execute(
            "SELECT prefs FROM preferences WHERE user_id = ?", (user_id,)
        ).fetchone()
        return json.loads(row[0]) if row else []

    def save(self, user_id: str, preferences: list[str]) -> list[str]:
        with self._lock:
            merged = self.get(user_id)[:]
            for pref in preferences:
                pref = (pref or "").strip()
                if pref and pref not in merged:
                    merged.append(pref)
            self._conn.execute(
                "INSERT INTO preferences (user_id, prefs) VALUES (?, ?) "
                "ON CONFLICT(user_id) DO UPDATE SET prefs = excluded.prefs",
                (user_id, json.dumps(merged, ensure_ascii=False)),
            )
            self._conn.commit()
        return merged

    def clear(self, user_id: str) -> None:
        with self._lock:
            self._conn.execute("DELETE FROM preferences WHERE user_id = ?", (user_id,))
            self._conn.commit()


class ConversationIndex:
    """Maps user_id -> conversation_id so a UI can list past conversations."""

    def __init__(self, path: str):
        self._conn = sqlite3.connect(path, check_same_thread=False)
        self._lock = threading.Lock()
        self._conn.execute(
            "CREATE TABLE IF NOT EXISTS conversations ("
            "user_id TEXT, conversation_id TEXT, preview TEXT, updated_at TEXT, "
            "PRIMARY KEY (user_id, conversation_id))"
        )
        self._conn.commit()

    def upsert(self, user_id: str, conversation_id: str, preview: str) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._lock:
            self._conn.execute(
                "INSERT INTO conversations (user_id, conversation_id, preview, updated_at) "
                "VALUES (?, ?, ?, ?) "
                "ON CONFLICT(user_id, conversation_id) "
                "DO UPDATE SET updated_at = excluded.updated_at",
                (user_id, conversation_id, preview, now),
            )
            self._conn.commit()

    def list_for_user(self, user_id: str) -> list[dict]:
        rows = self._conn.execute(
            "SELECT conversation_id, preview FROM conversations "
            "WHERE user_id = ? ORDER BY updated_at DESC LIMIT 50",
            (user_id,),
        ).fetchall()
        return [{"conversation_id": cid, "preview": preview} for cid, preview in rows]
