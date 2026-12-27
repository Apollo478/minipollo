
import sqlite3
from pathlib import Path
from contextlib import contextmanager
from typing import Iterator

from minipollo.memory.models import Memory, MemoryCategory, MemoryStatus


class MemoryDatabase:

    def __init__(self, db_path: str | Path = "Data/memory.db"):
        self.db_path = Path(db_path)

        if str(db_path) != ":memory:":
            self.db_path.parent.mkdir(parents=True, exist_ok=True)

        self.initialize_database()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        if str(self.db_path) == ":memory:":
            raise NotImplementedError(
                "Use a persistent connection for in-memory databases."
            )

        connection = sqlite3.connect(self.db_path)
        connection.row_factory = sqlite3.Row

        try:
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    def initialize_database(self) -> None:
        with self._connect() as connection:
            connection.execute("""
                CREATE TABLE IF NOT EXISTS memories (
                    id TEXT PRIMARY KEY,
                    category TEXT NOT NULL,
                    content TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    importance REAL NOT NULL,
                    source_chunk TEXT NOT NULL,
                    source_message_index INTEGER NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    status TEXT NOT NULL,
                    evidence TEXT NOT NULL
                )
            """)

            connection.execute("""
                CREATE INDEX IF NOT EXISTS idx_memories_category
                ON memories(category)
            """)

            connection.execute("""
                CREATE INDEX IF NOT EXISTS idx_memories_status
                ON memories(status)
            """)

    @staticmethod
    def _serialize(memory: Memory) -> dict:
        return memory.to_dict()

    @staticmethod
    def _deserialize(row: sqlite3.Row) -> Memory:
        return Memory.from_dict(dict(row))

    def insert_memory(self, memory: Memory) -> None:
        data = self._serialize(memory)

        with self._connect() as connection:
            connection.execute("""
                INSERT INTO memories (
                    id,
                    category,
                    content,
                    confidence,
                    importance,
                    source_chunk,
                    source_message_index,
                    created_at,
                    updated_at,
                    status,
                    evidence
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?,?)
            """, (
                data["id"],
                data["category"],
                data["content"],
                data["confidence"],
                data["importance"],
                data["source_chunk"],
                data["source_message_index"],
                data["created_at"],
                data["updated_at"],
                data["status"],
                data["evidence"],
            ))

    def get_memory(self, memory_id: str) -> Memory | None:
        with self._connect() as connection:
            row = connection.execute("""
                SELECT * FROM memories
                WHERE id = ?
            """, (memory_id,)).fetchone()

        return self._deserialize(row) if row else None

    def get_all_memories(
        self,
        status: MemoryStatus | None = None,
        limit: int | None = None,
        offset: int = 0
    ) -> list[Memory]:

        query = "SELECT * FROM memories"
        params = []

        if status is not None:
            query += " WHERE status = ?"
            params.append(status.value)

        query += " ORDER BY created_at DESC"

        if limit is not None:
            if limit < 0:
                raise ValueError("limit cannot be negative")
            query += " LIMIT ?"
            params.append(limit)

        if offset < 0:
            raise ValueError("offset cannot be negative")

        if limit is not None or offset > 0:
            if limit is None:
                query += " LIMIT -1"
            query += " OFFSET ?"
            params.append(offset)

        with self._connect() as connection:
            rows = connection.execute(query, params).fetchall()

        return [self._deserialize(row) for row in rows]

    def get_memories_by_category(
        self,
        category: MemoryCategory,
        status: MemoryStatus | None = None
    ) -> list[Memory]:

        query = """
            SELECT * FROM memories
            WHERE category = ?
        """
        params = [category.value]

        if status is not None:
            query += " AND status = ?"
            params.append(status.value)

        query += " ORDER BY importance DESC"

        with self._connect() as connection:
            rows = connection.execute(query, params).fetchall()

        return [self._deserialize(row) for row in rows]

    def update_memory(self, memory: Memory) -> bool:
        data = self._serialize(memory)

        with self._connect() as connection:
            cursor = connection.execute("""
                UPDATE memories SET
                    category = ?,
                    content = ?,
                    confidence = ?,
                    importance = ?,
                    source_chunk = ?,
                    source_message_index = ?,
                    created_at = ?,
                    updated_at = ?,
                    status = ?,
                    evidence = ?
                WHERE id = ?
            """, (
                data["category"],
                data["content"],
                data["confidence"],
                data["importance"],
                data["source_chunk"],
                data["source_message_index"],
                data["created_at"],
                data["updated_at"],
                data["status"],
                data["evidence"],
                data["id"],
            ))

        return cursor.rowcount > 0

    def delete_memory(self, memory_id: str) -> bool:
        with self._connect() as connection:
            cursor = connection.execute("""
                DELETE FROM memories
                WHERE id = ?
            """, (memory_id,))

        return cursor.rowcount > 0

    def memory_exists(self, memory_id: str) -> bool:
        with self._connect() as connection:
            row = connection.execute("""
                SELECT 1 FROM memories
                WHERE id = ?
            """, (memory_id,)).fetchone()

        return row is not None
