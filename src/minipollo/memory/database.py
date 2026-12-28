
import sqlite3
from pathlib import Path
from contextlib import contextmanager
from typing import Iterator
from collections.abc import Iterable

from minipollo.memory.models import (
    Memory,
    MemoryCategory,
    MemoryStatus,
    MemoryEvidence,
)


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
        connection.execute("PRAGMA foreign_keys = ON")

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
                CREATE TABLE IF NOT EXISTS memory_evidence (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    memory_id TEXT NOT NULL,
                    source_chunk TEXT NOT NULL,
                    source_message_index INTEGER NOT NULL,
                    evidence TEXT NOT NULL,

                    FOREIGN KEY (memory_id)
                        REFERENCES memories(id)
                        ON DELETE CASCADE,

                    UNIQUE (
                        memory_id,
                        source_chunk,
                        source_message_index
                    )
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

            connection.execute("""
                CREATE INDEX IF NOT EXISTS idx_memory_evidence_memory
                ON memory_evidence(memory_id)
            """)

            # Migrate existing memories into the evidence table.
            connection.execute("""
                INSERT OR IGNORE INTO memory_evidence (
                    memory_id,
                    source_chunk,
                    source_message_index,
                    evidence
                )
                SELECT
                    id,
                    source_chunk,
                    source_message_index,
                    evidence
                FROM memories
            """)

    @staticmethod
    def _serialize(memory: Memory) -> dict:
        if not memory.validate_memory():
            raise ValueError(f"Invalid memory: {memory.id}")

        return memory.to_dict()

    @staticmethod
    def _deserialize(row: sqlite3.Row) -> Memory:
        return Memory.from_dict(dict(row))

    @staticmethod
    def _insert_evidence(
        connection: sqlite3.Connection,
        memory_id: str,
        source_chunk: str,
        source_message_index: int,
        evidence: str,
    ) -> None:
        connection.execute("""
            INSERT OR IGNORE INTO memory_evidence (
                memory_id,
                source_chunk,
                source_message_index,
                evidence
            )
            VALUES (?, ?, ?, ?)
        """, (
            memory_id,
            source_chunk,
            source_message_index,
            evidence,
        ))

    def insert_memory(self, memory: Memory) -> None:
        data = self._serialize(memory)

        with self._connect() as connection:
            connection.execute("""
                INSERT INTO memories (
                    id, category, content, confidence, importance,
                    source_chunk, source_message_index,
                    created_at, updated_at, status, evidence
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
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

            self._insert_evidence(
                connection,
                data["id"],
                data["source_chunk"],
                data["source_message_index"],
                data["evidence"],
            )

    def insert_memories(self, memories: Iterable[Memory]) -> None:
        serialized = [self._serialize(memory) for memory in memories]

        if not serialized:
            return

        rows = [
            (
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
            )
            for data in serialized
        ]

        evidence_rows = [
            (
                data["id"],
                data["source_chunk"],
                data["source_message_index"],
                data["evidence"],
            )
            for data in serialized
        ]

        with self._connect() as connection:
            connection.executemany("""
                INSERT INTO memories (
                    id, category, content, confidence, importance,
                    source_chunk, source_message_index,
                    created_at, updated_at, status, evidence
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, rows)

            connection.executemany("""
                INSERT OR IGNORE INTO memory_evidence (
                    memory_id,
                    source_chunk,
                    source_message_index,
                    evidence
                )
                VALUES (?, ?, ?, ?)
            """, evidence_rows)

    def add_evidence(self, evidence: MemoryEvidence) -> None:
        if not evidence.evidence.strip():
            raise ValueError("Evidence cannot be empty.")

        if evidence.source_message_index < 0:
            raise ValueError("Source message index cannot be negative.")

        with self._connect() as connection:
            self._insert_evidence(
                connection,
                evidence.memory_id,
                evidence.source_chunk,
                evidence.source_message_index,
                evidence.evidence,
            )

    def get_evidence(self, memory_id: str) -> list[MemoryEvidence]:
        with self._connect() as connection:
            rows = connection.execute("""
                SELECT memory_id, source_chunk,
                       source_message_index, evidence
                FROM memory_evidence
                WHERE memory_id = ?
                ORDER BY id
            """, (memory_id,)).fetchall()

        return [
            MemoryEvidence(
                memory_id=row["memory_id"],
                source_chunk=row["source_chunk"],
                source_message_index=row["source_message_index"],
                evidence=row["evidence"],
            )
            for row in rows
        ]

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
        offset: int = 0,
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
        status: MemoryStatus | None = None,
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

            if cursor.rowcount > 0:
                self._insert_evidence(
                    connection,
                    data["id"],
                    data["source_chunk"],
                    data["source_message_index"],
                    data["evidence"],
                )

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
