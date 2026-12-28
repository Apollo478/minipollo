from enum import Enum
import datetime
import math
from dataclasses import dataclass
from minipollo.chunk import parse_timestamp


class MemoryCategory(Enum):
    OPINION = "opinion"
    PREFERENCE = "preference"
    INTEREST = "interest"
    EXPERIENCE = "experience"
    PERSONAL_FACT = "personal_fact"
    GOAL = "goal"
    BEHAVIOR = "behavior"
    RELATIONSHIP = "relationship"


class MemoryStatus(Enum):
    PENDING = "pending"
    APPROVED = "approved"
    REJECTED = "rejected"
    ARCHIVED = "archived"


@dataclass
class Memory:
    id: str
    category: MemoryCategory
    content: str
    confidence: float
    importance: float
    source_chunk: str
    source_message_index: int
    created_at: datetime.datetime
    updated_at: datetime.datetime
    status: MemoryStatus
    evidence: str

    def validate_memory(self) -> bool:
        if not isinstance(self.id, str) or not self.id.strip():
            return False

        if not isinstance(self.category, MemoryCategory):
            return False

        if not isinstance(self.status, MemoryStatus):
            return False

        if not isinstance(self.content, str) or not self.content.strip():
            return False

        if not isinstance(self.confidence, (int, float)):
            return False

        if not math.isfinite(self.confidence) or not 0 <= self.confidence <= 1:
            return False

        if not isinstance(self.importance, (int, float)):
            return False

        if not math.isfinite(self.importance) or not 0 <= self.importance <= 1:
            return False

        if not isinstance(self.source_chunk, str) or not self.source_chunk.strip():
            return False

        if (
            not isinstance(self.source_message_index, int)
            or isinstance(self.source_message_index, bool)
            or self.source_message_index < 0
        ):
            return False

        if not isinstance(self.created_at, datetime.datetime):
            return False

        if not isinstance(self.updated_at, datetime.datetime):
            return False

        if not isinstance(self.evidence, str) or not self.evidence.strip():
            return False

        return True

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "category": self.category.value,
            "content": self.content,
            "confidence": self.confidence,
            "importance": self.importance,
            "source_chunk": self.source_chunk,
            "source_message_index": self.source_message_index,
            "created_at": self.created_at.strftime("%Y-%m-%d %H:%M:%S"),
            "updated_at": self.updated_at.strftime("%Y-%m-%d %H:%M:%S"),
            "status": self.status.value,
            "evidence": self.evidence,
        }

    @staticmethod
    def from_dict(mem: dict) -> "Memory":
        return Memory(
            id=mem["id"],
            category=MemoryCategory(mem["category"]),
            content=mem["content"],
            confidence=mem["confidence"],
            importance=mem["importance"],
            source_chunk=mem["source_chunk"],
            source_message_index=mem["source_message_index"],
            created_at=parse_timestamp(mem["created_at"]),
            updated_at=parse_timestamp(mem["updated_at"]),
            status=MemoryStatus(mem["status"]),
            evidence=mem["evidence"],
        )


@dataclass
class MemoryEvidence:
    memory_id: str
    source_chunk: str
    source_message_index: int
    evidence: str
