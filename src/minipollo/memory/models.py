from enum import Enum
import datetime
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
    status:  MemoryStatus
    evidence: str

    def validate_memory(self) -> bool:
        if self.id == "":
            return False
        if not isinstance(self.category, MemoryCategory):
            return False
        if self.confidence < 0 and self.confidence > 0:
            return False
        if self.importance < 0 and self.importance > 0:
            return False
        if self.source_chunk == "":
            return False
        if self.source_message_index < 0:
            return False
        if not isinstance(self.created_at, datetime.datetime):
            return False
        if not isinstance(self.updated_at, datetime.datetime):
            return False
        if not isinstance(self.status, MemoryStatus):
            return False
        return True

    def to_dict(self) -> dict:
        result = {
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
            "evidence": self.evidence
        }
        return result

    def from_dict(mem: dict):
        return Memory(
            mem["id"],
            MemoryCategory(mem["category"]),
            mem["content"],
            mem["confidence"],
            mem["importance"],
            mem["source_chunk"],
            mem["source_message_index"],
            parse_timestamp(mem["created_at"]),
            parse_timestamp(mem["updated_at"]),
            MemoryStatus(mem["status"]),
            mem["evidence"]
        )
