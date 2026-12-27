import uuid
from datetime import datetime, timezone
import json
import re
from minipollo.llm import LocalLLMClient
from minipollo.memory.models import Memory, MemoryCategory, MemoryStatus
MEMORY_RESPONSE_SCHEMA = {
    "type": "json_schema",
    "schema": {
        "type": "object",
        "properties": {
            "memories": {
                "type": "array",
                "maxItems": 3,
                "items": {
                    "type": "object",
                    "properties": {
                        "category": {
                            "type": "string",
                            "enum": [
                                "OPINION",
                                "PREFERENCE",
                                "INTEREST",
                                "EXPERIENCE",
                                "PERSONAL_FACT",
                                "GOAL",
                                "BEHAVIOR",
                                "RELATIONSHIP",
                            ],
                        },
                        "content": {"type": "string"},
                        "confidence": {
                            "type": "number",
                            "minimum": 0,
                            "maximum": 1,
                        },
                        "importance": {
                            "type": "number",
                            "minimum": 0,
                            "maximum": 1,
                        },
                        "source_message_index": {
                            "type": "integer",
                            "minimum": 0,
                        },
                        "evidence": {"type": "string"},
                    },
                    "required": [
                        "category",
                        "content",
                        "confidence",
                        "importance",
                        "source_message_index",
                        "evidence",
                    ],
                    "additionalProperties": False,
                },
            }
        },
        "required": ["memories"],
        "additionalProperties": False,
    },
}


SYSTEM_PROMPT = """
You extract useful personal memories from a person's message history.

The messages are informal Discord messages. They may contain slang,
jokes, sarcasm, exaggeration, opinions, and incomplete sentences.

Extract information that helps another AI understand the author.

Categories:
- OPINION: beliefs, judgments, predictions, takes.
- PREFERENCE: likes, dislikes, personal preferences.
- INTEREST: topics, hobbies, things they follow.
- EXPERIENCE: things they have done or experienced.
- PERSONAL_FACT: age, background, circumstances.
- GOAL: ambitions and plans.
- BEHAVIOR: recurring habits or behavioral patterns.
- RELATIONSHIP: relationships with other people.

Rules:
1. Extract explicit opinions, preferences, interests, facts and goals
   even when they appear only once.
2. Opinions do not need to be objectively correct.
3. Preserve the author's actual meaning and tone.
4. Understand slang and informal expressions in context.
5. Do not interpret obvious jokes, memes or exaggerations as literal facts.
6. Do not invent context when a message is ambiguous.
7. Only infer recurring behavioral traits when multiple messages support them.
8. Do not extract information about other people as if it belongs to
   the author.
9. Combine duplicate or closely related memories.
10. Prefer useful memories, but do not be unnecessarily conservative.
11. Returning an empty list is appropriate only when the messages
    contain no useful information.
12. Every memory must reference a valid message index and include
    an exact supporting quote.

Return at most 3 distinct memories.

Return ONLY valid JSON:
{
  "memories": [
    {
      "category": "OPINION",
      "content": "Believes ...",
      "confidence": 0.9,
      "importance": 0.7,
      "source_message_index": 0,
      "evidence": "Exact original message excerpt"
    }
  ]
}
"""


class MemoryExtractor:
    def __init__(self, llm: LocalLLMClient):
        self.llm = llm

    def build_extraction_prompt(self, messages: list[str]) -> list[dict[str, str]]:
        numbered_messages = '\n'.join(
            f"[{index}] {message}" for index, message in enumerate(messages))
        return [
            {
                "role": "system",
                "content": SYSTEM_PROMPT,

            },
            {
                "role": "user",
                "content": (
                    "Extract useful personal memories from these messages. \n\n"
                    f"{numbered_messages}"
                ),
            },

        ]

    @staticmethod
    def _parse_json(response: str) -> dict:
        response = response.strip()
        # Handle accidental Markdown code fences.
        response = re.sub(
            r"^```(?:json)?\s*|\s*```$",
            "",
            response,
            flags=re.IGNORECASE,
        ).strip()

        try:
            result = json.loads(response)
        except json.JSONDecodeError as exc:
            raise ValueError("The LLM returned invalid json") from exc
        if not isinstance(result, dict):
            raise ValueError("Expected a JSON object.")

        if not isinstance(result.get("memories"), list):
            raise ValueError("Expected a 'memories' list.")

        return result

    def parse_extraction_response(
        self,
        response: str,
        source_chunk: str,
        messages: list[str],
    ) -> list[Memory]:
        result = self._parse_json(response)
        memories = []

        for item in result["memories"]:
            if not isinstance(item, dict):
                continue

            try:
                category = MemoryCategory(item["category"].lower())
                content = item["content"].strip()
                confidence = float(item["confidence"])
                importance = float(item["importance"])
                message_index = item["source_message_index"]
                evidence = item["evidence"].strip()

                if not content or not evidence:
                    continue

                if (
                    isinstance(message_index, bool)
                    or not isinstance(message_index, int)
                    or not 0 <= message_index < len(messages)
                ):
                    continue

                if not 0.0 <= confidence <= 1.0:
                    continue

                if not 0.0 <= importance <= 1.0:
                    continue

                # Evidence must actually appear in its claimed source.
                if evidence not in messages[message_index]:
                    continue

                now = datetime.now(timezone.utc)
                memory = Memory(
                    id=str(uuid.uuid4()),
                    created_at=now,
                    updated_at=now,
                    category=category,
                    content=content,
                    confidence=confidence,
                    importance=importance,
                    source_chunk=source_chunk,
                    source_message_index=message_index,
                    evidence=evidence,
                    status=MemoryStatus.PENDING,
                )
                memories.append(memory)

            except (KeyError, ValueError, TypeError, AttributeError) as exc:
                print(f"memory skipped: ", exc)
                continue

        return memories

    def extract_memories(self, messages: list[str], source_chunk: str) -> list[Memory]:
        if not messages:
            return []
        prompt = self.build_extraction_prompt(messages)
        # print("SYSTEM PROMPT:", prompt[0]["content"][:200])
        # print("USER PROMPT:", prompt[1]["content"])
        response = self.llm.generate(
            messages=prompt, temperature=0.2, max_tokens=512, response_format=MEMORY_RESPONSE_SCHEMA)
        # print("\n--- RAW RESPONSE ---")
        # print(response)
        # print("--- END RESPONSE ---")
        # return self.parse_extraction_response(response, source_chunk, messages)
        try:
            return self.parse_extraction_response(
                response=response,
                source_chunk=source_chunk,
                messages=messages,
            )
        except ValueError:
            print("\n--- RAW LLM RESPONSE ---")
            print(repr(response))
            print("--- END RESPONSE ---\n")
            raise
