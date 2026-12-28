
import uuid
import json
import re
import math

from datetime import datetime, timezone

from minipollo.llm import LocalLLMClient
from minipollo.memory.models import (
    Memory,
    MemoryCategory,
    MemoryStatus,
)


MEMORY_RESPONSE_SCHEMA = {
    "type": "json_schema",
    "schema": {
        "type": "object",
        "properties": {
            "memories": {
                "type": "array",
                "maxItems": 1,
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
                        "content": {
                            "type": "string",
                        },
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
                    },
                    "required": [
                        "category",
                        "content",
                        "confidence",
                        "importance",
                        "source_message_index",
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
You are a strict personal-memory extraction system.

Your task is to identify reliable, long-term information about
the AUTHOR of the supplied messages.

The messages are written by one person, but frequently contain
jokes, sarcasm, banter, roleplay, hypothetical scenarios,
quotes, and statements about other people.

Your priority is accuracy, not extraction volume.

## WHAT TO EXTRACT

Only extract information clearly supported by the author's messages:

- PERSONAL_FACT: Explicit facts about the author's life,
  background, age, education, location, or circumstances.
- OPINION: A genuine, clearly expressed personal belief or viewpoint.
- PREFERENCE: A clearly expressed like, dislike, or preference.
- INTEREST: A subject explicitly identified as an interest
  or supported by meaningful engagement.
- EXPERIENCE: A meaningful event explicitly described as
  something the author personally experienced.
- GOAL: An explicitly stated personal ambition or objective.
- BEHAVIOR: A recurring behavioral pattern supported by
  multiple examples.
- RELATIONSHIP: An explicitly established personal relationship.

## STRICT ATTRIBUTION RULES

1. Only extract information about the AUTHOR.
2. Never attribute statements about other people to the author.
3. First-person wording alone does not guarantee that a
   statement is genuine or autobiographical.
4. Never interpret roleplay, fictional scenarios, memes,
   copypastas, or hypothetical statements as personal facts.
5. Never interpret sarcasm, irony, exaggeration, or jokes
   as genuine opinions or preferences.
6. Do not infer personal information from usernames,
   nicknames, avatars, or playful descriptions.
7. Do not interpret a single mention of a subject as an
   established interest.
8. Do not infer recurring behavior from one message.
9. Do not infer preferences from temporary circumstances.
10. Do not infer beliefs, identity, relationships, or
    personal circumstances from ambiguous statements.

## MEMORY QUALITY RULES

- Extract only durable and useful information.
- Prefer explicit self-disclosure.
- Preserve the original meaning without exaggeration.
- Do not invent missing context.
- Do not turn fragments into complete personal claims.
- Do not convert questions into beliefs or preferences.
- Do not extract generic observations about the world.
- Do not extract conversational reactions or acknowledgments.
- Do not extract temporary moods or momentary situations.
- Do not generate memories merely to fill the output.
- Do not duplicate information.
- If a statement has multiple plausible interpretations,
  reject it.
## STRICT EVIDENCE AND INFERENCE RULES:

1. Every extracted claim MUST be directly supported by the
   selected TARGET message and its surrounding context.

2. Never invent personal attributes, identity, age, gender,
   physical characteristics, possessions, relationships,
   experience, or interests.

3. Never interpret a question as a statement about the author.
   Asking whether someone owns something does not mean the
   author owns it or is interested in it.

4. Never interpret fictional identities, roleplay, memes,
   absurd statements, or humorous self-descriptions as literal
   personal identity.

5. Never convert a philosophical statement into a personal
   goal, belief, or life philosophy unless the author clearly
   expresses that intention.

6. Context can clarify a statement, but it cannot create
   personal facts that the author never explicitly expressed.

7. Do not add explanations or details that are absent from
   the evidence.

8. If a claim requires guessing what the author meant,
   return no memory.

9. When uncertain whether a statement is serious or humorous,
   return no memory.

10. Prefer an empty memories array over a questionable memory.
## CONFIDENCE AND IMPORTANCE

Confidence measures how strongly the source supports
the extracted claim.

Importance measures how useful the information is
for understanding the author and predicting their responses.

Do not default to high scores.

A single explicit autobiographical statement can have
high confidence, but its importance may still be low.

## OUTPUT

Return at most ONE memory.

An empty memories array is correct when no reliable
personal information is present.

Never force an extraction.

source_message_index must reference the exact numbered
message that directly supports the memory.

Do not invent or paraphrase source evidence.

Return only valid JSON matching the supplied schema.
"""


class MemoryExtractor:

    def __init__(self, llm: LocalLLMClient):
        self.llm = llm

    def build_extraction_prompt(
        self,
        messages: list[str],
        target_start: int = 0,
        target_end: int | None = None
    ) -> list[dict[str, str]]:
        if target_end is None:
            target_end = len(messages)
        formatted_messages = []
        for index, message in enumerate(messages):
            if target_start <= index < target_end:
                label = "TARGET"
            else:
                label = "CONTEXT"
            formatted_messages.append(f"[{label} {index}] {message}")
            user_prompt = f"""
Analyze the following Discord messages written by the author.

Messages marked TARGET are eligible for memory extraction.
Messages marked CONTEXT are provided only to help interpret
the TARGET messages.

Use surrounding messages to understand:
- What a short reply refers to.
- Whether a statement is sarcastic, humorous, or serious.
- Whether the author is expressing their own opinion.
- Whether a statement is answering someone else's question.
- Whether a statement is hypothetical or literal.

IMPORTANT:
- Extract memories ONLY from TARGET messages.
- CONTEXT messages must never be selected as the source.
- A memory's source_message_index must be the index of its TARGET message.
- Evidence must be based on the exact TARGET message.
- Context may clarify meaning, but must not introduce unsupported facts.
- If context does not make the meaning clear, return no memory.

TARGET MESSAGE INDEX RANGE:
[{target_start}, {target_end - 1}]

MESSAGES:
{chr(10).join(formatted_messages)}

Return only valid JSON matching the supplied schema.
"""
        return [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ]

    @staticmethod
    def _parse_json(response: str) -> dict:
        response = response.strip()

        response = re.sub(
            r"^```(?:json)?\s*|\s*```$",
            "",
            response,
            flags=re.IGNORECASE,
        ).strip()

        try:
            result = json.loads(response)
        except json.JSONDecodeError as exc:
            raise ValueError(
                "The LLM returned invalid JSON."
            ) from exc

        if not isinstance(result, dict):
            raise ValueError("Expected a JSON object.")

        memories = result.get("memories")

        if not isinstance(memories, list):
            raise ValueError("Expected a memories list.")

        if len(memories) > 1:
            raise ValueError("The LLM returned more than one memory.")

        return result

    def parse_extraction_response(
        self,
        response: str,
        source_chunk: str,
        messages: list[str],
        target_start: int = 0,
        target_end: int | None = None
    ) -> list[Memory]:

        result = self._parse_json(response)
        memories = []

        for item in result["memories"]:

            if not isinstance(item, dict):
                continue

            try:
                category = MemoryCategory(
                    item["category"].lower()
                )

                content = item["content"]

                if not isinstance(content, str):
                    continue

                content = content.strip()

                if not content:
                    continue

                message_index = item["source_message_index"]

                if not isinstance(message_index, int) or isinstance(message_index, bool):
                    continue

                if not target_start <= message_index < target_end:
                    continue

                if message_index >= len(messages):
                    continue
                confidence = float(item["confidence"])
                importance = float(item["importance"])

                if not math.isfinite(confidence):
                    continue

                if not math.isfinite(importance):
                    continue

                if not 0.0 <= confidence <= 1.0:
                    continue

                if not 0.0 <= importance <= 1.0:
                    continue

                # Always use the original message as evidence.
                evidence = messages[message_index]

                if not evidence.strip():
                    continue

                now = datetime.now(timezone.utc)

                memory = Memory(
                    id=str(uuid.uuid4()),
                    category=category,
                    content=content,
                    confidence=confidence,
                    importance=importance,
                    source_chunk=source_chunk,
                    source_message_index=message_index,
                    created_at=now,
                    updated_at=now,
                    status=MemoryStatus.PENDING,
                    evidence=evidence,
                )

                if not memory.validate_memory():
                    continue

                memories.append(memory)

            except (KeyError, ValueError, TypeError, AttributeError) as exc:
                print(f"Memory skipped: {exc}")
                continue

        return memories

    def extract_memories(
        self,
        messages: list[str],
        source_chunk: str,
        target_start: int = 0,
        target_end: int | None = None
    ) -> list[Memory]:

        if not messages:
            return []

        prompt = self.build_extraction_prompt(
            messages, target_start, target_end)

        response = self.llm.generate(
            messages=prompt,
            temperature=0.2,
            max_tokens=192,
            response_format=MEMORY_RESPONSE_SCHEMA,
        )

        return self.parse_extraction_response(
            response=response,
            source_chunk=source_chunk,
            messages=messages,
            target_start=target_start,
            target_end=target_end
        )
