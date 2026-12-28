import argparse
import re
import logging
from pathlib import Path
import json
from collections import defaultdict
from minipollo.evaluate import load_records
from minipollo.llm import LocalLLMClient
from minipollo.memory.database import MemoryDatabase
from minipollo.memory.extractor import MemoryExtractor
from minipollo.io import load_messages
from minipollo.memory.models import Memory
from concurrent.futures import ThreadPoolExecutor, as_completed

logger = logging.getLogger(__name__)

FILLER_MESSAGES = {
    "lol", "lmao", "lmfao", "rofl",
    "haha", "hahaha", "hehe",
    "xd", "bruh",
    "yeah", "yea", "yep", "yup",
    "ok", "okay", "kk",
    "sure", "true",
    "fr", "ong", "oki", "okidoki",
    "bro", "wtf", "wth", "tf", "ig", "twin"
}

LOW_INFORMATION_PHRASES = {
    "bro what",
    "what the hell",
    "are you serious",
    "no way",
    "nah bro",
    "yeah bro",
    "i guess",
    "of course",
    "makes sense",
    "what do you mean",
    "how so",
    "for real",
    "thats crazy",
    "that's crazy",
}


def is_meaningful(message: str) -> bool:
    message = message.strip()
    if not message:
        return False

    if message.casefold() in FILLER_MESSAGES:
        return False
    if message.casefold() in LOW_INFORMATION_PHRASES:
        return False
    words = message.split()

    if len(words) <= 1:
        return False

    if not any(char.isalnum() for char in message):
        return False

    return True


def group_messages(messages: list[dict]) -> list[dict]:
    groups = defaultdict(list)

    for message in messages:
        key = (
            message["channel"],
            message["chunk_index"],
        )
        groups[key].append(message)

    chunks = []

    for (channel, chunk_index), group in groups.items():
        group.sort(key=lambda message: message["message_index"])

        chunks.append({
            "source_chunk": f"{channel}:{chunk_index}",
            "messages": [message["text"] for message in group],
            "message_indices": [
                message["message_index"] for message in group
            ],
        })

    return chunks


def filter_chunk(chunk: dict) -> dict | None:
    filtered = [
        (message, index)
        for message, index in zip(
            chunk["messages"],
            chunk["message_indices"],
        )
        if is_meaningful(message)
    ]

    if not filtered:
        return None

    messages, indices = zip(*filtered)

    return {
        **chunk,
        "messages": list(messages),
        "message_indices": list(indices),
    }


def extract_record(record: dict, extractor: MemoryExtractor) -> list[Memory]:
    messages = record["messages"]
    source_chunk = record["source_chunk"]

    batch_size = 24
    context_window = 2
    mems = []

    for start in range(0, len(messages), batch_size):
        end = min(start + batch_size, len(messages))

        context_start = max(0, start - context_window)
        context_end = min(len(messages), end + context_window)

        context_messages = messages[context_start:context_end]

        target_start = start - context_start
        target_end = end - context_start

        memories = extractor.extract_memories(
            messages=context_messages,
            source_chunk=source_chunk,
            target_start=target_start,
            target_end=target_end,
        )

        for memory in memories:
            memory.source_message_index += context_start
        if memories:
            mems.extend(memories)

    return mems


def run_extraction(chunks: list[dict], extractor: MemoryExtractor, database: MemoryDatabase) -> None:
    total_memories = 0
    failed_chunks = 0
    processed_chunks = 0
    pending_memories = []

    with ThreadPoolExecutor(max_workers=16) as executor:
        futures = {
            executor.submit(extract_record, chunk, extractor): chunk
            for chunk in chunks
        }

        for future in as_completed(futures):
            chunk = futures[future]
            processed_chunks += 1

            try:
                memories = future.result()

                if memories:
                    pending_memories.extend(memories)
                    total_memories += len(memories)

            except Exception:
                failed_chunks += 1
                logger.exception(
                    "Failed chunk %d/%d: %s",
                    processed_chunks,
                    len(chunks),
                    chunk["source_chunk"],
                )

            if len(pending_memories) >= 100:
                database.insert_memories(pending_memories)
                pending_memories.clear()

            if (
                processed_chunks % 5 == 0
                or processed_chunks == len(chunks)
            ):
                logger.info(
                    "Progress: %d/%d chunks | %d memories | %d failures",
                    processed_chunks,
                    len(chunks),
                    total_memories,
                    failed_chunks,
                )

    if pending_memories:
        database.insert_memories(pending_memories)

    logger.info("Extraction finished.")
    logger.info("Chunks processed: %d", processed_chunks)
    logger.info("Memories extracted: %d", total_memories)
    logger.info("Failed chunks: %d", failed_chunks)


parser = argparse.ArgumentParser(
    description="Extract personal memorie for personality messages")
parser.add_argument("--input", type=Path,
                    default="Processed/personality_messages.jsonl")
parser.add_argument("--limit", type=int, default=20,
                    help="Maximum number of chunks. use 0 for all")

parser.add_argument("--database", type=Path, default=Path("Data/memory.db"))
parser.add_argument(
    "--filter-only",
    action="store_true",
    help="Run filtering statistics without LLM extraction",
)
args = parser.parse_args()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)

if args.limit < 0:
    parser.error("--limit cannot be negative.")

if not args.input.is_file():
    parser.error(f"Input file does not exist: {args.input}")

messages = load_messages(args.input)
chunks = group_messages(messages)
logger.info("grouped %d chunks", len(chunks))

if args.limit:
    chunks = chunks[:args.limit]

logger.info("Loaded %d messages.", len(messages))
logger.info("Grouped into %d chunks.", len(chunks))
filtered_chunks = [
    filtered
    for chunk in chunks
    if (filtered := filter_chunk(chunk)) is not None
]


original_messages = sum(
    len(chunk["messages"]) for chunk in chunks
)

filtered_messages = sum(
    len(chunk["messages"]) for chunk in filtered_chunks
)

removed_messages = original_messages - filtered_messages

logger.info(
    "Messages: %d -> %d (%.1f%% retained, %d removed)",
    original_messages,
    filtered_messages,
    filtered_messages / original_messages * 100 if original_messages else 0,
    removed_messages,
)
logger.info(
    "Filtering: %d -> %d chunks (%.1f%% retained)",
    len(chunks),
    len(filtered_chunks),
    len(filtered_chunks) / len(chunks) * 100 if chunks else 0,
)
if args.filter_only:
    exit(0)

llm = LocalLLMClient(timeout=300)

if not llm.is_available():
    raise ConnectionError("The local LLM server is not available.")

extractor = MemoryExtractor(llm)
database = MemoryDatabase(str(args.database))
run_extraction(
    chunks=chunks,
    extractor=extractor,
    database=database,
)
