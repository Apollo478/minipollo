import argparse
import logging
from pathlib import Path
import json
from collections import defaultdict
from minipollo.evaluate import load_records
from minipollo.llm import LocalLLMClient
from minipollo.memory.database import MemoryDatabase
from minipollo.memory.extractor import MemoryExtractor
from minipollo.io import load_messages

logger = logging.getLogger(__name__)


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
        })

    return chunks


def extract_record(record: dict, extractor: MemoryExtractor, database: MemoryDatabase) -> int:

    # memories = extractor.extract_memories(
    #     messages=record["messages"], source_chunk=record["source_chunk"])
    #
    # for memory in memories:
    #     print(memory)
    #     database.insert_memory(memory)
    # return len(memories)
    messages = record["messages"]
    source_chunk = record["source_chunk"]
    batch_size = 6
    saved = 0

    for start in range(0, len(messages), batch_size):
        batch = messages[start:start+batch_size]
        memories = extractor.extract_memories(
            messages=batch, source_chunk=source_chunk)
    for memory in memories:
        memory.source_message_index += start
        database.insert_memory(memory)
        saved += 1
    return saved


def run_extraction(chunks: list[dict], extractor: MemoryExtractor, database: MemoryDatabase) -> None:
    total_memories = 0
    failed_chunks = 0

    for index, chunk in enumerate(chunks, start=1):
        try:
            extracted = extract_record(
                record=chunk,
                extractor=extractor,
                database=database,
            )

            total_memories += extracted

        except Exception:
            failed_chunks += 1
            logger.exception(
                "Failed chunk %d/%d: %s",
                index,
                len(chunks),
                chunk["source_chunk"],
            )
        if index % 5 == 0 or index == len(chunks):
            logger.info(
                "Progress: %d/%d chunks | %d memories | %d failures",
                index,
                len(chunks),
                total_memories,
                failed_chunks,
            )

    logger.info("Extraction finished.")
    logger.info("Chunks processed: %d", len(chunks))
    logger.info("Memories extracted: %d", total_memories)
    logger.info("Failed chunks: %d", failed_chunks)


parser = argparse.ArgumentParser(
    description="Extract personal memorie for personality messages")
parser.add_argument("--input", type=Path,
                    default="Processed/personality_messages.jsonl")
parser.add_argument("--limit", type=int, default=20,
                    help="Maximum number of chunks. use 0 for all")

parser.add_argument("--database", type=Path, default=Path("Data/memory.db"))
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
