
import json
import random
import statistics
from collections import defaultdict, Counter
from pathlib import Path
from minipollo.io import load_messages
from minipollo.chunk import group_messages

INPUT = Path("Processed/personality_messages.jsonl")
OUTPUT = Path("Processed/sequence_analysis.json")

random.seed(5464131)


def word_count(text):
    return len(text.split())


def classify_length(text):
    count = word_count(text)

    if count <= 2:
        return "short"
    elif count <= 9:
        return "medium"
    return "long"


messages = load_messages(INPUT)
groups = group_messages(messages)

transitions = Counter()
sequence_lengths = []
short_streaks = []
message_count_per_chunk = []

samples = []

for group in groups.values():
    if not group:
        continue

    message_count_per_chunk.append(len(group))

    categories = [
        classify_length(msg["text"])
        for msg in group
    ]

    for a, b in zip(categories, categories[1:]):
        transitions[f"{a} -> {b}"] += 1

    streak = 0

    for category in categories:
        if category == "short":
            streak += 1
        else:
            if streak:
                short_streaks.append(streak)
            streak = 0

    if streak:
        short_streaks.append(streak)

    for i in range(len(group) - 4):
        window = group[i:i + 5]

        sequence_lengths.append(
            sum(word_count(m["text"]) for m in window)
        )

        if len(samples) < 100:
            samples.append(window)

result = {
    "total_chunks": len(groups),
    "message_count_per_chunk": {
        "average": round(
            statistics.mean(message_count_per_chunk), 2
        ),
        "median": statistics.median(message_count_per_chunk),
    },
    "five_message_windows": {
        "count": len(sequence_lengths),
        "average_total_words": round(
            statistics.mean(sequence_lengths), 2
        ) if sequence_lengths else 0,
    },
    "length_transitions": transitions.most_common(),
    "short_message_streaks": {
        "average": round(
            statistics.mean(short_streaks), 2
        ) if short_streaks else 0,
        "max": max(short_streaks, default=0),
        "distribution": Counter(short_streaks).most_common(15),
    },
    "samples": [
        [msg["text"] for msg in window]
        for window in random.sample(
            samples, min(30, len(samples))
        )
    ],
}

with OUTPUT.open("w", encoding="utf-8") as f:
    json.dump(result, f, indent=2, ensure_ascii=False)

print(f"Analysed {len(groups)} chunks")

print("\nMessage count per chunk:")
print(result["message_count_per_chunk"])

print("\nFive-message windows:")
print(result["five_message_windows"])

print("\nMessage transitions:")
for transition, count in result["length_transitions"]:
    print(f"{transition}: {count}")

print("\nShort-message streaks:")
print(result["short_message_streaks"])

print("\nExample sequences:")
for sequence in result["samples"][:10]:
    print("\n---")
    for message in sequence:
        print(message)

print(f"\nSaved to {OUTPUT}")
