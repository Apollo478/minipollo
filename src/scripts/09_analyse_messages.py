import json
import re
from collections import Counter
from pathlib import Path
import argparse
import random


INPUT = Path("Processed/personality_messages.jsonl")

messages = []
with INPUT.open("r", encoding="utf-8") as f:
    for line in f:
        if line.strip():
            messages.append(json.loads(line))
if not messages:
    ValueError("No messages found")
texts = [m["text"] for m in messages]

word_counts = Counter()
channel_counts = Counter()
message_lengths = []
for message in messages:
    text = message["text"]
    words = re.findall(r"\b[\w']+\b", text.lower())
    word_counts.update(words)
    channel_counts[message.get("channel")] += 1
    message_lengths.append(len(words))
total_words = sum(message_lengths)
print(f"Total messages: {len(messages):,}")
print(f"Total words: {total_words:,}")
print(f"Unique words: {len(word_counts):,}")
print(f"Average words per message: {total_words / len(messages):.2f}")
print(
    f"Median words per message: "
    f"{sorted(message_lengths)[len(message_lengths) // 2]}"
)

print("\nTop 40 words:")
for word, count in word_counts.most_common(40):
    print(f"{word:<20} {count}")

print("\nTop 15 channels:")
for channel, count in channel_counts.most_common(15):
    print(f"{channel}: {count:,}")

print("\nRandom-looking samples from the dataset:")
sample = random.sample(messages, 50)
for message in sample:
    print("-", message["text"])

