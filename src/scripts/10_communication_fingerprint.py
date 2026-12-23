import json
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from minipollo.io import load_messages


INPUT = Path("Processed/personality_messages.jsonl")
OUTPUT = Path("Processed/communication_fingerprint.json")

WORD_RE = re.compile(r"\b[\w']+\b", re.UNICODE)

# Common English words that aren't particularly distinctive.
STOPWORDS = set("""
a an the and or but if then so because as of at by for from
in into on onto to with without about above below between
is am are was were be been being do does did have has had
i me my mine we us our ours you your yours he him his she
her hers it its they them their this that these those
what which who whom when where why how not no yes can could
would should will just really very too also there here
im i'm ive i've dont don't didnt didn't doesnt doesn't
its it's thats that's youre you're theyre they're were we're
""".split())

QUESTION_STARTERS = {
    "what", "why", "how", "when", "where", "who", "which",
    "would", "could", "can", "do", "does", "did", "is", "are",
    "was", "were", "have", "has", "should"
}

EMOJI_RE = re.compile(
    "["
    "\U0001F300-\U0001FAFF"
    "\U00002600-\U000027BF"
    "]"
)


def analyse(messages):
    word_counts = Counter()
    expression_counts = Counter()
    emoji_counts = Counter()
    channel_stats = defaultdict(lambda: {
        "messages": 0,
        "words": 0,
        "questions": 0,
        "exclamations": 0,
        "short_messages": 0,
        "long_messages": 0,
    })

    lengths = []
    total_questions = 0
    total_exclamations = 0
    total_uppercase = 0

    for msg in messages:
        text = msg["text"]
        channel = msg.get("channel", "unknown")
        lower = text.lower()

        words = WORD_RE.findall(lower)
        length = len(words)

        lengths.append(length)

        # Vocabulary
        word_counts.update(words)

        # Repeated multi-word expressions
        tokens = words
        for n in (2, 3):
            for i in range(len(tokens) - n + 1):
                expression_counts[" ".join(tokens[i:i+n])] += 1

        # Emoji
        emoji_counts.update(EMOJI_RE.findall(text))

        # Questions and exclamations
        is_question = (
            "?" in text
            or (
                bool(words)
                and words[0] in QUESTION_STARTERS
                and len(words) > 1
            )
        )

        is_exclamation = "!" in text

        total_questions += int(is_question)
        total_exclamations += int(is_exclamation)
        total_uppercase += int(text.isupper() and len(text) > 1)

        # Per-channel metrics
        stats = channel_stats[channel]
        stats["messages"] += 1
        stats["words"] += length
        stats["questions"] += int(is_question)
        stats["exclamations"] += int(is_exclamation)
        stats["short_messages"] += int(length <= 2)
        stats["long_messages"] += int(length >= 15)

    total = len(messages)

    channel_report = []

    for channel, stats in channel_stats.items():
        count = stats["messages"]

        channel_report.append({
            "channel": channel,
            "messages": count,
            "average_words": round(stats["words"] / count, 2),
            "question_rate": round(stats["questions"] / count, 4),
            "exclamation_rate": round(stats["exclamations"] / count, 4),
            "short_message_rate": round(stats["short_messages"] / count, 4),
            "long_message_rate": round(stats["long_messages"] / count, 4),
        })

    channel_report.sort(
        key=lambda x: x["messages"],
        reverse=True
    )

    # Exclude very common words and low-frequency noise.
    distinctive_words = [
        (word, count)
        for word, count in word_counts.items()
        if word not in STOPWORDS and count >= 20
    ]

    distinctive_words.sort(
        key=lambda x: x[1],
        reverse=True
    )

    result = {
        "total_messages": total,
        "total_words": sum(lengths),
        "message_lengths": {
            "average": round(statistics.mean(lengths), 2),
            "median": statistics.median(lengths),
            "p90": sorted(lengths)[int(total * 0.90)],
            "p99": sorted(lengths)[int(total * 0.99)],
        },
        "questions": {
            "count": total_questions,
            "rate": round(total_questions / total, 4),
        },
        "exclamations": {
            "count": total_exclamations,
            "rate": round(total_exclamations / total, 4),
        },
        "uppercase_messages": total_uppercase,
        "distinctive_words": distinctive_words[:100],
        "common_expressions": expression_counts.most_common(100),
        "emojis": emoji_counts.most_common(50),
        "channels": channel_report,
    }

    return result


messages = load_messages(INPUT)
result = analyse(messages)

OUTPUT.parent.mkdir(parents=True, exist_ok=True)

with OUTPUT.open("w", encoding="utf-8") as f:
    json.dump(result, f, indent=2, ensure_ascii=False)

print(f"Analysed {len(messages):,} messages")
print(f"Saved report to {OUTPUT}")

print("\nMessage lengths:")
for key, value in result["message_lengths"].items():
    print(f"{key}: {value}")

print("\nTop distinctive words:")
for word, count in result["distinctive_words"][:30]:
    print(f"{word:<20} {count}")

print("\nCommon expressions:")
for expression, count in result["common_expressions"][:25]:
    print(f"{expression:<35} {count}")

print("\nMost used emojis:")
for emoji, count in result["emojis"][:20]:
    print(f"{emoji} {count}")

print("\nTop channels by message count:")
for channel in result["channels"][:15]:
    print(
        f"{channel['channel']}: "
        f"{channel['messages']} messages, "
        f"{channel['average_words']} avg words"
    )
