import datetime
from collections import defaultdict
# 2026-02-01 21:35:56


def parse_timestamp(ts: str) -> datetime:
    date_and_time = ts.split(" ")
    date = date_and_time[0].split("-")
    time = date_and_time[1].split(":")
    timestamp = datetime.datetime(int(date[0]), int(date[1]), int(
        date[2]), int(time[0]), int(time[1]), int(time[2]))
    return timestamp


def chunk_channel(messages: list[dict], max_gap_minutes: int = 10) -> list[tuple[datetime, list[str]]]:
    messages.sort(key=lambda message: parse_timestamp(message["Timestamp"]))
    if not messages:
        return []
    result = []
    i = 0
    j = 1
    while j < len(messages):
        gap = (
            parse_timestamp(messages[j]["Timestamp"])
            - parse_timestamp(messages[j - 1]["Timestamp"])
        ).total_seconds() / 60

        if gap <= max_gap_minutes:
            j += 1
        else:
            result.append((parse_timestamp(messages[i]["Timestamp"]), list(
                map(lambda e: e["Contents"], messages[i:j]))))

            i = j
            j += 1
    result.append((parse_timestamp(messages[i]["Timestamp"]), list(
        map(lambda e: e["Contents"], messages[i:j]))))
    return result


def split_long_chunks(chunk: tuple[datetime, list[str]], max_chars: int = 1000) -> list[tuple[datetime, list[str]]]:
    start, messages = chunk
    result = []
    curr_split = []
    curr_char_count = 0
    for msg in messages:
        cost = len(msg) + 1
        if curr_split and curr_char_count + cost > max_chars:
            result.append((start, curr_split))
            curr_split = []
            curr_char_count = 0
        curr_split.append(msg)
        curr_char_count += cost
    if curr_split:
        result.append((start, curr_split))
    return result


def keep_chunk(chunk: tuple[datetime, list[str]], min_messages: int = 1, min_chars: int = 3) -> bool:
    if len(chunk[1]) < min_messages:
        return False
    concated_msg = str()
    for msg in chunk[1]:
        concated_msg += msg
    if len(concated_msg) < min_chars:
        return False

    return True


def chunk_all(channels: dict[str, list[dict]], gap_minutes: int = 10, min_messages: int = 1, max_chars: int = 1000, min_chars: int = 3) -> list[dict]:
    result: list[dict] = list()
    for channel, messages in channels.items():
        chunks = chunk_channel(messages, gap_minutes)
        split_chunks: list[tuple[datetime, list[str]]] = list()
        for chunk in chunks:
            split_chunks += split_long_chunks(chunk, max_chars)
        for chunk in split_chunks:
            if keep_chunk(chunk, min_messages, min_chars):
                result.append({
                    "Channel": channel,
                    "Start": chunk[0],
                    "Text": "\n".join(chunk[1])
                })
    return result


def group_messages(messages):
    groups = defaultdict(list)
    for message in messages:
        key = (
            message.get("channel"),
            message.get("chunk_index")
        )
        groups[key].append(message)
    for group in groups.values():
        group.sort(key=lambda m: m.get("message_index", 0))
    return groups
