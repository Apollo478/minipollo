import datetime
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
    result: list[tuple[datetime, list[str]]] = list()
    curr_char_count = 0
    curr_split = []
    for msg in chunk[1]:
        if len(msg) + curr_char_count > 1000:
            curr_char_count = 0
            result.append((chunk[0], curr_split))
            curr_split = []
        else:
            curr_char_count += len(msg)
            curr_split.append(msg)
    if curr_char_count > 0:
        result.append((chunk[0], curr_split))
    return result


def keep_chunk(chunk: tuple[datetime, list[str]], min_messages: int = 2, min_chars: int = 20) -> bool:
    if len(chunk[1]) < min_messages:
        return False
    for msg in chunk[1]:
        if len(msg) < min_chars:
            return False
    return True


def chunk_all(channels: dict[str, list[dict]], gap_minutes: int = 10, min_messages: int = 2, max_chars: int = 1000, min_chars: int = 20) -> list[dict]:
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
