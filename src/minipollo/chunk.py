import datetime
# 2026-02-01 21:35:56


def parse_timestamp(ts: str) -> datetime:
    date_and_time = ts.split(" ")
    date = date_and_time[0].split("-")
    time = date_and_time[1].split(":")
    timestamp = datetime.datetime(int(date[0]), int(date[1]), int(
        date[2]), int(time[0]), int(time[1]), int(time[2]))
    return timestamp


def chunk_channel(messages: list[dict], max_gap_minutes: int = 10) -> list[list[str]]:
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
            result.append(list(map(lambda e: e["Contents"], messages[i:j])))

            i = j
            j += 1
    result.append(list(map(lambda e: e["Contents"], messages[i:j])))
    return result


def split_long_chunks(chunk: list[str], max_chars: int = 1000) -> list[list[str]]:
    result: list[list[str]] = list()
    curr_char_count = 0
    curr_split = []
    for msg in chunk:
        if len(msg) + curr_char_count > 1000:
            curr_char_count = 0
            result.append(curr_split)
            curr_split = []
        else:
            curr_char_count += len(msg)
            curr_split.append(msg)
    return result


def keep_chunk(chunk: list[str], min_messages: int = 2, min_chars: int = 2) -> bool:
    if len(chunk) < min_messages:
        return False
    for msg in chunk:
        if len(msg) < min_chars:
            return False
    return True
