import os
from pathlib import Path
import json


def find_channel_files(message_dir: Path) -> list[Path]:
    dirs = os.listdir(message_dir)
    result = []
    for dir in dirs:
        dir = str(message_dir) + "/" + dir
        if Path(dir).is_dir():
            result.append(dir)
    return result


def load_channel(path: Path) -> list[dict]:
    result = list()
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    for obj in data:
        message = dict(obj)
        result.append(message)
    return result


def find_channel_names(channel_name_dict: Path) -> dict[str, str]:
    with open(channel_name_dict, "r", encoding="utf-8") as f:
        data = json.load(f)
    data = dict(data)
    return data


def load_all(message_dir: Path) -> dict[str, list[dict]]:
    channels = find_channel_files(message_dir)
    # channel_names = find_channel_names(Path(str(message_dir) + "/index.json"))
    result = dict()
    count = 0
    for channel in channels:
        messages_path = Path(str(channel) + "/messages.json")
        messages = load_channel(messages_path)
        count = count + len(messages)
        # channel_id = channel.__str__().split("/")[-1].removeprefix("c")
        channel_id = channel.__str__().split("/")[-1]
        result[channel_id] = messages
    return result


def load_messages(input_path: Path):
    messages = []
    with input_path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                messages.append(json.loads(line))
    return messages
