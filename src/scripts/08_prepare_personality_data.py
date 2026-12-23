import json
from pathlib import Path
import yaml

from minipollo.evaluate import load_records
from minipollo.train import load_configs
import argparse

parser = argparse.ArgumentParser(
    description="Reads config path")
parser.add_argument("conf_path", help="The configuration file path")

args = parser.parse_args()

cfg = load_configs(Path(args.conf_path))

records = load_records(Path(cfg["data"]["training-data"]))

output_path = Path("Processed/personality_messages.jsonl")
output_path.parent.mkdir(parents=True, exist_ok=True)

count = 0

with output_path.open("w", encoding="utf-8") as f:
    for chunk_index, record in enumerate(records):
        text = record.get("Text", "")

        messages = text.splitlines()
        for message_index, message in enumerate(messages):
            message = message.strip()
            if not message:
                continue
            item = {
                "text": message,
                "channel": record.get("Channel"),
                "timestamp": record.get("Start"),
                "chunk_index": chunk_index,
                "message_index": message_index,
            }

            f.write(json.dumps(item, ensure_ascii=False)+"\n")
            count += 1
    print(f"Extracted {count} messages")
    print(f"Saved to {output_path}")
