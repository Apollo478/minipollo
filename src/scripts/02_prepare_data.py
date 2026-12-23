import argparse
from minipollo.io import load_all
from minipollo.stats import clean_channels
from minipollo.chunk import chunk_all
from minipollo.split import write_jsonl, split_by_date
from pathlib import Path
parser = argparse.ArgumentParser(
    description="Reads message directory's path and the gap between chunks of messages in minutes")
parser.add_argument("dir_path", help="The message directory path")
parser.add_argument("-g", "--gap", type=int, default=10,
                    help="The gap between chunks of messages in minutes")

args = parser.parse_args()

channels = load_all(args.dir_path)

cleaned_channels = clean_channels(channels)
cl_msg_count = 0
for ch, lmsg in cleaned_channels.items():
    cl_msg_count += len(lmsg)
print("number of clean messages: ", cl_msg_count)

chunks = chunk_all(cleaned_channels, args.gap)

print(f"Gap is {args.gap}")
num_msgs_per_chunk = list()
for chunk in chunks:
    msgs = chunk["Text"].split("\n")
    num_msgs_per_chunk.append(len(msgs))

print("number of chunks: ", len(chunks))
print("number of messages: ", sum(num_msgs_per_chunk))
if len(num_msgs_per_chunk) != 0:
    print(f"Average messages per chunk {
          sum(num_msgs_per_chunk)/len(num_msgs_per_chunk)}")
    print(f"Max messages per chunk {max(num_msgs_per_chunk)}")

split = split_by_date(chunks)

Path("Processed/train.json").parent.mkdir(parents=True, exist_ok=True)
write_jsonl(split[0], "Processed/train.json")
write_jsonl(split[1], "Processed/val.json")
write_jsonl(split[2], "Processed/test.json")
