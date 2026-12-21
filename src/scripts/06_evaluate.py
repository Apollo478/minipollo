from pathlib import Path
import argparse
import math
from minipollo.evaluate import load_records, validation_loss
from minipollo.generate import load_model
from minipollo.train import load_configs
import gc
import torch
parser = argparse.ArgumentParser(
    description="Reads message validation file path, config path, adapter path and optinally a limit of chunks used")
parser.add_argument("val_path", help="The validation file path")
parser.add_argument("config_path", help="The configuration file path")
parser.add_argument("adapter", help="The adapter path")
parser.add_argument("-l", "--limit", type=int, default=-1,
                    help="use only the first N chunks, minimum 10 chunks")
# Limit 150
args = parser.parse_args()
records = load_records(Path(args.val_path))
if args.limit > 10:
    records = records[:args.limit]
cfg = load_configs(args.config_path)
model_name = cfg["model"]["name"]
model, tokenizer = load_model(model_name, None)

texts: list[str] = list()
for rec in records:
    texts = [
        rec["Text"].strip()
        for rec in records
        if isinstance(rec.get("Text"), str) and rec["Text"].strip()
    ]
max_length = cfg["model"]["max_length"]
batch_size = 4
temp = 0.7
top_p = 0.9
val_loss = validation_loss(model, tokenizer, texts, max_length, batch_size)
perplexity = math.exp(val_loss)
print(f"base model Valuation loss == {val_loss}")
print(f"base model perplexity == {perplexity}")

del model
gc.collect()
torch.cuda.empty_cache()
model, tokenizer = load_model(model_name, args.adapter)
val_loss = validation_loss(model, tokenizer, texts, max_length, batch_size)
perplexity = math.exp(val_loss)
print(f"trained model Valuation loss == {val_loss}")
print(f"trained model perplexity == {perplexity}")
