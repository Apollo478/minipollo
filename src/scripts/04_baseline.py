from pathlib import Path
import argparse
import math
from minipollo.evaluate import load_records, validation_loss
from minipollo.generate import load_model, generate
import random
import json
parser = argparse.ArgumentParser(
    description="Reads message validation file path and optinally a limit of chunks used")
parser.add_argument("path", help="The validation file path")
parser.add_argument("-l", "--limit", type=int, default=-1,
                    help="use only the first N chunks, minimum 10 chunks")
# Limit 150
args = parser.parse_args()
records = load_records(Path(args.path))
if args.limit > 10:
    records = records[:args.limit]
model_name = "Qwen/Qwen3-0.6B-Base"
model, tokenizer = load_model(model_name, None)

texts: list[str] = list()
for rec in records:
    texts = [
        rec["Text"].strip()
        for rec in records
        if isinstance(rec.get("Text"), str) and rec["Text"].strip()
    ]
max_length = 320
batch_size = 4
temp = 0.8
top_p = 0.9
val_loss = validation_loss(model, tokenizer, texts, max_length, batch_size)
perplexity = math.exp(val_loss)
print(f"Valuation loss == {val_loss}")
print(f"perplexity == {perplexity}")

random.seed(5464131)
samples = random.sample(records, 10)

for sample in samples:
    lines = sample["Text"].splitlines()

    prompt = "\n".join(lines[:batch_size])
    actual_continuation = "\n".join(lines[batch_size:])

    output = generate(
        model,
        tokenizer,
        prompt,
        temperature=temp,
        top_p=top_p,
    )
    with open("Baseline_outputs/baseline_samples.txt", "a", encoding="utf-8") as f:
        f.write("-----------------------------------------------------\n")
        f.write(f"Model name: {model_name} \n")
        f.write(f"Prompt: {prompt} \n")
        f.write(f"output: {output} \n")
        f.write(f"actual continuation: {actual_continuation} \n")
        f.write("-----------------------------------------------------\n")
obj = {
    "Model": model_name,
    "Chunk count": len(records),
    "validation_loss": val_loss,
    "Perplexity": perplexity,
    "Max length": max_length,
    "Temperature": temp,
    "Top p": top_p,
    "Batch size": batch_size
}
with open("Baseline_outputs/baseline.json", "w", encoding="utf-8") as f:
    json.dump(obj, f)
