import json
import sys
import numpy as np
from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B-Base")

with open(sys.argv[1], encoding="utf-8") as f:
    records = json.load(f)
texts = [r["Text"] for r in records]
lengths = [len(tokenizer(t)["input_ids"]) for t in texts]
print(tokenizer.eos_token)
print("chunks:", len(lengths))
print("median:", np.median(lengths))
print("90th:", np.percentile(lengths, 90))
print("99th:", np.percentile(lengths, 99))
print("max:", max(lengths))
