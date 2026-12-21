import matplotlib.pyplot as plt
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")


def smooth(values, window=10):
    out = []
    for i in range(len(values)):
        chunk = values[max(0, i - window + 1): i + 1]
        out.append(sum(chunk) / len(chunk))
    return out


state = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
log = state["log_history"]

train = [(e["step"], float(e["loss"])) for e in log if "loss" in e]
evals = [(e["step"], float(e["eval_loss"])) for e in log if "eval_loss" in e]

steps = [s for s, _ in train]
losses = [l for _, l in train]

plt.figure(figsize=(8, 4.5))
plt.plot(steps, losses, alpha=0.25, label="train loss (raw)")
plt.plot(steps, smooth(losses), label="train loss (smoothed)")
if evals:
    plt.scatter([s for s, _ in evals], [l for _, l in evals],
                color="red", zorder=3, label="validation loss")
plt.xlabel("step")
plt.ylabel("loss")
plt.title("Training curve")
plt.grid(alpha=0.3)
plt.legend()
plt.savefig(sys.argv[2], dpi=150, bbox_inches="tight")
