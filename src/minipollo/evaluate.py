
from pathlib import Path
import json
import torch


def load_records(path: Path) -> list[dict]:
    result: list[dict] = list()
    with open(path, "r", encoding="utf-8") as f:
        result = json.load(f)
    return result


@torch.no_grad()
def validation_loss(model, tokenizer, texts: list[str], max_length: int = 256, batch_size: int = 4) -> float:
    model.eval()
    device = next(model.parameters()).device
    pad_id = (
        tokenizer.pad_token_id
        if tokenizer.pad_token_id is not None
        else tokenizer.eos_token_id
    )

    encoded = []

    for text in texts:
        tokens = tokenizer(text, truncation=True, max_length=max_length -
                           1, add_special_tokens=False)["input_ids"]
        tokens.append(tokenizer.eos_token_id)
        encoded.append({"input_ids": tokens})

    encoded.sort(key=lambda x: len(x["input_ids"]), reverse=True)
    total_loss = 0.0
    total_tokens = 0

    for i in range(0, len(encoded), batch_size):
        batch_sample = encoded[i: i + batch_size]
        batch = tokenizer.pad(
            batch_sample,
            padding=True,
            pad_to_multiple_of=None,
            return_tensors="pt",
        )
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)

        labels = input_ids.clone()
        # for hugging face casual language models the padding token has an id of -100
        labels[attention_mask == 0] = -100
        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
        )
        # sum of valid prediction tokens
        num_tokens = (labels[:, 1:] != -100).sum().item()

        total_loss += outputs.loss.item() * num_tokens
        total_tokens += num_tokens
    return total_loss / total_tokens if total_tokens > 0 else float("nan")
