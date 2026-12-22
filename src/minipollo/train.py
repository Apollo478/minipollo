import yaml
from pathlib import Path
from datasets import Dataset
from peft import LoraConfig, TaskType, get_peft_model
import torch
from transformers import (
    Trainer,
    TrainingArguments,
)
from minipollo.generate import load_model
from minipollo.evaluate import load_records


def load_configs(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
        return data


def build_dataset(records, tokenizer, max_length):
    texts = [
        rec["Text"].strip()
        for rec in records
        if isinstance(rec.get("Text"), str)
        and rec["Text"].strip()
    ]

    tokenized = tokenizer(
        texts,
        truncation=True,
        max_length=max_length,
        padding=False,
    )

# Store each sequence's actual token length.
    tokenized["length"] = [
        len(ids) for ids in tokenized["input_ids"]
    ]

    return Dataset.from_dict(tokenized)


def apply_lora(model, cfg):
    lora_cfg = LoraConfig(
        r=cfg["r"],
        lora_alpha=cfg["lora_alpha"],
        lora_dropout=cfg["lora_dropout"],
        target_modules=cfg["target_modules"],
        task_type=TaskType.CAUSAL_LM,
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()
    return model


def train(cfg: dict):
    model_cfg = cfg["model"]
    lora_cfg = cfg["lora"]
    train_cfg = cfg["training"]
    data_cfg = cfg["data"]

    model, tokenizer = load_model(model_cfg["name"], adapater_path=None)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    tokenizer.padding_side = "right"

    train_records = load_records(Path(data_cfg["training-data"]))
    val_records = load_records(Path(data_cfg["val-data"]))
    test_records = load_records(Path(data_cfg["test-data"]))

    if not train_records:
        raise ValueError("The training dataset is empty")
    if not val_records:
        raise ValueError("The validation dataset is empty")
    if not test_records:
        raise ValueError("The testing dataset is empty")

    max_length = model_cfg["max_length"]
    train_dataset = build_dataset(train_records, tokenizer, max_length)
    val_dataset = build_dataset(val_records, tokenizer, max_length)
    test_dataset = build_dataset(test_records, tokenizer, max_length)

    model = apply_lora(model, lora_cfg)

    if train_cfg["gradient_checkpointing"]:
        model.config.use_cache = False

    def data_collator(features):
        batch = tokenizer.pad(
            features,
            padding=True,
            return_tensors="pt",
        )
        labels = batch["input_ids"].clone()

        labels[batch["attention_mask"] == 0] = -100

        batch["labels"] = labels

        return batch

    warmup_steps = 100
    max_grad_norm = 1.0
    training_args = TrainingArguments(
        output_dir=train_cfg["output_dir"],

        num_train_epochs=train_cfg["num_train_epochs"],

        per_device_train_batch_size=train_cfg[
            "per_device_train_batch_size"
        ],

        per_device_eval_batch_size=train_cfg[
            "per_device_eval_batch_size"
        ],

        gradient_accumulation_steps=train_cfg[
            "gradient_accumulation_steps"
        ],

        learning_rate=train_cfg["learning_rate"],
        weight_decay=train_cfg["weight_decay"],
        warmup_steps=warmup_steps,

        fp16=train_cfg["fp16"] and torch.cuda.is_available(),
        gradient_checkpointing=train_cfg["gradient_checkpointing"],
        max_grad_norm=max_grad_norm,

        logging_steps=train_cfg["logging_steps"],
        eval_strategy=train_cfg["eval_strategy"],
        save_strategy=train_cfg["save_strategy"],
        save_total_limit=train_cfg["save_total_limit"],

        seed=train_cfg["seed"],
        report_to=train_cfg["report_to"],
        dataloader_num_workers=train_cfg["dataloader_num_workers"],

        length_column_name="length",
        train_sampling_strategy="group_by_length",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=data_collator,
    )
    print("Starting MiniPollo training...")

    trainer.train()

    print("Evaluating MiniPollo on the test dataset...")

    test_results = trainer.evaluate(
        eval_dataset=test_dataset,
        metric_key_prefix="test",
    )

    print("Test results:", test_results)

    output_dir = Path(train_cfg["output_dir"]) / "final_adapter"
    output_dir.mkdir(parents=True, exist_ok=True)

    trainer.model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)

    print(f"Training complete. Adapter saved to: {output_dir}")

    return trainer
