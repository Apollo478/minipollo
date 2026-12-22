from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedModel, PreTrainedTokenizerBase
from peft import PeftModel
import torch


def load_model(model_name: str, adapater_path: str | None) -> tuple[PreTrainedModel, PreTrainedTokenizerBase]:
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    model = AutoModelForCausalLM.from_pretrained(model_name)
    if adapater_path is not None:
        model = PeftModel.from_pretrained(model, adapater_path)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    return (model, tokenizer)


def generate(model, tokenizer, prompt: str, max_new_tokens: int = 150, temperature: float = 0.8, top_p: float = 0.9) -> str:
    model.eval()
    device = model.get_input_embeddings().weight.device
    inputs = tokenizer(prompt, return_tensors="pt")
    inputs = {
        key: value.to(device)
        for key, value in inputs.items()
    }
    prompt_length = inputs["input_ids"].shape[1]
    pad_token_id = (
        tokenizer.pad_token_id
        if tokenizer.pad_token_id is not None
        else tokenizer.eos_token_id
    )
    with torch.inference_mode():
        output = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            do_sample=True,
            pad_token_id=pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
            no_repeat_ngram_size=3,
            repetition_penalty=1.15,
        )
    generated_tokens = output[0][prompt_length:]
    result = tokenizer.decode(generated_tokens, skip_special_tokens=True)
    return result
