"""Shared Gemma loading, chat template and greedy/beam generation."""

from .prompts import CONFIG, MODEL_ID


def load_model(adapter=None, *, trainable=False):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not torch.cuda.is_available():
        raise RuntimeError("Select a CUDA GPU. The recorded run used a T4.")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, dtype=torch.float16, device_map={"": 0}
    )
    if adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, str(adapter), is_trainable=trainable)
    if not trainable:
        model.eval().requires_grad_(False)
    return tokenizer, model


def chat_ids(tokenizer, text, answer=None):
    messages = [{"role": "user", "content": text}]
    if answer is not None:
        messages.append({"role": "assistant", "content": answer})
    return tokenizer.apply_chat_template(
        messages, tokenize=True, return_dict=False, add_generation_prompt=answer is None
    )


def encode_answer(tokenizer, text, answer):
    """Mark the prompt with -100. Include the assistant turn ending in the target."""
    prefix = chat_ids(tokenizer, text)
    ids = chat_ids(tokenizer, text, answer)
    if ids[: len(prefix)] != prefix or len(ids) <= len(prefix):
        raise ValueError("Chat template did not preserve the generation prefix")
    return ids, [-100] * len(prefix) + ids[len(prefix) :]


def generate(tokenizer, model, texts, beams=1):
    import torch

    ids = [chat_ids(tokenizer, text) for text in texts]
    enc = tokenizer.pad({"input_ids": ids}, padding=True, return_tensors="pt").to("cuda")
    with torch.inference_mode():
        outputs = model.generate(
            **enc,
            do_sample=False,
            num_beams=beams,
            num_return_sequences=beams,
            max_new_tokens=CONFIG["max_new_tokens"],
        )
    return tokenizer.batch_decode(
        outputs[:, enc.input_ids.shape[1] :], skip_special_tokens=True
    )


def likelihoods(tokenizer, model, jobs):
    """Teacher-force each proposed answer. Left padding aligns the last k logits."""
    import torch

    sequences, targets = [], []
    for text, candidate in jobs:
        ids, labels = encode_answer(tokenizer, text, candidate)
        sequences.append(ids[:-1])
        targets.append([t for t in labels if t != -100])
    width = max(map(len, sequences))
    k = max(map(len, targets))

    def left_pad(rows, size, pad):
        return torch.tensor([[pad] * (size - len(row)) + row for row in rows], device="cuda")

    inputs = left_pad(sequences, width, tokenizer.pad_token_id)
    mask = left_pad([[1] * len(row) for row in sequences], width, 0)
    target = left_pad(targets, k, -100)
    with torch.inference_mode():
        logits = model(
            input_ids=inputs, attention_mask=mask, use_cache=False, logits_to_keep=k
        ).logits[:, -k:]
        losses = torch.nn.functional.cross_entropy(
            logits.float().flatten(0, 1), target.flatten(), ignore_index=-100, reduction="none"
        ).view_as(target)
        if not torch.isfinite(losses).all():
            raise ValueError("Non-finite candidate loss")
        return list(zip((-losses.sum(1)).tolist(), map(len, targets)))
