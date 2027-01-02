"""GPU operations shared by warm-up, full coverage and adapter continuation."""

from ..evaluate import predict_dataset
from ..inference import Transliterator
from ..model import encode_answer, load_model
from ..prompts import CONFIG, prompt
from . import config
from .batches import batches
from .config import OPTIONS

ATTENTION = ["q_proj", "k_proj", "v_proj", "o_proj"]
MLP = ["gate_proj", "up_proj", "down_proj"]


def create_engine(parent=None, expand=False):
    """Initialize attention LoRA or continue a selected adapter, optionally adding MLP."""
    import torch
    from peft import (
        LoraConfig,
        get_peft_model,
        get_peft_model_state_dict,
        set_peft_model_state_dict,
    )
    from safetensors.torch import load_file
    from transformers import set_seed

    set_seed(config.INITIAL_SEED if parent is None else config.CONTINUATION_SEED)
    if parent and not expand:
        tokenizer, model = load_model(parent, trainable=True)
    else:
        tokenizer, base = load_model()
        layers = ATTENTION + MLP if expand else ATTENTION
        adapter_config = LoraConfig(
            task_type="CAUSAL_LM",
            r=config.LORA_RANK,
            lora_alpha=config.LORA_ALPHA,
            lora_dropout=config.LORA_DROPOUT,
            target_modules=layers,
        )
        model = get_peft_model(base, adapter_config)
        if expand:
            previous = load_file(str(parent / "adapter_model.safetensors"))
            weights = get_peft_model_state_dict(model, save_embedding_layers=False)
            added = weights.keys() - previous.keys()
            if not previous.keys() < weights.keys() or not all(
                any(layer in k for layer in MLP) for k in added
            ):
                raise ValueError("Expected an attention-only parent adapter")
            set_peft_model_state_dict(model, {**weights, **previous})
    trainable = [p for p in model.parameters() if p.requires_grad]
    if not trainable or any(p.dtype != torch.float32 for p in trainable):
        raise ValueError("Expected trainable FP32 adapter parameters")
    return TrainingEngine(tokenizer, model, trainable)


def target_tokens(batch):
    return sum(sum(t != -100 for t in labels[1:]) for _, labels in batch)


class TrainingEngine(Transliterator):
    """Use greedy validation during training, without release-time reranking."""

    def __init__(self, tokenizer, model, parameters):
        self.tokenizer, self.model, self.parameters = tokenizer, model, parameters
        self.use_word_reranking = False
        self.reset_optimizer()

    def reset_optimizer(self):
        import torch

        self.optimizer = torch.optim.AdamW(self.parameters, lr=config.CONTINUATION_LR)
        self.scaler = torch.amp.GradScaler("cuda", init_scale=1024)

    def encode(self, row):
        direction, level, src, target = row
        return encode_answer(self.tokenizer, prompt(CONFIG, direction, level, src), target)

    def loss(self, batch):
        import torch

        width = max(len(ids) for ids, _ in batch)

        def pad(rows, value):
            return torch.tensor(
                [row + [value] * (width - len(row)) for row in rows], device="cuda"
            )

        x = pad([ids for ids, _ in batch], self.tokenizer.pad_token_id)
        y = pad([labels for _, labels in batch], -100)
        mask = pad([[1] * len(ids) for ids, _ in batch], 0)
        with torch.autocast("cuda", dtype=torch.float16):
            return self.model(input_ids=x, attention_mask=mask, labels=y, use_cache=False).loss

    def update(self, groups, lr):
        """Accumulate gradients proportional to assistant token counts."""
        import torch

        self.model.train()
        for group in self.optimizer.param_groups:
            group["lr"] = lr
        self.optimizer.zero_grad(set_to_none=True)
        count = sum(map(target_tokens, groups))
        value = torch.zeros((), device="cuda")
        for batch in groups:
            part = self.loss(batch) * (target_tokens(batch) / count)
            self.scaler.scale(part).backward()
            value += part.detach().float()
        if not torch.isfinite(value):
            raise ValueError("Non-finite training loss")
        self.scaler.unscale_(self.optimizer)
        torch.nn.utils.clip_grad_norm_(self.parameters, 1.0)
        scale = self.scaler.get_scale()
        self.scaler.step(self.optimizer)
        self.scaler.update()
        return value.item(), self.scaler.get_scale() < scale

    def assess(self, dataset, with_loss=False):
        """Loss uses the first reference. Accuracy accepts any listed reference."""
        import torch

        self.model.eval()
        losses = {}
        with torch.inference_mode():
            if with_loss:
                for direction in ("r2i", "i2r"):
                    items = [
                        self.encode((direction, level, s, refs[0]))
                        for level in ("word", "sentence")
                        for s, refs in dataset[direction, level]
                    ]
                    losses[direction] = sum(
                        self.loss(b).item() * target_tokens(b) for b in batches(items, OPTIONS)
                    ) / target_tokens(items)
            scores, _ = predict_dataset(self, dataset)
        return scores, losses

    def snapshot(self):
        from peft import get_peft_model_state_dict

        state = get_peft_model_state_dict(self.model, save_embedding_layers=False)
        return {k: v.detach().cpu().clone() for k, v in state.items()}

    def restore(self, weights):
        from peft import set_peft_model_state_dict

        set_peft_model_state_dict(self.model, weights)
