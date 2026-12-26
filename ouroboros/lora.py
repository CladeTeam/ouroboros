"""Load paper-format adapters for either inference direction, or attach trainable LoRA."""

import json
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open

from .models import RETIRED_LARGE_REVISION


def resolve_adapter(source, revision=None):
    path = Path(source).expanduser()
    if path.is_dir():
        return path
    if path.is_absolute() or source.startswith(("./", "../")):
        raise FileNotFoundError(path)
    return Path(snapshot_download(source, revision=revision, allow_patterns=[
        "ouroboros_adapter.json", "p_t5_model/adapter_config.json", "p_t5_model/adapter_model.safetensors",
        "t_t5_model/adapter_config.json", "t_t5_model/adapter_model.safetensors",
    ]))


@torch.no_grad()
def merge_adapter(model, model_id, directory, direction="text2prot"):
    directory = Path(directory)
    manifest = directory / "ouroboros_adapter.json"
    if manifest.exists():
        metadata = json.loads(manifest.read_text())
        if metadata.get("status") == "pending_backbone_update" or metadata.get("base_model_revision") == RETIRED_LARGE_REVISION:
            raise ValueError("This PETase adapter requires retired Large V5 and is awaiting replacement; it is incompatible with the current Large Fix backbone.")
        if metadata["model"] != model_id:
            raise ValueError("Adapter and backbone model sizes do not match.")
    else:
        raise ValueError("Adapters require ouroboros_adapter.json identifying their backbone. Legacy PETase adapters are awaiting replacement.")
    pending = []
    for scope in ("p_t5_model", "t_t5_model"):
        base = directory / scope
        config = json.loads((base / "adapter_config.json").read_text())
        if config.get("peft_type") != "LORA" or config.get("bias", "none") != "none":
            raise ValueError(f"Unsupported LoRA configuration in {scope}.")
        if any(config.get(key) for key in ("rank_pattern", "alpha_pattern", "use_dora", "use_rslora", "fan_in_fan_out", "modules_to_save")):
            raise ValueError("This loader supports standard attention LoRA only.")
        rank, alpha = config["r"], config["lora_alpha"]
        if rank < 1:
            raise ValueError("LoRA rank must be positive.")
        stack = model.get_submodule(scope)
        branches = ("encoder", "decoder") if direction == "both" else (
            ("encoder",) if (scope == "t_t5_model") == (direction == "text2prot") else ("decoder",)
        )
        with safe_open(str(base / "adapter_model.safetensors"), framework="pt", device="cpu") as source:
            for name, layer in stack.named_modules():
                if not isinstance(layer, torch.nn.Linear) or name.split(".")[0] not in branches:
                    continue
                if name.split(".")[-1] not in ("q", "k", "v", "o"):
                    continue
                prefix = f"base_model.model.{name}"
                a, b = source.get_tensor(prefix + ".lora_A.weight"), source.get_tensor(prefix + ".lora_B.weight")
                if a.shape != (rank, layer.in_features) or b.shape != (layer.out_features, rank):
                    raise ValueError(f"Invalid LoRA shape at {scope}.{name}.")
                pending.append((layer, a, b, alpha / rank))
    # Replace Parameters, never mutate aliased encoder/decoder storage in place.
    for layer, a, b, scale in pending:
        weight = layer.weight
        merged = weight.float() + scale * (b.to(weight.device).float() @ a.to(weight.device).float())
        layer.weight = torch.nn.Parameter(merged.to(weight.dtype), requires_grad=False)
    return len(pending)


def attach_trainable_lora(model, rank=64, alpha=128, dropout=0.1):
    from peft import LoraConfig, TaskType, get_peft_model
    model.requires_grad_(False)
    for scope in ("p_t5_model", "t_t5_model"):
        config = LoraConfig(task_type=TaskType.SEQ_2_SEQ_LM, r=rank, lora_alpha=alpha,
                            lora_dropout=dropout, bias="none", target_modules=["q", "k", "v", "o"])
        setattr(model, scope, get_peft_model(getattr(model, scope), config))
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
