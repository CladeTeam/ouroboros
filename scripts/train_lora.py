"""Single-device LoRA adaptation from paired JSON records, with resumable checkpoints."""

import argparse
import contextlib
import hashlib
import json
import math
import random
import shutil
from pathlib import Path
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from transformers.modeling_outputs import BaseModelOutput

from ouroboros.inference import load_model, load_tokenizers, resolve_artifact
from ouroboros.io import read_samples
from ouroboros.lora import attach_trainable_lora
from ouroboros.models import MODELS
from ouroboros.checkpoint import publish_file


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=MODELS)
    parser.add_argument("--weights", help="Default: weights/<model>.")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--task", choices=("both", "text2prot", "prot2text"), default="both")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1.5e-4)
    parser.add_argument("--lr-scheduler", choices=("constant", "linear"), default="constant")
    parser.add_argument("--warmup-ratio", type=float, default=0.05)
    parser.add_argument("--rank", type=int, default=64)
    parser.add_argument("--alpha", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--p2t-weight", type=float, default=0.5)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--save-every", type=int, default=100)
    parser.add_argument("--keep-checkpoints", type=int, help="Retain this many complete periodic checkpoints.")
    parser.add_argument("--resume", type=Path, help="A checkpoint-N directory made by this script.")
    parser.add_argument("--gradient-checkpointing", action="store_true")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--precision", choices=("float32", "bfloat16", "float16"), default="float32")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--protein-tokenizer")
    parser.add_argument("--text-tokenizer")
    args = parser.parse_args(argv)
    if args.weights is None:
        local = Path("weights") / args.model
        if not (local / "model.safetensors").is_file():
            parser.error(f"Weights missing. Run ./quickstart.sh download --model {args.model}.")
        args.weights = str(local.resolve())
    if min(args.epochs, args.batch_size, args.gradient_accumulation, args.rank, args.alpha, args.save_every) < 1:
        parser.error("Counts must be positive.")
    if not 2 <= args.max_length <= 512 or not 0 <= args.p2t_weight <= 1 or not 0 <= args.dropout < 1:
        parser.error("Invalid max-length, p2t-weight, or dropout.")
    if not math.isfinite(args.lr) or args.lr <= 0 or (args.max_steps is not None and args.max_steps < 1):
        parser.error("Learning rate and max-steps must be positive.")
    if not 0 <= args.warmup_ratio < 1:
        parser.error("Warmup ratio must be in [0, 1).")
    if args.keep_checkpoints is not None and args.keep_checkpoints < 1:
        parser.error("Keep-checkpoints must be positive.")
    rows = read_samples(args.data, "both")
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    if device.startswith("cuda") and not torch.cuda.is_available():
        parser.error("CUDA is unavailable.")
    if args.precision == "float16" and device == "cpu":
        parser.error("float16 training requires CUDA.")
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items() if k != "resume"}
    config["data_sha256"] = hashlib.sha256(args.data.read_bytes()).hexdigest()
    weights = resolve_artifact(args.weights)
    digest = hashlib.sha256()
    with weights.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 ** 2), b""):
            digest.update(block)
    config["weights_sha256"] = digest.hexdigest()
    signature = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    if (args.output / "training_complete.json").exists() and not args.resume:
        parser.error("Output already contains a completed run. Choose a new output or --resume.")
    args.output.mkdir(parents=True, exist_ok=True)
    model = load_model(args.model, weights, device=device)
    trainable = attach_trainable_lora(model, args.rank, args.alpha, args.dropout)
    print(json.dumps({"event": "lora_attached", "trainable_parameters": trainable}), flush=True)
    if args.gradient_checkpointing:
        for stack in (model.p_t5_model, model.t_t5_model):
            stack.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            stack.enable_input_require_grads()
    for stack in (model.p_t5_model, model.t_t5_model):
        stack.config.use_cache = False
    protein, text = load_tokenizers(args.protein_tokenizer, args.text_tokenizer)
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=args.lr)
    batches = math.ceil(len(rows) / args.batch_size)
    groups = math.ceil(batches / args.gradient_accumulation)
    total_steps = args.max_steps if args.max_steps is not None else args.epochs * groups
    from transformers.optimization import get_scheduler
    scheduler = get_scheduler(args.lr_scheduler, optimizer,
                              num_warmup_steps=int(args.warmup_ratio * total_steps),
                              num_training_steps=total_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=device.startswith("cuda") and args.precision == "float16")
    step, start_epoch, start_group = 0, 0, 0
    if args.resume:
        if not (args.resume / "complete.json").is_file():
            raise ValueError("Resume requires a complete checkpoint.")
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file
        state = torch.load(args.resume / "training_state.pt", map_location="cpu", weights_only=True)
        if state["signature"] != signature:
            raise ValueError("Resume configuration or dataset does not match the saved checkpoint.")
        for scope in ("p_t5_model", "t_t5_model"):
            set_peft_model_state_dict(getattr(model, scope), load_file(str(args.resume / scope / "adapter_model.safetensors")))
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        step, start_epoch, start_group = state["step"], state["next_epoch"], state["next_group"]
        torch.set_rng_state(state["torch_rng"])
        random.setstate(state["python_rng"])
        if torch.cuda.is_available() and state["cuda_rng"]:
            torch.cuda.set_rng_state_all(state["cuda_rng"])
        print(json.dumps({"event": "resumed", "step": step}), flush=True)

    def save(directory, epoch, group):
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "complete.json").unlink(missing_ok=True)
        manifest = {"model": args.model, "task": args.task, "rank": args.rank, "alpha": args.alpha,
                    "training_signature": signature, "training_config": config}
        state = {"signature": signature, "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
                 "step": step, "next_epoch": epoch, "next_group": group, "torch_rng": torch.get_rng_state(),
                 "python_rng": random.getstate(), "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}
        # Serialize on the worker's local disk, then verify each shared-storage copy.
        with tempfile.TemporaryDirectory(prefix="ouroboros-checkpoint-") as temporary:
            staging = Path(temporary)
            for scope in ("p_t5_model", "t_t5_model"):
                getattr(model, scope).save_pretrained(staging / scope, safe_serialization=True)
            (staging / "ouroboros_adapter.json").write_text(json.dumps(manifest, indent=2) + "\n")
            torch.save(state, staging / "training_state.pt")
            checksums = {}
            for source in sorted(staging.rglob("*")):
                if source.is_file():
                    relative = source.relative_to(staging)
                    checksums[str(relative)] = publish_file(source, directory / relative)
            # Publish last so interrupted directories cannot be mistaken for resumable checkpoints.
            complete = staging / "complete.json"
            complete.write_text(json.dumps({"step": step, "signature": signature, "sha256": checksums}) + "\n")
            publish_file(complete, directory / "complete.json")

    epochs = args.epochs if args.max_steps is None else math.ceil(args.max_steps / groups)
    model.train()
    history = []
    finished = args.max_steps is not None and step >= args.max_steps
    for epoch in range(start_epoch, epochs):
        if finished:
            break
        order = list(range(len(rows)))
        random.Random(args.seed + epoch).shuffle(order)
        for group in range(start_group if epoch == start_epoch else 0, groups):
            first = group * args.gradient_accumulation
            last = min(first + args.gradient_accumulation, batches)
            optimizer.zero_grad(set_to_none=True)
            total = 0.0
            for batch_index in range(first, last):
                sample = [rows[i] for i in order[batch_index * args.batch_size:(batch_index + 1) * args.batch_size]]
                p = protein([" ".join(row.seq) for row in sample], padding="max_length", truncation=True,
                            max_length=args.max_length, return_tensors="pt").to(device)
                t = text([row.text for row in sample], padding="max_length", truncation=True,
                         max_length=args.max_length, return_tensors="pt").to(device)
                context = torch.autocast(device_type=torch.device(device).type, dtype=getattr(torch, args.precision)) if args.precision != "float32" else contextlib.nullcontext()
                with context:
                    loss = 0
                    for task, weight in (("text2prot", 1 - args.p2t_weight), ("prot2text", args.p2t_weight)):
                        if args.task != "both" and task != args.task:
                            continue
                        if args.task != "both":
                            weight = 1.0
                        if not weight:
                            continue
                        src, tgt, tokens, labels, projection = (
                            (model.t_t5_model, model.p_t5_model, t, p, model.fc_t2p) if task == "text2prot"
                            else (model.p_t5_model, model.t_t5_model, p, t, model.fc_p2t))
                        encoded = src.get_encoder()(input_ids=tokens.input_ids, attention_mask=tokens.attention_mask)
                        condition = BaseModelOutput(last_hidden_state=projection(encoded.last_hidden_state))
                        target_labels = labels.input_ids.masked_fill(labels.attention_mask == 0, -100)
                        loss = loss + weight * tgt(encoder_outputs=condition, labels=target_labels).loss
                if not torch.isfinite(loss):
                    raise RuntimeError("Non-finite training loss.")
                total += float(loss.detach()) / (last - first)
                scaler.scale(loss / (last - first)).backward()
            scaler.unscale_(optimizer)
            norm = torch.nn.utils.clip_grad_norm_(parameters, 1.0)
            if not torch.isfinite(norm):
                raise RuntimeError("Non-finite LoRA gradients.")
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            step += 1
            history.append({"step": step, "epoch": epoch, "loss": total, "gradient_norm": float(norm),
                            "next_lr": scheduler.get_last_lr()[0]})
            print(json.dumps(history[-1]), flush=True)
            next_epoch, next_group = (epoch + 1, 0) if group + 1 == groups else (epoch, group + 1)
            if step % args.save_every == 0:
                save(args.output / f"checkpoint-{step:06d}", next_epoch, next_group)
                if args.keep_checkpoints:
                    checkpoints = sorted(path for path in args.output.glob("checkpoint-*")
                                         if path.name.removeprefix("checkpoint-").isdigit()
                                         and (path / "complete.json").is_file())
                    for old in checkpoints[:-args.keep_checkpoints]:
                        shutil.rmtree(old)
            if args.max_steps and step >= args.max_steps:
                finished = True
                break
    save(args.output, next_epoch if history else start_epoch, next_group if history else start_group)
    (args.output / "training_complete.json").write_text(json.dumps({"step": step, "history": history, "trainable_parameters": trainable}, indent=2) + "\n")
    print(f"Saved LoRA adapters at {args.output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
