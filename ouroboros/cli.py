"""Quickstart for protein annotation, sequence generation, and family adapters."""

import argparse
import hashlib
import json
import math
import re
import sys
from pathlib import Path

from .io import read_samples
from .models import MODELS


def generation_options(args, task):
    decode = args.decode or ("sample" if task == "text2prot" else "greedy")
    beams = args.num_beams if args.num_beams is not None else (1 if decode == "greedy" else 4)
    if beams < 1 or (decode == "greedy" and beams != 1) or (decode == "beamsearch" and beams < 2):
        raise ValueError("greedy requires one beam; beamsearch requires at least 2 beams; sample requires positive beams.")
    if decode == "greedy" and args.num_return_sequences != 1:
        raise ValueError("greedy supports one return sequence per input.")
    if args.length_penalty is not None and decode == "greedy":
        raise ValueError("Length penalty requires beamsearch or beam sampling.")
    if decode == "beamsearch" and args.num_return_sequences > beams:
        raise ValueError("beamsearch requires num-return-sequences <= num-beams.")
    if decode == "sample" and beams > 1:
        beams = max(beams, args.num_return_sequences)
    result = dict(max_new_tokens=args.max_new_tokens, do_sample=decode == "sample", num_beams=beams,
                  num_return_sequences=args.num_return_sequences, repetition_penalty=1.0)
    if decode == "sample":
        result.update(temperature=args.temperature, top_k=args.top_k, top_p=args.top_p)
    if args.length_penalty is not None:
        result["length_penalty"] = args.length_penalty
    return decode, result


def main(argv=None):
    parser = argparse.ArgumentParser(prog="ouroboros", description=__doc__)
    parser.add_argument("--model", required=True, choices=MODELS)
    parser.add_argument("--weights", help="Local file/folder or Hub repo. Default: weights/<model>.")
    parser.add_argument("--task", choices=("prot2text", "text2prot", "both"), default="prot2text")
    parser.add_argument("--revision")
    parser.add_argument("--lora", "--petase-adapter", dest="lora", help="Adapter root with p_t5_model/ and t_t5_model/.")
    parser.add_argument("--lora-direction", choices=("text2prot", "prot2text", "both"), default="text2prot")
    parser.add_argument("--adapter-revision")
    parser.add_argument("--require-lora", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--protein-tokenizer", help="Local path or Hub repo; prefers downloaded local tokenizer.")
    parser.add_argument("--text-tokenizer", help="Local path or Hub repo; prefers downloaded local tokenizer.")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--decode", choices=("greedy", "beamsearch", "sample"), help="Default: P2T greedy, T2P sample.")
    parser.add_argument("--num-beams", type=int)
    parser.add_argument("--num-return-sequences", type=int, default=1)
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--deduplicate", action="store_true", help="Deduplicate candidates per input; retain raw candidates too.")
    parser.add_argument("--seed", type=int, default=20261007)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--length-penalty", type=float)
    parser.add_argument("--max-new-tokens", type=int, default=511)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--dtype", choices=("float32", "bfloat16", "float16"), default="float32")
    args = parser.parse_args(argv)
    if min(args.batch_size, args.rounds, args.num_return_sequences) < 1 or not 1 <= args.max_new_tokens <= 511:
        parser.error("Counts must be positive and max-new-tokens must be in 1..511.")
    if not math.isfinite(args.temperature) or args.temperature <= 0 or not 0 < args.top_p <= 1 or args.top_k < 0:
        parser.error("Require finite temperature > 0, 0 < top-p <= 1, and top-k >= 0.")
    if args.length_penalty is not None and not math.isfinite(args.length_penalty):
        parser.error("--length-penalty must be finite.")
    if args.require_lora and not args.lora:
        parser.error("The petase Quickstart requires --lora.")
    if args.adapter_revision and not args.lora:
        parser.error("--adapter-revision requires --lora.")
    if args.lora and args.task != "both" and args.lora_direction not in (args.task, "both"):
        parser.error("LoRA direction does not include the requested task.")
    if args.input.resolve() == args.output.resolve():
        parser.error("The input and output must differ.")
    if args.weights is None:
        local = Path("weights") / args.model
        if not (local / "model.safetensors").is_file():
            parser.error(f"Weights missing at {local}. Run ./quickstart.sh download --model {args.model}.")
        args.weights = str(local.resolve())
    tasks = ("prot2text", "text2prot") if args.task == "both" else (args.task,)
    try:
        samples = read_samples(args.input, args.task)
        settings = {task: generation_options(args, task) for task in tasks}
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    import torch
    from .inference import load_model, load_tokenizers, resolve_artifact
    from .lora import merge_adapter, resolve_adapter
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    if device.startswith("cuda") and not torch.cuda.is_available():
        parser.error("CUDA was requested but is unavailable.")
    if device == "cpu" and args.dtype == "float16":
        parser.error("Use float32 or bfloat16 on CPU.")
    weights = resolve_artifact(args.weights, revision=args.revision)
    if args.output.resolve() == weights.resolve():
        parser.error("The output cannot replace the model weights.")
    model = load_model(args.model, weights, device=device, dtype=getattr(torch, args.dtype), task=args.task)
    merged = 0
    if args.lora:
        adapter = resolve_adapter(args.lora, args.adapter_revision)
        merged = merge_adapter(model, args.model, adapter, args.lora_direction)
    protein, text = load_tokenizers(args.protein_tokenizer, args.text_tokenizer)
    records = [{"id": row.id} for row in samples]
    for task in tasks:
        decode, options = settings[task]
        field = "sequences" if task == "text2prot" else "annotations"
        for record in records:
            record[field] = []
        for round_index in range(args.rounds):
            for start in range(0, len(samples), args.batch_size):
                seed = args.seed + round_index * len(samples) + start
                torch.manual_seed(seed)
                if torch.cuda.is_available():
                    torch.cuda.manual_seed_all(seed)
                output = model.predict(samples[start:start + args.batch_size], task, protein, text, options)
                for offset, item in enumerate(output):
                    record = records[start + offset]
                    record[field].extend(item[field])
                    record[task + "_input_truncated"] = item["input_truncated"]
            print(f"{args.model} {task} {decode}: round {round_index + 1}/{args.rounds} complete", flush=True)
        for record in records:
            if args.deduplicate:
                record["raw_" + field] = list(record[field])
                record[field] = list(dict.fromkeys(record[field]))
            if len(record[field]) == 1:
                record["sequence" if task == "text2prot" else "annotation"] = record[field][0]
            if task == "text2prot":
                record["sequence_validity"] = [bool(re.fullmatch("[ACDEFGHIKLMNPQRSTVWYBXZJUO]+", value)) for value in record[field]]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(json.dumps(records, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(args.output)
    metadata = {"model": args.model, "task": args.task, "decode": settings, "rounds": args.rounds,
                "seed": args.seed, "seed_rule": "seed + round_index * n_inputs + batch_start_index",
                "batch_size": args.batch_size, "deduplicate": args.deduplicate,
                "lora": args.lora, "lora_direction": args.lora_direction, "merged_projections": merged,
                "dtype": args.dtype, "input_sha256": hashlib.sha256(args.input.read_bytes()).hexdigest()}
    args.output.with_suffix(args.output.suffix + ".run.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Saved {len(records)} input results to {args.output}")
    invalid = sum(not flag for record in records for flag in record.get("sequence_validity", []))
    if invalid:
        print(f"{invalid} empty or invalid protein candidate(s). Raw outputs were saved for inspection.", file=sys.stderr)
        return 1
    return 0
