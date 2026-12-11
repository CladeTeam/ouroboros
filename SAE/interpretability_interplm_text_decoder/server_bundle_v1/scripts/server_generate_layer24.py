"""Portable protein-only generation with optional direct Layer-24 capture.

Token-only mode is suitable for archiving model outputs.  Layer-24 capture is
intended for a bounded candidate/calibration subset; corpus-wide activation
storage is deliberately not the recommended SAE-training route.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import importlib.util
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from transformers.modeling_outputs import BaseModelOutput


def sha256(path: Path, block: int = 8 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(block), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(temporary, path)


def atomic_npz(path: Path, **arrays) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    os.replace(temporary, path)


def fasta_records(path: Path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        accession = None
        sequence = []
        for line in stream:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if accession is not None:
                    yield accession, "".join(sequence)
                accession = line[1:].split()[0]
                sequence = []
            else:
                sequence.append(line)
        if accession is not None:
            yield accession, "".join(sequence)


def randomize_text_decoder_(model, seed: int) -> dict:
    """Permute every unique parameter in the protein-to-text decoder branch.

    The unused T5 text encoder is excluded.  Shared/tied parameters are
    returned only once by ``named_parameters`` and are therefore shuffled
    exactly once.  Within-tensor permutation preserves shape, dtype and the
    exact multiset of parameter values while destroying learned structure.
    """
    generator = torch.Generator(device="cpu").manual_seed(seed)
    selected = []
    seen_parameters = set()
    total_elements = 0
    with torch.no_grad():
        modules = (
            ("shared", model.t_t5_model.shared),
            ("decoder", model.t_t5_model.decoder),
            ("lm_head", model.t_t5_model.lm_head),
        )
        for module_name, module in modules:
            for local_name, parameter in module.named_parameters(recurse=True):
                identity = id(parameter)
                if identity in seen_parameters:
                    continue
                seen_parameters.add(identity)
                if parameter.device.type != "cpu":
                    raise RuntimeError("text decoder must be randomized before CUDA transfer")
                flat = parameter.view(-1)
                if flat.numel() > 1:
                    permutation = torch.randperm(flat.numel(), generator=generator)
                    flat.copy_(flat[permutation])
                selected.append(f"{module_name}.{local_name}")
                total_elements += flat.numel()
    if not any(name.startswith("decoder.block.") for name in selected):
        raise RuntimeError("no text decoder blocks were selected for randomization")
    if "shared.weight" not in selected:
        raise RuntimeError("shared decoder token embedding was not selected for randomization")
    return {
        "randomized": True,
        "method": "independent within-tensor value permutation",
        "scope": "T5 shared token embedding, all 24 decoder blocks, decoder final norm, and untied lm_head if present; unused text encoder excluded",
        "seed": seed,
        "unique_tensors": len(selected),
        "elements": total_elements,
        "parameter_names": selected,
    }


def prune_for_protein_to_text_(model) -> dict:
    """Drop checkpoint modules that cannot affect protein-to-text decoding."""
    pruned = []
    # The text encoder is bypassed because protein memory is supplied through
    # encoder_outputs. Keep shared/decoder/lm_head, which form the text decoder.
    if getattr(model, "t_t5_encoder", None) is not None:
        model.t_t5_encoder = None
        pruned.append("t_t5_encoder")
    if getattr(model.t_t5_model, "encoder", None) is not None:
        model.t_t5_model.encoder = None
        pruned.append("t_t5_model.encoder")
    # Only the protein encoder and fc_p2t are used on the source side.
    if getattr(model.p_t5_model, "decoder", None) is not None:
        model.p_t5_model.decoder = None
        pruned.append("p_t5_model.decoder")
    if getattr(model.p_t5_model, "lm_head", None) is not None:
        model.p_t5_model.lm_head = None
        pruned.append("p_t5_model.lm_head")
    if getattr(model, "fc_t2p", None) is not None:
        model.fc_t2p = None
        pruned.append("fc_t2p")
    return {"mode": "protein_to_text_only", "pruned_modules": pruned}


def load_model(
    source: Path,
    checkpoint: Path,
    protein_tokenizer: Path,
    text_tokenizer: Path,
    randomize_text_decoder_seed: int | None = None,
):
    for required in (source, checkpoint, protein_tokenizer, text_tokenizer):
        if not required.exists():
            raise FileNotFoundError(required)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["WANDB_MODE"] = "disabled"
    sys.path.insert(0, str(source))
    os.chdir(source)
    from utils.dual_model import DUALMODEL

    args = SimpleNamespace(
        p_bert_hf_path=None, t_bert_hf_path=None,
        p_hf_path=str(protein_tokenizer), t_hf_path=str(text_tokenizer),
        p_model_type="train_from_scratch", t_model_type="train_from_scratch",
        p_t5config_path=str(source / "t5config_large.json"),
        t_t5config_path=str(source / "t5config_large.json"),
        text_share_param=True, protein_share_param=True,
        text_noshare_layer=0, protein_noshare_layer=0,
        share_fc=True, share_lm_head=True,
        use_mean_pooling=False, text_pooling=False, protein_pooling=False,
        temperature=1.0, top_k=40, top_p=0.9, num_beams=1,
    )
    model = DUALMODEL(args)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    model.load_state_dict({k.removeprefix("module."): v for k, v in state.items()}, strict=True)
    del state
    if randomize_text_decoder_seed is None:
        model.text_decoder_randomization_info = {
            "randomized": False,
            "method": None,
            "scope": None,
            "seed": None,
            "unique_tensors": 0,
            "elements": 0,
            "parameter_names": [],
        }
    else:
        model.text_decoder_randomization_info = randomize_text_decoder_(
            model, randomize_text_decoder_seed
        )
    model.protein_to_text_pruning_info = prune_for_protein_to_text_(model)
    model.to(device="cuda", dtype=torch.float16).eval().requires_grad_(False)
    if len(model.t_t5_model.decoder.block) != 24:
        raise RuntimeError("expected a 24-block text decoder")
    return model, checkpoint


@torch.inference_mode()
def protein_memory(model, sequences: list[str]) -> torch.Tensor:
    tokens = model.protein_tokenizer(
        [" ".join(sequence) for sequence in sequences],
        padding="max_length", truncation=False, max_length=512, return_tensors="pt",
    )
    for index, sequence in enumerate(sequences):
        if not 0 < len(sequence) < 511:
            raise RuntimeError("ineligible sequence reached inference")
        if int(tokens.attention_mask[index].sum()) != len(sequence) + 1:
            raise RuntimeError("protein tokenizer alignment failed")
    tokens = {key: value.cuda(non_blocking=True) for key, value in tokens.items()}
    return model.fc_p2t(model.p_t5_encoder(**tokens).last_hidden_state)


def emitted_lengths(generated: torch.Tensor, eos_id: int) -> tuple[list[int], list[bool]]:
    lengths = []
    eos_flags = []
    for row in generated[:, 1:]:
        positions = torch.nonzero(row == eos_id, as_tuple=False)
        if len(positions):
            lengths.append(int(positions[0, 0]) + 1)
            eos_flags.append(True)
        else:
            lengths.append(int(row.numel()))
            eos_flags.append(False)
    return lengths, eos_flags


@torch.inference_mode()
def generate_batch(model, rows, max_length: int, save_layer24: bool):
    sequences = [sequence for _, sequence in rows]
    memory = protein_memory(model, sequences)
    captured = []
    handle = None
    if save_layer24:
        def hook(_module, _args, output):
            hidden = output[0] if isinstance(output, tuple) else output
            captured.append(hidden[:, -1].detach().to(dtype=torch.float16))
        handle = model.t_t5_model.decoder.block[23].register_forward_hook(hook)
    started = time.perf_counter()
    generated = model.t_t5_model.generate(
        encoder_outputs=BaseModelOutput(last_hidden_state=memory),
        max_length=max_length,
        repetition_penalty=1.0,
        num_beams=1,
        do_sample=False,
        num_return_sequences=1,
        use_cache=True,
    )
    torch.cuda.synchronize()
    seconds = time.perf_counter() - started
    if handle is not None:
        handle.remove()
    eos_id = int(model.text_tokenizer.eos_token_id)
    lengths, eos_flags = emitted_lengths(generated, eos_id)

    token_arrays = []
    token_offsets = [0]
    hidden_arrays = []
    hidden_offsets = [0]
    records = []
    hidden = torch.stack(captured, dim=1) if captured else None
    for index, ((accession, sequence), length, ended) in enumerate(zip(rows, lengths, eos_flags)):
        ids = generated[index, 1:1 + length].cpu().numpy().astype(np.uint16)
        token_arrays.append(ids)
        token_offsets.append(token_offsets[-1] + len(ids))
        content_length = length - int(ended)
        if hidden is not None:
            states = hidden[index, :content_length].cpu().numpy()
            hidden_arrays.append(states)
            hidden_offsets.append(hidden_offsets[-1] + len(states))
        records.append({
            "accession": accession,
            "protein_length": len(sequence),
            "normalized_sequence_sha256": hashlib.sha256(sequence.encode("ascii")).hexdigest(),
            "generated_tokens_including_eos": length,
            "content_tokens": content_length,
            "ended_with_eos": ended,
            "hit_length_cap": not ended,
        })
    del generated, memory, hidden
    return {
        "token_ids": np.concatenate(token_arrays),
        "token_offsets": np.asarray(token_offsets, dtype=np.uint64),
        "hidden": np.concatenate(hidden_arrays) if hidden_arrays else None,
        "hidden_offsets": np.asarray(hidden_offsets, dtype=np.uint64) if hidden_arrays else None,
        "records": records,
        "generation_seconds": seconds,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bundle-root", type=Path, required=True)
    parser.add_argument("--repo", type=Path, required=True, help="server path to dual_training_t5")
    parser.add_argument("--checkpoint", type=Path, required=True, help="server path to dual_model.pt")
    parser.add_argument("--protein-tokenizer", type=Path, required=True)
    parser.add_argument("--text-tokenizer", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=48)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--proteins-per-output", type=int, default=500)
    parser.add_argument("--shard-begin", type=int, default=0)
    parser.add_argument("--shard-end", type=int, default=128)
    parser.add_argument("--max-proteins", type=int)
    parser.add_argument("--save-layer24", action="store_true")
    parser.add_argument("--record-order", choices=("hash", "source"), default="hash")
    args = parser.parse_args()
    if args.max_length != 512:
        raise ValueError("protocol v1 uses max_length=512")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required")
    args.output.mkdir(parents=True, exist_ok=True)
    chunks = args.output / "chunks"
    chunks.mkdir(exist_ok=True)
    data = args.bundle_root / "data" / "eligible_sequences"
    data_manifest = json.loads((data / "sequence_bundle_manifest.json").read_text())
    if data_manifest["eligible_proteins"] != 4_393_928:
        raise RuntimeError("unexpected eligible sequence inventory")

    model, checkpoint = load_model(
        args.repo, args.checkpoint, args.protein_tokenizer, args.text_tokenizer
    )
    config = {
        "checkpoint_sha256": sha256(checkpoint),
        "sequence_manifest_sha256": sha256(data / "sequence_bundle_manifest.json"),
        "protein_only": True,
        "reference_text_used": False,
        "layer": 24,
        "representation": "decoder.block[23] output during cached greedy generation",
        "batch_size": args.batch_size,
        "max_length": args.max_length,
        "source_attention_mask_passed_to_decoder": False,
        "save_layer24": args.save_layer24,
        "record_order": args.record_order,
        "dtype": "float16",
        "torch": str(torch.__version__),
        "gpu": torch.cuda.get_device_name(0),
    }
    worker_name = f"worker_{args.shard_begin:03d}_{args.shard_end:03d}"
    atomic_json(args.output / f"{worker_name}_config.json", config)

    processed_this_run = 0
    wall_started = time.perf_counter()
    for shard_id in range(args.shard_begin, args.shard_end):
        path = data / "sequences" / f"eligible_{shard_id:03d}.fasta.gz"
        rows = list(fasta_records(path))
        if args.record_order == "hash":
            rows.sort(key=lambda row: hashlib.sha256(row[0].encode("utf-8")).digest())
        for chunk_index, begin in enumerate(range(0, len(rows), args.proteins_per_output)):
            if args.max_proteins is not None and processed_this_run >= args.max_proteins:
                break
            selected = rows[begin:begin + args.proteins_per_output]
            if args.max_proteins is not None:
                selected = selected[:args.max_proteins - processed_this_run]
            stem = chunks / f"shard_{shard_id:03d}_chunk_{chunk_index:04d}"
            done_path = stem.with_suffix(".json")
            if done_path.exists():
                done = json.loads(done_path.read_text())
                if done.get("status") != "complete":
                    raise RuntimeError(f"incomplete existing chunk: {done_path}")
                continue
            token_parts = []
            offsets = [0]
            hidden_parts = []
            hidden_offsets = [0]
            records = []
            generation_seconds = 0.0
            torch.cuda.reset_peak_memory_stats()
            for batch_begin in range(0, len(selected), args.batch_size):
                result = generate_batch(
                    model, selected[batch_begin:batch_begin + args.batch_size],
                    args.max_length, args.save_layer24,
                )
                token_parts.append(result["token_ids"])
                offsets.extend((result["token_offsets"][1:] + offsets[-1]).tolist())
                if args.save_layer24:
                    hidden_parts.append(result["hidden"])
                    hidden_offsets.extend((result["hidden_offsets"][1:] + hidden_offsets[-1]).tolist())
                records.extend(result["records"])
                generation_seconds += result["generation_seconds"]
            arrays = {
                "token_ids": np.concatenate(token_parts).astype(np.uint16, copy=False),
                "token_offsets": np.asarray(offsets, dtype=np.uint64),
            }
            if args.save_layer24:
                arrays["layer24_fp16"] = np.concatenate(hidden_parts).astype(np.float16, copy=False)
                arrays["layer24_offsets"] = np.asarray(hidden_offsets, dtype=np.uint64)
            npz_path = stem.with_suffix(".npz")
            atomic_npz(npz_path, **arrays)
            atomic_json(done_path, {
                "status": "complete",
                "shard": shard_id,
                "chunk": chunk_index,
                "proteins": len(records),
                "records": records,
                "generated_tokens": int(len(arrays["token_ids"])),
                "layer24_content_states": int(len(arrays.get("layer24_fp16", []))),
                "generation_seconds": generation_seconds,
                "peak_cuda_memory_bytes": int(torch.cuda.max_memory_allocated()),
                "npz_sha256": sha256(npz_path),
            })
            processed_this_run += len(records)
            elapsed = time.perf_counter() - wall_started
            print(json.dumps({
                "event": "chunk_complete",
                "shard": shard_id,
                "chunk": chunk_index,
                "processed_this_run": processed_this_run,
                "proteins_per_second": processed_this_run / max(elapsed, 1e-12),
            }), flush=True)
        if args.max_proteins is not None and processed_this_run >= args.max_proteins:
            break
    atomic_json(args.output / f"{worker_name}_finished.json", {
        "status": "finished",
        "processed_this_run": processed_this_run,
        "elapsed_seconds": time.perf_counter() - wall_started,
        "shard_begin": args.shard_begin,
        "shard_end": args.shard_end,
    })


if __name__ == "__main__":
    main()
