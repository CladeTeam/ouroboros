"""Resumable shard worker for shuffled-decoder self-generated token IDs."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
GENERATION_PACKAGE = HERE.parent / "random_self_generation_full_v1"
sys.path.insert(0, str(GENERATION_PACKAGE))
from fingerprint import decoder_fingerprint  # noqa: E402
from server_generate_layer24 import (  # noqa: E402
    atomic_json, atomic_npz, fasta_records, generate_batch, load_model, sha256,
)


def add_generation_metadata(model):
    # Transformers checks encoder.main_input_name even with supplied protein
    # encoder_outputs. This no-op stub is never called by generate().
    if model.t_t5_model.encoder is None:
        stub = torch.nn.Identity()
        stub.main_input_name = "input_ids"
        model.t_t5_model.encoder = stub


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bundle-root", type=Path, required=True)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--protein-tokenizer", type=Path, required=True)
    parser.add_argument("--text-tokenizer", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", choices=("validation", "test"), required=True)
    parser.add_argument("--expected-proteins", type=int, required=True)
    parser.add_argument("--expected-manifest-sha256", required=True)
    parser.add_argument("--shard-begin", type=int, required=True)
    parser.add_argument("--shard-end", type=int, required=True)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--proteins-per-output", type=int, default=512)
    parser.add_argument("--seed", type=int, default=1701)
    parser.add_argument("--expected-fingerprint", required=True)
    parser.add_argument("--expected-checkpoint-sha256", required=True)
    parser.add_argument("--max-proteins", type=int)
    parser.add_argument("--fingerprint-only", action="store_true")
    args = parser.parse_args()
    if not 0 <= args.shard_begin < args.shard_end <= 8:
        raise ValueError("invalid 8-shard evaluation interval")
    if args.batch_size < 1 or args.proteins_per_output < args.batch_size:
        raise ValueError("invalid generation batch/chunk size")
    if args.max_proteins is not None and args.max_proteins < 1:
        raise ValueError("max-proteins must be positive")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required")
    data = args.bundle_root / "data" / "eligible_sequences"
    data_manifest_path = data / "sequence_bundle_manifest.json"
    data_manifest = json.loads(data_manifest_path.read_text())
    if sha256(data_manifest_path) != args.expected_manifest_sha256:
        raise RuntimeError("evaluation sequence manifest SHA256 differs from frozen expected value")
    if data_manifest.get("split") != args.split:
        raise RuntimeError(f"expected split={args.split}, observed {data_manifest.get('split')}")
    if data_manifest.get("eligible_proteins") != args.expected_proteins:
        raise RuntimeError(
            f"expected {args.expected_proteins} eligible proteins, "
            f"observed {data_manifest.get('eligible_proteins')}"
        )
    if data_manifest.get("hash_shards") != 8:
        raise RuntimeError("evaluation sequence inventory is not 8 shards")

    if sha256(args.checkpoint) != args.expected_checkpoint_sha256:
        raise RuntimeError("dual checkpoint SHA256 differs from frozen expected value")
    model, checkpoint = load_model(
        args.repo, args.checkpoint, args.protein_tokenizer,
        args.text_tokenizer, randomize_text_decoder_seed=args.seed,
    )
    fp = decoder_fingerprint(model)
    if fp["sha256"] != args.expected_fingerprint:
        raise RuntimeError(
            f"shuffled decoder fingerprint mismatch: observed {fp['sha256']}, "
            f"expected {args.expected_fingerprint}; no tokens generated"
        )
    print(json.dumps({"event": "weight_fingerprint_verified", "fingerprint": fp,
                      "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0)}), flush=True)
    if args.fingerprint_only:
        return
    add_generation_metadata(model)
    args.output.mkdir(parents=True, exist_ok=True)
    chunks = args.output / "chunks"
    chunks.mkdir(exist_ok=True)
    worker = f"worker_{args.shard_begin:03d}_{args.shard_end:03d}"
    config = {
        "status": "frozen", "split": args.split,
        "test_sequence_accessed": args.split == "test",
        "test_labels_accessed": False,
        "protein_only": True, "reference_text_used": False,
        "prefix_source": "shuffled_decoder_self_generated",
        "randomization_seed": args.seed,
        "randomization_method": model.text_decoder_randomization_info["method"],
        "decoder_fp16_fingerprint": fp,
        "checkpoint_sha256": sha256(checkpoint),
        "sequence_manifest_sha256": sha256(data_manifest_path),
        "generator_sha256": sha256(GENERATION_PACKAGE / "server_generate_layer24.py"),
        "worker_code_sha256": sha256(Path(__file__)),
        "fingerprint_code_sha256": sha256(GENERATION_PACKAGE / "fingerprint.py"),
        "max_length": 512, "batch_size": args.batch_size,
        "proteins_per_output": args.proteins_per_output,
        "record_order": "accession_sha256",
        "shard_begin": args.shard_begin, "shard_end": args.shard_end,
        "max_proteins": args.max_proteins,
        "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0),
    }
    config_path = args.output / f"{worker}_config.json"
    if config_path.exists():
        if json.loads(config_path.read_text()) != config:
            raise RuntimeError(f"cannot resume with changed config: {config_path}")
    else:
        atomic_json(config_path, config)
    config_hash = sha256(config_path)
    covered = generated_new = nonpad_proteins = nonpad_tokens = eos_count = 0
    started = time.perf_counter()
    pad = int(model.text_tokenizer.pad_token_id)
    eos = int(model.text_tokenizer.eos_token_id)
    for shard in range(args.shard_begin, args.shard_end):
        rows = list(fasta_records(data / "sequences" / f"eligible_{shard:03d}.fasta.gz"))
        rows.sort(key=lambda row: hashlib.sha256(row[0].encode("utf-8")).digest())
        for chunk_index, begin in enumerate(range(0, len(rows), args.proteins_per_output)):
            if args.max_proteins is not None and covered >= args.max_proteins:
                break
            chosen = rows[begin:begin + args.proteins_per_output]
            if args.max_proteins is not None:
                chosen = chosen[:args.max_proteins - covered]
            stem = chunks / f"shard_{shard:03d}_chunk_{chunk_index:04d}"
            npz_path, metadata_path = stem.with_suffix(".npz"), stem.with_suffix(".json")
            if metadata_path.exists():
                metadata = json.loads(metadata_path.read_text())
                if (metadata.get("status") != "complete"
                        or metadata.get("config_sha256") != config_hash
                        or metadata.get("npz_sha256") != sha256(npz_path)
                        or [r["accession"] for r in metadata["records"]] != [a for a, _ in chosen]):
                    raise RuntimeError(f"existing random token chunk is invalid: {metadata_path}")
            else:
                parts, offsets, records = [], [0], []
                seconds = 0.0
                torch.cuda.reset_peak_memory_stats()
                for batch_begin in range(0, len(chosen), args.batch_size):
                    result = generate_batch(model, chosen[batch_begin:batch_begin + args.batch_size], 512, False)
                    parts.append(result["token_ids"])
                    offsets.extend((result["token_offsets"][1:] + offsets[-1]).tolist())
                    records.extend(result["records"])
                    seconds += result["generation_seconds"]
                ids = np.concatenate(parts).astype(np.uint16, copy=False)
                offsets_array = np.asarray(offsets, dtype=np.uint64)
                atomic_npz(npz_path, token_ids=ids, token_offsets=offsets_array)
                chunk_nonpad_proteins = chunk_nonpad_tokens = 0
                for i, record in enumerate(records):
                    row = ids[int(offsets_array[i]):int(offsets_array[i + 1])]
                    usable = int(np.count_nonzero((row != pad) & (row != eos)))
                    chunk_nonpad_proteins += usable > 0
                    chunk_nonpad_tokens += usable
                    assert len(row) == int(record["generated_tokens_including_eos"])
                metadata = {
                    "status": "complete", "split": args.split,
                    "test_sequence_accessed": args.split == "test",
                    "test_labels_accessed": False,
                    "shard": shard, "chunk": chunk_index, "proteins": len(records),
                    "records": records, "generated_tokens": len(ids),
                    "nonpad_content_tokens": chunk_nonpad_tokens,
                    "proteins_with_nonpad": chunk_nonpad_proteins,
                    "eos_count": sum(bool(r["ended_with_eos"]) for r in records),
                    "generation_seconds": seconds,
                    "peak_cuda_memory_bytes": int(torch.cuda.max_memory_allocated()),
                    "npz_sha256": sha256(npz_path), "config_sha256": config_hash,
                    "decoder_fp16_fingerprint_sha256": fp["sha256"],
                }
                atomic_json(metadata_path, metadata)
                generated_new += len(records)
            covered += len(chosen)
            nonpad_proteins += metadata["proteins_with_nonpad"]
            nonpad_tokens += metadata["nonpad_content_tokens"]
            eos_count += metadata["eos_count"]
            print(json.dumps({
                "event": "random_token_chunk", "shard": shard, "chunk": chunk_index,
                "covered": covered, "newly_generated": generated_new,
                "proteins_with_nonpad": nonpad_proteins,
                "nonpad_content_tokens": nonpad_tokens, "eos_count": eos_count,
                "elapsed_seconds": time.perf_counter() - started,
            }), flush=True)
        if args.max_proteins is not None and covered >= args.max_proteins:
            break
    atomic_json(args.output / f"{worker}_finished.json", {
        "status": "finished", "shard_begin": args.shard_begin,
        "shard_end": args.shard_end, "covered": covered,
        "newly_generated": generated_new,
        "proteins_with_nonpad": nonpad_proteins,
        "nonpad_content_tokens": nonpad_tokens, "eos_count": eos_count,
        "config_sha256": config_hash, "decoder_fp16_fingerprint_sha256": fp["sha256"],
        "elapsed_seconds": time.perf_counter() - started,
        "split": args.split,
        "test_sequence_accessed": args.split == "test",
        "test_labels_accessed": False,
    })


if __name__ == "__main__":
    main()
