"""Generate validation-only protein-to-text token IDs with the frozen real model."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from server_generate_layer24 import (
    atomic_json,
    atomic_npz,
    fasta_records,
    generate_batch,
    load_model,
    sha256,
)


def finalize(output: Path, sequence_manifest: dict, config: dict) -> None:
    rows = []
    proteins = 0
    generated_tokens = 0
    content_tokens = 0
    eos = 0
    length_capped = 0
    for metadata_path in sorted((output / "chunks").glob("*.json")):
        metadata = json.loads(metadata_path.read_text())
        if metadata.get("status") != "complete":
            raise RuntimeError(f"incomplete chunk metadata: {metadata_path}")
        npz_path = metadata_path.with_suffix(".npz")
        if metadata.get("npz_sha256") != sha256(npz_path):
            raise RuntimeError(f"chunk hash mismatch: {npz_path}")
        proteins += int(metadata["proteins"])
        generated_tokens += int(metadata["generated_tokens"])
        for record in metadata["records"]:
            content_tokens += int(record["content_tokens"])
            eos += int(bool(record["ended_with_eos"]))
            length_capped += int(bool(record["hit_length_cap"]))
        rows.append({
            "npz": str(npz_path.relative_to(output)).replace("\\", "/"),
            "metadata": str(metadata_path.relative_to(output)).replace("\\", "/"),
            "proteins": int(metadata["proteins"]),
            "tokens": int(metadata["generated_tokens"]),
            "npz_sha256": metadata["npz_sha256"],
            "metadata_sha256": sha256(metadata_path),
        })
    expected = int(sequence_manifest["eligible_proteins"])
    if proteins != expected:
        raise RuntimeError(f"expected {expected} validation proteins, found {proteins}")
    atomic_json(output / "token_corpus_manifest.json", {
        "status": "complete",
        "split": "validation",
        "test_accessed": False,
        "proteins": proteins,
        "generated_tokens_including_eos": generated_tokens,
        "content_tokens": content_tokens,
        "ended_with_eos": eos,
        "hit_length_cap": length_capped,
        "files": rows,
        "generation_contract": config,
    })


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bundle-root", type=Path, required=True)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--protein-tokenizer", type=Path, required=True)
    parser.add_argument("--text-tokenizer", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--proteins-per-output", type=int, default=500)
    parser.add_argument("--shard-begin", type=int, default=0)
    parser.add_argument("--shard-end", type=int)
    args = parser.parse_args()
    if args.max_length != 512:
        raise ValueError("frozen protocol requires max_length=512")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required")

    data = args.bundle_root / "data" / "eligible_sequences"
    manifest_path = data / "sequence_bundle_manifest.json"
    sequence_manifest = json.loads(manifest_path.read_text())
    if sequence_manifest.get("status") != "complete":
        raise RuntimeError("validation sequence bundle is incomplete")
    if sequence_manifest.get("split") != "validation" or sequence_manifest.get("test_accessed") is not False:
        raise RuntimeError("this entry point accepts validation only")
    shard_count = int(sequence_manifest["hash_shards"])
    shard_end = shard_count if args.shard_end is None else args.shard_end
    if not 0 <= args.shard_begin < shard_end <= shard_count:
        raise ValueError("invalid shard range")

    args.output.mkdir(parents=True, exist_ok=True)
    chunks = args.output / "chunks"
    chunks.mkdir(exist_ok=True)
    model, checkpoint = load_model(
        args.repo, args.checkpoint, args.protein_tokenizer, args.text_tokenizer
    )
    config = {
        "checkpoint_sha256": sha256(checkpoint),
        "sequence_manifest_sha256": sha256(manifest_path),
        "split": "validation",
        "test_accessed": False,
        "protein_only": True,
        "reference_text_used": False,
        "layer": 24,
        "batch_size": args.batch_size,
        "max_length": args.max_length,
        "source_attention_mask_passed_to_decoder": False,
        "save_layer24": False,
        "record_order": "accession_hash_within_shard",
        "dtype": "token_ids_uint16",
        "torch": str(torch.__version__),
        "gpu": torch.cuda.get_device_name(0),
    }
    worker_name = f"worker_{args.shard_begin:03d}_{shard_end:03d}"
    atomic_json(args.output / f"{worker_name}_config.json", config)
    processed = 0
    started = time.perf_counter()
    for shard_id in range(args.shard_begin, shard_end):
        path = data / "sequences" / f"eligible_{shard_id:03d}.fasta.gz"
        rows = sorted(
            fasta_records(path),
            key=lambda row: hashlib.sha256(row[0].encode("utf-8")).digest(),
        )
        for chunk_index, begin in enumerate(range(0, len(rows), args.proteins_per_output)):
            selected = rows[begin:begin + args.proteins_per_output]
            stem = chunks / f"shard_{shard_id:03d}_chunk_{chunk_index:04d}"
            metadata_path = stem.with_suffix(".json")
            if metadata_path.exists():
                metadata = json.loads(metadata_path.read_text())
                if metadata.get("status") != "complete":
                    raise RuntimeError(f"incomplete existing chunk: {metadata_path}")
                processed += int(metadata["proteins"])
                continue
            token_parts = []
            offsets = [0]
            records = []
            generation_seconds = 0.0
            torch.cuda.reset_peak_memory_stats()
            for batch_begin in range(0, len(selected), args.batch_size):
                result = generate_batch(
                    model,
                    selected[batch_begin:batch_begin + args.batch_size],
                    args.max_length,
                    False,
                )
                token_parts.append(result["token_ids"])
                offsets.extend((result["token_offsets"][1:] + offsets[-1]).tolist())
                records.extend(result["records"])
                generation_seconds += result["generation_seconds"]
            arrays = {
                "token_ids": np.concatenate(token_parts).astype(np.uint16, copy=False),
                "token_offsets": np.asarray(offsets, dtype=np.uint64),
            }
            npz_path = stem.with_suffix(".npz")
            atomic_npz(npz_path, **arrays)
            atomic_json(metadata_path, {
                "status": "complete",
                "split": "validation",
                "test_accessed": False,
                "shard": shard_id,
                "chunk": chunk_index,
                "proteins": len(records),
                "records": records,
                "generated_tokens": int(len(arrays["token_ids"])),
                "generation_seconds": generation_seconds,
                "peak_cuda_memory_bytes": int(torch.cuda.max_memory_allocated()),
                "npz_sha256": sha256(npz_path),
            })
            processed += len(records)
            elapsed = time.perf_counter() - started
            print(json.dumps({
                "event": "chunk_complete",
                "split": "validation",
                "shard": shard_id,
                "chunk": chunk_index,
                "processed": processed,
                "proteins_per_second": processed / max(elapsed, 1e-12),
            }), flush=True)
    atomic_json(args.output / f"{worker_name}_finished.json", {
        "status": "finished",
        "split": "validation",
        "test_accessed": False,
        "processed": processed,
        "elapsed_seconds": time.perf_counter() - started,
        "shard_begin": args.shard_begin,
        "shard_end": shard_end,
    })
    if args.shard_begin == 0 and shard_end == shard_count:
        finalize(args.output, sequence_manifest, config)


if __name__ == "__main__":
    main()
