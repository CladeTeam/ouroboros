"""Generate and archive real-model test token IDs locally, without test labels.

This entry point is limited by TEST_TOKEN_ONLY_ACCESS_ADDENDUM_2026-09-14.json:
it does not load an SAE, test annotations, or any biological target matrix.
Completed chunks are immutable and hash-verified on resume.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
WORKSPACE = ROOT.parent
sys.path.insert(0, str(ROOT / "server_bundle_v1" / "scripts"))
from server_generate_layer24 import (  # noqa: E402
    atomic_json,
    atomic_npz,
    fasta_records,
    generate_batch,
    load_model,
    sha256,
)

BUNDLE = ROOT / "local_test_bundle_v1" / "data" / "eligible_sequences"
OUTPUT = ROOT / "server_tokens" / "decoder_layer24_test_tokens_v1_local_b48"
ADDENDUM = ROOT / "TEST_TOKEN_ONLY_ACCESS_ADDENDUM_2026-09-14.json"
REAL_LOCK = ROOT / "runs" / "layer24_full_real_v1" / "validation_full_real_v1" / "lock_manifest.json"
CHECKPOINT = WORKSPACE / "model_weights" / "dual_t5_large_newds_v5" / "best_recovery" / "dual_model.pt"
BATCH_SIZE = 48
PROTEINS_PER_CHUNK = 480
MAX_LENGTH = 512


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def ordered_rows(shard: int) -> list[tuple[str, str]]:
    path = BUNDLE / "sequences" / f"eligible_{shard:03d}.fasta.gz"
    return sorted(fasta_records(path), key=lambda row: hashlib.sha256(row[0].encode("utf-8")).digest())


def check_protocol() -> tuple[dict, dict]:
    addendum = read_json(ADDENDUM)
    bundle = read_json(BUNDLE / "sequence_bundle_manifest.json")
    if (addendum.get("status") != "frozen_before_test_sequence_content_access"
            or addendum.get("test_labels_accessed") is not False
            or addendum.get("test_biology_metrics_computed") is not False
            or addendum["real_full_validation_lock_sha256"] != sha256(REAL_LOCK)):
        raise RuntimeError("test token-only addendum or real validation lock has changed")
    if (bundle.get("status") != "complete"
            or bundle.get("split") != "test"
            or bundle.get("source_proteins") != 25_000
            or bundle.get("hash_shards") != 8
            or bundle.get("test_labels_accessed") is not False
            or bundle.get("test_access_addendum_sha256") != sha256(ADDENDUM)):
        raise RuntimeError("test sequence-only bundle is incomplete or outside the addendum")
    return addendum, bundle


def config(bundle: dict) -> dict:
    return {
        "status": "frozen_before_local_test_generation",
        "split": "test", "test_sequence_accessed": True,
        "test_labels_accessed": False, "test_biology_metrics_computed": False,
        "test_feature_selection_performed": False,
        "arm": "real", "protein_only": True, "reference_text_used": False,
        "model_checkpoint_sha256": sha256(CHECKPOINT),
        "real_validation_lock_sha256": sha256(REAL_LOCK),
        "sequence_bundle_manifest_sha256": sha256(BUNDLE / "sequence_bundle_manifest.json"),
        "access_addendum_sha256": sha256(ADDENDUM),
        "generator_sha256": sha256(Path(__file__)),
        "generation_helper_sha256": sha256(ROOT / "server_bundle_v1" / "scripts" / "server_generate_layer24.py"),
        "batch_size": BATCH_SIZE, "proteins_per_chunk": PROTEINS_PER_CHUNK,
        "max_length_including_start": MAX_LENGTH,
        "decoding": "greedy autoregressive, each emitted ID becomes its own next-step prefix",
        "source_attention_mask_passed_to_decoder": False,
        "save_layer24_activations": False,
        "record_order": "accession_sha256_within_shard",
        "token_ids_dtype": "uint16", "offsets_dtype": "uint64",
        "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name(0),
        "eligible_test_proteins": bundle["eligible_proteins"],
    }


def finalize(bundle: dict, generation_config: dict, expected_paths: list[Path]) -> None:
    files = []
    proteins = generated = content = eos = capped = 0
    seen: set[str] = set()
    by_shard = [0] * int(bundle["hash_shards"])
    for npz_path in expected_paths:
        meta_path = npz_path.with_suffix(".json")
        metadata = read_json(meta_path)
        if (metadata.get("status") != "complete"
                or metadata.get("split") != "test"
                or metadata.get("test_labels_accessed") is not False
                or metadata.get("config_sha256") != sha256(OUTPUT / "generation_config.json")
                or metadata.get("npz_sha256") != sha256(npz_path)):
            raise RuntimeError(f"invalid completed test chunk: {npz_path}")
        records = metadata["records"]
        with np.load(npz_path, allow_pickle=False) as data:
            token_ids = data["token_ids"]
            offsets = data["token_offsets"]
            if (token_ids.dtype != np.uint16 or offsets.dtype != np.uint64
                    or len(offsets) != len(records) + 1
                    or int(offsets[0]) != 0
                    or int(offsets[-1]) != len(token_ids)
                    or (offsets[1:] < offsets[:-1]).any()):
                raise RuntimeError(f"test token offsets are corrupt: {npz_path}")
            for i, record in enumerate(records):
                accession = record["accession"]
                shard = int.from_bytes(hashlib.sha256(accession.encode()).digest()[:8], "big") % 8
                if shard != metadata["shard"] or accession in seen:
                    raise RuntimeError(f"duplicate or mis-sharded test accession: {accession}")
                seen.add(accession)
                by_shard[shard] += 1
                if int(offsets[i + 1] - offsets[i]) != record["generated_tokens_including_eos"]:
                    raise RuntimeError(f"test token length mismatch: {accession}")
                content += int(record["content_tokens"])
                eos += int(bool(record["ended_with_eos"]))
                capped += int(bool(record["hit_length_cap"]))
            proteins += len(records)
            generated += len(token_ids)
        files.append({
            "npz": str(npz_path.relative_to(OUTPUT)).replace("\\", "/"),
            "metadata": str(meta_path.relative_to(OUTPUT)).replace("\\", "/"),
            "proteins": len(records), "tokens": metadata["generated_tokens"],
            "npz_sha256": metadata["npz_sha256"], "metadata_sha256": sha256(meta_path),
        })
    if proteins != bundle["eligible_proteins"]:
        raise RuntimeError("test token corpus does not cover every eligible test sequence")
    for shard, row in enumerate(bundle["shards"]):
        if by_shard[shard] != row["proteins"]:
            raise RuntimeError(f"test shard {shard} coverage mismatch")
    actual_paths = set((OUTPUT / "chunks").glob("*.npz"))
    if actual_paths != set(expected_paths):
        raise RuntimeError("unexpected test chunk files in output")
    atomic_json(OUTPUT / "token_corpus_manifest.json", {
        "status": "complete", "split": "test", "test_sequence_accessed": True,
        "test_labels_accessed": False, "test_biology_metrics_computed": False,
        "test_feature_selection_performed": False,
        "proteins": proteins, "generated_tokens_including_eos": generated,
        "content_tokens": content, "ended_with_eos": eos,
        "hit_length_cap": capped, "files": files,
        "generation_config": generation_config,
    })
    print(json.dumps({"event": "test_token_corpus_complete", "proteins": proteins,
                      "generated_tokens": generated, "content_tokens": content,
                      "eos": eos, "length_capped": capped,
                      "test_labels_accessed": False}), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-new-chunks", type=int)
    args = parser.parse_args()
    if args.max_new_chunks is not None and args.max_new_chunks < 1:
        raise ValueError("--max-new-chunks must be positive")
    if not torch.cuda.is_available():
        raise RuntimeError("local CUDA GPU is required")
    _, bundle = check_protocol()
    if (OUTPUT / "token_corpus_manifest.json").exists():
        raise RuntimeError("test token corpus already finalized; refusing to overwrite")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "chunks").mkdir(exist_ok=True)
    generation_config = config(bundle)
    config_path = OUTPUT / "generation_config.json"
    if config_path.exists() and read_json(config_path) != generation_config:
        raise RuntimeError("existing test token output has a different generation configuration")
    atomic_json(config_path, generation_config)
    config_hash = sha256(config_path)
    model = None
    expected_paths = []
    new_chunks = processed = 0
    started = time.perf_counter()
    for shard in range(int(bundle["hash_shards"])):
        rows = ordered_rows(shard)
        if len(rows) != bundle["shards"][shard]["proteins"]:
            raise RuntimeError(f"test sequence shard {shard} count mismatch")
        for chunk_index, begin in enumerate(range(0, len(rows), PROTEINS_PER_CHUNK)):
            selected = rows[begin:begin + PROTEINS_PER_CHUNK]
            stem = OUTPUT / "chunks" / f"shard_{shard:03d}_chunk_{chunk_index:04d}"
            npz_path, meta_path = stem.with_suffix(".npz"), stem.with_suffix(".json")
            expected_paths.append(npz_path)
            if meta_path.exists():
                metadata = read_json(meta_path)
                if (metadata.get("status") != "complete"
                        or metadata.get("config_sha256") != config_hash
                        or metadata.get("npz_sha256") != sha256(npz_path)
                        or [r["accession"] for r in metadata["records"]]
                        != [accession for accession, _ in selected]):
                    raise RuntimeError(f"existing test chunk is incompatible: {meta_path}")
                processed += len(selected)
                continue
            if npz_path.exists():
                raise RuntimeError(f"unfinalized test chunk NPZ exists; inspect before resume: {npz_path}")
            if model is None:
                model, _ = load_model(
                    WORKSPACE / "dual_training_t5", CHECKPOINT,
                    WORKSPACE / "hf_weights" / "prot_t5_xl_uniref50",
                    WORKSPACE / "hf_weights" / "t5-base",
                )
                if model.text_decoder_randomization_info.get("randomized") is not False:
                    raise RuntimeError("test generator loaded randomized decoder")
                # Local Transformers inspects this attribute even when the
                # pruned text encoder is bypassed via encoder_outputs.
                if model.t_t5_model.encoder is None:
                    stub = torch.nn.Identity()
                    stub.main_input_name = "input_ids"
                    model.t_t5_model.encoder = stub
            parts = []
            offsets = [0]
            records = []
            generation_seconds = 0.0
            torch.cuda.reset_peak_memory_stats()
            for batch_begin in range(0, len(selected), BATCH_SIZE):
                result = generate_batch(model, selected[batch_begin:batch_begin + BATCH_SIZE], MAX_LENGTH, False)
                parts.append(result["token_ids"])
                offsets.extend((result["token_offsets"][1:] + offsets[-1]).tolist())
                records.extend(result["records"])
                generation_seconds += result["generation_seconds"]
            token_ids = np.concatenate(parts).astype(np.uint16, copy=False)
            token_offsets = np.asarray(offsets, dtype=np.uint64)
            atomic_npz(npz_path, token_ids=token_ids, token_offsets=token_offsets)
            atomic_json(meta_path, {
                "status": "complete", "split": "test", "test_sequence_accessed": True,
                "test_labels_accessed": False, "test_biology_metrics_computed": False,
                "test_feature_selection_performed": False,
                "config_sha256": config_hash, "shard": shard, "chunk": chunk_index,
                "proteins": len(records), "records": records,
                "generated_tokens": len(token_ids),
                "generation_seconds": generation_seconds,
                "peak_cuda_memory_bytes": int(torch.cuda.max_memory_allocated()),
                "npz_sha256": sha256(npz_path),
            })
            processed += len(selected)
            new_chunks += 1
            print(json.dumps({"event": "test_token_chunk_complete", "shard": shard,
                              "chunk": chunk_index, "processed": processed,
                              "eligible_total": bundle["eligible_proteins"],
                              "new_chunks": new_chunks,
                              "generation_seconds": generation_seconds,
                              "elapsed_seconds": time.perf_counter() - started}), flush=True)
            if args.max_new_chunks is not None and new_chunks >= args.max_new_chunks:
                return
    finalize(bundle, generation_config, expected_paths)


if __name__ == "__main__":
    main()
