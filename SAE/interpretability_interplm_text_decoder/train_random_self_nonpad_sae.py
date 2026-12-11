"""Normalize and train a Layer-24 SAE on shuffled-decoder self-prefix non-PAD states.

This is a dedicated path for the degenerate random self-generation corpus.  It
skips all-PAD proteins before model inference and retains only emitted tokens
that are neither PAD nor EOS.  Saved server prefixes are replayed as generated;
argmax disagreements are counted but do not change the frozen primary mask.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from transformers.modeling_outputs import BaseModelOutput


ROOT = Path(__file__).resolve().parent
HELPERS = ROOT / "server_bundle_v1" / "scripts"
RANDOM_HELPERS = ROOT / "random_self_generation_full"
sys.path.insert(0, str(HELPERS))
sys.path.insert(0, str(RANDOM_HELPERS))

from fingerprint import decoder_fingerprint  # noqa: E402
from local_replay_train_sae import (  # noqa: E402
    SAEConfig,
    Trainer,
    load_sequence_shard,
    saved_token_rows,
)
from server_generate_layer24 import atomic_json, load_model, protein_memory, sha256  # noqa: E402


EXPECTED_PROTEINS = 4_393_928
EXPECTED_EFFECTIVE_PROTEINS = 252_450
EXPECTED_NONPAD_STATES = 126_940_618
EXPECTED_FILES = 8_644
EXPECTED_CHECKPOINT = "f11f6295794d027e03d6844d5b6d685641ca04d3558536416663ffddaa0b4067"
EXPECTED_FINGERPRINT = "f2a5cbd07d942282827bf1040580e1b3a3872490958bb65516fbdc8689c926a4"


def atomic_torch(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def validate_protocol(lock_path: Path, token_manifest_path: Path) -> dict:
    lock = read_json(lock_path)
    required = {
        "status": "frozen_before_random_self_nonpad_normalization",
        "test_accessed": False,
        "trainer_sha256": sha256(Path(__file__).resolve()),
        "token_manifest_sha256": sha256(token_manifest_path),
        "checkpoint_sha256": EXPECTED_CHECKPOINT,
        "decoder_fp16_fingerprint_sha256": EXPECTED_FINGERPRINT,
    }
    for key, value in required.items():
        if lock.get(key) != value:
            raise RuntimeError(f"protocol lock mismatch for {key}: {lock.get(key)!r} != {value!r}")
    training = lock.get("training", {})
    expected_training = {
        "layer": 24,
        "activation_dim": 1024,
        "dictionary_size": 10_240,
        "learning_rate": 2e-4,
        "l1_penalty": 0.07,
        "sae_seed": 17,
        "warmup_steps": 1_000,
        "sae_batch_size": 2_048,
        "shuffle_buffer_tokens": 65_536,
        "epoch": 1,
        "mask": "committed AND emitted_token != PAD AND emitted_token != EOS",
        "mismatch_policy": "keep_and_count",
    }
    if training != expected_training:
        raise RuntimeError("protocol training configuration differs from the implemented contract")
    return lock


def validate_corpus(tokens: Path, bundle_root: Path, checkpoint: Path) -> tuple[dict, list[dict]]:
    token_manifest_path = tokens / "token_corpus_manifest.json"
    manifest = read_json(token_manifest_path)
    expected = {
        "status": "complete",
        "split": "train",
        "test_accessed": False,
        "prefix_source": "shuffled_decoder_self_generated",
        "proteins": EXPECTED_PROTEINS,
        "proteins_with_nonpad": EXPECTED_EFFECTIVE_PROTEINS,
        "nonpad_content_tokens": EXPECTED_NONPAD_STATES,
        "eos_count": 0,
        "length_cap_count": EXPECTED_PROTEINS,
        "decoder_fp16_fingerprint_sha256": EXPECTED_FINGERPRINT,
        "checkpoint_sha256": EXPECTED_CHECKPOINT,
    }
    for key, value in expected.items():
        if manifest.get(key) != value:
            raise RuntimeError(f"random-self token manifest mismatch for {key}")
    files = manifest.get("files", [])
    if len(files) != EXPECTED_FILES:
        raise RuntimeError(f"expected {EXPECTED_FILES} corpus files, observed {len(files)}")
    sequence_manifest = bundle_root / "data" / "eligible_sequences" / "sequence_bundle_manifest.json"
    if sha256(sequence_manifest) != manifest.get("sequence_manifest_sha256"):
        raise RuntimeError("protein sequence bundle does not match random token generation")
    if sha256(checkpoint) != EXPECTED_CHECKPOINT:
        raise RuntimeError("dual checkpoint differs from the frozen token generator checkpoint")

    observed_paths: set[Path] = set()
    chunks_root = (tokens / "chunks").resolve()
    for entry in files:
        npz_path = (tokens / entry["npz"]).resolve()
        metadata_path = (tokens / entry["metadata"]).resolve()
        if npz_path.parent != chunks_root or metadata_path != npz_path.with_suffix(".json"):
            raise RuntimeError("unsafe or inconsistent path in token manifest")
        if npz_path in observed_paths:
            raise RuntimeError(f"duplicate token file in manifest: {npz_path}")
        observed_paths.add(npz_path)
    disk_paths = {path.resolve() for path in (tokens / "chunks").glob("*.npz")}
    if disk_paths != observed_paths:
        raise RuntimeError("token files on disk differ from the authoritative manifest")
    return manifest, files


def validate_chunk(tokens: Path, entry: dict, manifest: dict) -> tuple[Path, dict, list[np.ndarray]]:
    npz_path = tokens / entry["npz"]
    metadata_path = tokens / entry["metadata"]
    if sha256(npz_path) != entry["npz_sha256"] or sha256(metadata_path) != entry["metadata_sha256"]:
        raise RuntimeError(f"random-self chunk hash mismatch: {npz_path}")
    metadata = read_json(metadata_path)
    if (
        metadata.get("status") != "complete"
        or metadata.get("npz_sha256") != entry["npz_sha256"]
        or int(metadata.get("shard", -1)) != int(entry["shard"])
        or int(metadata.get("proteins", -1)) != int(entry["proteins"])
        or int(metadata.get("generated_tokens", -1)) != int(entry["tokens"])
        or metadata.get("decoder_fp16_fingerprint_sha256") != EXPECTED_FINGERPRINT
    ):
        raise RuntimeError(f"random-self metadata mismatch: {metadata_path}")
    rows = saved_token_rows(npz_path, metadata)
    if len(rows) != len(metadata["records"]):
        raise RuntimeError(f"record/token row count mismatch: {npz_path}")
    return npz_path, metadata, rows


def effective_records(
    metadata: dict,
    rows: list[np.ndarray],
    pad_id: int,
    eos_id: int,
) -> tuple[list[dict], list[np.ndarray], list[int]]:
    records_out: list[dict] = []
    rows_out: list[np.ndarray] = []
    counts_out: list[int] = []
    chunk_nonpad = 0
    for record, ids in zip(metadata["records"], rows):
        if len(ids) != int(record["generated_tokens_including_eos"]):
            raise RuntimeError(f"ragged row length mismatch: {record['accession']}")
        count = int(np.count_nonzero((ids != pad_id) & (ids != eos_id)))
        chunk_nonpad += count
        if count:
            records_out.append(record)
            rows_out.append(ids)
            counts_out.append(count)
    if len(records_out) != int(metadata["proteins_with_nonpad"]):
        raise RuntimeError("chunk effective-protein count differs from metadata")
    if chunk_nonpad != int(metadata["nonpad_content_tokens"]):
        raise RuntimeError("chunk non-PAD token count differs from metadata")
    return records_out, rows_out, counts_out


@torch.inference_mode()
def replay_nonpad(
    model,
    sequences: list[str],
    token_rows: list[np.ndarray],
    expected_nonpad: list[int],
) -> tuple[torch.Tensor, dict]:
    memory = protein_memory(model, sequences)
    device = memory.device
    widths = [len(ids) for ids in token_rows]
    width = max(widths)
    pad_id = int(model.text_tokenizer.pad_token_id)
    eos_id = int(model.text_tokenizer.eos_token_id)
    start_id = int(model.t_t5_model.config.decoder_start_token_id)
    decoder_input = torch.full((len(token_rows), width), pad_id, device=device, dtype=torch.long)
    targets = torch.full_like(decoder_input, pad_id)
    committed = torch.zeros_like(decoder_input, dtype=torch.bool)
    for index, ids in enumerate(token_rows):
        length = len(ids)
        decoder_input[index, 0] = start_id
        if length > 1:
            decoder_input[index, 1:length] = torch.as_tensor(ids[:-1], device=device, dtype=torch.long)
        targets[index, :length] = torch.as_tensor(ids, device=device, dtype=torch.long)
        committed[index, :length] = True
    nonpad = committed & targets.ne(pad_id) & targets.ne(eos_id)
    per_protein = nonpad.sum(dim=1).to(device="cpu", dtype=torch.int64).tolist()
    if per_protein != expected_nonpad or any(value <= 0 for value in per_protein):
        raise RuntimeError("runtime non-PAD mask differs from pre-replay token audit")

    capture: dict[str, torch.Tensor] = {}

    def hook(_module, _args, output):
        capture["hidden"] = output[0] if isinstance(output, tuple) else output

    handle = model.t_t5_model.decoder.block[23].register_forward_hook(hook)
    try:
        output = model.t_t5_model(
            encoder_outputs=BaseModelOutput(last_hidden_state=memory),
            decoder_input_ids=decoder_input,
            use_cache=False,
            return_dict=True,
        )
    finally:
        handle.remove()
    predictions = output.logits.argmax(dim=-1)
    mismatch = predictions.ne(targets) & committed
    mismatch_nonpad = mismatch & nonpad
    mismatch_pad = mismatch & committed & targets.eq(pad_id)
    states = capture["hidden"][nonpad].detach().to(device="cpu", dtype=torch.float16)
    if len(states) != sum(expected_nonpad) or states.shape[1:] != (1024,):
        raise RuntimeError("Layer-24 non-PAD state count or width mismatch")
    stats = {
        "committed_tokens": int(committed.sum()),
        "nonpad_states": len(states),
        "replay_mismatches_all": int(mismatch.sum()),
        "replay_mismatches_nonpad": int(mismatch_nonpad.sum()),
        "replay_mismatches_pad": int(mismatch_pad.sum()),
        "mismatch_proteins_all": int(mismatch.any(dim=1).sum()),
        "mismatch_proteins_nonpad": int(mismatch_nonpad.any(dim=1).sum()),
    }
    del output, memory, predictions, decoder_input, targets, committed, nonpad, mismatch, mismatch_nonpad, mismatch_pad, capture
    return states, stats


def add_stats(total: dict, update: dict) -> None:
    for key, value in update.items():
        total[key] = int(total.get(key, 0)) + int(value)


def load_and_verify_model(args, manifest: dict):
    model, checkpoint = load_model(
        args.repo,
        args.checkpoint,
        args.protein_tokenizer,
        args.text_tokenizer,
        randomize_text_decoder_seed=1701,
    )
    fingerprint = decoder_fingerprint(model)
    if fingerprint["sha256"] != EXPECTED_FINGERPRINT or fingerprint["sha256"] != manifest["decoder_fp16_fingerprint_sha256"]:
        raise RuntimeError("local shuffled decoder does not match server token generator weights")
    return model, checkpoint, fingerprint


def write_sample_accessions(path: Path, rows: list[tuple[str, str, int]]) -> None:
    with gzip.open(path, "wt", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t")
        writer.writerow(["accession", "normalized_sequence_sha256", "nonpad_tokens"])
        writer.writerows(rows)


def run_moments(args, manifest: dict, files: list[dict], model, fingerprint: dict, protocol: dict) -> None:
    if args.max_effective_proteins != 10_000:
        raise RuntimeError("the frozen normalization sample is exactly 10,000 effective proteins")
    output_npz = args.output / "layer24_normalization.npz"
    output_json = args.output / "layer24_normalization.json"
    if output_npz.exists() or output_json.exists():
        raise RuntimeError("normalization output already exists; refusing to overwrite")
    total = np.zeros(1024, dtype=np.float64)
    total_sq = np.zeros(1024, dtype=np.float64)
    count = 0
    effective = 0
    chunks = 0
    sample_rows: list[tuple[str, str, int]] = []
    replay_stats: dict[str, int] = {}
    current_shard = None
    sequence_map = None
    pad_id = int(model.text_tokenizer.pad_token_id)
    eos_id = int(model.text_tokenizer.eos_token_id)
    started = time.time()

    for entry in files:
        _, metadata, rows = validate_chunk(args.tokens, entry, manifest)
        chosen_records, chosen_rows, chosen_counts = effective_records(metadata, rows, pad_id, eos_id)
        remaining = args.max_effective_proteins - effective
        chosen_records = chosen_records[:remaining]
        chosen_rows = chosen_rows[:remaining]
        chosen_counts = chosen_counts[:remaining]
        if chosen_records:
            shard = int(metadata["shard"])
            if shard != current_shard:
                sequence_map = load_sequence_shard(args.bundle_root, shard)
                current_shard = shard
            for begin in range(0, len(chosen_records), args.replay_batch_size):
                batch_records = chosen_records[begin:begin + args.replay_batch_size]
                batch_rows = chosen_rows[begin:begin + args.replay_batch_size]
                batch_counts = chosen_counts[begin:begin + args.replay_batch_size]
                sequences = [sequence_map[row["accession"]] for row in batch_records]
                for record, sequence in zip(batch_records, sequences):
                    if hashlib.sha256(sequence.encode("ascii")).hexdigest() != record["normalized_sequence_sha256"]:
                        raise RuntimeError(f"sequence hash mismatch: {record['accession']}")
                states, stats = replay_nonpad(model, sequences, batch_rows, batch_counts)
                values = states.numpy().astype(np.float64)
                total += values.sum(axis=0)
                total_sq += np.square(values).sum(axis=0)
                count += len(values)
                add_stats(replay_stats, stats)
                for record, nonpad_count in zip(batch_records, batch_counts):
                    sample_rows.append((record["accession"], record["normalized_sequence_sha256"], nonpad_count))
                effective += len(batch_records)
        chunks += 1
        if chunks % 50 == 0 or effective >= args.max_effective_proteins:
            print(json.dumps({
                "event": "random_self_nonpad_moments",
                "chunks": chunks,
                "effective_proteins": effective,
                "states": count,
                "elapsed_seconds": time.time() - started,
            }), flush=True)
        if effective >= args.max_effective_proteins:
            break
    if effective != 10_000 or count <= 0 or len(sample_rows) != 10_000:
        raise RuntimeError("normalization sample did not reach the frozen effective-protein count")
    center = total / count
    variance = np.maximum(total_sq / count - np.square(center), 0)
    scale = float(np.sqrt(variance.mean()))
    if not np.isfinite(center).all() or not np.isfinite(scale) or scale <= 0:
        raise RuntimeError("invalid random-self non-PAD activation moments")
    temporary = output_npz.with_suffix(".npz.tmp")
    with temporary.open("wb") as stream:
        np.savez(stream, center=center.astype(np.float32), scale=np.asarray(scale, np.float32), count=count)
    os.replace(temporary, output_npz)
    sample_path = args.output / "normalization_sample_accessions.tsv.gz"
    write_sample_accessions(sample_path, sample_rows)
    sample_digest = hashlib.sha256("\n".join(row[0] for row in sample_rows).encode("utf-8")).hexdigest()
    atomic_json(output_json, {
        "status": "complete",
        "scope": "random_self_nonpad_training_only",
        "test_accessed": False,
        "sample_rule": "first 10000 effective proteins in authoritative accession-hash shard/chunk order",
        "effective_proteins": effective,
        "states": count,
        "chunks_scanned": chunks,
        "layer": 24,
        "mask": protocol["training"]["mask"],
        "mismatch_policy": protocol["training"]["mismatch_policy"],
        "scale": scale,
        "replay": replay_stats,
        "sample_accession_sha256": sample_digest,
        "sample_file": sample_path.name,
        "sample_file_sha256": sha256(sample_path),
        "normalization_sha256": sha256(output_npz),
        "trainer_sha256": sha256(Path(__file__).resolve()),
        "protocol_sha256": sha256(args.protocol_lock),
        "token_manifest_sha256": sha256(args.tokens / "token_corpus_manifest.json"),
        "checkpoint_sha256": EXPECTED_CHECKPOINT,
        "decoder_fp16_fingerprint": fingerprint,
        "elapsed_seconds": time.time() - started,
    })
    print(json.dumps({"event": "random_self_nonpad_normalization_complete", **read_json(output_json)}), flush=True)


def normalization(args) -> tuple[np.ndarray, float, dict]:
    if args.normalization is None:
        raise RuntimeError("train mode requires --normalization")
    metadata_path = args.normalization.with_suffix(".json")
    metadata = read_json(metadata_path)
    if (
        metadata.get("status") != "complete"
        or metadata.get("scope") != "random_self_nonpad_training_only"
        or metadata.get("normalization_sha256") != sha256(args.normalization)
        or metadata.get("trainer_sha256") != sha256(Path(__file__).resolve())
        or metadata.get("protocol_sha256") != sha256(args.protocol_lock)
        or metadata.get("decoder_fp16_fingerprint", {}).get("sha256") != EXPECTED_FINGERPRINT
    ):
        raise RuntimeError("normalization provenance does not match this frozen trainer")
    with np.load(args.normalization, allow_pickle=False) as data:
        center = data["center"].astype(np.float32)
        scale = float(data["scale"])
    if center.shape != (1024,) or not np.isfinite(center).all() or not np.isfinite(scale) or scale <= 0:
        raise RuntimeError("invalid normalization payload")
    return center, scale, metadata


def run_train(args, manifest: dict, files: list[dict], model, fingerprint: dict, protocol: dict) -> None:
    center, scale, normalization_metadata = normalization(args)
    config = SAEConfig(1024, 10_240, 2e-4, 0.07, 17, 1_000)
    trainer = Trainer(config, center, scale, torch.device("cuda:0"))
    pending = torch.empty((0, 1024), dtype=torch.float16)
    shuffle_generator = torch.Generator(device="cpu").manual_seed(17 + 1_000)
    state = {
        "next_file": 0,
        "source_proteins_scanned": 0,
        "effective_proteins_available_scanned": 0,
        "effective_proteins": 0,
        "skipped_allpad_proteins": 0,
        "smoke_unprocessed_effective_proteins": 0,
        "nonpad_states": 0,
        "committed_tokens": 0,
        "replay_mismatches_all": 0,
        "replay_mismatches_nonpad": 0,
        "replay_mismatches_pad": 0,
        "mismatch_proteins_all": 0,
        "mismatch_proteins_nonpad": 0,
    }
    metrics: list[dict] = []
    provenance = {
        "trainer_sha256": sha256(Path(__file__).resolve()),
        "protocol_sha256": sha256(args.protocol_lock),
        "token_manifest_sha256": sha256(args.tokens / "token_corpus_manifest.json"),
        "sequence_manifest_sha256": manifest["sequence_manifest_sha256"],
        "checkpoint_sha256": EXPECTED_CHECKPOINT,
        "decoder_fp16_fingerprint": fingerprint,
        "normalization_sha256": sha256(args.normalization),
        "normalization_metadata_sha256": sha256(args.normalization.with_suffix(".json")),
        "mask": protocol["training"]["mask"],
        "mismatch_policy": protocol["training"]["mismatch_policy"],
        "representation": "decoder.block[23] output before final decoder normalization",
        "prefix_source": "shuffled decoder's own server-generated greedy prefixes",
        "runtime": {
            "replay_batch_size": args.replay_batch_size,
            "sae_batch_size": 2_048,
            "shuffle_buffer_tokens": 65_536,
            "checkpoint_every_chunks": args.checkpoint_every_chunks,
            "log_every_steps": args.log_every,
            "max_effective_proteins": args.max_effective_proteins,
        },
        "test_accessed": False,
    }
    latest = args.output / "latest.pt"
    if latest.exists():
        saved = torch.load(latest, map_location="cpu", weights_only=False)
        if saved.get("config") != asdict(config) or saved.get("provenance") != provenance:
            raise RuntimeError("resume checkpoint configuration or provenance mismatch")
        trainer.model.load_state_dict(saved["model"], strict=True)
        trainer.optimizer.load_state_dict(saved["optimizer"])
        trainer.step = int(saved["step"])
        pending = saved["pending_states"]
        shuffle_generator.set_state(saved["shuffle_generator_state"])
        state = dict(saved["data_state"])
        metrics = list(saved.get("metrics", []))

    def train_buffer(force: bool = False) -> None:
        nonlocal pending
        if not len(pending) or (not force and len(pending) < 65_536):
            return
        order = torch.randperm(len(pending), generator=shuffle_generator)
        pending = pending[order]
        usable = len(pending) if force else (len(pending) // 2_048) * 2_048
        for begin in range(0, usable, 2_048):
            result = trainer.update(pending[begin:min(begin + 2_048, usable)])
            if trainer.step == 1 or trainer.step % args.log_every == 0:
                row = {
                    **result,
                    "effective_proteins": state["effective_proteins"],
                    "nonpad_states_seen": state["nonpad_states"],
                }
                metrics.append(row)
                print(json.dumps({"event": "random_self_nonpad_sae", **row}), flush=True)
        pending = pending[usable:]

    def save_checkpoint(status: str, elapsed: float) -> None:
        atomic_torch(latest, {
            "status": status,
            "config": asdict(config),
            "step": trainer.step,
            "model": trainer.model.state_dict(),
            "optimizer": trainer.optimizer.state_dict(),
            "pending_states": pending,
            "shuffle_generator_state": shuffle_generator.get_state(),
            "data_state": state,
            "metrics": metrics,
            "provenance": provenance,
        })
        atomic_json(args.output / "progress.json", {
            "status": status,
            "sae_step": trainer.step,
            "data_state": state,
            "pending_states": len(pending),
            "peak_cuda_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
            "peak_cuda_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
            "elapsed_seconds": elapsed,
            "test_accessed": False,
        })

    pad_id = int(model.text_tokenizer.pad_token_id)
    eos_id = int(model.text_tokenizer.eos_token_id)
    current_shard = None
    sequence_map = None
    started = time.time()
    print(json.dumps({
        "event": "random_self_nonpad_train_initialized",
        "gpu": torch.cuda.get_device_name(0),
        "config": asdict(config),
        "normalization_states": normalization_metadata["states"],
        "fingerprint": fingerprint,
        "resume_step": trainer.step,
        "resume_file": state["next_file"],
    }), flush=True)

    for file_index in range(state["next_file"], len(files)):
        entry = files[file_index]
        _, metadata, rows = validate_chunk(args.tokens, entry, manifest)
        chosen_records, chosen_rows, chosen_counts = effective_records(metadata, rows, pad_id, eos_id)
        state["source_proteins_scanned"] += int(metadata["proteins"])
        state["effective_proteins_available_scanned"] += len(chosen_records)
        state["skipped_allpad_proteins"] += int(metadata["proteins"]) - len(chosen_records)
        if args.max_effective_proteins is not None:
            remaining = args.max_effective_proteins - state["effective_proteins"]
            if remaining <= 0:
                break
            if len(chosen_records) > remaining:
                unprocessed = len(chosen_records) - remaining
                state["smoke_unprocessed_effective_proteins"] += unprocessed
                chosen_records = chosen_records[:remaining]
                chosen_rows = chosen_rows[:remaining]
                chosen_counts = chosen_counts[:remaining]
        if chosen_records:
            shard = int(metadata["shard"])
            if shard != current_shard:
                sequence_map = load_sequence_shard(args.bundle_root, shard)
                current_shard = shard
            for begin in range(0, len(chosen_records), args.replay_batch_size):
                batch_records = chosen_records[begin:begin + args.replay_batch_size]
                batch_rows = chosen_rows[begin:begin + args.replay_batch_size]
                batch_counts = chosen_counts[begin:begin + args.replay_batch_size]
                sequences = [sequence_map[row["accession"]] for row in batch_records]
                for record, sequence in zip(batch_records, sequences):
                    if hashlib.sha256(sequence.encode("ascii")).hexdigest() != record["normalized_sequence_sha256"]:
                        raise RuntimeError(f"sequence hash mismatch: {record['accession']}")
                states, replay_stats = replay_nonpad(model, sequences, batch_rows, batch_counts)
                state["effective_proteins"] += len(batch_records)
                add_stats(state, replay_stats)
                pending = torch.cat((pending, states), dim=0)
                train_buffer(force=False)
        state["next_file"] = file_index + 1
        at_limit = args.max_effective_proteins is not None and state["effective_proteins"] >= args.max_effective_proteins
        at_end = state["next_file"] == len(files)
        if state["next_file"] % args.checkpoint_every_chunks == 0 or at_limit or at_end:
            save_checkpoint("running", time.time() - started)
        if state["next_file"] % 50 == 0 or at_limit or at_end:
            print(json.dumps({
                "event": "random_self_nonpad_chunk_progress",
                "files": state["next_file"],
                "effective_proteins": state["effective_proteins"],
                "nonpad_states": state["nonpad_states"],
                "sae_step": trainer.step,
                "elapsed_seconds": time.time() - started,
            }), flush=True)
        if at_limit:
            break

    train_buffer(force=True)
    full_run = args.max_effective_proteins is None
    if full_run:
        expected_steps = (EXPECTED_NONPAD_STATES + 2_048 - 1) // 2_048
        checks = (
            state["next_file"] == len(files),
            state["source_proteins_scanned"] == EXPECTED_PROTEINS,
            state["effective_proteins"] == EXPECTED_EFFECTIVE_PROTEINS,
            state["effective_proteins_available_scanned"] == EXPECTED_EFFECTIVE_PROTEINS,
            state["skipped_allpad_proteins"] == EXPECTED_PROTEINS - EXPECTED_EFFECTIVE_PROTEINS,
            state["smoke_unprocessed_effective_proteins"] == 0,
            state["nonpad_states"] == EXPECTED_NONPAD_STATES,
            trainer.step == expected_steps,
            len(pending) == 0,
        )
        if not all(checks):
            raise RuntimeError("full random-self non-PAD epoch failed frozen accounting")
    completed_status = "complete_full_epoch" if full_run else "complete_smoke"
    save_checkpoint(completed_status, time.time() - started)
    candidate = args.output / "candidate.pt"
    atomic_torch(candidate, {
        "status": completed_status,
        "config": asdict(config),
        "step": trainer.step,
        "model": trainer.model.state_dict(),
        "data_state": state,
        "metrics": metrics,
        "provenance": provenance,
    })
    atomic_json(args.output / "manifest.json", {
        "status": completed_status,
        "scope": "random_self_nonpad",
        "test_accessed": False,
        "config": asdict(config),
        "step": trainer.step,
        "data_state": state,
        "candidate_sha256": sha256(candidate),
        "normalization_sha256": sha256(args.normalization),
        "provenance": provenance,
        "peak_cuda_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
        "peak_cuda_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
        "elapsed_seconds": time.time() - started,
    })
    print(json.dumps({"event": "random_self_nonpad_train_complete", **read_json(args.output / "manifest.json")}), flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("moments", "train"))
    parser.add_argument("--bundle-root", type=Path, required=True)
    parser.add_argument("--tokens", type=Path, required=True)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--protein-tokenizer", type=Path, required=True)
    parser.add_argument("--text-tokenizer", type=Path, required=True)
    parser.add_argument("--protocol-lock", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--normalization", type=Path)
    parser.add_argument("--max-effective-proteins", type=int)
    parser.add_argument("--replay-batch-size", type=int, default=16)
    parser.add_argument("--checkpoint-every-chunks", type=int, default=20)
    parser.add_argument("--log-every", type=int, default=250)
    args = parser.parse_args()
    if args.mode == "moments" and args.max_effective_proteins is None:
        args.max_effective_proteins = 10_000
    if args.mode == "train" and args.normalization is None:
        parser.error("train mode requires --normalization")
    if args.max_effective_proteins is not None and args.max_effective_proteins < 1:
        parser.error("--max-effective-proteins must be positive")
    if args.replay_batch_size < 1 or args.checkpoint_every_chunks < 1 or args.log_every < 1:
        parser.error("runtime batch/checkpoint/log settings must be positive")
    return args


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required")
    torch.backends.cuda.matmul.allow_tf32 = True
    args.output.mkdir(parents=True, exist_ok=True)
    manifest, files = validate_corpus(args.tokens, args.bundle_root, args.checkpoint)
    protocol = validate_protocol(args.protocol_lock, args.tokens / "token_corpus_manifest.json")
    model, _, fingerprint = load_and_verify_model(args, manifest)
    print(json.dumps({
        "event": "random_self_nonpad_model_verified",
        "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "fingerprint": fingerprint,
        "token_manifest_sha256": sha256(args.tokens / "token_corpus_manifest.json"),
        "mode": args.mode,
    }), flush=True)
    if args.mode == "moments":
        run_moments(args, manifest, files, model, fingerprint, protocol)
    else:
        run_train(args, manifest, files, model, fingerprint, protocol)


if __name__ == "__main__":
    main()
