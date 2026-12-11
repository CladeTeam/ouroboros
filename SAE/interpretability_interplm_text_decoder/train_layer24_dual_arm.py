"""Paired full-coverage training for real and shuffled-decoder Layer-24 SAEs."""

from __future__ import annotations

import argparse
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


HELPERS = Path(__file__).resolve().parent / "server_bundle_v1" / "scripts"
sys.path.insert(0, str(HELPERS))
from local_replay_train_sae import (  # noqa: E402
    SAEConfig,
    Trainer,
    load_sequence_shard,
    saved_token_rows,
)
from server_generate_layer24 import load_model, protein_memory, sha256  # noqa: E402


@torch.inference_mode()
def replay_from_shared_memory(
    model,
    memory: torch.Tensor,
    token_rows: list[np.ndarray],
    records: list[dict],
) -> tuple[torch.Tensor, int, int]:
    """Replay one decoder arm while reusing the paired protein memory."""
    device = memory.device
    lengths = [len(ids) for ids in token_rows]
    width = max(lengths)
    pad_id = int(model.text_tokenizer.pad_token_id)
    start_id = int(model.t_t5_model.config.decoder_start_token_id)
    decoder_input = torch.full((len(token_rows), width), pad_id, device=device, dtype=torch.long)
    targets = torch.full_like(decoder_input, pad_id)
    committed = torch.zeros_like(decoder_input, dtype=torch.bool)
    content = torch.zeros_like(decoder_input, dtype=torch.bool)
    for index, (ids, record) in enumerate(zip(token_rows, records)):
        length = len(ids)
        decoder_input[index, 0] = start_id
        if length > 1:
            decoder_input[index, 1:length] = torch.from_numpy(ids[:-1]).to(device)
        targets[index, :length] = torch.from_numpy(ids).to(device)
        committed[index, :length] = True
        content_length = length - int(bool(record["ended_with_eos"]))
        content[index, :content_length] = True

    capture = {}

    def hook(_module, _args, output):
        capture["hidden"] = output[0] if isinstance(output, tuple) else output

    handle = model.t_t5_model.decoder.block[23].register_forward_hook(hook)
    output = model.t_t5_model(
        encoder_outputs=BaseModelOutput(last_hidden_state=memory),
        decoder_input_ids=decoder_input,
        use_cache=False,
        return_dict=True,
    )
    handle.remove()
    predictions = output.logits.argmax(dim=-1)
    matches = predictions.eq(targets)
    mismatch_count = int((~matches & committed).sum())
    mismatch_proteins = int(((~matches & committed).sum(dim=1) > 0).sum())
    states = capture["hidden"][content].detach().to(device="cpu", dtype=torch.float16)
    del output, predictions, decoder_input, targets, committed, content, capture
    return states, mismatch_count, mismatch_proteins


def atomic_torch(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def load_normalization(path: Path) -> tuple[np.ndarray, float]:
    with np.load(path, allow_pickle=False) as data:
        center = data["center"].astype(np.float32)
        scale = float(data["scale"])
    if center.shape != (1024,) or not np.isfinite(center).all() or not np.isfinite(scale) or scale <= 0:
        raise RuntimeError(f"invalid normalization: {path}")
    return center, scale


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bundle-root", type=Path, required=True)
    parser.add_argument("--tokens", type=Path, required=True)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--protein-tokenizer", type=Path, required=True)
    parser.add_argument("--text-tokenizer", type=Path, required=True)
    parser.add_argument("--real-normalization", type=Path, required=True)
    parser.add_argument("--random-normalization", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dictionary-size", type=int, default=10_240)
    parser.add_argument("--learning-rate", type=float, required=True)
    parser.add_argument("--l1-penalty", type=float, required=True)
    parser.add_argument("--sae-seed", type=int, default=17)
    parser.add_argument("--randomization-seed", type=int, default=1701)
    parser.add_argument("--data-shuffle-seed", type=int, default=42)
    parser.add_argument("--replay-batch-size", type=int, default=16)
    parser.add_argument("--sae-batch-size", type=int, default=2_048)
    parser.add_argument("--shuffle-buffer-tokens", type=int, default=65_536)
    parser.add_argument("--warmup-steps", type=int, default=1_000)
    parser.add_argument("--checkpoint-every-chunks", type=int, default=20)
    parser.add_argument("--log-every", type=int, default=250)
    parser.add_argument("--max-proteins", type=int)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required")
    torch.backends.cuda.matmul.allow_tf32 = True
    args.output.mkdir(parents=True, exist_ok=True)
    started = time.time()
    device = torch.device("cuda:0")

    real_model, checkpoint = load_model(
        args.repo, args.checkpoint, args.protein_tokenizer, args.text_tokenizer
    )
    random_model, random_checkpoint = load_model(
        args.repo,
        args.checkpoint,
        args.protein_tokenizer,
        args.text_tokenizer,
        randomize_text_decoder_seed=args.randomization_seed,
    )
    if checkpoint != random_checkpoint:
        raise RuntimeError("real/random checkpoint paths differ")

    # Protein memory is computed only by the real arm. Remove the duplicate
    # random-arm source network after strict checkpoint loading/randomization.
    random_model.p_t5_encoder = None
    random_model.p_t5_model = None
    random_model.fc_p2t = None
    torch.cuda.empty_cache()

    real_center, real_scale = load_normalization(args.real_normalization)
    random_center, random_scale = load_normalization(args.random_normalization)
    config = SAEConfig(
        1024,
        args.dictionary_size,
        args.learning_rate,
        args.l1_penalty,
        args.sae_seed,
        args.warmup_steps,
    )
    real_trainer = Trainer(config, real_center, real_scale, device)
    random_trainer = Trainer(config, random_center, random_scale, device)

    token_manifest = json.loads((args.tokens / "token_corpus_manifest.json").read_text())
    if token_manifest.get("status") != "complete" or token_manifest.get("proteins") != 4_393_928:
        raise RuntimeError("authoritative token corpus is not complete")
    sequence_manifest_path = args.bundle_root / "data/eligible_sequences/sequence_bundle_manifest.json"
    if sha256(sequence_manifest_path) != token_manifest.get("sequence_manifest_sha256"):
        raise RuntimeError("training protein sequences differ from the token-corpus source")
    file_entries = token_manifest["files"]
    by_chunk_path = {}
    for entry in file_entries:
        chunk_path = (args.tokens / entry["npz"]).resolve()
        metadata_path = (args.tokens / entry["metadata"]).resolve()
        if chunk_path.parent != (args.tokens / "chunks").resolve() or metadata_path != chunk_path.with_suffix(".json"):
            raise RuntimeError("token manifest contains an invalid chunk/metadata path")
        if chunk_path in by_chunk_path:
            raise RuntimeError(f"duplicate token chunk in manifest: {chunk_path}")
        by_chunk_path[chunk_path] = entry
    chunk_paths = sorted((args.tokens / "chunks").glob("*.npz"))
    if {path.resolve() for path in chunk_paths} != set(by_chunk_path):
        raise RuntimeError("token chunk set differs from authoritative manifest")

    provenance = {
        "trainer_code_sha256": sha256(Path(__file__).resolve()),
        "replay_helper_sha256": sha256(HELPERS / "local_replay_train_sae.py"),
        "model_helper_sha256": sha256(HELPERS / "server_generate_layer24.py"),
        "checkpoint_sha256": sha256(checkpoint),
        "token_manifest_sha256": sha256(args.tokens / "token_corpus_manifest.json"),
        "real_normalization_sha256": sha256(args.real_normalization),
        "random_normalization_sha256": sha256(args.random_normalization),
        "real_randomization_info": real_model.text_decoder_randomization_info,
        "random_randomization_info": random_model.text_decoder_randomization_info,
        "real_pruning_info": real_model.protein_to_text_pruning_info,
        "random_pruning_info": random_model.protein_to_text_pruning_info,
        "shared_inputs": "same proteins, saved token prefixes, content mask, row permutation and SAE seed",
        "training_runtime": {
            "replay_batch_size": args.replay_batch_size,
            "sae_batch_size": args.sae_batch_size,
            "shuffle_buffer_tokens": args.shuffle_buffer_tokens,
            "data_shuffle_seed": args.data_shuffle_seed,
            "max_proteins": args.max_proteins,
        },
        "test_accessed": False,
    }
    state = {
        "next_chunk": 0,
        "proteins": 0,
        "content_states": 0,
        "real_replay_mismatches": 0,
        "real_mismatch_proteins": 0,
        "random_replay_mismatches": 0,
        "random_mismatch_proteins": 0,
    }
    pending_real = torch.empty((0, 1024), dtype=torch.float16)
    pending_random = torch.empty((0, 1024), dtype=torch.float16)
    shuffle_generator = torch.Generator(device="cpu").manual_seed(args.data_shuffle_seed)
    latest = args.output / "paired_latest.pt"
    config_dict = asdict(config)
    resumed_metrics = []
    if latest.exists():
        saved = torch.load(latest, map_location="cpu", weights_only=False)
        if saved["config"] != config_dict or saved["provenance"] != provenance:
            raise RuntimeError("paired resume configuration/provenance mismatch")
        real_trainer.model.load_state_dict(saved["real_model"], strict=True)
        random_trainer.model.load_state_dict(saved["random_model"], strict=True)
        real_trainer.optimizer.load_state_dict(saved["real_optimizer"])
        random_trainer.optimizer.load_state_dict(saved["random_optimizer"])
        real_trainer.step = int(saved["paired_step"])
        random_trainer.step = int(saved["paired_step"])
        state = dict(saved["data_state"])
        pending_real = saved["pending_real"]
        pending_random = saved["pending_random"]
        shuffle_generator.set_state(saved["shuffle_generator_state"])
        resumed_metrics = list(saved.get("metrics", []))
        if not 0 <= state["next_chunk"] <= len(chunk_paths):
            raise RuntimeError("paired checkpoint has an invalid next-chunk cursor")
        for prior_path in chunk_paths[:state["next_chunk"]]:
            entry = by_chunk_path[prior_path.resolve()]
            if (
                sha256(prior_path) != entry["npz_sha256"]
                or sha256(prior_path.with_suffix(".json")) != entry["metadata_sha256"]
            ):
                raise RuntimeError(f"an already-trained token chunk changed before resume: {prior_path}")

    metrics = resumed_metrics

    def train_buffer(force: bool = False) -> None:
        nonlocal pending_real, pending_random
        if len(pending_real) != len(pending_random):
            raise RuntimeError("paired pending-state counts differ")
        if not len(pending_real) or (not force and len(pending_real) < args.shuffle_buffer_tokens):
            return
        order = torch.randperm(len(pending_real), generator=shuffle_generator)
        pending_real = pending_real[order]
        pending_random = pending_random[order]
        usable = len(pending_real) if force else (len(pending_real) // args.sae_batch_size) * args.sae_batch_size
        for begin in range(0, usable, args.sae_batch_size):
            end = min(begin + args.sae_batch_size, usable)
            real_result = real_trainer.update(pending_real[begin:end])
            random_result = random_trainer.update(pending_random[begin:end])
            if real_trainer.step != random_trainer.step:
                raise RuntimeError("paired SAE step counters diverged")
            if real_trainer.step % args.log_every == 0:
                row = {
                    "paired_step": real_trainer.step,
                    "proteins": state["proteins"],
                    "real": real_result,
                    "random_decoder": random_result,
                }
                metrics.append(row)
                print(json.dumps({"event": "paired_sae", **row}), flush=True)
        pending_real = pending_real[usable:]
        pending_random = pending_random[usable:]

    current_shard = None
    sequence_map = None
    print(json.dumps({
        "event": "initialized",
        "gpu": torch.cuda.get_device_name(0),
        "cuda_allocated_gib": torch.cuda.memory_allocated() / 2**30,
        "config": config_dict,
        "randomization": provenance["random_randomization_info"],
    }), flush=True)

    for chunk_index in range(state["next_chunk"], len(chunk_paths)):
        path = chunk_paths[chunk_index]
        entry = by_chunk_path[path.resolve()]
        metadata_path = path.with_suffix(".json")
        if sha256(metadata_path) != entry["metadata_sha256"]:
            raise RuntimeError(f"token metadata hash mismatch: {metadata_path}")
        metadata = json.loads(metadata_path.read_text())
        chunk_sha256 = sha256(path)
        if (
            metadata.get("status") != "complete"
            or metadata.get("npz_sha256") != chunk_sha256
            or entry["npz_sha256"] != chunk_sha256
            or int(metadata["shard"]) != int(entry["shard"])
            or int(metadata["chunk"]) != int(entry["chunk"])
            or int(metadata["proteins"]) != int(entry["proteins"])
            or int(metadata["generated_tokens"]) != int(entry["tokens"])
            or metadata.get("generation_contract_sha256") != token_manifest["generation_contract_sha256"]
        ):
            raise RuntimeError(f"invalid token chunk: {path}")
        shard = int(metadata["shard"])
        if shard != current_shard:
            sequence_map = load_sequence_shard(args.bundle_root, shard)
            current_shard = shard
        records = metadata["records"]
        token_rows = saved_token_rows(path, metadata)
        if len(records) != int(metadata["proteins"]):
            raise RuntimeError(f"token record count mismatch: {path}")
        for record, ids in zip(records, token_rows):
            content_length = len(ids) - int(bool(record["ended_with_eos"]))
            if (
                len(ids) < 1
                or len(ids) != int(record["generated_tokens_including_eos"])
                or content_length != int(record["content_tokens"])
            ):
                raise RuntimeError(f"token row metadata mismatch: {record['accession']}")
        for begin in range(0, len(records), args.replay_batch_size):
            batch_records = records[begin:begin + args.replay_batch_size]
            batch_tokens = token_rows[begin:begin + args.replay_batch_size]
            if args.max_proteins is not None:
                remaining = args.max_proteins - state["proteins"]
                batch_records = batch_records[:remaining]
                batch_tokens = batch_tokens[:remaining]
                if not batch_records:
                    break
            sequences = [sequence_map[record["accession"]] for record in batch_records]
            for record, sequence in zip(batch_records, sequences):
                if hashlib.sha256(sequence.encode("ascii")).hexdigest() != record["normalized_sequence_sha256"]:
                    raise RuntimeError(f"sequence hash mismatch: {record['accession']}")
            memory = protein_memory(real_model, sequences)
            real_states, real_mismatches, real_mismatch_proteins = replay_from_shared_memory(
                real_model, memory, batch_tokens, batch_records
            )
            random_states, random_mismatches, random_mismatch_proteins = replay_from_shared_memory(
                random_model, memory, batch_tokens, batch_records
            )
            del memory
            if real_states.shape != random_states.shape:
                raise RuntimeError("paired Layer-24 state shapes differ")
            state["proteins"] += len(batch_records)
            state["content_states"] += len(real_states)
            state["real_replay_mismatches"] += real_mismatches
            state["real_mismatch_proteins"] += real_mismatch_proteins
            state["random_replay_mismatches"] += random_mismatches
            state["random_mismatch_proteins"] += random_mismatch_proteins
            pending_real = torch.cat((pending_real, real_states), dim=0)
            pending_random = torch.cat((pending_random, random_states), dim=0)
            train_buffer(force=False)
            if args.max_proteins is not None and state["proteins"] >= args.max_proteins:
                break
        state["next_chunk"] = chunk_index + 1
        at_end = state["next_chunk"] == len(chunk_paths)
        at_limit = args.max_proteins is not None and state["proteins"] >= args.max_proteins
        if state["next_chunk"] % args.checkpoint_every_chunks == 0 or at_end or at_limit:
            atomic_torch(latest, {
                "status": "running",
                "config": config_dict,
                "paired_step": real_trainer.step,
                "real_model": real_trainer.model.state_dict(),
                "random_model": random_trainer.model.state_dict(),
                "real_optimizer": real_trainer.optimizer.state_dict(),
                "random_optimizer": random_trainer.optimizer.state_dict(),
                "data_state": state,
                "pending_real": pending_real,
                "pending_random": pending_random,
                "shuffle_generator_state": shuffle_generator.get_state(),
                "provenance": provenance,
                "metrics": metrics,
            })
            (args.output / "progress.json").write_text(json.dumps({
                "status": "running",
                "paired_step": real_trainer.step,
                "data_state": state,
                "pending_states_per_arm": len(pending_real),
                "peak_cuda_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
                "peak_cuda_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
                "elapsed_seconds": time.time() - started,
                "test_accessed": False,
            }, indent=2))
        if at_limit:
            break

    train_buffer(force=True)
    if args.max_proteins is None:
        expected_content_states = int(token_manifest["generated_tokens_including_eos"]) - int(token_manifest["eos_count"])
        expected_steps = (expected_content_states + args.sae_batch_size - 1) // args.sae_batch_size
        if (
            state["next_chunk"] != len(chunk_paths)
            or state["proteins"] != int(token_manifest["proteins"])
            or state["content_states"] != expected_content_states
            or real_trainer.step != expected_steps
            or random_trainer.step != expected_steps
            or len(pending_real) != 0
            or len(pending_random) != 0
        ):
            raise RuntimeError("paired full-coverage epoch failed protein/state/step accounting")
    atomic_torch(latest, {
        "status": "complete",
        "config": config_dict,
        "paired_step": real_trainer.step,
        "real_model": real_trainer.model.state_dict(),
        "random_model": random_trainer.model.state_dict(),
        "real_optimizer": real_trainer.optimizer.state_dict(),
        "random_optimizer": random_trainer.optimizer.state_dict(),
        "data_state": state,
        "pending_real": pending_real,
        "pending_random": pending_random,
        "shuffle_generator_state": shuffle_generator.get_state(),
        "provenance": provenance,
        "metrics": metrics,
    })
    common = {
        "status": "complete",
        "config": config_dict,
        "paired_step": real_trainer.step,
        "data_state": state,
        "provenance": provenance,
        "metrics": metrics,
        "elapsed_seconds": time.time() - started,
        "peak_cuda_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
        "peak_cuda_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
        "test_accessed": False,
    }
    real_path = args.output / "real_sae.pt"
    random_path = args.output / "random_decoder_sae.pt"
    atomic_torch(real_path, common | {
        "representation_arm": "real",
        "model": real_trainer.model.state_dict(),
    })
    atomic_torch(random_path, common | {
        "representation_arm": "random_decoder",
        "model": random_trainer.model.state_dict(),
    })
    manifest = common | {
        "real_sae_sha256": sha256(real_path),
        "random_decoder_sae_sha256": sha256(random_path),
    }
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps({
        "event": "complete",
        "paired_step": real_trainer.step,
        "data_state": state,
        "elapsed_seconds": manifest["elapsed_seconds"],
        "peak_cuda_allocated_gib": manifest["peak_cuda_allocated_gib"],
        "peak_cuda_reserved_gib": manifest["peak_cuda_reserved_gib"],
    }), flush=True)


if __name__ == "__main__":
    main()
