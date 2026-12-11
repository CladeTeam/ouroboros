"""Replay saved free-generation tokens and stream Layer-24 states into an SAE.

Modes:
  moments: freeze a center and scalar RMS scale on a bounded replay sample.
  train:   replay token chunks, shuffle states in bounded RAM, and train one SAE.

The default mismatch policy keeps all replay states.  `drop_position` masks only
positions whose replay argmax differs from the saved free-generation token.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import os
import random
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from transformers.modeling_outputs import BaseModelOutput

from server_generate_layer24 import atomic_json, fasta_records, load_model, protein_memory, sha256


@dataclass(frozen=True)
class SAEConfig:
    activation_dim: int
    dictionary_size: int
    learning_rate: float
    l1_penalty: float
    seed: int
    warmup_steps: int


class InterPLMReLUSAE(nn.Module):
    def __init__(self, config: SAEConfig):
        super().__init__()
        state = torch.random.get_rng_state()
        torch.manual_seed(config.seed)
        self.bias = nn.Parameter(torch.zeros(config.activation_dim))
        self.encoder = nn.Linear(config.activation_dim, config.dictionary_size)
        nn.init.zeros_(self.encoder.bias)
        self.decoder = nn.Linear(config.dictionary_size, config.activation_dim, bias=False)
        with torch.no_grad():
            self.decoder.weight.copy_(torch.randn_like(self.decoder.weight))
            self.decoder.weight.div_(self.decoder.weight.norm(dim=0, keepdim=True).clamp_min(1e-12))
        torch.random.set_rng_state(state)

    def forward(self, x: torch.Tensor):
        features = torch.relu(self.encoder(x - self.bias))
        reconstruction = self.decoder(features) + self.bias
        return reconstruction, features

    @torch.no_grad()
    def constrain_decoder(self):
        self.decoder.weight.div_(self.decoder.weight.norm(dim=0, keepdim=True).clamp_min(1e-12))


class Trainer:
    def __init__(self, config: SAEConfig, center: np.ndarray, scale: float, device: torch.device):
        self.config = config
        self.model = InterPLMReLUSAE(config).to(device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=config.learning_rate)
        self.center = torch.from_numpy(center).to(device=device, dtype=torch.float32)
        self.scale = torch.tensor(scale, device=device, dtype=torch.float32)
        self.device = device
        self.step = 0

    def update(self, raw_cpu: torch.Tensor) -> dict:
        raw = raw_cpu.to(device=self.device, dtype=torch.float32, non_blocking=True)
        x = (raw - self.center) / self.scale
        warmup = min((self.step + 1) / max(self.config.warmup_steps, 1), 1.0)
        for group in self.optimizer.param_groups:
            group["lr"] = self.config.learning_rate * warmup
        l1_scale = self.config.l1_penalty * warmup
        self.optimizer.zero_grad(set_to_none=True)
        reconstruction, features = self.model(x)
        reconstruction_loss = torch.linalg.vector_norm(x - reconstruction, dim=-1).mean()
        sparsity_loss = features.abs().sum(dim=-1).mean()
        loss = reconstruction_loss + l1_scale * sparsity_loss
        loss.backward()
        with torch.no_grad():
            weight = self.model.decoder.weight
            directions = weight / weight.norm(dim=0, keepdim=True).clamp_min(1e-12)
            weight.grad.sub_((weight.grad * directions).sum(dim=0, keepdim=True) * directions)
        self.optimizer.step()
        self.model.constrain_decoder()
        self.step += 1
        with torch.no_grad():
            residual_ss = (x - reconstruction).square().sum()
            centered_ss = (x - x.mean(dim=0, keepdim=True)).square().sum().clamp_min(1e-12)
            return {
                "step": self.step,
                "loss": float(loss),
                "reconstruction": float(reconstruction_loss),
                "l1": float(sparsity_loss),
                "l0": float((features > 0).sum(dim=-1).float().mean()),
                "fve": float(1 - residual_ss / centered_ss),
                "learning_rate": self.optimizer.param_groups[0]["lr"],
                "l1_scale": l1_scale,
            }


def load_sequence_shard(bundle_root: Path, shard_id: int) -> dict[str, str]:
    path = bundle_root / "data" / "eligible_sequences" / "sequences" / f"eligible_{shard_id:03d}.fasta.gz"
    return dict(fasta_records(path))


def chunk_shard_id(path: Path) -> int:
    return int(path.stem.split("_")[1])


def saved_token_rows(npz_path: Path, metadata: dict):
    data = np.load(npz_path, allow_pickle=False)
    ids = data["token_ids"]
    offsets = data["token_offsets"]
    if len(offsets) != len(metadata["records"]) + 1 or int(offsets[-1]) != len(ids):
        raise RuntimeError(f"ragged token corruption: {npz_path}")
    return [ids[offsets[i]:offsets[i + 1]].astype(np.int64) for i in range(len(offsets) - 1)]


@torch.inference_mode()
def replay_batch(model, sequences: list[str], token_rows: list[np.ndarray], records: list[dict], mismatch_policy: str):
    memory = protein_memory(model, sequences)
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
    training_mask = content & matches if mismatch_policy == "drop_position" else content
    states = capture["hidden"][training_mask].detach().to(device="cpu", dtype=torch.float16)
    del output, memory, predictions, decoder_input, targets, committed, content, capture
    return states, mismatch_count, mismatch_proteins


def atomic_torch(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def freeze_moments(output: Path, total: np.ndarray, total_sq: np.ndarray, count: int, provenance: dict):
    center = total / count
    variance = np.maximum(total_sq / count - np.square(center), 0)
    scale = float(np.sqrt(variance.mean()))
    temporary = output.with_suffix(output.suffix + ".tmp")
    with temporary.open("wb") as stream:
        np.savez(stream, center=center.astype(np.float32), scale=np.asarray(scale, np.float32), count=count)
    os.replace(temporary, output)
    atomic_json(output.with_suffix(".json"), provenance | {
        "status": "complete", "states": count, "scale": scale,
        "normalization_sha256": sha256(output), "test_accessed": False,
    })


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("moments", "train"), required=True)
    parser.add_argument("--bundle-root", type=Path, required=True)
    parser.add_argument("--tokens", type=Path, required=True)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--protein-tokenizer", type=Path, required=True)
    parser.add_argument("--text-tokenizer", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--normalization", type=Path)
    parser.add_argument("--representation-arm", choices=("real", "random_decoder"), default="real")
    parser.add_argument("--randomization-seed", type=int, default=1701)
    parser.add_argument("--mismatch-policy", choices=("keep", "drop_position"), default="keep")
    parser.add_argument("--replay-batch-size", type=int, default=48)
    parser.add_argument("--max-proteins", type=int)
    parser.add_argument("--dictionary-size", type=int, default=10_240)
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--l1-penalty", type=float)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--warmup-steps", type=int, default=1_000)
    parser.add_argument("--sae-batch-size", type=int, default=2_048)
    parser.add_argument("--shuffle-buffer-tokens", type=int, default=65_536)
    parser.add_argument("--log-every", type=int, default=250)
    parser.add_argument("--checkpoint-every-chunks", type=int, default=20)
    args = parser.parse_args()
    if args.mode == "train" and (args.normalization is None or args.learning_rate is None or args.l1_penalty is None):
        raise ValueError("train mode requires --normalization, --learning-rate and --l1-penalty")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required")
    args.output.mkdir(parents=True, exist_ok=True)

    chunk_paths = sorted((args.tokens / "chunks").glob("*.npz"))
    if not chunk_paths:
        raise RuntimeError("no server token chunks found")
    randomization_seed = args.randomization_seed if args.representation_arm == "random_decoder" else None
    model, checkpoint = load_model(
        args.repo,
        args.checkpoint,
        args.protein_tokenizer,
        args.text_tokenizer,
        randomize_text_decoder_seed=randomization_seed,
    )
    randomization_info = model.text_decoder_randomization_info
    pruning_info = model.protein_to_text_pruning_info
    device = torch.device("cuda:0")
    config = SAEConfig(1024, args.dictionary_size, args.learning_rate or 0.0, args.l1_penalty or 0.0, args.seed, args.warmup_steps)
    trainer = None
    normalization_hash = None
    if args.mode == "train":
        norm = np.load(args.normalization, allow_pickle=False)
        center = norm["center"].astype(np.float32)
        scale = float(norm["scale"])
        if center.shape != (1024,) or not np.isfinite(center).all() or not np.isfinite(scale) or scale <= 0:
            raise RuntimeError("invalid normalization")
        trainer = Trainer(config, center, scale, device)
        normalization_hash = sha256(args.normalization)

    state = {
        "next_chunk": 0, "proteins": 0, "content_states": 0,
        "replay_mismatches": 0, "mismatch_proteins": 0,
    }
    pending = torch.empty((0, 1024), dtype=torch.float16)
    shuffle_generator = torch.Generator(device="cpu").manual_seed(args.seed + 1000)
    latest = args.output / "latest.pt"
    if args.mode == "train" and latest.exists():
        saved = torch.load(latest, map_location="cpu", weights_only=False)
        if saved["config"] != asdict(config) or saved["normalization_sha256"] != normalization_hash:
            raise RuntimeError("resume checkpoint configuration mismatch")
        if saved.get("representation_arm") != args.representation_arm:
            raise RuntimeError("resume checkpoint representation arm mismatch")
        if saved.get("randomization_info") != randomization_info:
            raise RuntimeError("resume checkpoint text-decoder randomization mismatch")
        trainer.model.load_state_dict(saved["model"], strict=True)
        trainer.optimizer.load_state_dict(saved["optimizer"])
        trainer.step = int(saved["step"])
        state = dict(saved["data_state"])
        pending = saved["pending_states"]
        shuffle_generator.set_state(saved["shuffle_generator_state"])

    moments_sum = np.zeros(1024, dtype=np.float64)
    moments_sq = np.zeros(1024, dtype=np.float64)
    metrics = []
    current_shard = None
    sequence_map = None
    started = time.time()

    def train_buffer(force: bool = False):
        nonlocal pending
        if trainer is None or len(pending) == 0:
            return
        if not force and len(pending) < args.shuffle_buffer_tokens:
            return
        pending = pending[torch.randperm(len(pending), generator=shuffle_generator)]
        usable = len(pending) if force else (len(pending) // args.sae_batch_size) * args.sae_batch_size
        for begin in range(0, usable, args.sae_batch_size):
            result = trainer.update(pending[begin:min(begin + args.sae_batch_size, usable)])
            if trainer.step % args.log_every == 0:
                metrics.append(result)
                print(json.dumps({"event": "sae", **result}), flush=True)
        pending = pending[usable:]

    for chunk_index in range(state["next_chunk"], len(chunk_paths)):
        path = chunk_paths[chunk_index]
        metadata_path = path.with_suffix(".json")
        metadata = json.loads(metadata_path.read_text())
        if metadata.get("status") != "complete" or metadata.get("npz_sha256") != sha256(path):
            raise RuntimeError(f"invalid token chunk: {path}")
        shard_id = int(metadata["shard"])
        if current_shard != shard_id:
            sequence_map = load_sequence_shard(args.bundle_root, shard_id)
            current_shard = shard_id
        records = metadata["records"]
        tokens = saved_token_rows(path, metadata)
        for begin in range(0, len(records), args.replay_batch_size):
            batch_records = records[begin:begin + args.replay_batch_size]
            token_batch = tokens[begin:begin + args.replay_batch_size]
            if args.max_proteins is not None:
                remaining = args.max_proteins - state["proteins"]
                batch_records = batch_records[:remaining]
                token_batch = token_batch[:remaining]
                if not batch_records:
                    break
            sequences = []
            for record in batch_records:
                sequence = sequence_map[record["accession"]]
                if hashlib.sha256(sequence.encode("ascii")).hexdigest() != record["normalized_sequence_sha256"]:
                    raise RuntimeError(f"sequence hash mismatch: {record['accession']}")
                sequences.append(sequence)
            states, mismatches, mismatch_proteins = replay_batch(
                model, sequences, token_batch, batch_records, args.mismatch_policy
            )
            state["proteins"] += len(batch_records)
            state["content_states"] += len(states)
            state["replay_mismatches"] += mismatches
            state["mismatch_proteins"] += mismatch_proteins
            if args.mode == "moments":
                x = states.numpy().astype(np.float64)
                moments_sum += x.sum(axis=0)
                moments_sq += np.square(x).sum(axis=0)
            else:
                pending = torch.cat((pending, states), dim=0)
                train_buffer(force=False)
            if args.max_proteins is not None and state["proteins"] >= args.max_proteins:
                break
        state["next_chunk"] = chunk_index + 1
        if args.mode == "train" and (
            state["next_chunk"] % args.checkpoint_every_chunks == 0
            or state["next_chunk"] == len(chunk_paths)
            or (args.max_proteins is not None and state["proteins"] >= args.max_proteins)
        ):
            atomic_torch(latest, {
                "status": "running", "config": asdict(config), "step": trainer.step,
                "model": trainer.model.state_dict(), "optimizer": trainer.optimizer.state_dict(),
                "normalization_sha256": normalization_hash, "data_state": state,
                "pending_states": pending, "shuffle_generator_state": shuffle_generator.get_state(),
                "checkpoint_sha256": sha256(checkpoint), "mismatch_policy": args.mismatch_policy,
                "representation_arm": args.representation_arm,
                "randomization_info": randomization_info,
                "pruning_info": pruning_info,
                "test_accessed": False,
            })
            atomic_json(args.output / "progress.json", {
                "status": "running", "data_state": state, "sae_step": trainer.step,
                "pending_states": len(pending), "elapsed_seconds": time.time() - started,
            })
        if args.max_proteins is not None and state["proteins"] >= args.max_proteins:
            break

    provenance = {
        "checkpoint_sha256": sha256(checkpoint), "token_root": str(args.tokens),
        "mismatch_policy": args.mismatch_policy, "proteins": state["proteins"],
        "representation_arm": args.representation_arm,
        "randomization_info": randomization_info,
        "pruning_info": pruning_info,
        "replay_mismatches": state["replay_mismatches"],
        "mismatch_proteins": state["mismatch_proteins"],
    }
    if args.mode == "moments":
        freeze_moments(args.output / "layer24_normalization.npz", moments_sum, moments_sq, state["content_states"], provenance)
    else:
        train_buffer(force=True)
        final = {
            "status": "complete", "config": asdict(config), "step": trainer.step,
            "model": trainer.model.state_dict(), "normalization_sha256": normalization_hash,
            "data_state": state, "mismatch_policy": args.mismatch_policy,
            "representation_arm": args.representation_arm,
            "randomization_info": randomization_info,
            "pruning_info": pruning_info,
            "checkpoint_sha256": sha256(checkpoint), "metrics": metrics, "test_accessed": False,
        }
        atomic_torch(args.output / "candidate.pt", final)
        atomic_json(args.output / "manifest.json", {
            "status": "complete", "config": asdict(config), "step": trainer.step,
            "data_state": state, "mismatch_policy": args.mismatch_policy,
            "representation_arm": args.representation_arm,
            "randomization_info": randomization_info,
            "pruning_info": pruning_info,
            "normalization_sha256": normalization_hash,
            "candidate_sha256": sha256(args.output / "candidate.pt"),
            "elapsed_seconds": time.time() - started, "test_accessed": False,
        })


if __name__ == "__main__":
    main()
