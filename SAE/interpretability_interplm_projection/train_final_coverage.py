"""Coverage-guaranteed, resumable full streaming training for the final SAE.

Every epoch is a deterministic shuffle of all 5,000 UniRef50 shards.  A
checkpoint is committed only after a complete shard chunk, which guarantees
that a resumed first epoch still visits every eligible protein exactly once.
Training activations remain bounded in RAM and are never written to disk.
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import random
import time
from dataclasses import asdict
from pathlib import Path
from typing import Iterator

import torch
from Bio import SeqIO

from train_screen import (
    CHECKPOINT,
    DATA,
    CandidateConfig,
    CandidateTrainer,
    FrozenProjectionEncoder,
    sha256,
)


FINAL_CONFIG = CandidateConfig(
    name="projection_w10240_lr2e-4_l10.04_seed17",
    dictionary_size=10_240,
    learning_rate=2e-4,
    l1_penalty=0.04,
    seed=17,
)
DEFAULT_OUTPUT = Path(
    "/mnt/d/dual_t5_workspace/interpretability_interplm_projection/runs/final_coverage_w10240_lr2e-4_l10.04"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--total-steps", type=int, default=500_000)
    parser.add_argument("--sequence-batch-size", type=int, default=4)
    parser.add_argument("--sae-batch-size", type=int, default=2_048)
    parser.add_argument("--buffer-residues", type=int, default=32_768)
    parser.add_argument("--checkpoint-shards", type=int, default=25)
    parser.add_argument("--milestone-every", type=int, default=50_000)
    parser.add_argument("--log-every", type=int, default=250)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--data-seed", type=int, default=42)
    parser.add_argument("--representation-shuffle-seed", type=int)
    parser.add_argument("--no-resume", action="store_true")
    return parser.parse_args()


def epoch_shards(epoch: int, seed: int) -> list[Path]:
    shards = sorted(DATA.glob("shard_*.fasta.gz"))
    if len(shards) != 5_000:
        raise RuntimeError(f"expected 5,000 training shards, found {len(shards)}")
    random.Random(seed + epoch).shuffle(shards)
    return shards


def chunk_activation_batches(
    embedder: FrozenProjectionEncoder,
    shards: list[Path],
    sequence_batch_size: int,
    sae_batch_size: int,
    buffer_residues: int,
    seed: int,
) -> Iterator[torch.Tensor]:
    """Yield every eligible residue in a finite shard chunk exactly once."""
    pending: list[torch.Tensor] = []
    pending_residues = 0
    torch_generator = torch.Generator(device="cpu").manual_seed(seed)
    record_rng = random.Random(seed)

    def drain(final: bool = False) -> Iterator[torch.Tensor]:
        nonlocal pending, pending_residues
        if not pending or (not final and pending_residues < buffer_residues):
            return
        merged = torch.cat(pending, dim=0)
        merged = merged[torch.randperm(len(merged), generator=torch_generator)]
        usable = len(merged) if final else (len(merged) // sae_batch_size) * sae_batch_size
        for offset in range(0, usable, sae_batch_size):
            yield merged[offset : min(offset + sae_batch_size, usable)]
        pending = [merged[usable:]] if usable < len(merged) else []
        pending_residues = len(pending[0]) if pending else 0

    for path in shards:
        with gzip.open(path, "rt") as stream:
            records = [str(record.seq).upper() for record in SeqIO.parse(stream, "fasta")]
        record_rng.shuffle(records)
        eligible = [sequence for sequence in records if 0 < len(sequence) < 511]
        for start in range(0, len(eligible), sequence_batch_size):
            activations = embedder.project(eligible[start : start + sequence_batch_size])
            pending.append(activations)
            pending_residues += len(activations)
            yield from drain(final=False)
    yield from drain(final=True)
    if pending_residues:
        raise RuntimeError("finite chunk did not drain all eligible residues")


def atomic_torch_save(payload: dict, destination: Path) -> None:
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, destination)


def save_state(
    output_dir: Path,
    trainer: CandidateTrainer,
    args: argparse.Namespace,
    data_state: dict,
    checkpoint_digest: str,
    started: float,
    status: str,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "status": status,
        "config": asdict(FINAL_CONFIG),
        "step": trainer.step,
        "total_steps": args.total_steps,
        "model": trainer.model.state_dict(),
        "optimizer": trainer.optimizer.state_dict(),
        "metrics": trainer.metrics,
        "data_state": data_state,
        "cpu_rng_state": torch.random.get_rng_state(),
        "cuda_rng_state": torch.cuda.get_rng_state(),
        "checkpoint_sha256": checkpoint_digest,
        "arguments": vars(args) | {"output_dir": str(args.output_dir)},
        "elapsed_this_process_seconds": time.time() - started,
        "test_accessed": False,
    }
    latest = output_dir / "latest.pt"
    atomic_torch_save(payload, latest)
    if args.milestone_every > 0:
        boundary = (trainer.step // args.milestone_every) * args.milestone_every
        existing = list(output_dir.glob(f"milestone_{boundary:07d}_at_step_*.pt"))
        if boundary > 0 and not existing:
            atomic_torch_save(
                payload, output_dir / f"milestone_{boundary:07d}_at_step_{trainer.step:07d}.pt"
            )
    if status == "complete":
        atomic_torch_save(payload, output_dir / f"step_{trainer.step:07d}.pt")

    manifest = {
        key: value
        for key, value in payload.items()
        if key not in {"model", "optimizer", "metrics", "cpu_rng_state", "cuda_rng_state"}
    }
    manifest["latest_checkpoint"] = str(latest)
    manifest["logged_metric_points"] = len(trainer.metrics)
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    (output_dir / "metrics.json").write_text(
        json.dumps(trainer.metrics, indent=2), encoding="utf-8"
    )


def restore_if_available(
    trainer: CandidateTrainer, args: argparse.Namespace
) -> tuple[bool, dict]:
    initial = {
        "epoch": 0,
        "next_shard_position": 0,
        "completed_shards_total": 0,
        "trained_residues": 0,
        "coverage_guarantee": "all 5000 shuffled shards are exhausted before epoch increment",
    }
    latest = args.output_dir / "latest.pt"
    if args.no_resume or not latest.exists():
        return False, initial
    payload = torch.load(latest, map_location="cpu", weights_only=False)
    if payload["config"] != asdict(FINAL_CONFIG):
        raise RuntimeError("checkpoint config does not match the locked final config")
    if int(payload["total_steps"]) != trainer.total_steps:
        raise RuntimeError("checkpoint total_steps differs from this run")
    previous_shuffle_seed = payload.get("arguments", {}).get(
        "representation_shuffle_seed"
    )
    if previous_shuffle_seed != args.representation_shuffle_seed:
        raise RuntimeError("checkpoint representation randomization differs from this run")
    trainer.model.load_state_dict(payload["model"], strict=True)
    trainer.optimizer.load_state_dict(payload["optimizer"])
    trainer.step = int(payload["step"])
    trainer.metrics = list(payload["metrics"])
    torch.random.set_rng_state(payload["cpu_rng_state"])
    torch.cuda.set_rng_state(payload["cuda_rng_state"])
    return True, dict(payload["data_state"])


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for final training")
    if args.total_steps <= 0 or args.checkpoint_shards <= 0:
        raise ValueError("total steps and checkpoint shard count must be positive")
    torch.backends.cuda.matmul.allow_tf32 = True
    device = torch.device("cuda:0")
    started = time.time()
    checkpoint_digest = sha256(CHECKPOINT)
    trainer = CandidateTrainer(FINAL_CONFIG, device, args.total_steps)
    resumed, data_state = restore_if_available(trainer, args)
    embedder = FrozenProjectionEncoder(
        device, representation_shuffle_seed=args.representation_shuffle_seed
    )
    print(
        json.dumps(
            {
                "event": "start",
                "resumed": resumed,
                "step": trainer.step,
                "total_steps": args.total_steps,
                "data_state": data_state,
                "config": asdict(FINAL_CONFIG),
                "representation_randomization": embedder.randomization_info,
                "device": torch.cuda.get_device_name(0),
                "test_accessed": False,
            }
        ),
        flush=True,
    )
    while trainer.step < args.total_steps:
        order = epoch_shards(int(data_state["epoch"]), args.data_seed)
        begin = int(data_state["next_shard_position"])
        end = min(len(order), begin + args.checkpoint_shards)
        chunk = order[begin:end]
        chunk_seed = args.data_seed + int(data_state["epoch"]) * 10_000 + begin
        completed_chunk = True
        for x_cpu in chunk_activation_batches(
            embedder,
            chunk,
            args.sequence_batch_size,
            args.sae_batch_size,
            args.buffer_residues,
            chunk_seed,
        ):
            if trainer.step >= args.total_steps:
                completed_chunk = False
                break
            x = x_cpu.to(device=device, dtype=torch.float32, non_blocking=True)
            metrics = trainer.update(x)
            data_state["trained_residues"] += len(x_cpu)
            if trainer.step % args.log_every == 0 or trainer.step == args.total_steps:
                trainer.metrics.append(metrics)
                print(
                    f"step {trainer.step}/{args.total_steps} "
                    f"loss={metrics['loss']:.5f} reconstruction={metrics['reconstruction']:.5f} "
                    f"l0={metrics['l0']:.2f} fve={metrics['fve']:.5f}",
                    flush=True,
                )

        if completed_chunk:
            data_state["next_shard_position"] = end
            data_state["completed_shards_total"] += len(chunk)
            if end == len(order):
                data_state["epoch"] += 1
                data_state["next_shard_position"] = 0
        data_state["final_partial_chunk"] = not completed_chunk
        status = "complete" if trainer.step == args.total_steps else "running"
        save_state(
            args.output_dir,
            trainer,
            args,
            data_state,
            checkpoint_digest,
            started,
            status,
        )
        print(
            json.dumps(
                {
                    "event": "checkpoint",
                    "step": trainer.step,
                    "completed_chunk": completed_chunk,
                    "data_state": data_state,
                    "test_accessed": False,
                }
            ),
            flush=True,
        )

    atomic_torch_save(
        {
            "config": asdict(FINAL_CONFIG),
            "step": trainer.step,
            "model": trainer.model.state_dict(),
            "metrics": trainer.metrics,
            "data_state": data_state,
            "representation_randomization": embedder.randomization_info,
            "test_accessed": False,
        },
        args.output_dir / "candidate.pt",
    )


if __name__ == "__main__":
    main()
