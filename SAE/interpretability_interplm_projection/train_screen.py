"""Streaming InterPLM-style SAE candidate screening on dual-T5 fc_p2t states.

The frozen protein encoder produces activations online.  Only a bounded CPU
shuffle buffer is retained; training activations are never written to disk.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterator

import torch
import torch.nn as nn
from Bio import SeqIO
from transformers import T5Config, T5EncoderModel, T5Tokenizer


WORK = Path("/mnt/d/dual_t5_workspace")
DATA = WORK / "interplm_data" / "uniref50_5m"
CHECKPOINT = WORK / "model_weights/dual_t5_large_newds_v5/best_recovery/dual_model.pt"
MODEL_CONFIG = WORK / "dual_training_t5/t5config_large.json"
TOKENIZER = WORK / "hf_weights/prot_t5_xl_uniref50"
DEFAULT_OUTPUT = WORK / "interpretability_interplm_projection/runs/screen"
CANONICAL = frozenset("ACDEFGHIKLMNPQRSTVWY")
RARE_TO_X = str.maketrans({aa: "X" for aa in "UZOB"})


@dataclass(frozen=True)
class CandidateConfig:
    name: str
    dictionary_size: int
    learning_rate: float
    l1_penalty: float
    seed: int


def candidate_grid() -> list[CandidateConfig]:
    """Locked 18 main candidates plus two 16,384-width controls."""
    learning_rates = (5e-5, 1e-4, 2e-4)
    l1_penalties = (0.02, 0.04, 0.07, 0.10, 0.14, 0.20)
    configs: list[CandidateConfig] = []
    index = 0
    for lr in learning_rates:
        for l1 in l1_penalties:
            configs.append(
                CandidateConfig(
                    name=f"main_{index:02d}_w10240_lr{lr:.0e}_l1{l1:.2f}",
                    dictionary_size=10_240,
                    learning_rate=lr,
                    l1_penalty=l1,
                    # Use the same initialization seed so hyperparameter
                    # comparisons are not confounded by random dictionaries.
                    seed=17,
                )
            )
            index += 1
    configs.extend(
        [
            CandidateConfig("width_18_w16384_lr1e-4_l10.07", 16_384, 1e-4, 0.07, 17),
            CandidateConfig("width_19_w16384_lr1e-4_l10.14", 16_384, 1e-4, 0.14, 17),
        ]
    )
    assert len(configs) == 20
    return configs


def sha256(path: Path, block_size: int = 8 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(block_size):
            digest.update(block)
    return digest.hexdigest()


class FrozenProjectionEncoder(nn.Module):
    """The exact protein encoder and fc_p2t weights from the frozen checkpoint."""

    def __init__(
        self, device: torch.device, representation_shuffle_seed: int | None = None
    ):
        super().__init__()
        config = T5Config.from_json_file(str(MODEL_CONFIG))
        config.vocab_size = 128
        config.use_cache = False
        self.encoder = T5EncoderModel(config)
        self.projection = nn.Linear(1024, 1024, bias=False)

        state = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
        prefix = "module.p_t5_model."
        encoder_state = {
            key[len(prefix) :]: value
            for key, value in state.items()
            if key.startswith(prefix)
            and (key[len(prefix) :] == "shared.weight" or key[len(prefix) :].startswith("encoder."))
        }
        missing, unexpected = self.encoder.load_state_dict(encoder_state, strict=False)
        if missing or unexpected:
            raise RuntimeError(f"protein encoder state mismatch: missing={missing}, unexpected={unexpected}")
        self.projection.weight.data.copy_(state["module.fc_p2t.weight"])
        del state, encoder_state

        self.randomization_info = {
            "randomized": representation_shuffle_seed is not None,
            "method": None,
            "seed": representation_shuffle_seed,
            "tensors": 0,
            "elements": 0,
        }
        if representation_shuffle_seed is not None:
            # InterPLM random-model baseline: permute values independently
            # within every parameter tensor, preserving each tensor's exact
            # marginal value distribution while destroying learned structure.
            generator = torch.Generator(device="cpu").manual_seed(
                representation_shuffle_seed
            )
            with torch.no_grad():
                named_parameters = [
                    (f"protein_encoder.{name}", parameter)
                    for name, parameter in self.encoder.named_parameters()
                ] + [
                    (f"fc_p2t.{name}", parameter)
                    for name, parameter in self.projection.named_parameters()
                ]
                for _, parameter in named_parameters:
                    flat = parameter.view(-1)
                    if flat.numel() > 1:
                        permutation = torch.randperm(flat.numel(), generator=generator)
                        flat.copy_(flat[permutation])
                    self.randomization_info["tensors"] += 1
                    self.randomization_info["elements"] += flat.numel()
            self.randomization_info["method"] = (
                "independent within-tensor permutation of protein encoder and fc_p2t parameters"
            )

        self.tokenizer = T5Tokenizer.from_pretrained(str(TOKENIZER), do_lower_case=False)
        self.encoder.to(device=device, dtype=torch.float16).eval()
        self.projection.to(device=device, dtype=torch.float16).eval()
        for parameter in self.parameters():
            parameter.requires_grad_(False)
        self.device = device

    @torch.inference_mode()
    def project(self, sequences: list[str]) -> torch.Tensor:
        normalized = [sequence.translate(RARE_TO_X) for sequence in sequences]
        spaced = [" ".join(sequence) for sequence in normalized]
        tokens = self.tokenizer(
            spaced,
            padding=True,
            truncation=False,
            return_tensors="pt",
        )
        lengths = torch.tensor([len(sequence) for sequence in normalized], dtype=torch.long)
        observed = tokens.attention_mask.sum(dim=1).cpu() - 1
        if not torch.equal(lengths, observed):
            raise RuntimeError(f"token/residue mismatch: expected={lengths.tolist()} observed={observed.tolist()}")
        if int(lengths.max()) >= 511:
            raise RuntimeError("stream admitted a protein with length >= 511")

        input_ids = tokens.input_ids.to(self.device)
        attention_mask = tokens.attention_mask.to(self.device)
        hidden = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        projected = self.projection(hidden)
        actual = [projected[i, : int(length)] for i, length in enumerate(lengths)]
        return torch.cat(actual, dim=0).to(device="cpu", dtype=torch.float16)


class InterPLMReLUSAE(nn.Module):
    """Official InterPLM ReLU+L1 architecture with unit decoder columns."""

    def __init__(self, activation_dim: int, dictionary_size: int, seed: int):
        super().__init__()
        generator_state = torch.random.get_rng_state()
        torch.manual_seed(seed)
        self.bias = nn.Parameter(torch.zeros(activation_dim))
        self.encoder = nn.Linear(activation_dim, dictionary_size, bias=True)
        nn.init.zeros_(self.encoder.bias)
        self.decoder = nn.Linear(dictionary_size, activation_dim, bias=False)
        with torch.no_grad():
            self.decoder.weight.copy_(torch.randn_like(self.decoder.weight))
            self.decoder.weight.div_(self.decoder.weight.norm(dim=0, keepdim=True).clamp_min(1e-12))
        torch.random.set_rng_state(generator_state)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        features = torch.relu(self.encoder(x - self.bias))
        reconstruction = self.decoder(features) + self.bias
        return reconstruction, features

    @torch.no_grad()
    def constrain_decoder(self) -> None:
        self.decoder.weight.div_(self.decoder.weight.norm(dim=0, keepdim=True).clamp_min(1e-12))


class CandidateTrainer:
    def __init__(self, config: CandidateConfig, device: torch.device, total_steps: int):
        self.config = config
        self.model = InterPLMReLUSAE(1024, config.dictionary_size, config.seed).to(device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=config.learning_rate)
        self.total_steps = total_steps
        self.warmup_steps = max(1, int(total_steps * 0.05))
        self.step = 0
        self.metrics: list[dict[str, float]] = []

    def update(self, x: torch.Tensor) -> dict[str, float]:
        warmup = min((self.step + 1) / self.warmup_steps, 1.0)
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
            grad = weight.grad
            directions = weight / weight.norm(dim=0, keepdim=True).clamp_min(1e-12)
            grad.sub_((grad * directions).sum(dim=0, keepdim=True) * directions)
        self.optimizer.step()
        self.model.constrain_decoder()

        with torch.no_grad():
            residual_ss = (x - reconstruction).float().square().sum()
            centered_ss = (x.float() - x.float().mean(dim=0, keepdim=True)).square().sum().clamp_min(1e-12)
            metrics = {
                "step": float(self.step + 1),
                "loss": float(loss.detach()),
                "reconstruction": float(reconstruction_loss.detach()),
                "l1": float(sparsity_loss.detach()),
                "l0": float((features > 0).sum(dim=-1).float().mean()),
                "fve": float(1.0 - residual_ss / centered_ss),
                "lr": float(self.optimizer.param_groups[0]["lr"]),
                "l1_scale": float(l1_scale),
            }
        self.step += 1
        return metrics


def iter_fasta_sequences(seed: int, max_shards: int | None = None) -> Iterator[list[str]]:
    shards = sorted(DATA.glob("shard_*.fasta.gz"))
    if max_shards is not None:
        shards = shards[:max_shards]
    epoch = 0
    while True:
        rng = random.Random(seed + epoch)
        rng.shuffle(shards)
        for path in shards:
            with gzip.open(path, "rt") as stream:
                records = [str(record.seq).upper() for record in SeqIO.parse(stream, "fasta")]
            rng.shuffle(records)
            yield records
        epoch += 1


def activation_batches(
    embedder: FrozenProjectionEncoder,
    sequence_batch_size: int,
    sae_batch_size: int,
    buffer_residues: int,
    seed: int,
    max_shards: int | None,
) -> Iterator[torch.Tensor]:
    pending: list[torch.Tensor] = []
    pending_residues = 0
    generator = torch.Generator(device="cpu").manual_seed(seed)
    for records in iter_fasta_sequences(seed, max_shards):
        eligible = [sequence for sequence in records if 0 < len(sequence) < 511]
        for start in range(0, len(eligible), sequence_batch_size):
            activations = embedder.project(eligible[start : start + sequence_batch_size])
            pending.append(activations)
            pending_residues += len(activations)
            if pending_residues < buffer_residues:
                continue
            merged = torch.cat(pending, dim=0)
            order = torch.randperm(len(merged), generator=generator)
            merged = merged[order]
            usable = (len(merged) // sae_batch_size) * sae_batch_size
            for offset in range(0, usable, sae_batch_size):
                yield merged[offset : offset + sae_batch_size]
            pending = [merged[usable:]] if usable < len(merged) else []
            pending_residues = len(pending[0]) if pending else 0


def save_run(
    output_dir: Path,
    trainers: list[CandidateTrainer],
    run_manifest: dict,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for trainer in trainers:
        candidate_dir = output_dir / trainer.config.name
        candidate_dir.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "config": asdict(trainer.config),
                "step": trainer.step,
                "model": trainer.model.state_dict(),
                "metrics": trainer.metrics,
            },
            candidate_dir / "candidate.pt",
        )
        (candidate_dir / "metrics.json").write_text(
            json.dumps(trainer.metrics, indent=2), encoding="utf-8"
        )
    (output_dir / "run_manifest.json").write_text(
        json.dumps(run_manifest, indent=2), encoding="utf-8"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=1_000)
    parser.add_argument("--sequence-batch-size", type=int, default=2)
    parser.add_argument("--sae-batch-size", type=int, default=2_048)
    parser.add_argument("--buffer-residues", type=int, default=32_768)
    parser.add_argument("--candidate-limit", type=int, default=20)
    parser.add_argument(
        "--candidate-indices",
        type=int,
        nargs="+",
        help="Explicit indices from the locked 20-candidate grid; overrides --candidate-limit.",
    )
    parser.add_argument("--max-shards", type=int)
    parser.add_argument("--log-every", type=int, default=25)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for the real screening run")
    torch.backends.cuda.matmul.allow_tf32 = True
    device = torch.device("cuda:0")
    started = time.time()
    grid = candidate_grid()
    if args.candidate_indices:
        if len(set(args.candidate_indices)) != len(args.candidate_indices):
            raise ValueError("--candidate-indices must not contain duplicates")
        if any(index < 0 or index >= len(grid) for index in args.candidate_indices):
            raise ValueError("--candidate-indices must be between 0 and 19")
        configs = [grid[index] for index in args.candidate_indices]
    else:
        configs = grid[: args.candidate_limit]
    embedder = FrozenProjectionEncoder(device)
    trainers = [CandidateTrainer(config, device, args.steps) for config in configs]
    stream = activation_batches(
        embedder,
        args.sequence_batch_size,
        args.sae_batch_size,
        args.buffer_residues,
        args.seed,
        args.max_shards,
    )

    for global_step in range(args.steps):
        x = next(stream).to(device=device, dtype=torch.float32, non_blocking=True)
        for trainer in trainers:
            metrics = trainer.update(x)
            if global_step % args.log_every == 0 or global_step + 1 == args.steps:
                trainer.metrics.append(metrics)
        if global_step % args.log_every == 0 or global_step + 1 == args.steps:
            summary = " | ".join(
                f"{trainer.config.name}: loss={trainer.metrics[-1]['loss']:.4f} "
                f"l0={trainer.metrics[-1]['l0']:.1f} fve={trainer.metrics[-1]['fve']:.4f}"
                for trainer in trainers
            )
            print(f"step {global_step + 1}/{args.steps} | {summary}", flush=True)

    manifest = {
        "status": "training_complete_concept_selection_pending",
        "created_unix": time.time(),
        "elapsed_seconds": time.time() - started,
        "device": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "checkpoint": str(CHECKPOINT),
        "checkpoint_sha256": sha256(CHECKPOINT),
        "activation": "fc_p2t(protein_encoder.last_hidden_state), actual residues only",
        "length_rule": "0 < length < 511",
        "rare_amino_acids": "U/Z/O/B mapped one-to-one to X",
        "test_accessed": False,
        "arguments": vars(args) | {"output_dir": str(args.output_dir)},
        "candidates": [asdict(config) for config in configs],
    }
    save_run(args.output_dir, trainers, manifest)
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
