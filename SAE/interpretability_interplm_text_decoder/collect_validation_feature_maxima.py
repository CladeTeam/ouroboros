"""Stream validation replay and collect per-protein decoder-SAE feature maxima.

Both the real decoder and the fully shuffled text-decoder control consume the
same saved real-model token prefixes and the same protein memory.  Only
validation data are accepted; test is rejected explicitly.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F


ROOT = Path(__file__).resolve().parent
HELPERS = ROOT / "server_bundle_v1" / "scripts"
sys.path.insert(0, str(HELPERS))
from local_replay_train_sae import load_sequence_shard, saved_token_rows  # noqa: E402
from server_generate_layer24 import atomic_json, atomic_npz, load_model, protein_memory, sha256  # noqa: E402
from train_layer24_dual_arm import replay_from_shared_memory  # noqa: E402


class FeatureEncoder(torch.nn.Module):
    """Inference-only SAE encoder; decoder weights are intentionally omitted."""

    def __init__(self, state: dict[str, torch.Tensor], center: np.ndarray, scale: float):
        super().__init__()
        self.register_buffer("sae_bias", state["bias"].detach().to(dtype=torch.float32))
        self.register_buffer("weight", state["encoder.weight"].detach().to(dtype=torch.float32))
        self.register_buffer("encoder_bias", state["encoder.bias"].detach().to(dtype=torch.float32))
        self.register_buffer("center", torch.from_numpy(center.astype(np.float32, copy=False)))
        self.register_buffer("scale", torch.tensor(float(scale), dtype=torch.float32))

    @property
    def width(self) -> int:
        return int(self.weight.shape[0])

    def forward(self, raw: torch.Tensor) -> torch.Tensor:
        x = (raw - self.center) / self.scale
        return torch.relu(F.linear(x - self.sae_bias, self.weight, self.encoder_bias))


def load_normalization(path: Path) -> tuple[np.ndarray, float]:
    with np.load(path, allow_pickle=False) as data:
        center = data["center"].astype(np.float32)
        scale = float(data["scale"])
    if center.shape != (1024,) or not np.isfinite(center).all() or not np.isfinite(scale) or scale <= 0:
        raise RuntimeError(f"invalid normalization: {path}")
    return center, scale


def load_encoders(
    run: Path,
    candidate_names: list[str],
    arm: str,
    normalization_path: Path,
    device: torch.device,
) -> tuple[list[FeatureEncoder], list[dict]]:
    center, scale = load_normalization(normalization_path)
    normalization_sha = sha256(normalization_path)
    encoders: list[FeatureEncoder] = []
    provenance: list[dict] = []
    for index, name in enumerate(candidate_names):
        path = run / name / "candidate.pt"
        payload = torch.load(path, map_location="cpu", weights_only=False)
        if payload.get("status") != "technical_screen_complete_biology_selection_pending":
            raise RuntimeError(f"candidate is incomplete: {path}")
        if payload.get("representation_arm") != arm:
            raise RuntimeError(f"candidate arm mismatch: {path}")
        if payload.get("normalization_sha256") != normalization_sha:
            raise RuntimeError(f"candidate normalization mismatch: {path}")
        encoder = FeatureEncoder(payload["model"], center, scale).to(device).eval()
        config = dict(payload["config"])
        if encoder.width != int(config["dictionary_size"]):
            raise RuntimeError(f"candidate width mismatch: {path}")
        encoders.append(encoder)
        provenance.append(
            {
                "array_key": f"{arm}__c{index:02d}",
                "candidate": name,
                "candidate_sha256": sha256(path),
                "config": config,
                "width": encoder.width,
            }
        )
    return encoders, provenance


@torch.inference_mode()
def protein_feature_maxima(
    encoder: FeatureEncoder,
    raw_cpu: torch.Tensor,
    lengths: list[int],
    device: torch.device,
) -> np.ndarray:
    raw = raw_cpu.to(device=device, dtype=torch.float32, non_blocking=True)
    features = encoder(raw)
    pieces = torch.split(features, lengths)
    if len(pieces) != len(lengths):
        raise RuntimeError("content-token split is inconsistent")
    maxima = torch.stack(
        [
            piece.amax(dim=0)
            if len(piece)
            else torch.zeros(encoder.width, device=device, dtype=torch.float32)
            for piece in pieces
        ]
    )
    return maxima.to(device="cpu", dtype=torch.float16).numpy()


def config_digest(config: dict) -> str:
    encoded = json.dumps(config, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def boolean_values(series: pd.Series) -> np.ndarray:
    if series.dtype == bool:
        return series.to_numpy(dtype=bool)
    normalized = series.astype(str).str.strip().str.lower()
    if not normalized.isin(("true", "false")).all():
        raise RuntimeError(f"invalid boolean values in {series.name}")
    return normalized.eq("true").to_numpy(dtype=bool)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sequence-bundle-root", type=Path, required=True)
    parser.add_argument("--tokens", type=Path, required=True)
    parser.add_argument("--target-cache", type=Path, required=True)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--protein-tokenizer", type=Path, required=True)
    parser.add_argument("--text-tokenizer", type=Path, required=True)
    parser.add_argument("--real-run", type=Path, required=True)
    parser.add_argument("--random-run", type=Path, required=True)
    parser.add_argument("--real-normalization", type=Path, required=True)
    parser.add_argument("--random-normalization", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scope", choices=("validation20", "validation_full"), required=True)
    parser.add_argument("--candidate-names", nargs="+")
    parser.add_argument("--randomization-seed", type=int, default=1701)
    parser.add_argument("--replay-batch-size", type=int, default=16)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required")
    torch.backends.cuda.matmul.allow_tf32 = True
    started = time.time()
    device = torch.device("cuda:0")

    token_manifest_path = args.tokens / "token_corpus_manifest.json"
    token_manifest = json.loads(token_manifest_path.read_text(encoding="utf-8"))
    if (
        token_manifest.get("status") != "complete"
        or token_manifest.get("split") != "validation"
        or token_manifest.get("test_accessed") is not False
        or token_manifest.get("proteins") != 21_045
    ):
        raise RuntimeError("only the complete 21,045-protein validation token corpus is accepted")
    target_manifest_path = args.target_cache / "manifest.json"
    target_manifest = json.loads(target_manifest_path.read_text(encoding="utf-8"))
    if (
        target_manifest.get("status") != "complete"
        or target_manifest.get("source_split") != "validation only"
        or target_manifest.get("test_accessed") is not False
        or target_manifest.get("concepts") != 449
    ):
        raise RuntimeError("target cache is not sealed validation-only data")

    target_rows = pd.read_csv(args.target_cache / "proteins.tsv", sep="\t")
    selected_rows = (
        target_rows
        if args.scope == "validation_full"
        else target_rows[boolean_values(target_rows["validation20"])]
    )
    selected_accessions = set(selected_rows["accession"].astype(str))
    expected_count = 21_045 if args.scope == "validation_full" else int(target_manifest["validation20_proteins"])
    if len(selected_accessions) != expected_count:
        raise RuntimeError("selected validation accession count mismatch")

    candidate_names = args.candidate_names
    if candidate_names is None:
        real_names = sorted(path.name for path in args.real_run.iterdir() if (path / "candidate.pt").is_file())
        random_names = sorted(path.name for path in args.random_run.iterdir() if (path / "candidate.pt").is_file())
        if real_names != random_names or not real_names:
            raise RuntimeError("real/random candidate inventories differ or are empty")
        candidate_names = real_names
    if len(candidate_names) != len(set(candidate_names)):
        raise ValueError("candidate names contain duplicates")

    real_encoders, real_candidates = load_encoders(
        args.real_run, candidate_names, "real", args.real_normalization, device
    )
    random_encoders, random_candidates = load_encoders(
        args.random_run, candidate_names, "random_decoder", args.random_normalization, device
    )
    for real, random in zip(real_candidates, random_candidates):
        if real["candidate"] != random["candidate"] or real["config"] != random["config"]:
            raise RuntimeError("paired candidate configurations differ")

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
        raise RuntimeError("real/random model checkpoint paths differ")
    random_model.p_t5_encoder = None
    random_model.p_t5_model = None
    random_model.fc_p2t = None
    torch.cuda.empty_cache()

    extraction_config = {
        "scope": args.scope,
        "split": "validation",
        "test_accessed": False,
        "selected_proteins": expected_count,
        "aggregation": "maximum over generated content-token positions within each protein",
        "stored_dtype": "float16",
        "replay_policy": "same saved real-model prefixes for both arms; keep mismatches and count them",
        "randomization_seed": args.randomization_seed,
        "checkpoint_sha256": sha256(checkpoint),
        "token_manifest_sha256": sha256(token_manifest_path),
        "target_manifest_sha256": sha256(target_manifest_path),
        "real_normalization_sha256": sha256(args.real_normalization),
        "random_normalization_sha256": sha256(args.random_normalization),
        "real_candidates": real_candidates,
        "random_candidates": random_candidates,
        "real_randomization_info": real_model.text_decoder_randomization_info,
        "random_randomization_info": random_model.text_decoder_randomization_info,
    }
    digest = config_digest(extraction_config)
    args.output.mkdir(parents=True, exist_ok=True)
    chunk_output = args.output / "chunks"
    chunk_output.mkdir(exist_ok=True)
    atomic_json(args.output / "extraction_config.json", extraction_config | {"config_sha256": digest})

    seen: set[str] = set()
    totals = {
        "proteins": 0,
        "content_states": 0,
        "real_replay_mismatches": 0,
        "real_mismatch_proteins": 0,
        "random_replay_mismatches": 0,
        "random_mismatch_proteins": 0,
    }
    current_shard = None
    sequence_map = None
    output_files = []
    input_files = token_manifest["files"]
    for input_index, item in enumerate(input_files):
        input_npz = args.tokens / item["npz"]
        input_meta = args.tokens / item["metadata"]
        if item["npz_sha256"] != sha256(input_npz) or item["metadata_sha256"] != sha256(input_meta):
            raise RuntimeError(f"validation token manifest hash mismatch: {input_npz}")
        metadata = json.loads(input_meta.read_text(encoding="utf-8"))
        if metadata.get("status") != "complete" or metadata.get("npz_sha256") != sha256(input_npz):
            raise RuntimeError(f"invalid validation token chunk: {input_npz}")
        records_all = metadata["records"]
        token_rows_all = saved_token_rows(input_npz, metadata)
        keep = [i for i, record in enumerate(records_all) if record["accession"] in selected_accessions]
        if not keep:
            continue
        records = [records_all[i] for i in keep]
        token_rows = [token_rows_all[i] for i in keep]
        stem = f"input_{input_index:04d}_{input_npz.stem}"
        output_npz = chunk_output / f"{stem}.npz"
        output_meta = chunk_output / f"{stem}.json"
        if output_meta.exists():
            prior = json.loads(output_meta.read_text(encoding="utf-8"))
            if (
                prior.get("status") != "complete"
                or prior.get("config_sha256") != digest
                or prior.get("npz_sha256") != sha256(output_npz)
            ):
                raise RuntimeError(f"incompatible or corrupt existing output: {output_meta}")
            accessions = prior["accessions"]
            overlap = seen.intersection(accessions)
            if overlap:
                raise RuntimeError(f"duplicate cached accessions: {sorted(overlap)[:3]}")
            seen.update(accessions)
            for key in totals:
                totals[key] += int(prior[key])
            output_files.append(prior["manifest_item"])
            continue

        shard = int(metadata["shard"])
        if shard != current_shard:
            sequence_map = load_sequence_shard(args.sequence_bundle_root, shard)
            current_shard = shard
        arrays: dict[str, list[np.ndarray]] = {
            row["array_key"]: [] for row in real_candidates + random_candidates
        }
        accessions: list[str] = []
        chunk_totals = {key: 0 for key in totals}
        for begin in range(0, len(records), args.replay_batch_size):
            batch_records = records[begin : begin + args.replay_batch_size]
            batch_tokens = token_rows[begin : begin + args.replay_batch_size]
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
            lengths = [int(record["content_tokens"]) for record in batch_records]
            if sum(lengths) != len(real_states) or real_states.shape != random_states.shape:
                raise RuntimeError("replayed content states do not match token metadata")
            for encoder, row in zip(real_encoders, real_candidates):
                arrays[row["array_key"]].append(protein_feature_maxima(encoder, real_states, lengths, device))
            for encoder, row in zip(random_encoders, random_candidates):
                arrays[row["array_key"]].append(protein_feature_maxima(encoder, random_states, lengths, device))
            batch_accessions = [str(record["accession"]) for record in batch_records]
            accessions.extend(batch_accessions)
            chunk_totals["proteins"] += len(batch_records)
            chunk_totals["content_states"] += len(real_states)
            chunk_totals["real_replay_mismatches"] += real_mismatches
            chunk_totals["real_mismatch_proteins"] += real_mismatch_proteins
            chunk_totals["random_replay_mismatches"] += random_mismatches
            chunk_totals["random_mismatch_proteins"] += random_mismatch_proteins

        overlap = seen.intersection(accessions)
        if overlap or len(accessions) != len(set(accessions)):
            raise RuntimeError(f"duplicate output accessions in {input_npz}")
        seen.update(accessions)
        npz_arrays = {"accessions": np.asarray(accessions)}
        for key, blocks in arrays.items():
            npz_arrays[key] = np.concatenate(blocks, axis=0)
            if npz_arrays[key].shape[0] != len(accessions):
                raise RuntimeError(f"feature row count mismatch for {key}")
        atomic_npz(output_npz, **npz_arrays)
        manifest_item = {
            "npz": str(output_npz.relative_to(args.output)).replace("\\", "/"),
            "metadata": str(output_meta.relative_to(args.output)).replace("\\", "/"),
            "proteins": len(accessions),
            "npz_sha256": sha256(output_npz),
        }
        result = {
            "status": "complete",
            "config_sha256": digest,
            "input_npz": item["npz"],
            "input_npz_sha256": item["npz_sha256"],
            "accessions": accessions,
            **chunk_totals,
            "npz_sha256": manifest_item["npz_sha256"],
            "manifest_item": manifest_item,
        }
        atomic_json(output_meta, result)
        for key in totals:
            totals[key] += int(chunk_totals[key])
        output_files.append(manifest_item)
        print(
            json.dumps(
                {
                    "event": "validation_feature_chunk_complete",
                    "input_index": input_index,
                    "scope": args.scope,
                    "proteins_complete": totals["proteins"],
                    "content_states": totals["content_states"],
                }
            ),
            flush=True,
        )

    missing = selected_accessions - seen
    extra = seen - selected_accessions
    if missing or extra or len(seen) != expected_count:
        raise RuntimeError(
            f"validation feature cache accession mismatch: missing={len(missing)} extra={len(extra)} seen={len(seen)}"
        )
    manifest = {
        "status": "complete",
        "purpose": "paired decoder-SAE per-protein feature maxima for biological selection",
        "scope": args.scope,
        "split": "validation",
        "test_accessed": False,
        "config_sha256": digest,
        "extraction_config": extraction_config,
        **totals,
        "elapsed_seconds": time.time() - started,
        "files": output_files,
    }
    atomic_json(args.output / "manifest.json", manifest)
    print(json.dumps({"event": "complete", **totals, "elapsed_seconds": manifest["elapsed_seconds"]}), flush=True)


if __name__ == "__main__":
    main()
