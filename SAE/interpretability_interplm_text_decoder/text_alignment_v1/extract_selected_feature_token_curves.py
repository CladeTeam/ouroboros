#!/usr/bin/env python3
"""Replay the real decoder and store token-level curves for frozen features.

The output is a ragged, accession-keyed cache.  Each row is one generated
content token (EOS excluded), each column is one of the 57 validation-frozen
high-value SAE features, and values are divided by the already frozen
full-validation per-feature maxima.  Test labels are never opened here.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


EXPECTED = {
    "validation": {
        "proteins": 21_045,
        "content_tokens": 3_226_364,
        "token_manifest_sha256": "6103a1b0a2f174d64b1d7e747be2baf5520543a22b7c5c957807a501663420c7",
        "sequence_manifest_sha256": "d899bb3847f9ea95ea62abf5eda7f182a89c1827fa2019bde2e9e069a37b16d5",
    },
    "test": {
        "proteins": 20_897,
        "content_tokens": 3_258_272,
        "token_manifest_sha256": "09453e1d70c6a625052c3e4c5896c5596c724c2e2e4d141f1eb1ef8cc6de681f",
        "sequence_manifest_sha256": "fcd0d3506bec1d999b89439f823caf4dc025052b84dcfc78df9e301cb0368203",
    },
}
EXPECTED_SELECTION_PROTOCOL_SHA256 = "58a97b906192a9429a206a09cd3c6b2f21f3a022a60a51a2bb17b5475ba7ec90"
EXPECTED_SELECTION_MANIFEST_SHA256 = "c8e20bafefb84473baf20441bd162438505d335ca4fc28d3be9ed282ad3b02fe"
EXPECTED_FEATURES = 57


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=path.name, suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(payload, handle, indent=2, ensure_ascii=False)
            handle.write("\n")
        os.replace(tmp_name, path)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise


def atomic_npz(path: Path, **arrays: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=path.name, suffix=".npz", dir=path.parent)
    os.close(fd)
    tmp = Path(tmp_name)
    try:
        np.savez_compressed(tmp, **arrays)
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


class SelectedFeatureEncoder(torch.nn.Module):
    def __init__(
        self,
        state: dict[str, torch.Tensor],
        center: np.ndarray,
        scale: float,
        feature_ids: np.ndarray,
        denominators: np.ndarray,
    ):
        super().__init__()
        selected = torch.from_numpy(feature_ids.astype(np.int64, copy=False))
        self.register_buffer("sae_bias", state["bias"].detach().float())
        self.register_buffer("weight", state["encoder.weight"].detach().float()[selected])
        self.register_buffer("encoder_bias", state["encoder.bias"].detach().float()[selected])
        self.register_buffer("center", torch.from_numpy(center.astype(np.float32, copy=False)))
        self.register_buffer("scale", torch.tensor(float(scale), dtype=torch.float32))
        self.register_buffer("denominators", torch.from_numpy(denominators.astype(np.float32, copy=False)))

    @torch.inference_mode()
    def forward(self, raw: torch.Tensor) -> torch.Tensor:
        normalized_state = (raw - self.center) / self.scale
        activation = torch.relu(F.linear(normalized_state - self.sae_bias, self.weight, self.encoder_bias))
        return activation / self.denominators


def load_normalization(path: Path) -> tuple[np.ndarray, float]:
    with np.load(path, allow_pickle=False) as data:
        center = np.asarray(data["center"], dtype=np.float32)
        scale = float(data["scale"])
    if center.shape != (1024,) or not np.isfinite(center).all() or not np.isfinite(scale) or scale <= 0:
        raise RuntimeError("invalid real-SAE activation normalization")
    return center, scale


def load_frozen_features(selection_dir: Path, denominator_path: Path) -> tuple[np.ndarray, np.ndarray, dict]:
    manifest_path = selection_dir / "selection_manifest.json"
    if sha256(manifest_path) != EXPECTED_SELECTION_MANIFEST_SHA256:
        raise RuntimeError("high-value selection manifest hash mismatch")
    manifest = read_json(manifest_path)
    if (
        manifest.get("status") != "complete_and_frozen_before_token_activation_extraction"
        or manifest.get("test_accessed") is not False
        or manifest.get("decoded_text_accessed") is not False
        or manifest.get("unique_high_value_features") != EXPECTED_FEATURES
        or manifest.get("protocol_sha256") != EXPECTED_SELECTION_PROTOCOL_SHA256
    ):
        raise RuntimeError("high-value feature selection is incomplete or not frozen")
    feature_path = selection_dir / "high_value_features.tsv"
    if sha256(feature_path) != manifest["files"][feature_path.name]["sha256"]:
        raise RuntimeError("high-value feature table hash mismatch")
    import pandas as pd

    frame = pd.read_csv(feature_path, sep="\t")
    feature_ids = frame["feature"].to_numpy(dtype=np.int32)
    if len(feature_ids) != EXPECTED_FEATURES or len(np.unique(feature_ids)) != EXPECTED_FEATURES:
        raise RuntimeError("expected 57 unique frozen features")
    with np.load(denominator_path, allow_pickle=False) as data:
        all_denominators = np.asarray(data["denominator"], dtype=np.float32)
    denominators = all_denominators[feature_ids]
    if denominators.shape != (EXPECTED_FEATURES,) or not np.isfinite(denominators).all() or (denominators <= 0).any():
        raise RuntimeError("invalid frozen feature denominators")
    return feature_ids, denominators, manifest


def inventory_from_sequence_bundle(sequence_bundle: Path) -> set[str]:
    import gzip

    index_path = sequence_bundle / "data" / "eligible_sequences" / "eligible_index.tsv.gz"
    result: set[str] = set()
    with gzip.open(index_path, "rt", encoding="utf-8") as handle:
        next(handle)
        for line in handle:
            accession = line.split("\t", 1)[0]
            if accession in result:
                raise RuntimeError(f"duplicate sequence accession: {accession}")
            result.add(accession)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=("validation", "test"), required=True)
    parser.add_argument("--sequence-bundle", type=Path, required=True)
    parser.add_argument("--tokens", type=Path, required=True)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--protein-tokenizer", type=Path, required=True)
    parser.add_argument("--text-tokenizer", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--activation-normalization", type=Path, required=True)
    parser.add_argument("--feature-denominators", type=Path, required=True)
    parser.add_argument("--selection-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--replay-batch-size", type=int, default=16)
    parser.add_argument("--max-chunks", type=int)
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for Layer-24 token-curve extraction")
    expected = EXPECTED[args.split]
    token_manifest_path = args.tokens / "token_corpus_manifest.json"
    sequence_manifest_path = args.sequence_bundle / "data" / "eligible_sequences" / "sequence_bundle_manifest.json"
    if sha256(token_manifest_path) != expected["token_manifest_sha256"]:
        raise RuntimeError(f"{args.split} token manifest hash mismatch")
    if sha256(sequence_manifest_path) != expected["sequence_manifest_sha256"]:
        raise RuntimeError(f"{args.split} sequence manifest hash mismatch")
    token_manifest = read_json(token_manifest_path)
    if (
        token_manifest.get("status") != "complete"
        or token_manifest.get("split") != args.split
        or int(token_manifest.get("proteins", -1)) != expected["proteins"]
        or int(token_manifest.get("content_tokens", -1)) != expected["content_tokens"]
    ):
        raise RuntimeError("token corpus does not match frozen split inventory")
    if args.split == "validation" and token_manifest.get("test_accessed") is not False:
        raise RuntimeError("validation token corpus provenance is invalid")
    if args.split == "test" and (
        token_manifest.get("test_feature_selection_performed") is not False
        or token_manifest.get("test_labels_accessed") is not False
    ):
        raise RuntimeError("test token corpus was not generated label-blind")

    selection_protocol = args.selection_dir.parent / "LEVEL2_CASE_SELECTION_PROTOCOL_v1.json"
    if sha256(selection_protocol) != EXPECTED_SELECTION_PROTOCOL_SHA256:
        raise RuntimeError("Level-2 case selection protocol changed")
    feature_ids, denominators, selection_manifest = load_frozen_features(
        args.selection_dir, args.feature_denominators
    )
    if args.preflight_only:
        print(json.dumps({
            "status": "preflight_complete",
            "split": args.split,
            "proteins": expected["proteins"],
            "content_tokens": expected["content_tokens"],
            "feature_count": len(feature_ids),
            "feature_ids": feature_ids.tolist(),
            "token_manifest_sha256": sha256(token_manifest_path),
            "sequence_manifest_sha256": sha256(sequence_manifest_path),
            "selection_manifest_sha256": sha256(args.selection_dir / "selection_manifest.json"),
            "test_labels_accessed": False,
        }, indent=2))
        return

    candidate = torch.load(args.candidate, map_location="cpu", weights_only=False)
    if (
        candidate.get("status") != "complete"
        or candidate.get("representation_arm") != "real"
        or int(candidate.get("step", -1)) != 293_802
        or candidate.get("normalization_sha256") != sha256(args.activation_normalization)
    ):
        raise RuntimeError("real Layer-24 SAE candidate is incompatible")
    center, scale = load_normalization(args.activation_normalization)
    encoder = SelectedFeatureEncoder(
        candidate["model"], center, scale, feature_ids, denominators
    ).cuda().eval()
    del candidate

    helper_root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(helper_root / "server_bundle_v1" / "scripts"))
    sys.path.insert(0, str(helper_root))
    from local_replay_train_sae import load_sequence_shard, saved_token_rows
    from server_generate_layer24 import load_model, protein_memory
    from train_layer24_dual_arm import replay_from_shared_memory

    model, loaded_checkpoint = load_model(
        args.repo, args.checkpoint, args.protein_tokenizer, args.text_tokenizer
    )
    if loaded_checkpoint.resolve() != args.checkpoint.resolve():
        raise RuntimeError("model helper returned a different checkpoint")
    if model.text_decoder_randomization_info.get("randomized") is not False:
        raise RuntimeError("token curves require the real, non-randomized decoder")
    torch.backends.cuda.matmul.allow_tf32 = True

    config = {
        "status": "frozen_real_layer24_selected_feature_token_curve_extraction",
        "split": args.split,
        "test_labels_accessed": False,
        "test_feature_selection_performed": False,
        "proteins": expected["proteins"],
        "content_tokens": expected["content_tokens"],
        "feature_ids": feature_ids.tolist(),
        "feature_count": len(feature_ids),
        "activation": "ReLU SAE encoder activation divided by the feature's frozen full-validation maximum",
        "token_scope": "all generated content tokens; EOS excluded",
        "representation": "text decoder block[23] output before final decoder normalization",
        "replay_mismatch_policy": "keep saved real-model prefixes and count argmax mismatches",
        "stored_activation_dtype": "float16",
        "replay_batch_size": args.replay_batch_size,
        "token_manifest_sha256": sha256(token_manifest_path),
        "sequence_manifest_sha256": sha256(sequence_manifest_path),
        "selection_protocol_sha256": sha256(selection_protocol),
        "selection_manifest_sha256": sha256(args.selection_dir / "selection_manifest.json"),
        "candidate_sha256": sha256(args.candidate),
        "activation_normalization_sha256": sha256(args.activation_normalization),
        "feature_denominators_sha256": sha256(args.feature_denominators),
        "checkpoint_sha256": sha256(args.checkpoint),
        "extractor_sha256": sha256(Path(__file__).resolve()),
    }
    config_digest = hashlib.sha256(
        json.dumps(config, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    chunk_dir = output / "chunks"
    chunk_dir.mkdir(exist_ok=True)
    config_path = output / "extraction_config.json"
    frozen_config = {**config, "config_digest": config_digest}
    if config_path.exists() and read_json(config_path) != frozen_config:
        raise RuntimeError("existing token-curve output uses a different configuration")
    if not config_path.exists():
        atomic_json(config_path, frozen_config)

    expected_accessions = inventory_from_sequence_bundle(args.sequence_bundle)
    if len(expected_accessions) != expected["proteins"]:
        raise RuntimeError("sequence bundle accession count mismatch")
    seen: set[str] = set()
    files: list[dict] = []
    totals = {"proteins": 0, "content_tokens": 0, "replay_mismatches": 0, "mismatch_proteins": 0}
    current_shard = None
    sequence_map = None
    started = time.time()
    for index, item in enumerate(token_manifest["files"]):
        input_npz = args.tokens / item["npz"]
        input_meta = args.tokens / item["metadata"]
        if sha256(input_npz) != item["npz_sha256"] or sha256(input_meta) != item["metadata_sha256"]:
            raise RuntimeError(f"token chunk hash mismatch: {input_npz}")
        metadata = read_json(input_meta)
        records = metadata["records"]
        out_npz = chunk_dir / f"input_{index:04d}.npz"
        out_meta = chunk_dir / f"input_{index:04d}.json"
        if out_meta.exists():
            prior = read_json(out_meta)
            if (
                prior.get("status") != "complete"
                or prior.get("config_digest") != config_digest
                or prior.get("input_npz_sha256") != item["npz_sha256"]
                or prior.get("npz_sha256") != sha256(out_npz)
            ):
                raise RuntimeError(f"incompatible cached output: {out_meta}")
            chunk_accessions = [str(x) for x in prior["accessions"]]
            chunk_totals = {key: int(prior[key]) for key in totals}
        else:
            shard = int(metadata["shard"])
            if current_shard != shard:
                sequence_map = load_sequence_shard(args.sequence_bundle, shard)
                current_shard = shard
            token_rows = saved_token_rows(input_npz, metadata)
            chunk_accessions: list[str] = []
            token_blocks: list[np.ndarray] = []
            activation_blocks: list[np.ndarray] = []
            offsets = [0]
            chunk_totals = {key: 0 for key in totals}
            for begin in range(0, len(records), args.replay_batch_size):
                batch_records = records[begin : begin + args.replay_batch_size]
                batch_tokens = token_rows[begin : begin + args.replay_batch_size]
                sequences = [sequence_map[str(record["accession"])] for record in batch_records]
                for record, sequence in zip(batch_records, sequences):
                    if hashlib.sha256(sequence.encode("ascii")).hexdigest() != record["normalized_sequence_sha256"]:
                        raise RuntimeError(f"sequence hash mismatch: {record['accession']}")
                memory = protein_memory(model, sequences)
                raw, mismatches, mismatch_proteins = replay_from_shared_memory(
                    model, memory, batch_tokens, batch_records
                )
                if raw.ndim != 2 or raw.shape[1] != 1024:
                    raise RuntimeError("Layer-24 replay returned invalid states")
                normalized_activation = encoder(
                    raw.to(device="cuda:0", dtype=torch.float32, non_blocking=True)
                ).to(device="cpu", dtype=torch.float16).numpy()
                cursor = 0
                for record, ids in zip(batch_records, batch_tokens):
                    length = int(record["content_tokens"])
                    content_ids = np.asarray(ids[:length], dtype=np.uint16)
                    feature_rows = normalized_activation[cursor : cursor + length]
                    if feature_rows.shape != (length, EXPECTED_FEATURES):
                        raise RuntimeError("ragged activation split mismatch")
                    chunk_accessions.append(str(record["accession"]))
                    token_blocks.append(content_ids)
                    activation_blocks.append(feature_rows)
                    offsets.append(offsets[-1] + length)
                    cursor += length
                if cursor != len(normalized_activation):
                    raise RuntimeError("batch activation cursor mismatch")
                chunk_totals["proteins"] += len(batch_records)
                chunk_totals["content_tokens"] += len(raw)
                chunk_totals["replay_mismatches"] += mismatches
                chunk_totals["mismatch_proteins"] += mismatch_proteins
                del memory, raw, normalized_activation
            content_token_ids = np.concatenate(token_blocks)
            activations = np.concatenate(activation_blocks, axis=0)
            offsets_array = np.asarray(offsets, dtype=np.uint64)
            if (
                len(offsets_array) != len(chunk_accessions) + 1
                or int(offsets_array[-1]) != len(content_token_ids)
                or activations.shape != (len(content_token_ids), EXPECTED_FEATURES)
                or not np.isfinite(activations).all()
            ):
                raise RuntimeError("invalid token-curve chunk arrays")
            atomic_npz(
                out_npz,
                accessions=np.asarray(chunk_accessions, dtype="U32"),
                token_offsets=offsets_array,
                content_token_ids=content_token_ids,
                feature_ids=feature_ids,
                normalized_activations=activations,
            )
            atomic_json(out_meta, {
                "status": "complete",
                "split": args.split,
                "test_labels_accessed": False,
                "test_feature_selection_performed": False,
                "config_digest": config_digest,
                "input_npz": item["npz"],
                "input_npz_sha256": item["npz_sha256"],
                "accessions": chunk_accessions,
                **chunk_totals,
                "npz_sha256": sha256(out_npz),
            })

        if seen.intersection(chunk_accessions) or len(set(chunk_accessions)) != len(chunk_accessions):
            raise RuntimeError("duplicate accession in token-curve cache")
        seen.update(chunk_accessions)
        for key in totals:
            totals[key] += chunk_totals[key]
        files.append({
            "npz": str(out_npz.relative_to(output)).replace("\\", "/"),
            "metadata": str(out_meta.relative_to(output)).replace("\\", "/"),
            "npz_sha256": sha256(out_npz),
            "proteins": chunk_totals["proteins"],
            "content_tokens": chunk_totals["content_tokens"],
        })
        print(json.dumps({
            "event": "selected_feature_token_curve_chunk",
            "split": args.split,
            "chunk": index + 1,
            "chunks": len(token_manifest["files"]),
            **totals,
            "elapsed_seconds": time.time() - started,
        }), flush=True)
        if args.max_chunks is not None and index + 1 >= args.max_chunks:
            return

    if (
        seen != expected_accessions
        or totals["proteins"] != expected["proteins"]
        or totals["content_tokens"] != expected["content_tokens"]
    ):
        raise RuntimeError("completed token-curve cache failed frozen corpus accounting")
    manifest = {
        "status": "complete",
        "purpose": "real decoder Layer-24 high-value SAE token-level activation curves",
        "split": args.split,
        "test_labels_accessed": False,
        "test_feature_selection_performed": False,
        "config_digest": config_digest,
        "config_sha256": sha256(config_path),
        **totals,
        "feature_ids": feature_ids.tolist(),
        "feature_count": len(feature_ids),
        "files": files,
        "elapsed_seconds": time.time() - started,
    }
    atomic_json(output / "manifest.json", manifest)
    print(json.dumps({"event": "selected_feature_token_curves_complete", **manifest}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
