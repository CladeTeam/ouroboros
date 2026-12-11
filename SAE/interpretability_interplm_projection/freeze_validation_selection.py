"""Freeze validation-only SAE feature/concept/threshold selections for test."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import torch

from evaluate_validation20 import THRESHOLDS, feature_maxima, load_model


def sha256(path: Path, block_size: int = 8 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(block_size):
            digest.update(block)
    return digest.hexdigest()


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--validation-cache", type=Path, required=True)
    parser.add_argument("--selection-tsv", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--activation-batch-size", type=int, default=1024)
    parser.add_argument("--expected-random-seed", type=int)
    args = parser.parse_args()

    run_manifest_path = args.run_dir / "manifest.json"
    candidate_path = args.run_dir / "candidate.pt"
    cache_manifest_path = args.validation_cache / "manifest.json"
    eval_manifest_path = args.selection_tsv.parent / "manifest.json"
    run_manifest = json.loads(run_manifest_path.read_text(encoding="utf-8"))
    cache_manifest = json.loads(cache_manifest_path.read_text(encoding="utf-8"))
    eval_manifest = json.loads(eval_manifest_path.read_text(encoding="utf-8"))
    if run_manifest.get("status") != "complete" or run_manifest.get("test_accessed") is not False:
        raise RuntimeError("training run is incomplete or test sealing was violated")
    if cache_manifest.get("status") != "complete" or cache_manifest.get("source_split") != "validation only":
        raise RuntimeError("selection maxima must come from a complete validation-only cache")
    if cache_manifest.get("test_accessed") is not False or eval_manifest.get("test_accessed") is not False:
        raise RuntimeError("validation artifacts report test access")
    if cache_manifest.get("source_shards") != list(range(25)):
        raise RuntimeError("selection lock requires all 25 validation shards")

    randomization = cache_manifest.get("representation_randomization", {})
    if args.expected_random_seed is None:
        if randomization.get("randomized") is not False:
            raise RuntimeError("real selection cache unexpectedly uses randomized representations")
    elif randomization.get("randomized") is not True or randomization.get("seed") != args.expected_random_seed:
        raise RuntimeError("random selection cache does not use the expected randomization seed")

    rows = read_tsv(args.selection_tsv)
    concept_names = (args.validation_cache / "concept_names.txt").read_text(encoding="utf-8").splitlines()
    if len(rows) != 449 or [row["concept"] for row in rows] != concept_names:
        raise RuntimeError("selection rows do not match the ordered 449-concept vocabulary")
    allowed_thresholds = set(float(value) for value in THRESHOLDS)
    if any(float(row["threshold"]) not in allowed_thresholds for row in rows):
        raise RuntimeError("selection contains a threshold outside the locked grid")

    device = torch.device("cuda:0")
    model, config = load_model(candidate_path, device)
    shard_paths = [
        args.validation_cache / f"shard_{shard}" / "projected_fp16.npy"
        for shard in cache_manifest["source_shards"]
    ]
    maxima = feature_maxima(model, shard_paths, args.activation_batch_size, device)
    if maxima.shape != (int(config["dictionary_size"]),):
        raise RuntimeError(f"unexpected maxima shape {maxima.shape}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    maxima_path = args.output_dir / "validation_feature_maxima.npy"
    locked_selection_path = args.output_dir / "locked_feature_concept_threshold.tsv"
    np.save(maxima_path, maxima.astype(np.float32, copy=False), allow_pickle=False)
    shutil.copyfile(args.selection_tsv, locked_selection_path)

    artifact_hashes = {
        "candidate_pt": sha256(candidate_path),
        "training_manifest": sha256(run_manifest_path),
        "validation_cache_manifest": sha256(cache_manifest_path),
        "validation_evaluation_manifest": sha256(eval_manifest_path),
        "locked_selection_tsv": sha256(locked_selection_path),
        "validation_feature_maxima_npy": sha256(maxima_path),
    }
    lock_id = hashlib.sha256(
        "\n".join(f"{key}:{value}" for key, value in sorted(artifact_hashes.items())).encode()
    ).hexdigest()
    manifest = {
        "status": "complete",
        "purpose": "immutable validation-only feature-concept-threshold and normalization lock for one-shot test evaluation",
        "lock_id": lock_id,
        "run_name": args.run_dir.name,
        "sae_config": config,
        "training_step": run_manifest["step"],
        "validation_source_shards": cache_manifest["source_shards"],
        "validation_proteins": cache_manifest["proteins"],
        "validation_residues": cache_manifest["residues"],
        "concepts": len(rows),
        "eligible_concepts": sum(row["eligible"] == "True" for row in rows),
        "eligible_non_aa_concepts": sum(
            row["eligible"] == "True" and row["aa_level"] == "False" for row in rows
        ),
        "thresholds": THRESHOLDS.tolist(),
        "selection_rule": "for each concept, maximize validation F1 over all SAE features and the fixed threshold grid",
        "normalization_rule": "divide each SAE feature by its own maximum activation on the matching full validation cache; clamp denominator to 1e-12",
        "maxima_shape": list(maxima.shape),
        "zero_validation_max_features": int((maxima <= 0).sum()),
        "representation_randomization": randomization,
        "files": {
            "selection": locked_selection_path.name,
            "validation_feature_maxima": maxima_path.name,
        },
        "artifact_sha256": artifact_hashes,
        "test_accessed": False,
    }
    manifest_path = args.output_dir / "lock_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
