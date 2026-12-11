"""Audit server-generated token chunks before download or local replay."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from server_generate_layer24 import atomic_json, sha256


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bundle-root", type=Path, required=True)
    parser.add_argument("--tokens", type=Path, required=True)
    args = parser.parse_args()
    inventory = json.loads((
        args.bundle_root / "data" / "eligible_sequences" / "sequence_bundle_manifest.json"
    ).read_text())
    expected_by_shard = {int(row["shard"]): int(row["proteins"]) for row in inventory["shards"]}
    observed_by_shard = defaultdict(int)
    total_proteins = total_tokens = eos = caps = 0
    files = []
    for path in sorted((args.tokens / "chunks").glob("*.npz")):
        metadata_path = path.with_suffix(".json")
        metadata = json.loads(metadata_path.read_text())
        digest = sha256(path)
        if metadata.get("status") != "complete" or metadata.get("npz_sha256") != digest:
            raise RuntimeError(f"invalid token chunk: {path}")
        data = np.load(path, allow_pickle=False)
        offsets = data["token_offsets"]
        token_ids = data["token_ids"]
        records = metadata["records"]
        if len(offsets) != len(records) + 1 or int(offsets[-1]) != len(token_ids):
            raise RuntimeError(f"ragged token corruption: {path}")
        shard = int(metadata["shard"])
        observed_by_shard[shard] += len(records)
        total_proteins += len(records)
        total_tokens += len(token_ids)
        eos += sum(bool(row["ended_with_eos"]) for row in records)
        caps += sum(bool(row["hit_length_cap"]) for row in records)
        files.append({
            "npz": str(path.relative_to(args.tokens)), "npz_sha256": digest,
            "metadata": str(metadata_path.relative_to(args.tokens)),
            "metadata_sha256": sha256(metadata_path), "proteins": len(records),
            "tokens": len(token_ids), "shard": shard,
        })
    bad = {
        shard: {"expected": expected_by_shard[shard], "observed": observed_by_shard[shard]}
        for shard in expected_by_shard if observed_by_shard[shard] != expected_by_shard[shard]
    }
    status = "complete" if not bad and total_proteins == inventory["eligible_proteins"] else "incomplete"
    manifest = {
        "status": status,
        "protein_only": True,
        "reference_text_used": False,
        "eligible_proteins_expected": inventory["eligible_proteins"],
        "proteins": total_proteins,
        "generated_tokens_including_eos": total_tokens,
        "eos_count": eos,
        "length_cap_count": caps,
        "shard_count": len(observed_by_shard),
        "shard_count_mismatches": bad,
        "files": files,
        "test_accessed": False,
    }
    atomic_json(args.tokens / "token_corpus_manifest.json", manifest)
    print(json.dumps({k: manifest[k] for k in (
        "status", "proteins", "generated_tokens_including_eos", "eos_count",
        "length_cap_count", "shard_count", "shard_count_mismatches"
    )}, indent=2))
    if status != "complete":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
