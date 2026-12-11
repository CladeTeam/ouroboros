"""Verify complete shuffled-decoder token shards before local transfer."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections import defaultdict
from pathlib import Path

import numpy as np


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bundle-root", type=Path, required=True)
    parser.add_argument("--tokens", type=Path, required=True)
    parser.add_argument("--expected-fingerprint", required=True)
    parser.add_argument("--verify-only", action="store_true",
                        help="Compare the complete audit with the downloaded manifest without rewriting it")
    args = parser.parse_args()
    source_path = args.bundle_root / "data/eligible_sequences/sequence_bundle_manifest.json"
    source = json.loads(source_path.read_text())
    expected = {int(row["shard"]): int(row["proteins"]) for row in source["shards"]}
    observed = defaultdict(int)
    seen_by_shard = defaultdict(set)
    config_hashes = {}
    for i in range(16):
        begin, end = 8 * i, 8 * (i + 1)
        worker = f"worker_{begin:03d}_{end:03d}"
        config_path = args.tokens / f"{worker}_config.json"
        finished_path = args.tokens / f"{worker}_finished.json"
        if not config_path.exists() or not finished_path.exists():
            raise RuntimeError(f"worker {worker} has not finished")
        config = json.loads(config_path.read_text())
        finished = json.loads(finished_path.read_text())
        if (config["decoder_fp16_fingerprint"]["sha256"] != args.expected_fingerprint
                or finished["decoder_fp16_fingerprint_sha256"] != args.expected_fingerprint
                or config["max_proteins"] is not None
                or config["shard_begin"] != begin or config["shard_end"] != end
                or config["batch_size"] != 512 or config["proteins_per_output"] != 512
                or config["sequence_manifest_sha256"] != sha256(source_path)
                or finished["status"] != "finished"):
            raise RuntimeError(f"worker config/finish mismatch: {worker}")
        config_hashes[worker] = sha256(config_path)
        if finished["config_sha256"] != config_hashes[worker]:
            raise RuntimeError(f"worker config hash mismatch: {worker}")
    files = []
    proteins = steps = eos = caps = nonpad_proteins = nonpad_steps = 0
    for npz_path in sorted((args.tokens / "chunks").glob("*.npz")):
        metadata_path = npz_path.with_suffix(".json")
        metadata = json.loads(metadata_path.read_text())
        shard = int(metadata["shard"])
        worker = f"worker_{8 * (shard // 8):03d}_{8 * (shard // 8 + 1):03d}"
        if (metadata.get("status") != "complete"
                or metadata.get("test_accessed") is not False
                or metadata["decoder_fp16_fingerprint_sha256"] != args.expected_fingerprint
                or metadata["config_sha256"] != config_hashes[worker]
                or metadata["npz_sha256"] != sha256(npz_path)):
            raise RuntimeError(f"invalid chunk metadata: {metadata_path}")
        with np.load(npz_path, allow_pickle=False) as data:
            ids = data["token_ids"]
            offsets = data["token_offsets"]
            records = metadata["records"]
            if len(offsets) != len(records) + 1 or int(offsets[0]) != 0 or int(offsets[-1]) != len(ids):
                raise RuntimeError(f"ragged token array corruption: {npz_path}")
            if (offsets[1:] < offsets[:-1]).any():
                raise RuntimeError(f"nonmonotonic token offsets: {npz_path}")
            for i, record in enumerate(records):
                accession = record["accession"]
                assigned = int.from_bytes(hashlib.sha256(accession.encode()).digest()[:8], "big") % 128
                if assigned != shard or accession in seen_by_shard[shard]:
                    raise RuntimeError(f"duplicate or misassigned accession: {accession}")
                seen_by_shard[shard].add(accession)
                if int(offsets[i + 1] - offsets[i]) != record["generated_tokens_including_eos"]:
                    raise RuntimeError(f"record/token length mismatch: {accession}")
            if metadata["generated_tokens"] != len(ids) or metadata["proteins"] != len(records):
                raise RuntimeError(f"chunk count mismatch: {npz_path}")
            proteins += len(records)
            steps += len(ids)
        observed[shard] += len(records)
        eos += metadata["eos_count"]
        caps += sum(bool(record["hit_length_cap"]) for record in records)
        nonpad_proteins += metadata["proteins_with_nonpad"]
        nonpad_steps += metadata["nonpad_content_tokens"]
        files.append({
            "npz": str(npz_path.relative_to(args.tokens)),
            "npz_sha256": metadata["npz_sha256"],
            "metadata": str(metadata_path.relative_to(args.tokens)),
            "metadata_sha256": sha256(metadata_path),
            "shard": shard, "proteins": len(records), "tokens": len(ids),
        })
    bad = {str(shard): {"expected": count, "observed": observed[shard]}
           for shard, count in expected.items() if observed[shard] != count}
    if proteins != source["eligible_proteins"] or bad:
        raise RuntimeError(f"incomplete random corpus: proteins={proteins}, bad_shards={bad}")
    manifest = {
        "status": "complete", "split": "train", "test_accessed": False,
        "prefix_source": "shuffled_decoder_self_generated",
        "proteins": proteins, "generated_tokens_including_eos": steps,
        "eos_count": eos, "length_cap_count": caps,
        "proteins_with_nonpad": nonpad_proteins,
        "nonpad_content_tokens": nonpad_steps,
        "decoder_fp16_fingerprint_sha256": args.expected_fingerprint,
        "sequence_manifest_sha256": sha256(source_path),
        "checkpoint_sha256": "f11f6295794d027e03d6844d5b6d685641ca04d3558536416663ffddaa0b4067",
        "worker_config_sha256": config_hashes,
        "files": files,
    }
    if args.verify_only:
        recorded = json.loads((args.tokens / "token_corpus_manifest.json").read_text())
        if manifest != recorded:
            raise RuntimeError("downloaded manifest differs from independent local audit")
    else:
        atomic_json(args.tokens / "token_corpus_manifest.json", manifest)
    print(json.dumps({key: manifest[key] for key in (
        "status", "proteins", "generated_tokens_including_eos", "eos_count",
        "length_cap_count", "proteins_with_nonpad", "nonpad_content_tokens",
        "decoder_fp16_fingerprint_sha256",
    )}, indent=2), flush=True)


if __name__ == "__main__":
    main()
