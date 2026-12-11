"""Verify compressed and optionally decompressed sequence-bundle integrity."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path


def sha256(path: Path, block: int = 8 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(block), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--deep", action="store_true")
    args = parser.parse_args()
    manifest_path = args.bundle / "sequence_bundle_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    total = 0
    total_residues = 0
    for row in manifest["shards"]:
        path = args.bundle / row["file"]
        observed = sha256(path)
        if observed != row["compressed_sha256"]:
            raise RuntimeError(f"compressed SHA256 mismatch: {path}")
        total += int(row["proteins"])
        total_residues += int(row["residues"])
        if args.deep:
            digest = hashlib.sha256()
            with gzip.open(path, "rb") as stream:
                for chunk in iter(lambda: stream.read(8 << 20), b""):
                    digest.update(chunk)
            if digest.hexdigest() != row["decompressed_content_sha256"]:
                raise RuntimeError(f"decompressed SHA256 mismatch: {path}")
    index = args.bundle / manifest["index_file"]
    if sha256(index) != manifest["index_sha256"]:
        raise RuntimeError("eligible index SHA256 mismatch")
    if total != manifest["eligible_proteins"] or total_residues != manifest["eligible_residues"]:
        raise RuntimeError("manifest totals do not equal shard totals")
    print(json.dumps({
        "status": "verified",
        "deep": args.deep,
        "shards": len(manifest["shards"]),
        "proteins": total,
        "residues": total_residues,
    }, indent=2))


if __name__ == "__main__":
    main()
