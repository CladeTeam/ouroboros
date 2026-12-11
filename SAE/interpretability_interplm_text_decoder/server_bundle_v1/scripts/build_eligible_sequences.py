"""Build deterministic, server-portable hash shards for all eligible proteins."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path


RARE_TO_X = str.maketrans({aa: "X" for aa in "UZOB"})
ALLOWED = frozenset("ACDEFGHIKLMNPQRSTVWYX")


def fasta_records(path: Path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        header = None
        sequence = []
        for line in stream:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if header is not None:
                    yield header, "".join(sequence).upper()
                header = line[1:]
                sequence = []
            else:
                sequence.append(line)
        if header is not None:
            yield header, "".join(sequence).upper()


def sha256(path: Path, block: int = 8 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(block), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--shards", type=int, default=128)
    args = parser.parse_args()
    if args.shards <= 0 or args.shards > 512:
        raise ValueError("--shards must be between 1 and 512")

    input_paths = sorted(args.input.glob("shard_*.fasta.gz"))
    if len(input_paths) != 5_000:
        raise RuntimeError(f"expected 5,000 input shards, found {len(input_paths)}")
    args.output.mkdir(parents=True, exist_ok=True)
    sequence_dir = args.output / "sequences"
    sequence_dir.mkdir(exist_ok=True)

    raw_files = []
    gzip_files = []
    content_hashes = [hashlib.sha256() for _ in range(args.shards)]
    counts = [0] * args.shards
    residues = [0] * args.shards
    for shard in range(args.shards):
        path = sequence_dir / f"eligible_{shard:03d}.fasta.gz"
        raw = path.open("wb")
        zipped = gzip.GzipFile(filename="", mode="wb", compresslevel=6, fileobj=raw, mtime=0)
        raw_files.append(raw)
        gzip_files.append(zipped)

    index_raw = (args.output / "eligible_index.tsv.gz").open("wb")
    index_gzip = gzip.GzipFile(filename="", mode="wb", compresslevel=6, fileobj=index_raw, mtime=0)
    index_gzip.write(b"accession\tlength\thash_shard\tnormalized_sequence_sha256\n")

    total = 0
    total_residues = 0
    rare_sequences = 0
    try:
        for input_number, input_path in enumerate(input_paths, start=1):
            for header, raw_sequence in fasta_records(input_path):
                if not 0 < len(raw_sequence) < 511:
                    continue
                accession = header.split()[0]
                sequence = raw_sequence.translate(RARE_TO_X)
                if set(sequence) - ALLOWED:
                    raise RuntimeError(
                        f"unsupported residue in {accession}: {sorted(set(sequence) - ALLOWED)}"
                    )
                rare_sequences += sequence != raw_sequence
                shard = int.from_bytes(
                    hashlib.sha256(accession.encode("utf-8")).digest()[:8], "big"
                ) % args.shards
                record = f">{accession}\n{sequence}\n".encode("ascii")
                gzip_files[shard].write(record)
                content_hashes[shard].update(record)
                counts[shard] += 1
                residues[shard] += len(sequence)
                sequence_digest = hashlib.sha256(sequence.encode("ascii")).hexdigest()
                index_gzip.write(
                    f"{accession}\t{len(sequence)}\t{shard}\t{sequence_digest}\n".encode("ascii")
                )
                total += 1
                total_residues += len(sequence)
            if input_number % 250 == 0:
                print(json.dumps({"input_shards": input_number, "eligible": total}), flush=True)
    finally:
        index_gzip.close()
        index_raw.close()
        for zipped, raw in zip(gzip_files, raw_files):
            zipped.close()
            raw.close()

    if total != 4_393_928:
        raise RuntimeError(f"expected 4,393,928 eligible proteins, built {total}")

    shard_rows = []
    for shard in range(args.shards):
        path = sequence_dir / f"eligible_{shard:03d}.fasta.gz"
        shard_rows.append({
            "shard": shard,
            "file": f"sequences/{path.name}",
            "proteins": counts[shard],
            "residues": residues[shard],
            "compressed_bytes": path.stat().st_size,
            "compressed_sha256": sha256(path),
            "decompressed_content_sha256": content_hashes[shard].hexdigest(),
        })
    manifest = {
        "status": "complete",
        "source": str(args.input),
        "source_shards": len(input_paths),
        "selection": "0 < full protein length < 511; no truncation",
        "normalization": "U/Z/O/B -> X; all other residues unchanged",
        "assignment": f"uint64_be(SHA256(accession)[0:8]) modulo {args.shards}",
        "hash_shards": args.shards,
        "eligible_proteins": total,
        "eligible_residues": total_residues,
        "sequences_with_rare_residue_normalization": rare_sequences,
        "index_file": "eligible_index.tsv.gz",
        "index_sha256": sha256(args.output / "eligible_index.tsv.gz"),
        "shards": shard_rows,
    }
    temporary = args.output / "sequence_bundle_manifest.json.tmp"
    temporary.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    os.replace(temporary, args.output / "sequence_bundle_manifest.json")
    print(json.dumps({
        "status": "complete",
        "eligible_proteins": total,
        "eligible_residues": total_residues,
        "compressed_bytes": sum(row["compressed_bytes"] for row in shard_rows),
    }, indent=2))


if __name__ == "__main__":
    main()
