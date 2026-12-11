"""Build a deterministic validation-only bundle for server token generation."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path


RARE_TO_X = str.maketrans({aa: "X" for aa in "UZOB"})
ALLOWED = frozenset("ACDEFGHIKLMNPQRSTVWYX")


def sha256(path: Path, block: int = 8 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(block), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fasta_records(path: Path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as stream:
        accession = None
        sequence: list[str] = []
        for line in stream:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if accession is not None:
                    yield accession, "".join(sequence).upper()
                accession = line[1:].split()[0]
                sequence = []
            else:
                sequence.append(line)
        if accession is not None:
            yield accession, "".join(sequence).upper()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-fasta", type=Path, required=True)
    parser.add_argument("--source-metadata", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", choices=("validation",), default="validation")
    parser.add_argument("--shards", type=int, default=8)
    parser.add_argument("--expected-source-proteins", type=int, default=25_000)
    parser.add_argument("--expected-eligible-proteins", type=int, default=21_045)
    args = parser.parse_args()
    if not 1 <= args.shards <= 128:
        raise ValueError("--shards must be between 1 and 128")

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

    index_path = args.output / "eligible_index.tsv.gz"
    index_raw = index_path.open("wb")
    index_gzip = gzip.GzipFile(filename="", mode="wb", compresslevel=6, fileobj=index_raw, mtime=0)
    index_gzip.write(
        b"accession\tsource_index\tlength\thash_shard\tnormalized_sequence_sha256\n"
    )
    source_count = 0
    eligible_count = 0
    eligible_residues = 0
    rare_sequences = 0
    seen_accessions: set[str] = set()
    try:
        for source_index, (accession, raw_sequence) in enumerate(fasta_records(args.input_fasta)):
            source_count += 1
            if accession in seen_accessions:
                raise RuntimeError(f"duplicate accession: {accession}")
            seen_accessions.add(accession)
            if not 0 < len(raw_sequence) < 511:
                continue
            sequence = raw_sequence.translate(RARE_TO_X)
            unsupported = set(sequence) - ALLOWED
            if unsupported:
                raise RuntimeError(f"unsupported residue in {accession}: {sorted(unsupported)}")
            rare_sequences += sequence != raw_sequence
            shard = int.from_bytes(
                hashlib.sha256(accession.encode("utf-8")).digest()[:8], "big"
            ) % args.shards
            record = f">{accession}\n{sequence}\n".encode("ascii")
            gzip_files[shard].write(record)
            content_hashes[shard].update(record)
            counts[shard] += 1
            residues[shard] += len(sequence)
            digest = hashlib.sha256(sequence.encode("ascii")).hexdigest()
            index_gzip.write(
                f"{accession}\t{source_index}\t{len(sequence)}\t{shard}\t{digest}\n".encode("ascii")
            )
            eligible_count += 1
            eligible_residues += len(sequence)
    finally:
        index_gzip.close()
        index_raw.close()
        for zipped, raw in zip(gzip_files, raw_files):
            zipped.close()
            raw.close()

    if source_count != args.expected_source_proteins:
        raise RuntimeError(f"expected {args.expected_source_proteins} source proteins, found {source_count}")
    if eligible_count != args.expected_eligible_proteins:
        raise RuntimeError(
            f"expected {args.expected_eligible_proteins} eligible proteins, found {eligible_count}"
        )
    metadata = json.loads(args.source_metadata.read_text())
    if int(metadata["n_proteins"]) != source_count:
        raise RuntimeError("FASTA and source metadata protein counts differ")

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
        "split": args.split,
        "test_accessed": False,
        "source_fasta": str(args.input_fasta),
        "source_fasta_sha256": sha256(args.input_fasta),
        "source_metadata_sha256": sha256(args.source_metadata),
        "source_proteins": source_count,
        "selection": "0 < full protein length < 511; no truncation",
        "normalization": "U/Z/O/B -> X; all other residues unchanged",
        "assignment": f"uint64_be(SHA256(accession)[0:8]) modulo {args.shards}",
        "hash_shards": args.shards,
        "eligible_proteins": eligible_count,
        "eligible_residues": eligible_residues,
        "excluded_long_or_empty_proteins": source_count - eligible_count,
        "sequences_with_rare_residue_normalization": rare_sequences,
        "index_file": index_path.name,
        "index_sha256": sha256(index_path),
        "shards": shard_rows,
    }
    temporary = args.output / "sequence_bundle_manifest.json.tmp"
    temporary.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    os.replace(temporary, args.output / "sequence_bundle_manifest.json")
    print(json.dumps({
        "status": "complete",
        "split": args.split,
        "eligible_proteins": eligible_count,
        "eligible_residues": eligible_residues,
        "compressed_bytes": sum(row["compressed_bytes"] for row in shard_rows),
    }))


if __name__ == "__main__":
    main()
