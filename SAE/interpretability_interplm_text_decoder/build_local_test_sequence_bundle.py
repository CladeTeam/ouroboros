"""Package test FASTA sequences only, with no annotation or target access."""

from __future__ import annotations

import gzip
import hashlib
import json
import os
from pathlib import Path

from build_eval_sequence_bundle import ALLOWED, RARE_TO_X, fasta_records, sha256

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent / "interplm_data" / "swissprot_50k_corrected" / "test.fasta"
OUTPUT = ROOT / "local_test_bundle_v1" / "data" / "eligible_sequences"
ADDENDUM = ROOT / "TEST_TOKEN_ONLY_ACCESS_ADDENDUM_2026-09-14.json"
SHARDS = 8


def main() -> None:
    if OUTPUT.exists():
        raise RuntimeError(f"test sequence bundle already exists: {OUTPUT}")
    addendum = json.loads(ADDENDUM.read_text(encoding="utf-8"))
    if (addendum.get("status") != "frozen_before_test_sequence_content_access"
            or addendum.get("test_labels_accessed") is not False):
        raise RuntimeError("test sequence-only access addendum is invalid")
    if not SOURCE.is_file():
        raise FileNotFoundError(SOURCE)
    sequence_dir = OUTPUT / "sequences"
    sequence_dir.mkdir(parents=True)
    raw_files = []
    compressed_files = []
    content_hashes = [hashlib.sha256() for _ in range(SHARDS)]
    counts = [0] * SHARDS
    residues = [0] * SHARDS
    for shard in range(SHARDS):
        raw = (sequence_dir / f"eligible_{shard:03d}.fasta.gz").open("wb")
        zipped = gzip.GzipFile(filename="", mode="wb", fileobj=raw, compresslevel=6, mtime=0)
        raw_files.append(raw)
        compressed_files.append(zipped)
    index_path = OUTPUT / "eligible_index.tsv.gz"
    index_raw = index_path.open("wb")
    index_gzip = gzip.GzipFile(filename="", mode="wb", fileobj=index_raw, compresslevel=6, mtime=0)
    index_gzip.write(b"accession\tsource_index\tlength\thash_shard\tnormalized_sequence_sha256\n")
    source_count = eligible = eligible_residues = rare_sequences = 0
    seen: set[str] = set()
    try:
        for source_index, (accession, raw_sequence) in enumerate(fasta_records(SOURCE)):
            source_count += 1
            if accession in seen:
                raise RuntimeError(f"duplicate test FASTA accession: {accession}")
            seen.add(accession)
            if not 0 < len(raw_sequence) < 511:
                continue
            sequence = raw_sequence.translate(RARE_TO_X)
            if set(sequence) - ALLOWED:
                raise RuntimeError(f"unsupported test amino acid: {accession}")
            rare_sequences += sequence != raw_sequence
            shard = int.from_bytes(hashlib.sha256(accession.encode("utf-8")).digest()[:8], "big") % SHARDS
            record = f">{accession}\n{sequence}\n".encode("ascii")
            compressed_files[shard].write(record)
            content_hashes[shard].update(record)
            counts[shard] += 1
            residues[shard] += len(sequence)
            digest = hashlib.sha256(sequence.encode("ascii")).hexdigest()
            index_gzip.write(f"{accession}\t{source_index}\t{len(sequence)}\t{shard}\t{digest}\n".encode("ascii"))
            eligible += 1
            eligible_residues += len(sequence)
    finally:
        index_gzip.close()
        index_raw.close()
        for zipped, raw in zip(compressed_files, raw_files):
            zipped.close()
            raw.close()
    if source_count != 25_000:
        raise RuntimeError(f"expected 25,000 test sequences, found {source_count}")
    shards = []
    for shard in range(SHARDS):
        path = sequence_dir / f"eligible_{shard:03d}.fasta.gz"
        shards.append({
            "shard": shard, "file": f"sequences/{path.name}",
            "proteins": counts[shard], "residues": residues[shard],
            "compressed_bytes": path.stat().st_size,
            "compressed_sha256": sha256(path),
            "decompressed_content_sha256": content_hashes[shard].hexdigest(),
        })
    manifest = {
        "status": "complete", "split": "test", "test_sequence_accessed": True,
        "test_labels_accessed": False, "test_biology_metrics_computed": False,
        "test_feature_selection_performed": False,
        "test_access_addendum_sha256": sha256(ADDENDUM),
        "builder_sha256": sha256(Path(__file__)),
        "source_fasta": str(SOURCE), "source_fasta_sha256": sha256(SOURCE),
        "source_proteins": source_count,
        "selection": "0 < full protein length < 511; no truncation",
        "normalization": "U/Z/O/B -> X; all other residues unchanged",
        "assignment": "uint64_be(SHA256(accession)[0:8]) modulo 8",
        "hash_shards": SHARDS, "eligible_proteins": eligible,
        "eligible_residues": eligible_residues,
        "excluded_long_or_empty_proteins": source_count - eligible,
        "sequences_with_rare_residue_normalization": rare_sequences,
        "index_file": index_path.name, "index_sha256": sha256(index_path),
        "shards": shards,
    }
    temporary = OUTPUT / "sequence_bundle_manifest.json.tmp"
    temporary.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    os.replace(temporary, OUTPUT / "sequence_bundle_manifest.json")
    print(json.dumps({key: manifest[key] for key in (
        "status", "split", "source_proteins", "eligible_proteins",
        "eligible_residues", "excluded_long_or_empty_proteins",
        "test_labels_accessed",
    )}), flush=True)


if __name__ == "__main__":
    main()
