"""Build validation-only protein-level targets for decoder-SAE selection.

The cache joins the exact 21,045 length-eligible validation accessions used by
the protein-only generation bundle to the official 449 per-residue concepts.
It never opens the test split.  The fixed development subset is selected by
uint64_be(SHA256(accession)[0:8]) modulo 5 == 0.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse


def sha256(path: Path, block_size: int = 8 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(block_size):
            digest.update(block)
    return digest.hexdigest()


def is_aa_level(name: str) -> bool:
    return any(
        token in name
        for token in (
            "Active site",
            "Cofactor",
            "Glycosylation",
            "Modified residue",
            "amino_acid",
            "Disulfide bond",
        )
    )


def read_eligible_index(path: Path) -> dict[int, dict[str, str]]:
    with gzip.open(path, "rt", encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    by_source: dict[int, dict[str, str]] = {}
    for row in rows:
        source_index = int(row["source_index"])
        if source_index in by_source:
            raise RuntimeError(f"duplicate source_index {source_index}")
        by_source[source_index] = row
    return by_source


def dev20(accession: str) -> bool:
    value = int.from_bytes(hashlib.sha256(accession.encode("utf-8")).digest()[:8], "big")
    return value % 5 == 0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--label-root", type=Path, required=True)
    parser.add_argument("--sequence-bundle", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    bundle_manifest_path = args.sequence_bundle / "sequence_bundle_manifest.json"
    bundle_manifest = json.loads(bundle_manifest_path.read_text(encoding="utf-8"))
    if (
        bundle_manifest.get("status") != "complete"
        or bundle_manifest.get("split") != "validation"
        or bundle_manifest.get("test_accessed") is not False
    ):
        raise RuntimeError("sequence bundle is not a sealed validation-only bundle")
    if bundle_manifest.get("eligible_proteins") != 21_045:
        raise RuntimeError("unexpected eligible validation protein count")

    metadata_path = args.label_root / "valid" / "metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata.get("n_proteins") != 25_000 or metadata.get("n_concepts") != 449:
        raise RuntimeError("unexpected official validation metadata")
    source_shards = list(metadata["shard_source"])
    if source_shards != list(range(25)):
        raise RuntimeError("validation target cache requires exactly source shards 0..24")
    concept_indices = np.asarray(metadata["indices_of_concepts_to_keep"], dtype=np.int64)
    concept_names = (args.label_root / "valid" / "aa_concepts_columns.txt").read_text(
        encoding="utf-8"
    ).splitlines()
    if len(concept_indices) != 449 or len(concept_names) != 449:
        raise RuntimeError("official concept vocabulary is not exactly 449 columns")

    eligible = read_eligible_index(args.sequence_bundle / bundle_manifest["index_file"])
    all_rows: list[dict[str, object]] = []
    presence_parts: list[sparse.csr_matrix] = []
    positive_residues = np.zeros(449, dtype=np.int64)
    positive_domains = np.zeros(449, dtype=np.int64)
    positive_residues_validation20 = np.zeros(449, dtype=np.int64)
    positive_domains_validation20 = np.zeros(449, dtype=np.int64)
    aa_level = np.asarray([is_aa_level(name) for name in concept_names], dtype=bool)
    global_source_index = 0

    for shard_id in source_shards:
        shard = args.label_root / f"shard_{shard_id}"
        proteins = pd.read_csv(shard / "protein_data.tsv", sep="\t", dtype=str).fillna("")
        lengths = proteins["Length"].astype(int).to_numpy()
        labels = sparse.load_npz(shard / "aa_concepts.npz").tocsr()[:, concept_indices]
        if labels.shape[0] != int(lengths.sum()) or labels.shape[1] != 449:
            raise RuntimeError(f"shard {shard_id}: label shape mismatch {labels.shape}")
        offsets = np.concatenate(([0], np.cumsum(lengths, dtype=np.int64)))
        local_indices = [
            local_index
            for local_index in range(len(proteins))
            if global_source_index + local_index in eligible
        ]
        if not local_indices:
            global_source_index += len(proteins)
            continue

        residue_parts = [labels[offsets[i] : offsets[i + 1]] for i in local_indices]
        selected_labels = sparse.vstack(residue_parts, format="csr")
        binary = selected_labels.copy().astype(np.int32)
        binary.data[:] = 1
        positive_residues += np.asarray(binary.sum(axis=0)).ravel().astype(np.int64)

        validation20_parts = [
            part
            for local_index, part in zip(local_indices, residue_parts)
            if dev20(str(proteins.iloc[local_index]["Entry"]))
        ]
        if validation20_parts:
            validation20_labels = sparse.vstack(validation20_parts, format="csr")
            validation20_binary = validation20_labels.copy().astype(np.int32)
            validation20_binary.data[:] = 1
            positive_residues_validation20 += np.asarray(
                validation20_binary.sum(axis=0)
            ).ravel().astype(np.int64)
        else:
            validation20_labels = sparse.csr_matrix((0, 449), dtype=selected_labels.dtype)

        for concept in np.flatnonzero(~aa_level):
            values = selected_labels.getcol(int(concept)).data
            if len(values):
                positive_domains[concept] += len(np.unique(values))
            validation20_values = validation20_labels.getcol(int(concept)).data
            if len(validation20_values):
                positive_domains_validation20[concept] += len(np.unique(validation20_values))

        selected_lengths = lengths[local_indices]
        protein_row = np.repeat(np.arange(len(local_indices), dtype=np.int32), selected_lengths)
        residue_col = np.arange(int(selected_lengths.sum()), dtype=np.int64)
        incidence = sparse.csr_matrix(
            (np.ones(len(residue_col), dtype=np.int8), (protein_row, residue_col)),
            shape=(len(local_indices), len(residue_col)),
        )
        protein_presence = incidence.dot(binary).tocsr()
        protein_presence.data[:] = 1
        protein_presence.eliminate_zeros()
        presence_parts.append(protein_presence.astype(np.int8))

        for local_index in local_indices:
            source_index = global_source_index + local_index
            source = eligible[source_index]
            row = proteins.iloc[local_index]
            accession = str(row["Entry"])
            sequence = str(row["Sequence"]).replace("U", "X").replace("Z", "X").replace("O", "X").replace("B", "X")
            if accession != source["accession"]:
                raise RuntimeError(f"source-index accession mismatch at {source_index}")
            if len(sequence) != int(source["length"]):
                raise RuntimeError(f"source-index length mismatch at {source_index}")
            if hashlib.sha256(sequence.encode("ascii")).hexdigest() != source["normalized_sequence_sha256"]:
                raise RuntimeError(f"source-index sequence hash mismatch at {source_index}")
            all_rows.append(
                {
                    "accession": accession,
                    "source_index": source_index,
                    "length": len(sequence),
                    "hash_shard": int(source["hash_shard"]),
                    "validation20": dev20(accession),
                }
            )
        global_source_index += len(proteins)

    if global_source_index != 25_000:
        raise RuntimeError(f"expected 25,000 source proteins, observed {global_source_index}")
    if len(all_rows) != 21_045 or len(all_rows) != len(eligible):
        raise RuntimeError(f"eligible join incomplete: {len(all_rows)}")
    protein_concepts = sparse.vstack(presence_parts, format="csr")
    if protein_concepts.shape != (21_045, 449):
        raise RuntimeError(f"protein concept matrix has wrong shape {protein_concepts.shape}")
    positive_domains[aa_level] = positive_residues[aa_level]
    positive_domains_validation20[aa_level] = positive_residues_validation20[aa_level]
    official_eligible = (positive_domains > 10) | (positive_residues > 1_500)
    validation20_eligible = (positive_domains_validation20 > 10) | (positive_residues_validation20 > 1_500)

    args.output.mkdir(parents=True, exist_ok=True)
    proteins_path = args.output / "proteins.tsv"
    concepts_path = args.output / "protein_concepts.npz"
    names_path = args.output / "concept_names.txt"
    metadata_out = args.output / "concept_metadata.tsv"
    pd.DataFrame(all_rows).to_csv(proteins_path, sep="\t", index=False)
    sparse.save_npz(concepts_path, protein_concepts, compressed=True)
    names_path.write_text("\n".join(concept_names) + "\n", encoding="utf-8")
    pd.DataFrame(
        {
            "concept": concept_names,
            "aa_level": aa_level,
            "positive_residues": positive_residues,
            "positive_domains": positive_domains,
            "official_eligible": official_eligible,
            "positive_residues_validation20": positive_residues_validation20,
            "positive_domains_validation20": positive_domains_validation20,
            "validation20_eligible": validation20_eligible,
            "positive_proteins_full": np.asarray(protein_concepts.sum(axis=0)).ravel(),
            "positive_proteins_validation20": np.asarray(
                protein_concepts[np.asarray([bool(row["validation20"]) for row in all_rows])].sum(axis=0)
            ).ravel(),
        }
    ).to_csv(metadata_out, sep="\t", index=False)

    manifest = {
        "status": "complete",
        "purpose": "decoder-SAE validation-only protein-level official concept targets",
        "source_split": "validation only",
        "test_accessed": False,
        "length_rule": "0 < full protein length < 511; no truncation",
        "concepts": 449,
        "proteins": 21_045,
        "validation20_rule": "uint64_be(SHA256(accession)[0:8]) modulo 5 == 0",
        "validation20_proteins": int(sum(bool(row["validation20"]) for row in all_rows)),
        "official_eligibility_rule": "positive_domains > 10 OR positive_residues > 1500; AA-level domains equal residues",
        "official_eligible_concepts": int(official_eligible.sum()),
        "official_eligible_non_aa_concepts": int((official_eligible & ~aa_level).sum()),
        "validation20_eligible_concepts": int(validation20_eligible.sum()),
        "validation20_eligible_non_aa_concepts": int((validation20_eligible & ~aa_level).sum()),
        "sequence_bundle_manifest_sha256": sha256(bundle_manifest_path),
        "official_validation_metadata_sha256": sha256(metadata_path),
        "files": {
            "proteins_tsv": {"path": proteins_path.name, "sha256": sha256(proteins_path)},
            "protein_concepts_npz": {"path": concepts_path.name, "sha256": sha256(concepts_path)},
            "concept_names_txt": {"path": names_path.name, "sha256": sha256(names_path)},
            "concept_metadata_tsv": {"path": metadata_out.name, "sha256": sha256(metadata_out)},
        },
    }
    manifest_path = args.output / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
