"""Build protein-level test truth for the already locked 449-concept inventory.

This program is permitted only by REAL_ONLY_LOCKED_TEST_AUTHORIZATION_2026-09-15.json.
It never recomputes concept eligibility and never selects a feature or threshold.
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

ROOT = Path(__file__).resolve().parent
WORKSPACE = ROOT.parent
AUTH = ROOT / "REAL_ONLY_LOCKED_TEST_AUTHORIZATION_2026-09-15.json"
BUNDLE = ROOT / "local_test_bundle_v1" / "data" / "eligible_sequences"
LABEL_ROOT = WORKSPACE / "interplm_data" / "swissprot_50k"
VALID_TARGETS = ROOT / "cache" / "validation_protein_concepts_v2"
OUTPUT = ROOT / "cache" / "test_protein_concepts_locked449_v1"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_index(path: Path) -> dict[int, dict[str, str]]:
    with gzip.open(path, "rt", encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    result = {int(row["source_index"]): row for row in rows}
    if len(result) != len(rows):
        raise RuntimeError("duplicate source index in test sequence bundle")
    return result


def main() -> None:
    if OUTPUT.exists():
        raise RuntimeError(f"test target cache already exists: {OUTPUT}")
    auth = json.loads(AUTH.read_text(encoding="utf-8"))
    bundle_path = BUNDLE / "sequence_bundle_manifest.json"
    bundle = json.loads(bundle_path.read_text(encoding="utf-8"))
    validation_manifest = json.loads((VALID_TARGETS / "manifest.json").read_text(encoding="utf-8"))
    if (auth.get("status") != "frozen_before_test_label_access"
            or auth.get("allow_test_label_access") is not True
            or auth.get("allow_test_feature_selection") is not False
            or auth["test_target_builder_sha256"] != sha256(Path(__file__))
            or auth["test_sequence_bundle_manifest_sha256"] != sha256(bundle_path)):
        raise RuntimeError("locked-test authorization does not match target builder or sequence bundle")
    if (bundle.get("status") != "complete" or bundle.get("split") != "test"
            or bundle.get("eligible_proteins") != 20_897):
        raise RuntimeError("test sequence bundle is incomplete")
    if (validation_manifest.get("status") != "complete"
            or validation_manifest.get("concepts") != 449
            or validation_manifest.get("official_eligible_concepts") != 335):
        raise RuntimeError("frozen validation concept inventory is invalid")

    metadata_path = LABEL_ROOT / "test" / "metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    source_shards = list(metadata["shard_source"])
    if (metadata.get("n_proteins") != 25_000 or metadata.get("n_concepts") != 449
            or source_shards != list(range(25, 50))):
        raise RuntimeError("official test label metadata has an unexpected scope")
    concept_indices = np.asarray(metadata["indices_of_concepts_to_keep"], dtype=np.int64)
    test_names_path = LABEL_ROOT / "test" / "aa_concepts_columns.txt"
    validation_names_path = VALID_TARGETS / "concept_names.txt"
    concept_names = test_names_path.read_text(encoding="utf-8").splitlines()
    validation_names = validation_names_path.read_text(encoding="utf-8").splitlines()
    if len(concept_indices) != 449 or concept_names != validation_names:
        raise RuntimeError("test concept order differs from the validation-locked 449 vocabulary")

    eligible = read_index(BUNDLE / bundle["index_file"])
    all_rows: list[dict] = []
    presence_parts = []
    global_source_index = 0
    for shard_id in source_shards:
        shard = LABEL_ROOT / f"shard_{shard_id}"
        proteins = pd.read_csv(shard / "protein_data.tsv", sep="\t", dtype=str).fillna("")
        lengths = proteins["Length"].astype(int).to_numpy()
        labels = sparse.load_npz(shard / "aa_concepts.npz").tocsr()[:, concept_indices]
        if labels.shape != (int(lengths.sum()), 449):
            raise RuntimeError(f"test label shape mismatch in source shard {shard_id}")
        offsets = np.concatenate(([0], np.cumsum(lengths, dtype=np.int64)))
        local_indices = [i for i in range(len(proteins)) if global_source_index + i in eligible]
        if local_indices:
            residue_parts = [labels[offsets[i]:offsets[i + 1]] for i in local_indices]
            selected = sparse.vstack(residue_parts, format="csr")
            selected.data[:] = 1
            selected.eliminate_zeros()
            selected_lengths = lengths[local_indices]
            protein_row = np.repeat(np.arange(len(local_indices), dtype=np.int32), selected_lengths)
            residue_col = np.arange(int(selected_lengths.sum()), dtype=np.int64)
            incidence = sparse.csr_matrix(
                (np.ones(len(residue_col), dtype=np.int8), (protein_row, residue_col)),
                shape=(len(local_indices), len(residue_col)),
            )
            presence = incidence.dot(selected.astype(np.int8)).tocsr()
            presence.data[:] = 1
            presence.eliminate_zeros()
            presence_parts.append(presence.astype(np.int8))
            for local_index in local_indices:
                source_index = global_source_index + local_index
                source = eligible[source_index]
                row = proteins.iloc[local_index]
                accession = str(row["Entry"])
                sequence = str(row["Sequence"]).translate(str.maketrans({aa: "X" for aa in "UZOB"}))
                if (accession != source["accession"] or len(sequence) != int(source["length"])
                        or hashlib.sha256(sequence.encode("ascii")).hexdigest()
                        != source["normalized_sequence_sha256"]):
                    raise RuntimeError(f"test sequence-label join mismatch at source index {source_index}")
                all_rows.append({
                    "accession": accession, "source_index": source_index,
                    "length": len(sequence), "hash_shard": int(source["hash_shard"]),
                })
        global_source_index += len(proteins)
    if global_source_index != 25_000 or len(all_rows) != 20_897 or len(eligible) != 20_897:
        raise RuntimeError("test label join did not cover the expected source/eligible proteins")
    truth = sparse.vstack(presence_parts, format="csr")
    if truth.shape != (20_897, 449):
        raise RuntimeError(f"test protein-concept truth has wrong shape: {truth.shape}")

    OUTPUT.mkdir(parents=True)
    proteins_path = OUTPUT / "proteins.tsv"
    truth_path = OUTPUT / "protein_concepts.npz"
    names_path = OUTPUT / "concept_names.txt"
    metadata_out = OUTPUT / "concept_metadata.tsv"
    pd.DataFrame(all_rows).to_csv(proteins_path, sep="\t", index=False)
    sparse.save_npz(truth_path, truth, compressed=True)
    names_path.write_text("\n".join(concept_names) + "\n", encoding="utf-8")
    validation_concepts = pd.read_csv(VALID_TARGETS / "concept_metadata.tsv", sep="\t")
    if validation_concepts["concept"].astype(str).tolist() != concept_names:
        raise RuntimeError("validation metadata concept order differs from locked names")
    validation_concepts = validation_concepts.copy()
    validation_concepts["positive_proteins_test"] = np.asarray(truth.sum(axis=0)).ravel()
    validation_concepts.to_csv(metadata_out, sep="\t", index=False)
    manifest = {
        "status": "complete", "purpose": "locked real-decoder test protein-level truth",
        "source_split": "test only", "test_sequence_accessed": True,
        "test_labels_accessed": True, "test_biology_metrics_computed": False,
        "test_feature_selection_performed": False,
        "proteins": 20_897, "concepts": 449,
        "concept_eligibility_source": "validation lock only; no test eligibility filtering",
        "locked_eligible_concepts": 335,
        "sequence_bundle_manifest_sha256": sha256(bundle_path),
        "official_test_metadata_sha256": sha256(metadata_path),
        "test_concept_names_sha256": sha256(test_names_path),
        "validation_concept_names_sha256": sha256(validation_names_path),
        "authorization_sha256": sha256(AUTH),
        "builder_sha256": sha256(Path(__file__)),
        "files": {
            "proteins": {"path": proteins_path.name, "sha256": sha256(proteins_path)},
            "truth": {"path": truth_path.name, "sha256": sha256(truth_path)},
            "names": {"path": names_path.name, "sha256": sha256(names_path)},
            "metadata": {"path": metadata_out.name, "sha256": sha256(metadata_out)},
        },
    }
    (OUTPUT / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps({key: manifest[key] for key in (
        "status", "proteins", "concepts", "locked_eligible_concepts",
        "test_labels_accessed", "test_feature_selection_performed",
    )}), flush=True)


if __name__ == "__main__":
    main()
