"""Build the one-shot test representation cache without fitting any choices."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from numpy.lib.format import open_memmap
from scipy import sparse

from train_screen import FrozenProjectionEncoder, WORK


LABEL_ROOT = WORK / "interplm_data/swissprot_50k"


def sha256(path: Path, block_size: int = 8 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(block_size):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--selection-lock", type=Path, required=True)
    parser.add_argument("--sequence-batch-size", type=int, default=4)
    parser.add_argument("--representation-shuffle-seed", type=int)
    args = parser.parse_args()

    lock_manifest_path = args.selection_lock / "lock_manifest.json"
    lock = json.loads(lock_manifest_path.read_text(encoding="utf-8"))
    if lock.get("status") != "complete" or lock.get("test_accessed") is not False:
        raise RuntimeError("selection lock is incomplete or already contaminated")
    expected_random = args.representation_shuffle_seed is not None
    lock_random = lock.get("representation_randomization", {})
    if lock_random.get("randomized") is not expected_random:
        raise RuntimeError("test representation path does not match the selection lock")
    if expected_random and lock_random.get("seed") != args.representation_shuffle_seed:
        raise RuntimeError("test randomization seed does not match the selection lock")

    valid_metadata = json.loads((LABEL_ROOT / "valid/metadata.json").read_text())
    test_metadata = json.loads((LABEL_ROOT / "test/metadata.json").read_text())
    expected_shards = list(range(25, 50))
    if test_metadata["shard_source"] != expected_shards:
        raise RuntimeError("test metadata does not contain the expected sealed shards 25-49")
    if valid_metadata["indices_of_concepts_to_keep"] != test_metadata["indices_of_concepts_to_keep"]:
        raise RuntimeError("validation/test official concept indices differ")
    concept_indices = np.asarray(test_metadata["indices_of_concepts_to_keep"], dtype=np.int64)
    concept_names = (LABEL_ROOT / "test/aa_concepts_columns.txt").read_text().splitlines()
    locked_names = (args.selection_lock / "locked_feature_concept_threshold.tsv").read_text(
        encoding="utf-8"
    ).splitlines()[1:]
    locked_names = [line.split("\t", 1)[0] for line in locked_names]
    if len(concept_indices) != 449 or concept_names != locked_names:
        raise RuntimeError("test vocabulary does not exactly match the locked 449 concepts")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")
    embedder = FrozenProjectionEncoder(
        device, representation_shuffle_seed=args.representation_shuffle_seed
    )
    manifest: dict = {
        "status": "building",
        "purpose": "one-shot locked test evaluation cache; no feature or threshold fitting",
        "source_split": "test only",
        "source_shards": expected_shards,
        "length_rule": "0 < length < 511",
        "concepts": 449,
        "selection_lock_id": lock["lock_id"],
        "selection_lock_manifest_sha256_before_test": sha256(lock_manifest_path),
        "representation_randomization": embedder.randomization_info,
        "test_accessed": True,
        "shards": [],
    }
    (args.output_dir / "concept_names.txt").write_text(
        "\n".join(concept_names), encoding="utf-8"
    )

    for shard_id in expected_shards:
        started = time.time()
        source = LABEL_ROOT / f"shard_{shard_id}"
        proteins = pd.read_csv(source / "protein_data.tsv", sep="\t", dtype=str).fillna("")
        if set(proteins["split"].unique()) != {"test"}:
            raise RuntimeError(f"shard {shard_id} is not exclusively test data")
        lengths = proteins["Length"].astype(int).to_numpy()
        labels_all = sparse.load_npz(source / "aa_concepts.npz").tocsr()
        if labels_all.shape[0] != int(lengths.sum()):
            raise RuntimeError(f"shard {shard_id}: label rows do not match protein lengths")
        labels_all = labels_all[:, concept_indices]

        eligible_indices = np.flatnonzero((lengths > 0) & (lengths < 511))
        eligible_residues = int(lengths[eligible_indices].sum())
        shard_out = args.output_dir / f"shard_{shard_id}"
        shard_out.mkdir(parents=True, exist_ok=True)
        activation_memmap = open_memmap(
            shard_out / "projected_fp16.npy",
            mode="w+",
            dtype=np.float16,
            shape=(eligible_residues, 1024),
        )

        offsets = np.concatenate([[0], np.cumsum(lengths)])
        label_parts = []
        output_rows = []
        write_at = 0
        for batch_start in range(0, len(eligible_indices), args.sequence_batch_size):
            batch_indices = eligible_indices[batch_start : batch_start + args.sequence_batch_size]
            sequences = proteins.iloc[batch_indices]["Sequence"].tolist()
            activations = embedder.project(sequences).numpy()
            expected = int(sum(len(sequence) for sequence in sequences))
            if len(activations) != expected:
                raise RuntimeError(f"shard {shard_id}: activation count mismatch")
            activation_memmap[write_at : write_at + expected] = activations
            local = write_at
            for protein_index, sequence in zip(batch_indices, sequences):
                length = len(sequence)
                source_start = int(offsets[protein_index])
                source_end = int(offsets[protein_index + 1])
                label_parts.append(labels_all[source_start:source_end])
                row = proteins.iloc[protein_index]
                output_rows.append(
                    {
                        "Entry": row["Entry"],
                        "Length": length,
                        "activation_start": local,
                        "activation_end_exclusive": local + length,
                        "source_protein_index": int(protein_index),
                    }
                )
                local += length
            write_at += expected
        activation_memmap.flush()
        if write_at != eligible_residues:
            raise RuntimeError(f"shard {shard_id}: incomplete activation cache")

        labels = sparse.vstack(label_parts, format="csr")
        if labels.shape != (eligible_residues, 449):
            raise RuntimeError(f"shard {shard_id}: filtered label shape mismatch {labels.shape}")
        sparse.save_npz(shard_out / "labels_instances.npz", labels, compressed=True)
        pd.DataFrame(output_rows).to_csv(shard_out / "proteins.tsv", sep="\t", index=False)
        item = {
            "shard": shard_id,
            "proteins": len(eligible_indices),
            "residues": eligible_residues,
            "activation_shape": [eligible_residues, 1024],
            "label_shape": list(labels.shape),
            "seconds": time.time() - started,
        }
        manifest["shards"].append(item)
        print(json.dumps(item), flush=True)

    manifest["status"] = "complete"
    manifest["proteins"] = sum(item["proteins"] for item in manifest["shards"])
    manifest["residues"] = sum(item["residues"] for item in manifest["shards"])
    (args.output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
