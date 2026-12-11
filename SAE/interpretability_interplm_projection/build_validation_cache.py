"""Build a sealed validation activation cache from Swiss-Prot validation.

This cache is deliberately small enough to reuse for candidate selection.  It
contains projected activations and official-parser labels for complete proteins
with length < 511.  No test shard is read.
"""

from __future__ import annotations

import argparse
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
CACHE_ROOT = WORK / "interpretability_interplm_projection/cache"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--scope", choices=("validation20", "validation_full"), default="validation20"
    )
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--sequence-batch-size", type=int, default=2)
    parser.add_argument("--shards", type=int, nargs="*")
    parser.add_argument(
        "--representation-shuffle-seed",
        type=int,
        help="Permute frozen protein-encoder/fc_p2t parameters before embedding.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    expected_shards = list(range(5)) if args.scope == "validation20" else list(range(25))
    if args.shards is None:
        args.shards = expected_shards
    if args.shards != expected_shards:
        raise ValueError(f"{args.scope} requires exactly shards {expected_shards}")
    if args.output_dir is None:
        args.output_dir = CACHE_ROOT / args.scope
    args.output_dir.mkdir(parents=True, exist_ok=True)

    metadata = json.loads((LABEL_ROOT / "valid/metadata.json").read_text())
    concept_indices = np.asarray(metadata["indices_of_concepts_to_keep"], dtype=np.int64)
    concept_names = (LABEL_ROOT / "valid/aa_concepts_columns.txt").read_text().splitlines()
    if len(concept_indices) != 449 or len(concept_names) != 449:
        raise RuntimeError("locked official-semantics vocabulary is not 449 columns")

    device = torch.device("cuda:0")
    embedder = FrozenProjectionEncoder(
        device, representation_shuffle_seed=args.representation_shuffle_seed
    )
    manifest: dict = {
        "status": "building",
        "purpose": (
            "20% validation candidate selection"
            if args.scope == "validation20"
            else "full validation final feature-concept-threshold lock"
        ),
        "scope": args.scope,
        "source_split": "validation only",
        "source_shards": args.shards,
        "length_rule": "0 < length < 511",
        "concepts": 449,
        "representation_randomization": embedder.randomization_info,
        "test_accessed": False,
        "shards": [],
    }
    (args.output_dir / "concept_names.txt").write_text("\n".join(concept_names), encoding="utf-8")

    for shard_id in args.shards:
        started = time.time()
        source = LABEL_ROOT / f"shard_{shard_id}"
        proteins = pd.read_csv(source / "protein_data.tsv", sep="\t", dtype=str).fillna("")
        lengths = proteins["Length"].astype(int).to_numpy()
        labels_all = sparse.load_npz(source / "aa_concepts.npz").tocsr()
        if labels_all.shape[0] != int(lengths.sum()):
            raise RuntimeError(f"shard {shard_id}: label rows do not match protein lengths")
        labels_all = labels_all[:, concept_indices]

        eligible_indices = np.flatnonzero((lengths > 0) & (lengths < 511))
        eligible_residues = int(lengths[eligible_indices].sum())
        shard_out = args.output_dir / f"shard_{shard_id}"
        shard_out.mkdir(parents=True, exist_ok=True)
        activation_path = shard_out / "projected_fp16.npy"
        activation_memmap = open_memmap(
            activation_path,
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
                source_start, source_end = int(offsets[protein_index]), int(offsets[protein_index + 1])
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
    (args.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
