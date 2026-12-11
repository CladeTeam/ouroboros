"""Evaluate validation-locked feature/threshold pairs on test without search."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy import sparse

from evaluate_validation20 import is_aa_level, load_model


def sha256(path: Path, block_size: int = 8 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(block_size):
            digest.update(block)
    return digest.hexdigest()


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def write_tsv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


@torch.inference_mode()
def locked_predictions(
    model,
    activation_path: Path,
    unique_features: np.ndarray,
    concept_to_unique: np.ndarray,
    concept_thresholds: np.ndarray,
    maxima: np.ndarray,
    batch_size: int,
    device: torch.device,
) -> np.ndarray:
    activations = np.load(activation_path, mmap_mode="r")
    predictions = np.empty((len(activations), len(concept_thresholds)), dtype=np.bool_)
    feature_ids = torch.from_numpy(unique_features).to(device=device, dtype=torch.long)
    inverse = torch.from_numpy(concept_to_unique).to(device=device, dtype=torch.long)
    thresholds = torch.from_numpy(concept_thresholds).to(device=device, dtype=torch.float32)
    scales = torch.from_numpy(maxima[unique_features]).to(
        device=device, dtype=torch.float32
    ).clamp_min(1e-12)
    weights = model.encoder.weight.index_select(0, feature_ids)
    biases = model.encoder.bias.index_select(0, feature_ids)
    for start in range(0, len(activations), batch_size):
        x = torch.from_numpy(
            np.array(activations[start : start + batch_size], copy=True)
        ).to(device=device, dtype=torch.float32)
        features = torch.relu(F.linear(x - model.bias, weights, biases)) / scales
        selected = features.index_select(1, inverse)
        predictions[start : start + len(x)] = (selected > thresholds).cpu().numpy()
    return predictions


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--test-cache", type=Path, required=True)
    parser.add_argument("--selection-lock", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--activation-batch-size", type=int, default=2048)
    args = parser.parse_args()

    candidate_path = args.run_dir / "candidate.pt"
    lock_manifest_path = args.selection_lock / "lock_manifest.json"
    lock = json.loads(lock_manifest_path.read_text(encoding="utf-8"))
    cache_manifest_path = args.test_cache / "manifest.json"
    cache = json.loads(cache_manifest_path.read_text(encoding="utf-8"))
    if lock.get("status") != "complete" or lock.get("test_accessed") is not False:
        raise RuntimeError("selection lock is invalid")
    if cache.get("status") != "complete" or cache.get("source_split") != "test only":
        raise RuntimeError("test cache is incomplete or not test-only")
    if cache.get("test_accessed") is not True or cache.get("source_shards") != list(range(25, 50)):
        raise RuntimeError("expected the sealed test shards 25-49")
    if cache.get("selection_lock_id") != lock["lock_id"]:
        raise RuntimeError("test cache was not generated from this selection lock")
    if cache.get("selection_lock_manifest_sha256_before_test") != sha256(lock_manifest_path):
        raise RuntimeError("selection lock changed after test access")
    if lock["artifact_sha256"]["candidate_pt"] != sha256(candidate_path):
        raise RuntimeError("candidate checkpoint differs from the validation lock")

    selection_path = args.selection_lock / lock["files"]["selection"]
    maxima_path = args.selection_lock / lock["files"]["validation_feature_maxima"]
    if sha256(selection_path) != lock["artifact_sha256"]["locked_selection_tsv"]:
        raise RuntimeError("locked feature/concept/threshold table changed")
    if sha256(maxima_path) != lock["artifact_sha256"]["validation_feature_maxima_npy"]:
        raise RuntimeError("locked validation maxima changed")

    rows = read_tsv(selection_path)
    concept_names = (args.test_cache / "concept_names.txt").read_text(
        encoding="utf-8"
    ).splitlines()
    if len(rows) != 449 or [row["concept"] for row in rows] != concept_names:
        raise RuntimeError("test concepts do not align with the selection lock")
    if any((row["aa_level"] == "True") != is_aa_level(row["concept"]) for row in rows):
        raise RuntimeError("AA/residue concept classification changed")

    selected_features = np.asarray([int(row["feature"]) for row in rows], dtype=np.int64)
    concept_thresholds = np.asarray([float(row["threshold"]) for row in rows], dtype=np.float32)
    unique_features, concept_to_unique = np.unique(selected_features, return_inverse=True)
    maxima = np.load(maxima_path, allow_pickle=False)
    device = torch.device("cuda:0")
    model, config = load_model(candidate_path, device)
    if len(maxima) != int(config["dictionary_size"]):
        raise RuntimeError("validation maxima width does not match the SAE")

    positive_residues = np.zeros(449, dtype=np.int64)
    positive_domains = np.zeros(449, dtype=np.int64)
    tp_total = np.zeros(449, dtype=np.int64)
    fp_total = np.zeros(449, dtype=np.int64)
    domain_tp_total = np.zeros(449, dtype=np.int64)
    aa_level = np.asarray([row["aa_level"] == "True" for row in rows])

    for shard_id in cache["source_shards"]:
        shard = args.test_cache / f"shard_{shard_id}"
        labels = sparse.load_npz(shard / "labels_instances.npz").tocsr()
        predictions = locked_predictions(
            model,
            shard / "projected_fp16.npy",
            unique_features,
            concept_to_unique,
            concept_thresholds,
            maxima,
            args.activation_batch_size,
            device,
        )
        label_binary = labels.copy().astype(np.int8)
        label_binary.data[:] = 1
        positives = np.asarray(label_binary.sum(axis=0)).ravel().astype(np.int64)
        true_positives = np.asarray(label_binary.multiply(predictions).sum(axis=0)).ravel().astype(np.int64)
        predicted_positives = predictions.sum(axis=0, dtype=np.int64)
        positive_residues += positives
        tp_total += true_positives
        fp_total += predicted_positives - true_positives
        domain_tp_total[aa_level] += true_positives[aa_level]
        positive_domains[aa_level] += positives[aa_level]
        for concept in np.flatnonzero(~aa_level):
            column = labels.getcol(int(concept)).tocoo()
            if not len(column.data):
                continue
            domain_ids = np.unique(column.data)
            positive_domains[concept] += len(domain_ids)
            hit_ids = np.unique(column.data[predictions[column.row, concept]])
            domain_tp_total[concept] += len(hit_ids)
        print(
            json.dumps(
                {
                    "shard": shard_id,
                    "residues": labels.shape[0],
                    "unique_locked_features": len(unique_features),
                }
            ),
            flush=True,
        )

    precision = np.divide(
        tp_total,
        tp_total + fp_total,
        out=np.zeros(449, dtype=np.float64),
        where=(tp_total + fp_total) > 0,
    )
    recall = np.divide(
        domain_tp_total,
        positive_domains,
        out=np.zeros(449, dtype=np.float64),
        where=positive_domains > 0,
    )
    f1 = np.divide(
        2 * precision * recall,
        precision + recall,
        out=np.zeros(449, dtype=np.float64),
        where=(precision + recall) > 0,
    )
    output_rows = []
    for index, row in enumerate(rows):
        output_rows.append(
            {
                "concept": row["concept"],
                "eligible_validation": row["eligible"],
                "aa_level": row["aa_level"],
                "locked_feature": int(row["feature"]),
                "locked_threshold": float(row["threshold"]),
                "validation_precision": float(row["precision"]),
                "validation_domain_recall": float(row["domain_recall"]),
                "validation_f1": float(row["f1"]),
                "test_positive_residues": int(positive_residues[index]),
                "test_positive_domains": int(positive_domains[index]),
                "test_true_positive_residues": int(tp_total[index]),
                "test_false_positive_residues": int(fp_total[index]),
                "test_true_positive_domains": int(domain_tp_total[index]),
                "test_precision": float(precision[index]),
                "test_domain_recall": float(recall[index]),
                "test_f1": float(f1[index]),
                "test_minus_validation_f1": float(f1[index] - float(row["f1"])),
            }
        )
    eligible = np.asarray([row["eligible"] == "True" for row in rows])
    eligible_non_aa = eligible & ~aa_level
    summary = {
        "status": "complete",
        "run_name": args.run_dir.name,
        "selection_lock_id": lock["lock_id"],
        "selection_source": "full validation shards 0-24",
        "evaluation_source": "one-shot test shards 25-49",
        "selection_performed_on_test": False,
        "normalization_source": "locked full-validation feature maxima",
        "thresholds_changed_on_test": False,
        "concept_eligibility_changed_on_test": False,
        "test_proteins": cache["proteins"],
        "test_residues": cache["residues"],
        "concepts": 449,
        "eligible_concepts": int(eligible.sum()),
        "eligible_non_aa_concepts": int(eligible_non_aa.sum()),
        "unique_locked_features": int(len(unique_features)),
        "mean_test_f1": float(f1[eligible].mean()),
        "mean_test_f1_non_aa": float(f1[eligible_non_aa].mean()),
        "mean_validation_f1": float(np.asarray([float(row["f1"]) for row in rows])[eligible].mean()),
        "mean_validation_f1_non_aa": float(np.asarray([float(row["f1"]) for row in rows])[eligible_non_aa].mean()),
        "representation_randomization": cache["representation_randomization"],
        "test_accessed": True,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    result_path = args.output_dir / "locked_test_concepts.tsv"
    write_tsv(result_path, output_rows)
    summary["result_sha256"] = sha256(result_path)
    (args.output_dir / "manifest.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
