"""Recompute locked metrics on validation and verify evaluator equivalence."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from scipy import sparse

from evaluate_locked_test import locked_predictions
from evaluate_validation20 import load_model


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--validation-cache", type=Path, required=True)
    parser.add_argument("--selection-lock", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    cache = json.loads((args.validation_cache / "manifest.json").read_text())
    lock = json.loads((args.selection_lock / "lock_manifest.json").read_text())
    if cache.get("source_split") != "validation only" or cache.get("source_shards") != list(range(25)):
        raise RuntimeError("audit requires the complete validation cache")
    rows = read_tsv(args.selection_lock / lock["files"]["selection"])
    selected = np.asarray([int(row["feature"]) for row in rows], dtype=np.int64)
    thresholds = np.asarray([float(row["threshold"]) for row in rows], dtype=np.float32)
    unique_features, inverse = np.unique(selected, return_inverse=True)
    maxima = np.load(args.selection_lock / lock["files"]["validation_feature_maxima"], allow_pickle=False)
    aa = np.asarray([row["aa_level"] == "True" for row in rows])
    model, _ = load_model(args.run_dir / "candidate.pt", torch.device("cuda:0"))
    tp = np.zeros(449, dtype=np.int64)
    fp = np.zeros(449, dtype=np.int64)
    domains = np.zeros(449, dtype=np.int64)
    domain_tp = np.zeros(449, dtype=np.int64)
    for shard_id in cache["source_shards"]:
        shard = args.validation_cache / f"shard_{shard_id}"
        labels = sparse.load_npz(shard / "labels_instances.npz").tocsr()
        predictions = locked_predictions(
            model, shard / "projected_fp16.npy", unique_features, inverse,
            thresholds, maxima, 2048, torch.device("cuda:0")
        )
        binary = labels.copy().astype(np.int8)
        binary.data[:] = 1
        positives = np.asarray(binary.sum(axis=0)).ravel().astype(np.int64)
        shard_tp = np.asarray(binary.multiply(predictions).sum(axis=0)).ravel().astype(np.int64)
        tp += shard_tp
        fp += predictions.sum(axis=0, dtype=np.int64) - shard_tp
        domains[aa] += positives[aa]
        domain_tp[aa] += shard_tp[aa]
        for concept in np.flatnonzero(~aa):
            column = labels.getcol(int(concept)).tocoo()
            if len(column.data):
                domains[concept] += len(np.unique(column.data))
                domain_tp[concept] += len(np.unique(column.data[predictions[column.row, concept]]))
    precision = np.divide(tp, tp + fp, out=np.zeros(449), where=(tp + fp) > 0)
    recall = np.divide(domain_tp, domains, out=np.zeros(449), where=domains > 0)
    f1 = np.divide(2 * precision * recall, precision + recall, out=np.zeros(449), where=(precision + recall) > 0)
    expected_precision = np.asarray([float(row["precision"]) for row in rows])
    expected_recall = np.asarray([float(row["domain_recall"]) for row in rows])
    expected_f1 = np.asarray([float(row["f1"]) for row in rows])
    result = {
        "status": "complete",
        "purpose": "locked evaluator equivalence audit on validation",
        "run_name": args.run_dir.name,
        "lock_id": lock["lock_id"],
        "max_abs_precision_difference": float(np.max(np.abs(precision - expected_precision))),
        "max_abs_recall_difference": float(np.max(np.abs(recall - expected_recall))),
        "max_abs_f1_difference": float(np.max(np.abs(f1 - expected_f1))),
        "tolerance": 1e-6,
        "passed": bool(
            np.max(np.abs(precision - expected_precision)) < 1e-6
            and np.max(np.abs(recall - expected_recall)) < 1e-6
            and np.max(np.abs(f1 - expected_f1)) < 1e-6
        ),
        "test_accessed_by_audit": False,
    }
    if not result["passed"]:
        raise RuntimeError(json.dumps(result, indent=2))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
