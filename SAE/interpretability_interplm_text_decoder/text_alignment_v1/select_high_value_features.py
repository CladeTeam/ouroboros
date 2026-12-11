#!/usr/bin/env python3
"""Freeze high-value real-SAE features and validation examples for Levels 2/4.

Selection deliberately does not read decoded text, text-rule matches, token-level
activation curves, or test artifacts.  It only applies the prespecified filter to
the already locked full-validation feature--concept table, then ranks proteins by
their already cached per-protein feature maximum.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse


EXPECTED_PROTEINS = 21_045
EXPECTED_CONCEPTS = 449
EXPECTED_ROWS = 81
EXPECTED_FEATURES = 57
CASES_PER_FEATURE = 12


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=path.name, suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(payload, handle, indent=2, ensure_ascii=False)
            handle.write("\n")
        os.replace(tmp_name, path)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise


def atomic_tsv(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=path.name, suffix=".tmp", dir=path.parent)
    os.close(fd)
    tmp = Path(tmp_name)
    try:
        frame.to_csv(tmp, sep="\t", index=False, lineterminator="\n")
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def atomic_npz(path: Path, **arrays: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=path.name, suffix=".npz", dir=path.parent)
    os.close(fd)
    tmp = Path(tmp_name)
    try:
        np.savez_compressed(tmp, **arrays)
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def parse_bool(series: pd.Series) -> pd.Series:
    values = series.astype(str).str.lower()
    if not values.isin(("true", "false")).all():
        raise RuntimeError(f"invalid boolean values in {series.name}")
    return values.eq("true")


def text_partition(accession: str) -> str:
    digest = hashlib.sha256(("text-alignment-v1|" + accession).encode("utf-8")).digest()
    return "mapping_dev20" if int.from_bytes(digest, "big") % 5 == 0 else "mapping_eval80"


def verify_locked_input(path: Path, expected: str, label: str) -> None:
    observed = sha256(path)
    if observed != expected:
        raise RuntimeError(f"{label} SHA256 mismatch: {observed} != {expected}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    root = args.experiment_root.resolve()
    protocol_path = root / "text_alignment_v1" / "LEVEL2_CASE_SELECTION_PROTOCOL_v1.json"
    protocol = read_json(protocol_path)
    if protocol.get("status") != "frozen_before_token_activation_extraction":
        raise RuntimeError("case-selection protocol is not frozen")

    validation = root / "runs" / "layer24_full_real_v1" / "validation_full_real_v1"
    targets = root / "cache" / "validation_protein_concepts_v2"
    lock_tsv = validation / "locked_335_feature_concept_threshold.tsv"
    feature_manifest_path = validation / "manifest.json"
    denominator_path = validation / "locked_validation_feature_maxima.npz"
    target_manifest_path = targets / "manifest.json"
    frozen = protocol["frozen_inputs"]
    verify_locked_input(root / "text_alignment_v1" / "TEXT_ALIGNMENT_PROTOCOL_v1.json",
                        frozen["text_alignment_protocol_sha256"], "text alignment protocol")
    verify_locked_input(lock_tsv, frozen["validation_feature_concept_lock_sha256"], "feature-concept lock")
    verify_locked_input(feature_manifest_path, frozen["validation_feature_cache_manifest_sha256"], "feature cache manifest")
    verify_locked_input(denominator_path, frozen["validation_feature_denominators_sha256"], "feature denominators")
    verify_locked_input(target_manifest_path, frozen["validation_target_manifest_sha256"], "validation targets")

    locked = pd.read_csv(lock_tsv, sep="\t")
    locked["eligible"] = parse_bool(locked["eligible"])
    locked["aa_level"] = parse_bool(locked["aa_level"])
    for column in ("positive_proteins", "feature"):
        locked[column] = pd.to_numeric(locked[column], errors="raise").astype(np.int64)
    for column in ("threshold", "precision", "recall", "f1"):
        locked[column] = pd.to_numeric(locked[column], errors="raise").astype(np.float64)
    high = locked.loc[
        locked["eligible"]
        & ~locked["aa_level"]
        & locked["f1"].ge(0.65)
        & locked["positive_proteins"].ge(10)
    ].copy()
    high.sort_values(["feature", "concept"], inplace=True, ignore_index=True)
    feature_ids = np.asarray(sorted(high["feature"].unique()), dtype=np.int64)
    if len(high) != EXPECTED_ROWS or len(feature_ids) != EXPECTED_FEATURES:
        raise RuntimeError(f"high-value set changed: {len(high)} rows, {len(feature_ids)} features")

    protein_frame = pd.read_csv(targets / "proteins.tsv", sep="\t")
    accessions = protein_frame["accession"].astype(str).to_numpy()
    if len(accessions) != EXPECTED_PROTEINS or len(set(accessions)) != EXPECTED_PROTEINS:
        raise RuntimeError("validation accession table is not the expected unique 21,045 proteins")
    row_for_accession = {accession: i for i, accession in enumerate(accessions)}
    concept_names = (targets / "concept_names.txt").read_text(encoding="utf-8").splitlines()
    if len(concept_names) != EXPECTED_CONCEPTS:
        raise RuntimeError("official concept count is not 449")
    concept_index = {name: i for i, name in enumerate(concept_names)}
    if not set(high["concept"]).issubset(concept_index):
        raise RuntimeError("high-value lock contains a concept absent from official targets")
    truth = sparse.load_npz(targets / "protein_concepts.npz").tocsr()
    if truth.shape != (EXPECTED_PROTEINS, EXPECTED_CONCEPTS):
        raise RuntimeError(f"unexpected truth matrix shape: {truth.shape}")

    with np.load(denominator_path, allow_pickle=False) as data:
        denominator = np.asarray(data["denominator"], dtype=np.float32)
    if denominator.shape != (10_240,) or not np.isfinite(denominator).all() or (denominator <= 0).any():
        raise RuntimeError("invalid frozen feature denominator vector")

    feature_manifest = read_json(feature_manifest_path)
    if feature_manifest.get("status") != "complete" or feature_manifest.get("test_accessed") is not False:
        raise RuntimeError("validation feature cache provenance is not valid")
    raw = np.full((EXPECTED_PROTEINS, EXPECTED_FEATURES), np.nan, dtype=np.float16)
    seen = np.zeros(EXPECTED_PROTEINS, dtype=bool)
    for item in feature_manifest["files"]:
        path = validation / item["npz"]
        verify_locked_input(path, item["npz_sha256"], str(item["npz"]))
        with np.load(path, allow_pickle=False) as data:
            chunk_accessions = data["accessions"].astype(str)
            maxima = np.asarray(data["maxima"][:, feature_ids], dtype=np.float16)
        if maxima.shape != (len(chunk_accessions), EXPECTED_FEATURES):
            raise RuntimeError(f"selected maxima shape mismatch in {path}")
        rows = np.asarray([row_for_accession[a] for a in chunk_accessions], dtype=np.int64)
        if seen[rows].any() or len(np.unique(rows)) != len(rows):
            raise RuntimeError(f"duplicate validation proteins in feature cache at {path}")
        raw[rows] = maxima
        seen[rows] = True
    if not seen.all() or not np.isfinite(raw.astype(np.float32)).all():
        raise RuntimeError("feature cache does not cover every validation protein with finite maxima")
    normalized = raw.astype(np.float32) / denominator[feature_ids][None, :]

    partitions = np.asarray([text_partition(a) for a in accessions])
    partition_counts = {str(k): int(v) for k, v in zip(*np.unique(partitions, return_counts=True))}
    if partition_counts != {"mapping_dev20": 4169, "mapping_eval80": 16876}:
        raise RuntimeError(f"unexpected text-alignment partitions: {partition_counts}")

    feature_rows: list[dict] = []
    case_rows: list[dict] = []
    truth_rows: list[dict] = []
    for feature_column, feature in enumerate(feature_ids):
        associations = high.loc[high["feature"].eq(feature)].copy()
        values = normalized[:, feature_column]
        order = np.lexsort((accessions, -values))[:CASES_PER_FEATURE]
        feature_rows.append({
            "feature": int(feature),
            "qualifying_concepts": int(len(associations)),
            "concepts_json": json.dumps(associations["concept"].tolist(), ensure_ascii=False, separators=(",", ":")),
            "validation_denominator": float(denominator[feature]),
            "top_normalized_maximum": float(values[order[0]]),
        })
        for rank, row in enumerate(order, start=1):
            accession = str(accessions[row])
            case_rows.append({
                "feature": int(feature),
                "rank": rank,
                "accession": accession,
                "partition": str(partitions[row]),
                "raw_protein_max": float(raw[row, feature_column]),
                "normalized_protein_max": float(values[row]),
                "qualifying_concepts": int(len(associations)),
            })
            for association in associations.itertuples(index=False):
                present = bool(truth[row, concept_index[str(association.concept)]])
                truth_rows.append({
                    "feature": int(feature),
                    "rank": rank,
                    "accession": accession,
                    "partition": str(partitions[row]),
                    "concept": str(association.concept),
                    "official_truth": present,
                    "locked_threshold": float(association.threshold),
                    "locked_activation_prediction": bool(values[row] > float(association.threshold)),
                    "normalized_protein_max": float(values[row]),
                })

    feature_frame = pd.DataFrame(feature_rows).sort_values("feature", ignore_index=True)
    case_frame = pd.DataFrame(case_rows).sort_values(["feature", "rank"], ignore_index=True)
    case_truth_frame = pd.DataFrame(truth_rows).sort_values(["feature", "rank", "concept"], ignore_index=True)
    selected_accessions = np.asarray(sorted(case_frame["accession"].unique()))

    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    high_path = output / "high_value_feature_concepts.tsv"
    feature_path = output / "high_value_features.tsv"
    case_path = output / "selected_feature_cases.tsv"
    case_truth_path = output / "selected_feature_case_truth.tsv"
    matrix_path = output / "validation_selected_feature_maxima.npz"
    accession_path = output / "selected_accessions.txt"
    atomic_tsv(high_path, high)
    atomic_tsv(feature_path, feature_frame)
    atomic_tsv(case_path, case_frame)
    atomic_tsv(case_truth_path, case_truth_frame)
    atomic_npz(matrix_path,
               accessions=accessions.astype("U32"),
               partitions=partitions.astype("U16"),
               feature_ids=feature_ids,
               raw_maxima=raw,
               normalized_maxima=normalized.astype(np.float32))
    accession_path.write_text("\n".join(selected_accessions.tolist()) + "\n", encoding="utf-8", newline="\n")

    files = {}
    for path in (high_path, feature_path, case_path, case_truth_path, matrix_path, accession_path):
        files[path.name] = {"sha256": sha256(path), "bytes": path.stat().st_size}
    manifest = {
        "status": "complete_and_frozen_before_token_activation_extraction",
        "scope": "real Layer-24 SAE, validation-only high-value feature and case selection",
        "test_accessed": False,
        "decoded_text_accessed": False,
        "text_match_results_accessed": False,
        "protocol_sha256": sha256(protocol_path),
        "selector_sha256": sha256(Path(__file__)),
        "validation_proteins": EXPECTED_PROTEINS,
        "partition_counts": partition_counts,
        "high_value_feature_concept_rows": int(len(high)),
        "unique_high_value_features": int(len(feature_ids)),
        "cases_per_feature": CASES_PER_FEATURE,
        "feature_case_rows": int(len(case_frame)),
        "feature_case_truth_rows": int(len(case_truth_frame)),
        "unique_selected_accessions": int(len(selected_accessions)),
        "ranking": "descending normalized full-validation per-protein feature maximum, then ascending accession",
        "files": files,
    }
    atomic_json(output / "selection_manifest.json", manifest)
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
