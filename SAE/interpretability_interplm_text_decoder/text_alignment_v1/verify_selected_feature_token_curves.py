#!/usr/bin/env python3
"""Audit token IDs and protein maxima reconstructed from Level-2/4 curves."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path

import numpy as np


TOLERANCE = 0.0025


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
            json.dump(payload, handle, indent=2)
            handle.write("\n")
        os.replace(tmp_name, path)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise


def reference_validation(path: Path, expected_features: np.ndarray) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as data:
        if not np.array_equal(data["feature_ids"].astype(np.int32), expected_features):
            raise RuntimeError("validation reference feature order mismatch")
        return {
            str(accession): row.astype(np.float32)
            for accession, row in zip(data["accessions"].astype(str), data["normalized_maxima"])
        }


def reference_test(
    directory: Path, expected_features: np.ndarray, denominators: np.ndarray
) -> dict[str, np.ndarray]:
    manifest = read_json(directory / "feature_manifest.json")
    if (
        manifest.get("status") != "complete"
        or manifest.get("split") != "test"
        or manifest.get("test_feature_selection_performed") is not False
    ):
        raise RuntimeError("locked test maxima reference is incompatible")
    reference_features = np.asarray(manifest["feature_ids"], dtype=np.int32)
    column = {int(feature): i for i, feature in enumerate(reference_features)}
    try:
        selected_columns = np.asarray([column[int(feature)] for feature in expected_features], dtype=np.int64)
    except KeyError as error:
        raise RuntimeError(f"test reference lacks selected feature {error}") from error
    result: dict[str, np.ndarray] = {}
    for item in manifest["files"]:
        path = directory / item["npz"]
        if sha256(path) != item["npz_sha256"]:
            raise RuntimeError(f"test maxima reference hash mismatch: {path}")
        with np.load(path, allow_pickle=False) as data:
            for accession, raw in zip(data["accessions"].astype(str), data["maxima"][:, selected_columns]):
                if accession in result:
                    raise RuntimeError(f"duplicate test reference accession: {accession}")
                result[str(accession)] = raw.astype(np.float32) / denominators
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=("validation", "test"), required=True)
    parser.add_argument("--curves", type=Path, required=True)
    parser.add_argument("--tokens", type=Path, required=True)
    parser.add_argument("--selection-dir", type=Path, required=True)
    parser.add_argument("--feature-denominators", type=Path, required=True)
    parser.add_argument("--test-reference", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    manifest = read_json(args.curves / "manifest.json")
    if manifest.get("status") != "complete" or manifest.get("split") != args.split:
        raise RuntimeError("curve manifest is incomplete")
    feature_ids = np.asarray(manifest["feature_ids"], dtype=np.int32)
    selection_manifest = read_json(args.selection_dir / "selection_manifest.json")
    with np.load(args.feature_denominators, allow_pickle=False) as data:
        denominators = np.asarray(data["denominator"], dtype=np.float32)[feature_ids]
    if args.split == "validation":
        reference = reference_validation(
            args.selection_dir / "validation_selected_feature_maxima.npz", feature_ids
        )
    else:
        if args.test_reference is None:
            raise ValueError("--test-reference is required for test")
        reference = reference_test(args.test_reference, feature_ids, denominators)

    total_tokens = 0
    total_values = 0
    differences: list[np.ndarray] = []
    seen: set[str] = set()
    for item in manifest["files"]:
        curve_path = args.curves / item["npz"]
        curve_meta_path = args.curves / item["metadata"]
        if sha256(curve_path) != item["npz_sha256"]:
            raise RuntimeError(f"curve chunk hash mismatch: {curve_path}")
        curve_meta = read_json(curve_meta_path)
        input_npz = args.tokens / curve_meta["input_npz"]
        input_meta = input_npz.with_suffix(".json")
        if sha256(input_npz) != curve_meta["input_npz_sha256"]:
            raise RuntimeError(f"source token chunk hash mismatch: {input_npz}")
        source_metadata = read_json(input_meta)
        with np.load(input_npz, allow_pickle=False) as source, np.load(curve_path, allow_pickle=False) as curve:
            accessions = curve["accessions"].astype(str)
            if accessions.tolist() != [str(record["accession"]) for record in source_metadata["records"]]:
                raise RuntimeError(f"source/curve accession order mismatch: {curve_path}")
            source_offsets = np.asarray(source["token_offsets"], dtype=np.int64)
            source_ids = np.asarray(source["token_ids"], dtype=np.uint16)
            curve_offsets = np.asarray(curve["token_offsets"], dtype=np.int64)
            curve_ids = np.asarray(curve["content_token_ids"], dtype=np.uint16)
            activations = np.asarray(curve["normalized_activations"], dtype=np.float16)
            if not np.array_equal(curve["feature_ids"].astype(np.int32), feature_ids):
                raise RuntimeError("curve feature order mismatch")
            expected_offsets = [0]
            expected_id_blocks = []
            for i, record in enumerate(source_metadata["records"]):
                content = int(record["content_tokens"])
                row = source_ids[source_offsets[i] : source_offsets[i + 1]][:content]
                expected_id_blocks.append(row)
                expected_offsets.append(expected_offsets[-1] + content)
            expected_ids = np.concatenate(expected_id_blocks)
            if not np.array_equal(curve_offsets, np.asarray(expected_offsets)) or not np.array_equal(curve_ids, expected_ids):
                raise RuntimeError(f"content token IDs differ from authoritative source: {curve_path}")
            for i, accession in enumerate(accessions):
                if accession in seen:
                    raise RuntimeError(f"duplicate curve accession: {accession}")
                seen.add(str(accession))
                begin, end = int(curve_offsets[i]), int(curve_offsets[i + 1])
                observed = activations[begin:end].astype(np.float32).max(axis=0)
                difference = np.abs(observed - reference[str(accession)])
                differences.append(difference)
                total_values += len(difference)
            total_tokens += len(curve_ids)

    if seen != set(reference):
        raise RuntimeError(f"curve/reference accession mismatch: {len(seen)} vs {len(reference)}")
    errors = np.concatenate(differences)
    failures = int((errors > TOLERANCE).sum())
    report = {
        "status": "pass" if failures == 0 else "fail",
        "split": args.split,
        "proteins": len(seen),
        "content_tokens": total_tokens,
        "features": len(feature_ids),
        "protein_feature_maxima_compared": total_values,
        "absolute_tolerance": TOLERANCE,
        "differences_above_tolerance": failures,
        "max_absolute_difference": float(errors.max()),
        "p99_absolute_difference": float(np.quantile(errors, 0.99)),
        "mean_absolute_difference": float(errors.mean()),
        "source_token_ids_exact": True,
        "curve_manifest_sha256": sha256(args.curves / "manifest.json"),
        "selection_manifest_sha256": sha256(args.selection_dir / "selection_manifest.json"),
        "denominator_sha256": sha256(args.feature_denominators),
        "verifier_sha256": sha256(Path(__file__).resolve()),
    }
    atomic_json(args.output, report)
    print(json.dumps(report, indent=2))
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
