#!/usr/bin/env python3
"""Build auditable Level-2 token-localization records for frozen cases."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from transformers import T5Tokenizer


EXPECTED_FEATURES = 57
EXPECTED_CASES = 684
EXPECTED_UNIQUE_ACCESSIONS = 664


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
            json.dump(payload, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
        os.replace(tmp_name, path)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise


def atomic_gzip_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=path.name, suffix=".tmp", dir=path.parent)
    os.close(fd)
    tmp = Path(tmp_name)
    try:
        with gzip.open(tmp, "wt", encoding="utf-8", newline="\n", compresslevel=6) as handle:
            json.dump(payload, handle, ensure_ascii=False, separators=(",", ":"))
            handle.write("\n")
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def load_decoded(path: Path, wanted: set[str]) -> dict[str, dict]:
    records: dict[str, dict] = {}
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            record = json.loads(line)
            accession = str(record["accession"])
            if accession in wanted:
                if accession in records:
                    raise RuntimeError(f"duplicate decoded accession: {accession}")
                records[accession] = record
    if set(records) != wanted:
        raise RuntimeError(f"decoded corpus missing {len(wanted - set(records))} selected accessions")
    return records


def load_selected_curves(curve_dir: Path, wanted: set[str]) -> tuple[np.ndarray, dict[str, tuple[np.ndarray, np.ndarray]]]:
    manifest = read_json(curve_dir / "manifest.json")
    if (
        manifest.get("status") != "complete"
        or manifest.get("split") != "validation"
        or manifest.get("test_labels_accessed") is not False
        or manifest.get("feature_count") != EXPECTED_FEATURES
    ):
        raise RuntimeError("validation token-curve cache is incomplete")
    feature_ids = np.asarray(manifest["feature_ids"], dtype=np.int32)
    result: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for item in manifest["files"]:
        path = curve_dir / item["npz"]
        if sha256(path) != item["npz_sha256"]:
            raise RuntimeError(f"token-curve chunk hash mismatch: {path}")
        with np.load(path, allow_pickle=False) as data:
            accessions = data["accessions"].astype(str)
            offsets = np.asarray(data["token_offsets"], dtype=np.int64)
            token_ids = np.asarray(data["content_token_ids"], dtype=np.uint16)
            activations = np.asarray(data["normalized_activations"], dtype=np.float16)
            if not np.array_equal(data["feature_ids"].astype(np.int32), feature_ids):
                raise RuntimeError(f"feature order changed in {path}")
            for i, accession in enumerate(accessions):
                if accession not in wanted:
                    continue
                if accession in result:
                    raise RuntimeError(f"duplicate selected curve accession: {accession}")
                begin, end = int(offsets[i]), int(offsets[i + 1])
                result[accession] = (token_ids[begin:end].copy(), activations[begin:end].copy())
    if set(result) != wanted:
        raise RuntimeError(f"token curves missing {len(wanted - set(result))} selected accessions")
    return feature_ids, result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--selection-dir", type=Path, required=True)
    parser.add_argument("--validation-curves", type=Path, required=True)
    parser.add_argument("--decoded-validation", type=Path, required=True)
    parser.add_argument("--text-tokenizer", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    selection_manifest = read_json(args.selection_dir / "selection_manifest.json")
    if (
        selection_manifest.get("status") != "complete_and_frozen_before_token_activation_extraction"
        or selection_manifest.get("feature_case_rows") != EXPECTED_CASES
        or selection_manifest.get("unique_selected_accessions") != EXPECTED_UNIQUE_ACCESSIONS
        or selection_manifest.get("decoded_text_accessed") is not False
    ):
        raise RuntimeError("frozen case selection is incompatible")
    case_path = args.selection_dir / "selected_feature_cases.tsv"
    truth_path = args.selection_dir / "selected_feature_case_truth.tsv"
    if (
        sha256(case_path) != selection_manifest["files"][case_path.name]["sha256"]
        or sha256(truth_path) != selection_manifest["files"][truth_path.name]["sha256"]
    ):
        raise RuntimeError("frozen case-selection tables changed")
    cases = pd.read_csv(case_path, sep="\t")
    truth = pd.read_csv(truth_path, sep="\t")
    if len(cases) != EXPECTED_CASES:
        raise RuntimeError("expected 684 frozen feature-case rows")
    wanted = set(cases["accession"].astype(str))
    decoded = load_decoded(args.decoded_validation, wanted)
    feature_ids, curves = load_selected_curves(args.validation_curves, wanted)
    feature_column = {int(feature): i for i, feature in enumerate(feature_ids)}
    tokenizer = T5Tokenizer.from_pretrained(str(args.text_tokenizer), local_files_only=True, legacy=True)

    truth_lookup: dict[tuple[int, int, str], list[dict]] = {}
    for row in truth.itertuples(index=False):
        key = (int(row.feature), int(row.rank), str(row.accession))
        truth_lookup.setdefault(key, []).append({
            "concept": str(row.concept),
            "official_truth": str(row.official_truth).lower() == "true",
            "locked_threshold": float(row.locked_threshold),
            "locked_activation_prediction": str(row.locked_activation_prediction).lower() == "true",
        })

    all_records: list[dict] = []
    summary_rows: list[dict] = []
    feature_payloads: dict[int, list[dict]] = {}
    for row in cases.itertuples(index=False):
        feature = int(row.feature)
        accession = str(row.accession)
        token_ids, activation_matrix = curves[accession]
        decoded_record = decoded[accession]
        decoded_ids = np.asarray(decoded_record["content_token_ids"], dtype=np.uint16)
        pieces = [str(piece) for piece in decoded_record["token_pieces"]]
        if not np.array_equal(token_ids, decoded_ids) or len(pieces) != len(token_ids):
            raise RuntimeError(f"decoded/token-curve alignment mismatch for {accession}")
        curve = activation_matrix[:, feature_column[feature]].astype(np.float32)
        if len(curve) == 0:
            raise RuntimeError(f"selected protein has no generated content tokens: {accession}")
        peak = int(np.argmax(curve))
        left = max(0, peak - 20)
        right = min(len(curve), peak + 21)
        peak_id = int(token_ids[peak])
        record = {
            "feature": feature,
            "rank": int(row.rank),
            "accession": accession,
            "partition": str(row.partition),
            "protein_normalized_max_from_selection": float(row.normalized_protein_max),
            "peak_token_index_zero_based": peak,
            "peak_token_index_one_based": peak + 1,
            "peak_token_id": peak_id,
            "peak_token_piece": pieces[peak],
            "peak_decoded_token": tokenizer.decode([peak_id], skip_special_tokens=False),
            "peak_normalized_activation": float(curve[peak]),
            "context_start_zero_based": left,
            "context_end_exclusive": right,
            "context_token_ids": token_ids[left:right].astype(int).tolist(),
            "context_token_pieces": pieces[left:right],
            "context_decoded_text": tokenizer.decode(token_ids[left:right].astype(int).tolist(), skip_special_tokens=True),
            "complete_generated_text": str(decoded_record["generated_text"]),
            "content_token_ids": token_ids.astype(int).tolist(),
            "token_pieces": pieces,
            "normalized_activation_curve": curve.tolist(),
            "qualifying_concept_truth": truth_lookup[(feature, int(row.rank), accession)],
        }
        if abs(record["peak_normalized_activation"] - float(row.normalized_protein_max)) > 2e-3:
            raise RuntimeError(
                f"token peak differs from frozen protein maximum for f{feature}/{accession}: "
                f"{record['peak_normalized_activation']} vs {row.normalized_protein_max}"
            )
        all_records.append(record)
        feature_payloads.setdefault(feature, []).append(record)
        summary_rows.append({
            "feature": feature,
            "rank": int(row.rank),
            "accession": accession,
            "partition": str(row.partition),
            "peak_token_index_zero_based": peak,
            "peak_token_id": peak_id,
            "peak_token_piece": pieces[peak],
            "peak_decoded_token": record["peak_decoded_token"],
            "peak_normalized_activation": float(curve[peak]),
            "context_decoded_text": record["context_decoded_text"],
        })

    if len(all_records) != EXPECTED_CASES or len(feature_payloads) != EXPECTED_FEATURES:
        raise RuntimeError("Level-2 localization output count mismatch")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    feature_dir = output / "features"
    feature_dir.mkdir(exist_ok=True)
    file_rows = []
    token_summary_rows = []
    for feature in sorted(feature_payloads):
        records = sorted(feature_payloads[feature], key=lambda x: x["rank"])
        path = feature_dir / f"f{feature}.json.gz"
        atomic_gzip_json(path, {"feature": feature, "cases": records})
        counts = Counter(record["peak_token_piece"] for record in records)
        ranked_tokens = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
        token_summary_rows.append({
            "feature": feature,
            "cases": len(records),
            "distinct_peak_token_pieces": len(counts),
            "top_peak_token_pieces_json": json.dumps(ranked_tokens[:10], ensure_ascii=False, separators=(",", ":")),
        })
        file_rows.append({"path": str(path.relative_to(output)).replace("\\", "/"), "sha256": sha256(path), "bytes": path.stat().st_size})

    summary_path = output / "token_localization_summary.tsv"
    token_summary_path = output / "feature_peak_token_summary.tsv"
    pd.DataFrame(summary_rows).to_csv(summary_path, sep="\t", index=False, lineterminator="\n")
    pd.DataFrame(token_summary_rows).to_csv(token_summary_path, sep="\t", index=False, lineterminator="\n")
    manifest = {
        "status": "complete",
        "level": 2,
        "scope": "frozen top-12 validation examples per high-value real-SAE feature",
        "selection_changed_after_token_inspection": False,
        "test_accessed": False,
        "features": len(feature_payloads),
        "feature_cases": len(all_records),
        "unique_accessions": len(wanted),
        "context_tokens_each_side": 20,
        "activation_normalization": "divide by frozen full-validation feature maximum",
        "selection_manifest_sha256": sha256(args.selection_dir / "selection_manifest.json"),
        "token_curve_manifest_sha256": sha256(args.validation_curves / "manifest.json"),
        "decoded_validation_sha256": sha256(args.decoded_validation),
        "tokenizer_spiece_sha256": sha256(args.text_tokenizer / "spiece.model"),
        "builder_sha256": sha256(Path(__file__).resolve()),
        "summary_sha256": sha256(summary_path),
        "feature_peak_token_summary_sha256": sha256(token_summary_path),
        "feature_files": file_rows,
    }
    atomic_json(output / "manifest.json", manifest)
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
