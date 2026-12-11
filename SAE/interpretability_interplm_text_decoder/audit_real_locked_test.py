"""Independent, read-only audit of the real-decoder locked test evaluation."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse


ROOT = Path(__file__).resolve().parent
RUN = ROOT / "runs" / "layer24_full_real_v1"
VALID = RUN / "validation_full_real_v1"
TEST = RUN / "test_locked_real_v1"
TARGETS = ROOT / "cache" / "test_protein_concepts_locked449_v1"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    feature_manifest = json.loads((TEST / "feature_manifest.json").read_text(encoding="utf-8"))
    result_manifest = json.loads((TEST / "test_results_manifest.json").read_text(encoding="utf-8"))
    targets_manifest = json.loads((TARGETS / "manifest.json").read_text(encoding="utf-8"))
    locks = pd.read_csv(VALID / "locked_335_feature_concept_threshold.tsv", sep="\t")
    reported = pd.read_csv(TEST / "locked_test_results_335.tsv", sep="\t")
    proteins = pd.read_csv(TARGETS / "proteins.tsv", sep="\t")
    concepts = pd.read_csv(TARGETS / "concept_metadata.tsv", sep="\t")
    truth = sparse.load_npz(TARGETS / "protein_concepts.npz").tocsr()
    with np.load(VALID / "locked_validation_feature_maxima.npz", allow_pickle=False) as data:
        denominator = data["denominator"].astype(np.float64)

    assert feature_manifest["status"] == "complete"
    assert feature_manifest["test_labels_accessed_during_extraction"] is False
    assert feature_manifest["test_feature_selection_performed"] is False
    assert result_manifest["test_feature_selection_performed"] is False
    assert len(locks) == len(reported) == 335
    assert int((~locks["aa_level"].astype(bool)).sum()) == 224
    assert len(proteins) == truth.shape[0] == 20_897
    assert len(concepts) == truth.shape[1] == 449

    feature_ids = np.asarray(feature_manifest["feature_ids"], dtype=np.int64)
    assert len(feature_ids) == len(np.unique(feature_ids)) == 218
    feature_column = {int(feature): index for index, feature in enumerate(feature_ids)}
    accession_row = {str(accession): index for index, accession in enumerate(proteins["accession"])}
    maxima = np.empty((len(proteins), len(feature_ids)), dtype=np.float64)
    seen = np.zeros(len(proteins), dtype=bool)
    chunk_hashes_ok = True
    for item in feature_manifest["files"]:
        path = TEST / item["npz"]
        chunk_hashes_ok &= sha256(path) == item["npz_sha256"]
        with np.load(path, allow_pickle=False) as data:
            accessions = data["accessions"].astype(str)
            values = data["maxima"].astype(np.float64)
        rows = np.asarray([accession_row[a] for a in accessions], dtype=np.int64)
        assert not seen[rows].any()
        assert values.shape == (len(rows), len(feature_ids))
        seen[rows] = True
        maxima[rows] = values
    assert seen.all()
    assert chunk_hashes_ok

    concept_column = {str(name): index for index, name in enumerate(concepts["concept"])}
    recalculated = []
    for item in locks.itertuples(index=False):
        values = maxima[:, feature_column[int(item.feature)]] / denominator[int(item.feature)]
        prediction = values > float(item.threshold)
        actual = truth[:, concept_column[str(item.concept)]].toarray().ravel().astype(bool)
        tp = int(np.count_nonzero(prediction & actual))
        fp = int(np.count_nonzero(prediction & ~actual))
        fn = int(np.count_nonzero(~prediction & actual))
        tn = int(np.count_nonzero(~prediction & ~actual))
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        recalculated.append((str(item.concept), tp, fp, fn, tn, precision, recall, f1))

    check = pd.DataFrame(
        recalculated,
        columns=["concept", "tp_audit", "fp_audit", "fn_audit", "tn_audit", "precision_audit", "recall_audit", "f1_audit"],
    ).merge(reported, on="concept", validate="one_to_one")
    counts_match = bool(
        (check["tp_audit"] == check["tp"]).all()
        and (check["fp_audit"] == check["fp"]).all()
        and (check["fn_audit"] == check["fn"]).all()
        and (check["tn_audit"] == check["tn"]).all()
    )
    max_metric_error = float(
        max(
            np.max(np.abs(check["precision_audit"] - check["test_precision"])),
            np.max(np.abs(check["recall_audit"] - check["test_recall"])),
            np.max(np.abs(check["f1_audit"] - check["test_f1"])),
        )
    )
    result_hash_ok = sha256(TEST / "locked_test_results_335.tsv") == result_manifest["results_sha256"]
    target_hash_ok = sha256(TARGETS / "manifest.json") == result_manifest["target_manifest_sha256"]
    passed = counts_match and max_metric_error < 1e-12 and result_hash_ok and target_hash_ok
    print(json.dumps({
        "status": "passed" if passed else "failed",
        "independent_recalculation": True,
        "locked_concepts": len(check),
        "proteins": len(proteins),
        "feature_chunks": len(feature_manifest["files"]),
        "feature_chunk_hashes_ok": chunk_hashes_ok,
        "confusion_counts_match": counts_match,
        "max_metric_absolute_error": max_metric_error,
        "results_hash_ok": result_hash_ok,
        "target_manifest_hash_ok": target_hash_ok,
        "target_source_metadata_sha256": targets_manifest["official_test_metadata_sha256"],
    }, indent=2))
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
