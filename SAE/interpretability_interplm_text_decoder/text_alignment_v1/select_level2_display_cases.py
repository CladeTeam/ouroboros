#!/usr/bin/env python3
"""Apply the frozen display-case rule to validation-eval80 artifacts."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--showcases", type=Path, required=True)
    parser.add_argument("--validation-level4", type=Path, required=True)
    parser.add_argument("--truth-cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    protocol = json.loads(args.protocol.read_text(encoding="utf-8"))
    if protocol.get("status") != "frozen_before_validation_token_curve_inspection":
        raise RuntimeError("display-case protocol is not frozen")
    showcase_manifest_path = args.showcases.with_suffix(".manifest.json")
    showcase_manifest = json.loads(showcase_manifest_path.read_text(encoding="utf-8"))
    if (
        showcase_manifest.get("status") != "locked_on_validation_eval80_before_level4_test_inspection"
        or showcase_manifest.get("test_level4_accessed") is not False
        or showcase_manifest.get("output_sha256") != sha256(args.showcases)
    ):
        raise RuntimeError("showcases were not locked before test Level-4 inspection")
    showcases = pd.read_csv(args.showcases, sep="\t", na_values=["NA"])
    level4_manifest = json.loads((args.validation_level4 / "manifest.json").read_text(encoding="utf-8"))
    occurrence_path = args.validation_level4 / "phrase_occurrences.tsv.gz"
    maxima_path = args.validation_level4 / "protein_feature_maxima.npz"
    if (
        level4_manifest.get("status") != "complete"
        or level4_manifest.get("split") != "validation"
        or level4_manifest.get("validation_partition") != "mapping_eval80"
        or level4_manifest["outputs"][occurrence_path.name] != sha256(occurrence_path)
        or level4_manifest["outputs"][maxima_path.name] != sha256(maxima_path)
    ):
        raise RuntimeError("validation Level-4 artifacts changed")
    occurrences = pd.read_csv(occurrence_path, sep="\t", compression="gzip", na_values=["NA"])
    with np.load(maxima_path, allow_pickle=False) as data:
        accessions = data["accessions"].astype(str)
        partitions = data["partitions"].astype(str)
        feature_ids = data["feature_ids"].astype(int)
        maxima = data["normalized_maxima"].astype(np.float32)
    feature_column = {int(feature): i for i, feature in enumerate(feature_ids)}
    row_for_accession = {str(accession): i for i, accession in enumerate(accessions)}
    proteins = pd.read_csv(args.truth_cache / "proteins.tsv", sep="\t")
    truth_accessions = proteins["accession"].astype(str).to_numpy()
    if not np.array_equal(truth_accessions, accessions):
        raise RuntimeError("Level-4 maxima and official truth order differ")
    concept_names = (args.truth_cache / "concept_names.txt").read_text(encoding="utf-8").splitlines()
    concept_column = {name: i for i, name in enumerate(concept_names)}
    truth = sparse.load_npz(args.truth_cache / "protein_concepts.npz").tocsr()

    rows = []
    for showcase in showcases.itertuples(index=False):
        concept = str(showcase.concept)
        feature = int(showcase.feature)
        feature_values = maxima[:, feature_column[feature]]
        concept_truth = np.asarray(truth[:, concept_column[concept]].toarray()).ravel().astype(bool)
        eval80 = partitions == "mapping_eval80"
        concept_occurrences = occurrences[
            occurrences["concept"].eq(concept) & occurrences["official_truth"].eq(True)  # noqa: E712
        ]
        mentioned = set(concept_occurrences["accession"].astype(str))
        if str(showcase.showcase_role) == "boundary_no_literal_mention":
            candidate_rows = np.flatnonzero(concept_truth & eval80 & ~np.isin(accessions, list(mentioned)))
            count = 2
            case_type = "official_positive_text_omission"
        else:
            candidate_rows = np.asarray([row_for_accession[a] for a in mentioned], dtype=int)
            count = 2
            case_type = "official_positive_literal_mention"
        if len(candidate_rows) < count:
            raise RuntimeError(f"insufficient display cases for {concept}/f{feature}")
        ranked = candidate_rows[np.lexsort((accessions[candidate_rows], -feature_values[candidate_rows]))][:count]
        for rank, row in enumerate(ranked, start=1):
            accession = str(accessions[row])
            spans = concept_occurrences[concept_occurrences["accession"].eq(accession)][
                ["phrase_start", "phrase_end_exclusive", "phrase", "matched_text"]
            ].to_dict(orient="records")
            rows.append({
                "showcase_order": int(showcase.showcase_order),
                "showcase_role": str(showcase.showcase_role),
                "concept": concept,
                "feature": feature,
                "case_type": case_type,
                "case_rank": rank,
                "accession": accession,
                "normalized_protein_max": float(feature_values[row]),
                "phrase_spans_json": json.dumps(spans, ensure_ascii=False, separators=(",", ":")),
            })
    output = pd.DataFrame(rows).sort_values(["showcase_order", "case_rank"], ignore_index=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(args.output, sep="\t", index=False, lineterminator="\n")
    manifest = {
        "status": "locked_on_validation_eval80",
        "test_level4_accessed": False,
        "showcase_feature_concepts": int(showcases.shape[0]),
        "display_cases": int(output.shape[0]),
        "protocol_sha256": sha256(args.protocol),
        "showcase_manifest_sha256": sha256(showcase_manifest_path),
        "validation_level4_manifest_sha256": sha256(args.validation_level4 / "manifest.json"),
        "selector_sha256": sha256(Path(__file__).resolve()),
        "output": args.output.name,
        "output_sha256": sha256(args.output),
    }
    manifest_path = args.output.with_suffix(".manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
