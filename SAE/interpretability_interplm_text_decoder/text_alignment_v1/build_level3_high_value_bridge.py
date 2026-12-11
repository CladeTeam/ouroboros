#!/usr/bin/env python3
"""Join frozen SAE biology locks to frozen generated-text evaluation results."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path

import pandas as pd


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def atomic_json(path: Path, payload: dict) -> None:
    fd, tmp_name = tempfile.mkstemp(prefix=path.name, suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(payload, handle, indent=2, ensure_ascii=False)
            handle.write("\n")
        os.replace(tmp_name, path)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--selection-dir", type=Path, required=True)
    parser.add_argument("--rules", type=Path, required=True)
    parser.add_argument("--validation-evaluation", type=Path, required=True)
    parser.add_argument("--test-evaluation", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    selection_manifest = json.loads((args.selection_dir / "selection_manifest.json").read_text(encoding="utf-8"))
    high_path = args.selection_dir / "high_value_feature_concepts.tsv"
    if sha256(high_path) != selection_manifest["files"][high_path.name]["sha256"]:
        raise RuntimeError("high-value selection changed")
    high = pd.read_csv(high_path, sep="\t")
    rules = json.loads(args.rules.read_text(encoding="utf-8"))
    if rules.get("status") != "frozen_after_mapping_dev20_before_validation_eval80_and_test":
        raise RuntimeError("text concept rules are not frozen")
    rule_rows = pd.DataFrame([
        {
            "concept": row["concept"],
            "text_evaluation_class": row["evaluation_class"],
            "canonical_phrase": row["canonical_phrase"],
            "accepted_text_patterns": len(row["positive_patterns"]),
            "text_rule_sha256": row["rule_sha256"],
        }
        for row in rules["rules"]
    ])

    def metrics(directory: Path, prefix: str) -> pd.DataFrame:
        manifest = json.loads((directory / "evaluation_manifest.json").read_text(encoding="utf-8"))
        path = directory / "concept_text_metrics.tsv"
        if sha256(path) != manifest["metrics_sha256"]:
            raise RuntimeError(f"{prefix} text metrics changed")
        frame = pd.read_csv(path, sep="\t")
        columns = ["concept", "truth_positives", "predicted_mentions", "tp", "fp", "fn", "precision", "recall", "f1"]
        frame = frame[columns].copy()
        frame.rename(columns={column: f"{prefix}_{column}" for column in columns if column != "concept"}, inplace=True)
        return frame

    validation = metrics(args.validation_evaluation, "validation_eval80_text")
    test = metrics(args.test_evaluation, "test_text")
    bridge = high.merge(rule_rows, on="concept", how="left", validate="one_to_one")
    bridge = bridge.merge(validation, on="concept", how="left", validate="one_to_one")
    bridge = bridge.merge(test, on="concept", how="left", validate="one_to_one")
    if len(bridge) != 81 or bridge.isna().all(axis=1).any():
        raise RuntimeError("Level-3 bridge failed the 81-row join")
    bridge["validation_has_literal_mention"] = bridge["validation_eval80_text_predicted_mentions"].gt(0)
    bridge["test_has_literal_mention"] = bridge["test_text_predicted_mentions"].gt(0)
    bridge["has_literal_mention_both_splits"] = bridge["validation_has_literal_mention"] & bridge["test_has_literal_mention"]
    bridge.sort_values(["f1", "feature", "concept"], ascending=[False, True, True], inplace=True, kind="mergesort")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    bridge.to_csv(args.output, sep="\t", index=False, lineterminator="\n")
    summary = {
        "status": "complete",
        "scope": "81 validation-locked high-value non-AA feature--concept rows",
        "selection_or_tuning_on_test": False,
        "rows": len(bridge),
        "unique_features": int(bridge["feature"].nunique()),
        "text_evaluable_rows": int(bridge["text_evaluation_class"].ne("not_text_evaluable").sum()),
        "concepts_with_literal_mentions_validation_eval80": int(bridge["validation_has_literal_mention"].sum()),
        "concepts_with_literal_mentions_test": int(bridge["test_has_literal_mention"].sum()),
        "concepts_with_literal_mentions_both": int(bridge["has_literal_mention_both_splits"].sum()),
        "activation_biology_relation_is_not_text_relation": True,
        "selection_manifest_sha256": sha256(args.selection_dir / "selection_manifest.json"),
        "rules_sha256": sha256(args.rules),
        "validation_evaluation_manifest_sha256": sha256(args.validation_evaluation / "evaluation_manifest.json"),
        "test_evaluation_manifest_sha256": sha256(args.test_evaluation / "evaluation_manifest.json"),
        "builder_sha256": sha256(Path(__file__).resolve()),
        "output": args.output.name,
        "output_sha256": sha256(args.output),
    }
    atomic_json(args.output.with_suffix(".manifest.json"), summary)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
