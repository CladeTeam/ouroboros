"""Freeze the dev20-reviewed 449-row generated-text rule table."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from collections import Counter, defaultdict
from pathlib import Path

from transformers import T5Tokenizer


CLASSES = {"strict_lexical", "curated_alias", "context_required", "not_text_evaluable"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--draft", type=Path, required=True)
    parser.add_argument("--dev-audit", type=Path, required=True)
    parser.add_argument("--concepts", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if any(args.output.iterdir()):
        raise RuntimeError("frozen-rule output directory must be empty")
    official = [line.strip() for line in args.concepts.read_text(encoding="utf-8").splitlines() if line.strip()]
    payload = json.loads(args.draft.read_text(encoding="utf-8"))
    rules = payload["rules"]
    if len(rules) != 449 or [rule["concept"] for rule in rules] != official:
        raise RuntimeError("draft does not contain the official 449 concepts in order")
    tokenizer = T5Tokenizer.from_pretrained(str(args.tokenizer), legacy=True)
    phrases: dict[str, set[str]] = defaultdict(set)
    for rule in rules:
        if rule["evaluation_class"] not in CLASSES:
            raise RuntimeError(f"invalid class: {rule['concept']}")
        patterns = rule["positive_patterns"]
        if rule["evaluation_class"] == "not_text_evaluable" and patterns:
            raise RuntimeError(f"non-evaluable concept has patterns: {rule['concept']}")
        if rule["evaluation_class"] != "not_text_evaluable" and not patterns:
            raise RuntimeError(f"evaluable concept has no pattern: {rule['concept']}")
        for pattern in patterns:
            encoded = tokenizer.encode(pattern["phrase"], add_special_tokens=False)
            if encoded != pattern["token_ids"] or len(encoded) < 2 or len(pattern["phrase"]) < 4:
                raise RuntimeError(f"unsafe or stale phrase encoding: {rule['concept']} / {pattern['phrase']}")
            contexts = [tokenizer.encode(value, add_special_tokens=False) for value in pattern["required_context_any"]]
            if contexts != pattern["context_token_ids"]:
                raise RuntimeError(f"stale context encoding: {rule['concept']}")
            phrases[pattern["phrase"].casefold()].add(rule["concept"])
        rule["semantic_review_status"] = "reviewed_v1_on_mapping_dev20"
        rule["locked_for_test"] = True
        canonical = json.dumps({k: rule[k] for k in ("concept", "evaluation_class", "positive_patterns", "forbidden_aliases")}, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        rule["rule_sha256"] = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    collisions = {phrase: sorted(concepts) for phrase, concepts in phrases.items() if len(concepts) > 1}
    if collisions:
        raise RuntimeError(f"cross-concept accepted-phrase collisions remain: {collisions}")
    frozen = {
        "status": "frozen_after_mapping_dev20_before_validation_eval80_and_test",
        "version": "1.0.0",
        "test_text_accessed": False,
        "concepts": 449,
        "class_counts": dict(Counter(rule["evaluation_class"] for rule in rules)),
        "accepted_patterns": sum(len(rule["positive_patterns"]) for rule in rules),
        "cross_concept_phrase_collisions": 0,
        "review_scope": "Every official concept received a semantic class; finite aliases were reviewed under the protocol. Dev20 match examples were used only to remove broad domain/function and ordinal-subtype ambiguity.",
        "no_fuzzy_matching": True,
        "rules": rules,
        "provenance": {
            "draft_sha256": sha256(args.draft),
            "dev20_audit_manifest_sha256": sha256(args.dev_audit),
            "official_concepts_sha256": sha256(args.concepts),
            "protocol_sha256": sha256(args.protocol),
            "tokenizer_spiece_sha256": sha256(args.tokenizer / "spiece.model"),
            "freezer_sha256": sha256(Path(__file__).resolve()),
        },
    }
    output_json = args.output / "concept_text_rules_v1_frozen.json"
    atomic_json(output_json, frozen)
    output_tsv = args.output / "concept_text_rules_v1_frozen.tsv"
    with output_tsv.open("w", encoding="utf-8", newline="") as stream:
        fields = ["concept", "concept_type", "evaluation_class", "canonical_phrase", "accepted_patterns", "accepted_phrases", "decision_reason", "rule_sha256", "locked_for_test"]
        writer = csv.DictWriter(stream, fieldnames=fields, delimiter="\t")
        writer.writeheader()
        for rule in rules:
            writer.writerow({
                "concept": rule["concept"], "concept_type": rule["concept_type"],
                "evaluation_class": rule["evaluation_class"], "canonical_phrase": rule["canonical_phrase"],
                "accepted_patterns": len(rule["positive_patterns"]),
                "accepted_phrases": json.dumps([p["phrase"] for p in rule["positive_patterns"]], ensure_ascii=False),
                "decision_reason": rule["decision_reason"], "rule_sha256": rule["rule_sha256"], "locked_for_test": True,
            })
    atomic_json(args.output / "rule_freeze_manifest.json", {
        "status": "frozen_before_validation_eval80_and_test",
        "test_text_accessed": False,
        "rules_json_sha256": sha256(output_json),
        "rules_tsv_sha256": sha256(output_tsv),
        "protocol_sha256": sha256(args.protocol),
        "freezer_sha256": sha256(Path(__file__).resolve()),
        "concepts": 449,
        "accepted_patterns": frozen["accepted_patterns"],
        "class_counts": frozen["class_counts"],
        "cross_concept_phrase_collisions": 0,
    })
    print(json.dumps(json.loads((args.output / "rule_freeze_manifest.json").read_text(encoding="utf-8")), indent=2))


if __name__ == "__main__":
    main()
