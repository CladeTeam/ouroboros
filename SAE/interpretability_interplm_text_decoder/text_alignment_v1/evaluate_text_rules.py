"""Apply frozen generated-text concept rules to validation-eval80 or locked test."""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import os
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix, save_npz
from transformers import T5Tokenizer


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


def occurrences(ids: list[int], needle: list[int]) -> list[tuple[int, int]]:
    if not needle:
        return []
    width = len(needle)
    return [(i, i + width) for i in range(len(ids) - width + 1) if ids[i:i + width] == needle]


def preceding_any(ids: list[int], start: int, needles: list[list[int]], window: int = 6) -> bool:
    region = ids[max(0, start - window):start]
    return any(occurrences(region, needle) for needle in needles)


def near_any(ids: list[int], start: int, end: int, needles: list[list[int]], window: int = 12) -> bool:
    region = ids[max(0, start - window):min(len(ids), end + window)]
    return any(occurrences(region, needle) for needle in needles)


def registry(rules: list[dict]) -> dict[int, list[tuple[int, dict]]]:
    result: dict[int, list[tuple[int, dict]]] = defaultdict(list)
    for rule_index, rule in enumerate(rules):
        for pattern in rule["positive_patterns"]:
            if pattern["token_ids"]:
                result[pattern["token_ids"][0]].append((rule_index, pattern))
    return result


def match_all(patterns: dict[int, list[tuple[int, dict]]], ids: list[int], tokenizer, negations: list[list[int]], uncertainties: list[list[int]]) -> dict[int, list[dict]]:
    raw: dict[int, list[dict]] = defaultdict(list)
    for start, token_id in enumerate(ids):
        for rule_index, pattern in patterns.get(token_id, []):
            needle = pattern["token_ids"]
            end = start + len(needle)
            if ids[start:end] != needle:
                continue
            if pattern["context_token_ids"] and not near_any(ids, start, end, pattern["context_token_ids"], 12):
                continue
            if preceding_any(ids, start, negations, 6):
                continue
            raw[rule_index].append({
                "start": start, "end": end, "phrase": pattern["phrase"],
                "matched_text": tokenizer.decode(ids[start:end], skip_special_tokens=True, clean_up_tokenization_spaces=False),
                "uncertain": preceding_any(ids, start, uncertainties, 6),
            })
    result: dict[int, list[dict]] = {}
    for index, matches in raw.items():
        seen, dedup = set(), []
        for match in sorted(matches, key=lambda x: (x["start"], x["end"], x["phrase"].casefold())):
            key = (match["start"], match["end"])
            if key not in seen:
                seen.add(key)
                dedup.append(match)
        result[index] = dedup
    return result


def load_truth(cache: Path) -> tuple[list[str], list[str], csr_matrix]:
    with (cache / "proteins.tsv").open(encoding="utf-8", newline="") as stream:
        accessions = [row["accession"] for row in csv.DictReader(stream, delimiter="\t")]
    concepts = [line.strip() for line in (cache / "concept_names.txt").read_text(encoding="utf-8").splitlines() if line.strip()]
    with np.load(cache / "protein_concepts.npz", allow_pickle=False) as data:
        matrix = csr_matrix((data["data"], data["indices"], data["indptr"]), shape=tuple(data["shape"]), dtype=np.int8)
    return accessions, concepts, matrix


def safe_div(numerator: int, denominator: int) -> float:
    return numerator / denominator if denominator else 0.0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("validation_eval80", "test"), required=True)
    parser.add_argument("--decoded", type=Path, required=True)
    parser.add_argument("--truth-cache", type=Path, required=True)
    parser.add_argument("--rules", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rule-lock", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if any(args.output.iterdir()):
        raise RuntimeError("evaluation output directory must be empty")
    if args.mode == "test":
        if args.rule_lock is None:
            raise RuntimeError("test evaluation requires the pre-test text-rule lock")
        lock = json.loads(args.rule_lock.read_text(encoding="utf-8"))
        if lock.get("status") != "text_rules_locked_after_test_decode_before_test_matching" or lock.get("test_text_accessed") is not True:
            raise RuntimeError("invalid post-decode/pre-matching text-rule lock")
        if lock.get("rules_sha256") != sha256(args.rules) or lock.get("matcher_sha256") != sha256(Path(__file__).resolve()):
            raise RuntimeError("test evaluator or rule table differs from pre-test lock")

    frozen = json.loads(args.rules.read_text(encoding="utf-8"))
    if frozen.get("status") != "frozen_after_mapping_dev20_before_validation_eval80_and_test" or frozen.get("test_text_accessed") is not False:
        raise RuntimeError("rule table is not in the expected frozen pre-test state")
    rules = frozen["rules"]
    tokenizer = T5Tokenizer.from_pretrained(str(args.tokenizer), legacy=True)
    patterns = registry(rules)
    negations = [tokenizer.encode(value, add_special_tokens=False) for value in ["no", "not", "without", "lacks", "lacking", "absent"]]
    uncertainties = [tokenizer.encode(value, add_special_tokens=False) for value in ["possible", "possibly", "potential", "potentially", "putative", "probable", "predicted"]]
    truth_accessions, concepts, truth = load_truth(args.truth_cache)
    if concepts != [rule["concept"] for rule in rules]:
        raise RuntimeError("truth and rule concept order mismatch")
    truth_row = {accession: index for index, accession in enumerate(truth_accessions)}

    selected_records: list[dict] = []
    with gzip.open(args.decoded, "rt", encoding="utf-8") as stream:
        for line in stream:
            record = json.loads(line)
            if args.mode == "test" or record["partition"] == "validation_eval80":
                selected_records.append(record)
    expected_count = 16_876 if args.mode == "validation_eval80" else 20_897
    if len(selected_records) != expected_count:
        raise RuntimeError(f"unexpected evaluation protein count: {len(selected_records)}")

    rows, cols = [], []
    events_path = args.output / "positive_text_matches.jsonl.gz"
    uncertain_matches = 0
    proteins_with_match = 0
    with gzip.open(events_path, "wt", encoding="utf-8", newline="\n") as event_stream:
        for output_row, record in enumerate(selected_records):
            ids = record["content_token_ids"]
            found = match_all(patterns, ids, tokenizer, negations, uncertainties)
            if found:
                proteins_with_match += 1
            for concept_index, matches in found.items():
                rows.append(output_row)
                cols.append(concept_index)
                uncertain_matches += int(any(item["uncertain"] for item in matches))
                event_stream.write(json.dumps({
                    "accession": record["accession"], "concept": concepts[concept_index],
                    "concept_index": concept_index, "matches": matches,
                    "generated_text": record["generated_text"],
                }, ensure_ascii=False, separators=(",", ":")) + "\n")
    prediction = csr_matrix((np.ones(len(rows), dtype=np.int8), (rows, cols)), shape=(len(selected_records), 449), dtype=np.int8)
    truth_indices = [truth_row[record["accession"]] for record in selected_records]
    truth_selected = truth[truth_indices].astype(np.int8)
    if prediction.nnz != len(rows):
        raise RuntimeError("duplicate protein-concept predictions escaped deduplication")
    prediction_path = args.output / "text_concept_predictions.npz"
    save_npz(prediction_path, prediction, compressed=True)
    accessions_path = args.output / "proteins.tsv"
    with accessions_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t")
        writer.writerow(["row", "accession"])
        writer.writerows(enumerate((record["accession"] for record in selected_records)))

    metrics_path = args.output / "concept_text_metrics.tsv"
    metric_rows = []
    with metrics_path.open("w", encoding="utf-8", newline="") as stream:
        fields = ["concept", "concept_type", "evaluation_class", "truth_positives", "predicted_mentions", "tp", "fp", "fn", "tn", "precision", "recall", "f1"]
        writer = csv.DictWriter(stream, fieldnames=fields, delimiter="\t")
        writer.writeheader()
        for index, rule in enumerate(rules):
            actual = truth_selected[:, index].toarray().ravel().astype(bool)
            predicted = prediction[:, index].toarray().ravel().astype(bool)
            tp = int(np.sum(actual & predicted)); fp = int(np.sum(~actual & predicted))
            fn = int(np.sum(actual & ~predicted)); tn = int(np.sum(~actual & ~predicted))
            precision = safe_div(tp, tp + fp); recall = safe_div(tp, tp + fn)
            f1 = safe_div(2 * precision * recall, precision + recall)
            row = {
                "concept": rule["concept"], "concept_type": rule["concept_type"], "evaluation_class": rule["evaluation_class"],
                "truth_positives": int(actual.sum()), "predicted_mentions": int(predicted.sum()),
                "tp": tp, "fp": fp, "fn": fn, "tn": tn,
                "precision": precision, "recall": recall, "f1": f1,
            }
            metric_rows.append(row)
            writer.writerow({**row, "precision": f"{precision:.8g}", "recall": f"{recall:.8g}", "f1": f"{f1:.8g}"})

    evaluable = [row for row in metric_rows if row["evaluation_class"] != "not_text_evaluable"]
    supported = [row for row in evaluable if row["truth_positives"] > 0]
    tp = sum(row["tp"] for row in evaluable); fp = sum(row["fp"] for row in evaluable); fn = sum(row["fn"] for row in evaluable)
    micro_precision = safe_div(tp, tp + fp); micro_recall = safe_div(tp, tp + fn)
    micro_f1 = safe_div(2 * micro_precision * micro_recall, micro_precision + micro_recall)
    class_summary = {}
    for class_name in sorted({row["evaluation_class"] for row in evaluable}):
        subset = [row for row in evaluable if row["evaluation_class"] == class_name]
        class_summary[class_name] = {
            "concepts": len(subset), "supported_concepts": sum(row["truth_positives"] > 0 for row in subset),
            "mean_f1_supported": float(np.mean([row["f1"] for row in subset if row["truth_positives"] > 0])) if any(row["truth_positives"] > 0 for row in subset) else 0.0,
            "concepts_with_mentions": sum(row["predicted_mentions"] > 0 for row in subset),
        }
    summary = {
        "status": "complete_locked_application" if args.mode == "test" else "complete_frozen_rules_validation_eval80",
        "mode": args.mode,
        "test_text_accessed": args.mode == "test",
        "proteins": len(selected_records),
        "official_concepts": 449,
        "text_evaluable_concepts": len(evaluable),
        "not_text_evaluable_concepts": 449 - len(evaluable),
        "supported_text_evaluable_concepts": len(supported),
        "concepts_with_at_least_one_predicted_mention": sum(row["predicted_mentions"] > 0 for row in evaluable),
        "proteins_with_at_least_one_match": proteins_with_match,
        "protein_concept_match_events": int(prediction.nnz),
        "uncertain_match_events": uncertain_matches,
        "micro": {"tp": tp, "fp": fp, "fn": fn, "precision": micro_precision, "recall": micro_recall, "f1": micro_f1},
        "macro_f1_all_evaluable": float(np.mean([row["f1"] for row in evaluable])),
        "macro_f1_supported_evaluable": float(np.mean([row["f1"] for row in supported])) if supported else 0.0,
        "class_summary": class_summary,
        "rules_sha256": sha256(args.rules),
        "matcher_sha256": sha256(Path(__file__).resolve()),
        "decoded_sha256": sha256(args.decoded),
        "truth_manifest_sha256": sha256(args.truth_cache / "manifest.json"),
        "protocol_sha256": sha256(args.protocol),
        "predictions_sha256": sha256(prediction_path),
        "events_sha256": sha256(events_path),
        "metrics_sha256": sha256(metrics_path),
        "proteins_sha256": sha256(accessions_path),
        "rule_lock_sha256": sha256(args.rule_lock) if args.rule_lock else None,
        "selection_or_tuning_on_this_partition": False,
    }
    atomic_json(args.output / "evaluation_manifest.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
