#!/usr/bin/env python3
"""Quantify frozen feature--generated-text temporal alignment.

For validation, inferential summaries use mapping_eval80 only.  Test applies
the same 81 feature--concept rows, validation denominators, text rules, and
10/phrase/10 windows without any selection or tuning.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import os
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import mannwhitneyu, wilcoxon


EXPECTED_FEATURES = 57
EXPECTED_ROWS = 81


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


def atomic_tsv(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=path.name, suffix=".tmp", dir=path.parent)
    os.close(fd)
    tmp = Path(tmp_name)
    try:
        frame.to_csv(tmp, sep="\t", index=False, lineterminator="\n", na_rep="NA")
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def load_events(path: Path, allowed_concepts: set[str]) -> tuple[dict[str, list[dict]], int]:
    by_accession: dict[str, list[dict]] = defaultdict(list)
    event_count = 0
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            record = json.loads(line)
            concept = str(record["concept"])
            if concept not in allowed_concepts:
                continue
            for match in record["matches"]:
                by_accession[str(record["accession"])].append({
                    "concept": concept,
                    "concept_index": int(record["concept_index"]),
                    "generated_text": str(record["generated_text"]),
                    **match,
                })
                event_count += 1
    return dict(by_accession), event_count


def load_decoded_for_events(path: Path, wanted: set[str]) -> dict[str, dict]:
    result: dict[str, dict] = {}
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            record = json.loads(line)
            accession = str(record["accession"])
            if accession in wanted:
                if accession in result:
                    raise RuntimeError(f"duplicate decoded accession: {accession}")
                result[accession] = record
    if set(result) != wanted:
        raise RuntimeError(f"decoded corpus lacks {len(wanted - set(result))} event proteins")
    return result


def mean_or_nan(values: np.ndarray) -> float:
    return float(values.mean()) if len(values) else math.nan


def max_or_nan(values: np.ndarray) -> float:
    return float(values.max()) if len(values) else math.nan


def bh_adjust(values: pd.Series) -> np.ndarray:
    raw = pd.to_numeric(values, errors="coerce").to_numpy(dtype=float)
    result = np.full(len(raw), np.nan, dtype=float)
    finite = np.flatnonzero(np.isfinite(raw))
    if not len(finite):
        return result
    order = finite[np.argsort(raw[finite], kind="mergesort")]
    adjusted = np.empty(len(order), dtype=float)
    running = 1.0
    total = len(order)
    for reverse_rank in range(total - 1, -1, -1):
        index = order[reverse_rank]
        rank = reverse_rank + 1
        running = min(running, raw[index] * total / rank)
        adjusted[reverse_rank] = min(running, 1.0)
    result[order] = adjusted
    return result


def text_partition(accession: str) -> str:
    digest = hashlib.sha256(("text-alignment-v1|" + accession).encode("utf-8")).digest()
    return "mapping_dev20" if int.from_bytes(digest, "big") % 5 == 0 else "mapping_eval80"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=("validation", "test"), required=True)
    parser.add_argument("--selection-dir", type=Path, required=True)
    parser.add_argument("--curves", type=Path, required=True)
    parser.add_argument("--decoded", type=Path, required=True)
    parser.add_argument("--text-evaluation", type=Path, required=True)
    parser.add_argument("--truth-cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    selection_manifest = read_json(args.selection_dir / "selection_manifest.json")
    high_path = args.selection_dir / "high_value_feature_concepts.tsv"
    if (
        selection_manifest.get("status") != "complete_and_frozen_before_token_activation_extraction"
        or selection_manifest.get("high_value_feature_concept_rows") != EXPECTED_ROWS
        or selection_manifest.get("unique_high_value_features") != EXPECTED_FEATURES
        or sha256(high_path) != selection_manifest["files"][high_path.name]["sha256"]
    ):
        raise RuntimeError("high-value feature--concept selection is not frozen")
    high = pd.read_csv(high_path, sep="\t")
    if len(high) != EXPECTED_ROWS or high["concept"].duplicated().any():
        raise RuntimeError("expected 81 unique high-value concepts")
    high["feature"] = high["feature"].astype(int)
    high["threshold"] = high["threshold"].astype(float)
    high_by_concept = {str(row.concept): row for row in high.itertuples(index=False)}
    feature_ids = np.asarray(sorted(high["feature"].unique()), dtype=np.int32)
    feature_column = {int(feature): i for i, feature in enumerate(feature_ids)}

    curve_manifest = read_json(args.curves / "manifest.json")
    expected_proteins = 21_045 if args.split == "validation" else 20_897
    if (
        curve_manifest.get("status") != "complete"
        or curve_manifest.get("split") != args.split
        or curve_manifest.get("proteins") != expected_proteins
        or curve_manifest.get("feature_count") != EXPECTED_FEATURES
        or curve_manifest.get("test_feature_selection_performed") is not False
        or curve_manifest.get("test_labels_accessed") is not False
        or curve_manifest.get("feature_ids") != feature_ids.tolist()
    ):
        raise RuntimeError("token-curve cache is incomplete or incompatible")

    evaluation_manifest = read_json(args.text_evaluation / "evaluation_manifest.json")
    expected_evaluation_status = (
        "complete_frozen_rules_validation_eval80"
        if args.split == "validation"
        else "complete_locked_application"
    )
    if (
        evaluation_manifest.get("status") != expected_evaluation_status
        or evaluation_manifest.get("selection_or_tuning_on_this_partition") is not False
    ):
        raise RuntimeError("frozen text-rule evaluation is incomplete")
    if args.split == "validation" and evaluation_manifest.get("mode") != "validation_eval80":
        raise RuntimeError("Level-4 validation must use mapping_eval80")
    if args.split == "test" and evaluation_manifest.get("mode") != "test":
        raise RuntimeError("Level-4 test requires the locked test text evaluation")
    if sha256(args.decoded) != evaluation_manifest.get("decoded_sha256"):
        raise RuntimeError("decoded text corpus hash differs from the frozen text evaluation")
    if sha256(args.truth_cache / "manifest.json") != evaluation_manifest.get("truth_manifest_sha256"):
        raise RuntimeError("official truth cache hash differs from the frozen text evaluation")
    event_path = args.text_evaluation / "positive_text_matches.jsonl.gz"
    if sha256(event_path) != evaluation_manifest["events_sha256"]:
        raise RuntimeError("text match event file hash mismatch")
    events_by_accession, high_event_count = load_events(event_path, set(high_by_concept))
    decoded_events = load_decoded_for_events(args.decoded, set(events_by_accession))

    proteins = pd.read_csv(args.truth_cache / "proteins.tsv", sep="\t")
    accessions = proteins["accession"].astype(str).to_numpy()
    if len(accessions) != expected_proteins or len(set(accessions)) != expected_proteins:
        raise RuntimeError("truth cache accession inventory mismatch")
    row_for_accession = {accession: i for i, accession in enumerate(accessions)}
    concepts = (args.truth_cache / "concept_names.txt").read_text(encoding="utf-8").splitlines()
    concept_column = {concept: i for i, concept in enumerate(concepts)}
    truth = sparse.load_npz(args.truth_cache / "protein_concepts.npz").tocsr()
    if truth.shape != (expected_proteins, 449):
        raise RuntimeError("official truth matrix has an unexpected shape")
    if not set(high_by_concept).issubset(concept_column):
        raise RuntimeError("high-value concept absent from official truth cache")
    partitions = np.asarray(
        [text_partition(accession) if args.split == "validation" else "test" for accession in accessions]
    )
    analysis_mask = partitions == ("mapping_eval80" if args.split == "validation" else "test")
    expected_analysis = 16_876 if args.split == "validation" else 20_897
    if int(analysis_mask.sum()) != expected_analysis:
        raise RuntimeError("analysis partition size mismatch")

    maxima = np.full((expected_proteins, EXPECTED_FEATURES), np.nan, dtype=np.float32)
    occurrence_rows: list[dict] = []
    relative_rows: list[dict] = []
    seen: set[str] = set()
    for item in curve_manifest["files"]:
        path = args.curves / item["npz"]
        if sha256(path) != item["npz_sha256"]:
            raise RuntimeError(f"token-curve hash mismatch: {path}")
        with np.load(path, allow_pickle=False) as data:
            chunk_accessions = data["accessions"].astype(str)
            offsets = np.asarray(data["token_offsets"], dtype=np.int64)
            token_ids = np.asarray(data["content_token_ids"], dtype=np.uint16)
            activations = np.asarray(data["normalized_activations"], dtype=np.float16)
            if not np.array_equal(data["feature_ids"].astype(np.int32), feature_ids):
                raise RuntimeError("feature order differs across token-curve chunks")
            for i, accession in enumerate(chunk_accessions):
                accession = str(accession)
                if accession in seen:
                    raise RuntimeError(f"duplicate curve accession: {accession}")
                seen.add(accession)
                row = row_for_accession[accession]
                begin, end = int(offsets[i]), int(offsets[i + 1])
                protein_tokens = token_ids[begin:end]
                protein_activation = activations[begin:end].astype(np.float32)
                if not len(protein_tokens) or protein_activation.shape != (len(protein_tokens), EXPECTED_FEATURES):
                    raise RuntimeError(f"invalid protein token curve: {accession}")
                maxima[row] = protein_activation.max(axis=0)
                if accession not in events_by_accession:
                    continue
                decoded = decoded_events[accession]
                if not np.array_equal(protein_tokens, np.asarray(decoded["content_token_ids"], dtype=np.uint16)):
                    raise RuntimeError(f"text-event/token-curve token IDs differ: {accession}")
                pieces = [str(piece) for piece in decoded["token_pieces"]]
                for event in events_by_accession[accession]:
                    association = high_by_concept[event["concept"]]
                    column = feature_column[int(association.feature)]
                    curve = protein_activation[:, column]
                    start, phrase_end = int(event["start"]), int(event["end"])
                    if not 0 <= start < phrase_end <= len(curve):
                        raise RuntimeError(f"invalid frozen phrase span for {accession}/{event['concept']}")
                    pre_start = max(0, start - 10)
                    post_end = min(len(curve), phrase_end + 10)
                    pre = curve[pre_start:start]
                    phrase = curve[start:phrase_end]
                    post = curve[phrase_end:post_end]
                    background = np.concatenate((curve[:pre_start], curve[post_end:]))
                    peak = int(np.argmax(curve))
                    if pre_start <= peak < start:
                        peak_bin = "before"
                    elif start <= peak < phrase_end:
                        peak_bin = "phrase"
                    elif phrase_end <= peak < post_end:
                        peak_bin = "after"
                    else:
                        peak_bin = "elsewhere"
                    official_truth = bool(truth[row, concept_column[event["concept"]]])
                    phrase_mean = mean_or_nan(phrase)
                    post_mean = mean_or_nan(post)
                    occurrence_id = len(occurrence_rows)
                    occurrence_rows.append({
                        "occurrence_id": occurrence_id,
                        "split": args.split,
                        "accession": accession,
                        "concept": event["concept"],
                        "feature": int(association.feature),
                        "official_truth": official_truth,
                        "uncertain_text_match": bool(event.get("uncertain", False)),
                        "phrase": str(event["phrase"]),
                        "matched_text": str(event["matched_text"]),
                        "phrase_start": start,
                        "phrase_end_exclusive": phrase_end,
                        "peak_token_index": peak,
                        "peak_bin": peak_bin,
                        "peak_to_phrase_start_lag": start - peak,
                        "global_peak_activation": float(curve[peak]),
                        "pre_mean": mean_or_nan(pre),
                        "pre_max": max_or_nan(pre),
                        "phrase_mean": phrase_mean,
                        "phrase_max": max_or_nan(phrase),
                        "post_mean": post_mean,
                        "post_max": max_or_nan(post),
                        "background_mean": mean_or_nan(background),
                        "background_max": max_or_nan(background),
                        "post_to_phrase_mean_ratio": post_mean / max(phrase_mean, 1e-12),
                        "locked_threshold": float(association.threshold),
                        "phrase_exceeds_locked_threshold": bool(max_or_nan(phrase) > float(association.threshold)),
                        "pre_token_pieces": json.dumps(pieces[pre_start:start], ensure_ascii=False, separators=(",", ":")),
                        "phrase_token_pieces": json.dumps(pieces[start:phrase_end], ensure_ascii=False, separators=(",", ":")),
                        "post_token_pieces": json.dumps(pieces[phrase_end:post_end], ensure_ascii=False, separators=(",", ":")),
                        "complete_generated_text": event["generated_text"],
                    })
                    for relative in range(-20, 21):
                        token_index = start + relative
                        relative_rows.append({
                            "occurrence_id": occurrence_id,
                            "split": args.split,
                            "accession": accession,
                            "concept": event["concept"],
                            "feature": int(association.feature),
                            "official_truth": official_truth,
                            "relative_to_phrase_start": relative,
                            "token_index": token_index if 0 <= token_index < len(curve) else pd.NA,
                            "token_piece": pieces[token_index] if 0 <= token_index < len(curve) else pd.NA,
                            "normalized_activation": float(curve[token_index]) if 0 <= token_index < len(curve) else math.nan,
                            "in_phrase": bool(start <= token_index < phrase_end) if 0 <= token_index < len(curve) else False,
                        })

    if seen != set(accessions) or not np.isfinite(maxima).all():
        raise RuntimeError("token curves do not cover the complete truth-cache accession inventory")
    occurrence = pd.DataFrame(occurrence_rows)
    relative = pd.DataFrame(relative_rows)
    if len(occurrence) != high_event_count:
        raise RuntimeError("high-value match occurrence count changed during curve join")

    text_metrics = pd.read_csv(args.text_evaluation / "concept_text_metrics.tsv", sep="\t").set_index("concept")
    mention_sets: dict[str, set[str]] = defaultdict(set)
    for accession, records in events_by_accession.items():
        for record in records:
            mention_sets[record["concept"]].add(accession)
    summary_rows: list[dict] = []
    for association in high.itertuples(index=False):
        concept = str(association.concept)
        feature = int(association.feature)
        column = feature_column[feature]
        concept_truth = np.asarray(truth[:, concept_column[concept]].toarray()).ravel().astype(bool)
        eligible_truth = concept_truth & analysis_mask
        mentioned = np.asarray([accession in mention_sets[concept] for accession in accessions]) & analysis_mask
        correct_mention = eligible_truth & mentioned
        omission = eligible_truth & ~mentioned
        x = maxima[correct_mention, column]
        y = maxima[omission, column]
        if len(x) and len(y):
            test = mannwhitneyu(x, y, alternative="two-sided")
            mention_p = float(test.pvalue)
            mention_effect = float(2 * test.statistic / (len(x) * len(y)) - 1)
        else:
            mention_p = math.nan
            mention_effect = math.nan

        concept_occurrences = occurrence[
            (occurrence["concept"] == concept) & (occurrence["official_truth"] == True)  # noqa: E712
        ] if len(occurrence) else occurrence
        phrase_values = pd.to_numeric(concept_occurrences.get("phrase_mean", pd.Series(dtype=float)), errors="coerce").to_numpy(float)
        background_values = pd.to_numeric(concept_occurrences.get("background_mean", pd.Series(dtype=float)), errors="coerce").to_numpy(float)
        paired = np.isfinite(phrase_values) & np.isfinite(background_values)
        if paired.sum() >= 2 and np.any(phrase_values[paired] != background_values[paired]):
            phrase_p = float(wilcoxon(phrase_values[paired], background_values[paired], alternative="two-sided").pvalue)
        else:
            phrase_p = math.nan
        peak_counts = concept_occurrences["peak_bin"].value_counts() if len(concept_occurrences) else pd.Series(dtype=int)
        level3 = text_metrics.loc[concept]
        summary_rows.append({
            "split": args.split,
            "concept": concept,
            "feature": feature,
            "locked_activation_threshold": float(association.threshold),
            "validation_locked_activation_f1": float(association.f1),
            "official_positive_proteins_in_analysis": int(eligible_truth.sum()),
            "correct_text_mention_proteins": int(correct_mention.sum()),
            "text_omission_proteins": int(omission.sum()),
            "level3_text_precision": float(level3["precision"]),
            "level3_text_recall": float(level3["recall"]),
            "level3_text_f1": float(level3["f1"]),
            "activation_max_mean_correct_mentions": float(x.mean()) if len(x) else math.nan,
            "activation_max_median_correct_mentions": float(np.median(x)) if len(x) else math.nan,
            "activation_max_mean_omissions": float(y.mean()) if len(y) else math.nan,
            "activation_max_median_omissions": float(np.median(y)) if len(y) else math.nan,
            "activation_positive_rate_correct_mentions": float((x > float(association.threshold)).mean()) if len(x) else math.nan,
            "activation_positive_rate_omissions": float((y > float(association.threshold)).mean()) if len(y) else math.nan,
            "mention_vs_omission_mannwhitney_p": mention_p,
            "mention_vs_omission_rank_biserial": mention_effect,
            "truth_positive_phrase_occurrences": int(len(concept_occurrences)),
            "phrase_mean_mean": float(np.nanmean(phrase_values)) if len(phrase_values) else math.nan,
            "background_mean_mean": float(np.nanmean(background_values)) if len(background_values) else math.nan,
            "phrase_minus_background_median": float(np.nanmedian(phrase_values - background_values)) if paired.any() else math.nan,
            "phrase_vs_background_wilcoxon_p": phrase_p,
            "peak_before_count": int(peak_counts.get("before", 0)),
            "peak_phrase_count": int(peak_counts.get("phrase", 0)),
            "peak_after_count": int(peak_counts.get("after", 0)),
            "peak_elsewhere_count": int(peak_counts.get("elsewhere", 0)),
            "peak_before_fraction": float(peak_counts.get("before", 0) / len(concept_occurrences)) if len(concept_occurrences) else math.nan,
            "peak_phrase_fraction": float(peak_counts.get("phrase", 0) / len(concept_occurrences)) if len(concept_occurrences) else math.nan,
            "peak_after_fraction": float(peak_counts.get("after", 0) / len(concept_occurrences)) if len(concept_occurrences) else math.nan,
            "peak_elsewhere_fraction": float(peak_counts.get("elsewhere", 0) / len(concept_occurrences)) if len(concept_occurrences) else math.nan,
            "median_peak_to_phrase_start_lag": float(concept_occurrences["peak_to_phrase_start_lag"].median()) if len(concept_occurrences) else math.nan,
            "median_post_to_phrase_mean_ratio": float(concept_occurrences["post_to_phrase_mean_ratio"].median()) if len(concept_occurrences) else math.nan,
        })
    summary = pd.DataFrame(summary_rows)
    summary["mention_vs_omission_q_bh"] = bh_adjust(summary["mention_vs_omission_mannwhitney_p"])
    summary["phrase_vs_background_q_bh"] = bh_adjust(summary["phrase_vs_background_wilcoxon_p"])

    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    summary_path = output / "feature_text_alignment_summary.tsv"
    occurrence_path = output / "phrase_occurrences.tsv.gz"
    relative_path = output / "phrase_start_relative_curves.tsv.gz"
    maxima_path = output / "protein_feature_maxima.npz"
    atomic_tsv(summary_path, summary)
    occurrence.to_csv(occurrence_path, sep="\t", index=False, compression="gzip", lineterminator="\n", na_rep="NA")
    relative.to_csv(relative_path, sep="\t", index=False, compression="gzip", lineterminator="\n", na_rep="NA")
    fd, tmp_name = tempfile.mkstemp(prefix=maxima_path.name, suffix=".npz", dir=output)
    os.close(fd)
    tmp = Path(tmp_name)
    try:
        np.savez_compressed(tmp, accessions=accessions.astype("U32"), partitions=partitions.astype("U16"),
                            feature_ids=feature_ids, normalized_maxima=maxima.astype(np.float32))
        os.replace(tmp, maxima_path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise

    manifest = {
        "status": "complete",
        "level": 4,
        "split": args.split,
        "selection_or_tuning_on_this_split": False,
        "validation_partition": "mapping_eval80" if args.split == "validation" else None,
        "test_policy": "frozen application only" if args.split == "test" else None,
        "analysis_proteins": expected_analysis,
        "feature_concept_rows": len(high),
        "features": len(feature_ids),
        "high_value_text_match_occurrences_all_truth_states": len(occurrence),
        "truth_positive_text_match_occurrences": int(occurrence["official_truth"].sum()) if len(occurrence) else 0,
        "pre_phrase_tokens": 10,
        "post_phrase_tokens": 10,
        "relative_curve_offsets": [-20, 20],
        "mention_omission_test": "two-sided Mann-Whitney U on per-protein normalized feature maxima among official concept-positive proteins",
        "phrase_background_test": "two-sided paired Wilcoxon signed-rank on phrase mean versus same-protein background mean for truth-positive phrase occurrences",
        "multiple_testing": "Benjamini-Hochberg separately within this split and endpoint across finite tests among all 81 frozen rows",
        "selection_manifest_sha256": sha256(args.selection_dir / "selection_manifest.json"),
        "curve_manifest_sha256": sha256(args.curves / "manifest.json"),
        "decoded_sha256": sha256(args.decoded),
        "text_evaluation_manifest_sha256": sha256(args.text_evaluation / "evaluation_manifest.json"),
        "truth_manifest_sha256": sha256(args.truth_cache / "manifest.json"),
        "analyzer_sha256": sha256(Path(__file__).resolve()),
        "outputs": {
            summary_path.name: sha256(summary_path),
            occurrence_path.name: sha256(occurrence_path),
            relative_path.name: sha256(relative_path),
            maxima_path.name: sha256(maxima_path),
        },
    }
    atomic_json(output / "manifest.json", manifest)
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
