"""Validation-lock and locked-test evaluation for the self-generating random decoder SAE.

The primary denominator is every eligible protein. Proteins whose shuffled decoder
emits no non-PAD/non-EOS token receive an implicit all-zero feature-maxima row.
Feature, threshold, and validation-max normalization are selected on validation;
test collection extracts only validation-selected features and never reads labels.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy import sparse, stats

ROOT = Path(__file__).resolve().parent
WORKSPACE = ROOT.parent
sys.path.insert(0, str(ROOT / "server_bundle_v1" / "scripts"))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "random_self_generation_full"))

from collect_validation_feature_maxima import FeatureEncoder, load_normalization, protein_feature_maxima  # noqa: E402
from fingerprint import decoder_fingerprint  # noqa: E402
from local_replay_train_sae import load_sequence_shard, saved_token_rows  # noqa: E402
from server_generate_layer24 import atomic_json, atomic_npz, load_model, sha256  # noqa: E402
from train_random_self_nonpad_sae import effective_records, replay_nonpad  # noqa: E402

FP = "f2a5cbd07d942282827bf1040580e1b3a3872490958bb65516fbdc8689c926a4"
CHECKPOINT_SHA = "f11f6295794d027e03d6844d5b6d685641ca04d3558536416663ffddaa0b4067"
WIDTH = 10_240
TOKENS = {
    "validation": ROOT / "server_tokens" / "decoder_layer24_random_self_validation_tokens_v1_b512",
    "test": ROOT / "server_tokens" / "decoder_layer24_random_self_test_tokens_v1_b512",
}
SEQUENCES = {
    "validation": ROOT / "server_validation_bundle_v1",
    "test": ROOT / "local_test_bundle_v1",
}
EXPECTED = {
    "validation": {"proteins": 21_045, "effective": 1_474, "states": 742_376},
    "test": {"proteins": 20_897, "effective": 1_395, "states": 704_411},
}
VALID_TARGETS = ROOT / "cache" / "validation_protein_concepts_v2"
TEST_TARGETS = ROOT / "cache" / "test_protein_concepts_locked449_v1"
TRAIN = ROOT / "runs" / "random_self_nonpad_layer24_full_v1" / "train"
NORMALIZATION = ROOT / "runs" / "random_self_nonpad_layer24_normalization_hash10000" / "layer24_normalization.npz"
VALID_OUTPUT = ROOT / "runs" / "random_self_nonpad_layer24_full_v1" / "validation_full_random_self_v1"
TEST_OUTPUT = ROOT / "runs" / "random_self_nonpad_layer24_full_v1" / "test_locked_random_self_v1"
AUTH = ROOT / "RANDOM_SELF_LOCKED_TEST_AUTHORIZATION_2026-09-15.json"
CHECKPOINT = WORKSPACE / "model_weights" / "dual_t5_large_newds_v5" / "best_recovery" / "dual_model.pt"
PROTOCOL = ROOT / "VALIDATION_EVALUATION_LOCK_v2.json"
REAL_RESULTS = ROOT / "runs" / "layer24_full_real_v1" / "test_locked_real_v1" / "locked_test_results_335.tsv"
REPORT = ROOT / "runs" / "random_self_nonpad_layer24_full_v1" / "random_vs_real_report_v1"


class SelectedFeatureEncoder(torch.nn.Module):
    def __init__(self, state: dict[str, torch.Tensor], center: np.ndarray, scale: float, ids: np.ndarray):
        super().__init__()
        selected = torch.from_numpy(ids.astype(np.int64, copy=False))
        self.register_buffer("sae_bias", state["bias"].detach().float())
        self.register_buffer("weight", state["encoder.weight"].detach().float()[selected])
        self.register_buffer("encoder_bias", state["encoder.bias"].detach().float()[selected])
        self.register_buffer("center", torch.from_numpy(center.astype(np.float32, copy=False)))
        self.register_buffer("scale", torch.tensor(float(scale), dtype=torch.float32))

    @property
    def width(self) -> int:
        return int(self.weight.shape[0])

    def forward(self, raw: torch.Tensor) -> torch.Tensor:
        normalized = (raw - self.center) / self.scale
        return torch.relu(F.linear(normalized - self.sae_bias, self.weight, self.encoder_bias))


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write_tsv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def boolean_values(series: pd.Series) -> np.ndarray:
    if series.dtype == bool:
        return series.to_numpy(dtype=bool)
    normalized = series.astype(str).str.strip().str.lower()
    if not normalized.isin(("true", "false")).all():
        raise RuntimeError(f"invalid boolean column: {series.name}")
    return normalized.eq("true").to_numpy(dtype=bool)


def accession_inventory(split: str) -> set[str]:
    path = SEQUENCES[split] / "data" / "eligible_sequences" / "eligible_index.tsv.gz"
    accessions: set[str] = set()
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        next(stream)
        for line in stream:
            accessions.add(line.split("\t", 1)[0])
    return accessions


def check_common(split: str) -> tuple[dict, dict]:
    token_path = TOKENS[split] / "token_corpus_manifest.json"
    token = read_json(token_path)
    train = read_json(TRAIN / "manifest.json")
    expected = EXPECTED[split]
    if (token.get("status") != "complete" or token.get("split") != split
            or token.get("proteins") != expected["proteins"]
            or token.get("proteins_with_nonpad") != expected["effective"]
            or token.get("nonpad_content_tokens") != expected["states"]
            or token.get("decoder_fp16_fingerprint_sha256") != FP
            or token.get("test_labels_accessed") is not False):
        raise RuntimeError(f"{split} random-self token corpus is incomplete or changed")
    if (train.get("status") != "complete_full_epoch" or train.get("step") != 61_983
            or train.get("data_state", {}).get("effective_proteins") != 252_450
            or train.get("data_state", {}).get("nonpad_states") != 126_940_618
            or train.get("candidate_sha256") != sha256(TRAIN / "candidate.pt")
            or train.get("normalization_sha256") != sha256(NORMALIZATION)
            or train.get("provenance", {}).get("decoder_fp16_fingerprint", {}).get("sha256") != FP
            or train.get("test_accessed") is not False):
        raise RuntimeError("random-self SAE training artefacts are incomplete or changed")
    if sha256(CHECKPOINT) != CHECKPOINT_SHA:
        raise RuntimeError("dual-model checkpoint differs from the frozen checkpoint")
    if len(accession_inventory(split)) != expected["proteins"]:
        raise RuntimeError(f"{split} sequence inventory is incomplete")
    return token, train


def load_random_model(token: dict):
    model, _ = load_model(
        WORKSPACE / "dual_training_t5", CHECKPOINT,
        WORKSPACE / "hf_weights" / "prot_t5_xl_uniref50",
        WORKSPACE / "hf_weights" / "t5-base",
        randomize_text_decoder_seed=1701,
    )
    fingerprint = decoder_fingerprint(model)
    if fingerprint["sha256"] != FP or token["decoder_fp16_fingerprint_sha256"] != FP:
        raise RuntimeError("local shuffled decoder does not match server generation")
    return model, fingerprint


def collection_config(split: str, token: dict, train: dict, feature_ids: np.ndarray | None) -> dict:
    return {
        "status": "frozen_before_random_self_replay",
        "split": split,
        "arm": "random_self_nonpad",
        "test_sequence_accessed": split == "test",
        "test_labels_accessed_during_extraction": False,
        "test_feature_selection_performed": False,
        "proteins": EXPECTED[split]["proteins"],
        "effective_proteins": EXPECTED[split]["effective"],
        "implicit_zero_proteins": EXPECTED[split]["proteins"] - EXPECTED[split]["effective"],
        "nonpad_states": EXPECTED[split]["states"],
        "layer": 24,
        "dictionary_size": WIDTH,
        "selected_feature_ids": None if feature_ids is None else feature_ids.tolist(),
        "aggregation": "per-protein max over random-self emitted non-PAD/non-EOS positions; all-PAD proteins are implicit zeros",
        "stored_maxima_dtype": "float16",
        "replay_mismatch_policy": "keep saved random-self prefixes; count mismatches",
        "randomization_seed": 1701,
        "decoder_fp16_fingerprint_sha256": FP,
        "collector_sha256": sha256(Path(__file__)),
        "token_manifest_sha256": sha256(TOKENS[split] / "token_corpus_manifest.json"),
        "sequence_manifest_sha256": sha256(SEQUENCES[split] / "data" / "eligible_sequences" / "sequence_bundle_manifest.json"),
        "train_manifest_sha256": sha256(TRAIN / "manifest.json"),
        "candidate_sha256": train["candidate_sha256"],
        "normalization_sha256": train["normalization_sha256"],
        "checkpoint_sha256": CHECKPOINT_SHA,
        "validation_lock_sha256": None if split == "validation" else sha256(VALID_OUTPUT / "lock_manifest.json"),
    }


def collect(split: str, args: argparse.Namespace) -> None:
    token, train = check_common(split)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for random-self replay")
    torch.backends.cuda.matmul.allow_tf32 = True
    output = VALID_OUTPUT if split == "validation" else TEST_OUTPUT
    if (output / ("manifest.json" if split == "validation" else "feature_manifest.json")).exists():
        raise RuntimeError(f"completed {split} feature cache already exists")
    if split == "validation":
        feature_ids = None
    else:
        lock_manifest = read_json(VALID_OUTPUT / "lock_manifest.json")
        locks = pd.read_csv(VALID_OUTPUT / lock_manifest["locked_concepts_file"], sep="\t")
        feature_ids = np.sort(locks["feature"].astype(int).unique()).astype(np.int32)
    config = collection_config(split, token, train, feature_ids)
    output.mkdir(parents=True, exist_ok=True)
    (output / "chunks").mkdir(exist_ok=True)
    config_path = output / "collection_config.json"
    if config_path.exists() and read_json(config_path) != config:
        raise RuntimeError("partial feature cache has a different frozen configuration")
    atomic_json(config_path, config)
    config_hash = sha256(config_path)

    candidate = torch.load(TRAIN / "candidate.pt", map_location="cpu", weights_only=False)
    if candidate.get("status") != "complete_full_epoch" or candidate.get("step") != 61_983:
        raise RuntimeError("random-self SAE candidate is incomplete")
    if candidate.get("provenance", {}).get("normalization_sha256") != sha256(NORMALIZATION):
        raise RuntimeError("candidate normalization provenance differs")
    center, scale = load_normalization(NORMALIZATION)
    if feature_ids is None:
        encoder = FeatureEncoder(candidate["model"], center, scale).cuda().eval()
    else:
        encoder = SelectedFeatureEncoder(candidate["model"], center, scale, feature_ids).cuda().eval()
    del candidate
    model, fingerprint = load_random_model(token)
    pad_id = int(model.text_tokenizer.pad_token_id)
    eos_id = int(model.text_tokenizer.eos_token_id)

    all_expected = accession_inventory(split)
    seen_all: set[str] = set()
    seen_effective: set[str] = set()
    files = []
    source_proteins = effective_proteins = states = 0
    stat_totals: dict[str, int] = {}
    current_shard = None
    sequence_map = None
    started = time.time()
    for index, item in enumerate(token["files"]):
        npz_path = TOKENS[split] / item["npz"]
        metadata_path = TOKENS[split] / item["metadata"]
        if sha256(npz_path) != item["npz_sha256"] or sha256(metadata_path) != item["metadata_sha256"]:
            raise RuntimeError(f"token chunk hash mismatch: {npz_path}")
        metadata = read_json(metadata_path)
        if (metadata.get("status") != "complete" or metadata.get("split") != split
                or metadata.get("test_labels_accessed") is not False
                or metadata.get("decoder_fp16_fingerprint_sha256") != FP):
            raise RuntimeError(f"invalid random-self token metadata: {metadata_path}")
        records = metadata["records"]
        all_accessions = [str(row["accession"]) for row in records]
        if seen_all.intersection(all_accessions) or len(all_accessions) != len(set(all_accessions)):
            raise RuntimeError("duplicate source accession in random-self corpus")
        seen_all.update(all_accessions)
        token_rows = saved_token_rows(npz_path, metadata)
        effective, rows, counts = effective_records(metadata, token_rows, pad_id, eos_id)
        out_npz = output / "chunks" / f"input_{index:04d}.npz"
        out_meta = out_npz.with_suffix(".json")
        if out_meta.exists():
            prior = read_json(out_meta)
            if (prior.get("status") != "complete" or prior.get("config_sha256") != config_hash
                    or prior.get("input_npz_sha256") != item["npz_sha256"]
                    or prior.get("npz_sha256") != sha256(out_npz)):
                raise RuntimeError(f"incompatible cached maxima: {out_meta}")
            effective_accessions = prior["effective_accessions"]
            chunk_states = int(prior["nonpad_states"])
            chunk_stats = prior["replay_stats"]
        else:
            shard = int(metadata["shard"])
            if shard != current_shard:
                sequence_map = load_sequence_shard(SEQUENCES[split], shard)
                current_shard = shard
            effective_accessions = []
            blocks = []
            chunk_states = 0
            chunk_stats: dict[str, int] = {}
            for begin in range(0, len(effective), args.replay_batch_size):
                batch_records = effective[begin:begin + args.replay_batch_size]
                batch_rows = rows[begin:begin + args.replay_batch_size]
                batch_counts = counts[begin:begin + args.replay_batch_size]
                sequences = [sequence_map[str(row["accession"])] for row in batch_records]
                for record, sequence in zip(batch_records, sequences):
                    if hashlib.sha256(sequence.encode("ascii")).hexdigest() != record["normalized_sequence_sha256"]:
                        raise RuntimeError(f"sequence hash mismatch: {record['accession']}")
                raw, replay_stats = replay_nonpad(model, sequences, batch_rows, batch_counts)
                blocks.append(protein_feature_maxima(encoder, raw, batch_counts, torch.device("cuda:0")))
                effective_accessions.extend(str(row["accession"]) for row in batch_records)
                chunk_states += len(raw)
                for key, value in replay_stats.items():
                    chunk_stats[key] = chunk_stats.get(key, 0) + int(value)
                del raw
            values = (np.concatenate(blocks, axis=0) if blocks
                      else np.empty((0, encoder.width), dtype=np.float16))
            if values.shape != (len(effective_accessions), encoder.width) or not np.isfinite(values).all():
                raise RuntimeError("invalid effective feature-maxima matrix")
            atomic_npz(out_npz, accessions=np.asarray(effective_accessions), maxima=values)
            atomic_json(out_meta, {
                "status": "complete", "split": split,
                "test_labels_accessed": False, "test_feature_selection_performed": False,
                "config_sha256": config_hash, "input_npz_sha256": item["npz_sha256"],
                "source_proteins": len(records), "effective_proteins": len(effective_accessions),
                "implicit_zero_proteins": len(records) - len(effective_accessions),
                "effective_accessions": effective_accessions, "nonpad_states": chunk_states,
                "replay_stats": chunk_stats, "npz_sha256": sha256(out_npz),
            })
        if seen_effective.intersection(effective_accessions) or len(effective_accessions) != len(set(effective_accessions)):
            raise RuntimeError("duplicate effective accession in feature cache")
        seen_effective.update(effective_accessions)
        source_proteins += len(records)
        effective_proteins += len(effective_accessions)
        states += chunk_states
        for key, value in chunk_stats.items():
            stat_totals[key] = stat_totals.get(key, 0) + int(value)
        files.append({
            "npz": str(out_npz.relative_to(output)).replace("\\", "/"),
            "metadata": str(out_meta.relative_to(output)).replace("\\", "/"),
            "npz_sha256": sha256(out_npz), "source_proteins": len(records),
            "effective_proteins": len(effective_accessions),
        })
        print(json.dumps({"event": f"random_self_{split}_maxima_chunk", "index": index,
                          "chunks_total": len(token["files"]), "source_proteins": source_proteins,
                          "effective_proteins": effective_proteins, "nonpad_states": states,
                          "elapsed_seconds": time.time() - started}), flush=True)
        if args.max_chunks is not None and index + 1 >= args.max_chunks:
            return
    expected = EXPECTED[split]
    if (seen_all != all_expected or source_proteins != expected["proteins"]
            or effective_proteins != expected["effective"] or states != expected["states"]):
        raise RuntimeError(f"{split} feature cache coverage is incomplete")
    manifest_name = "manifest.json" if split == "validation" else "feature_manifest.json"
    atomic_json(output / manifest_name, {
        "status": "complete", "purpose": f"random-self {split} per-protein SAE maxima",
        "split": split, "arm": "random_self_nonpad",
        "test_sequence_accessed": split == "test",
        "test_labels_accessed_during_extraction": False,
        "test_feature_selection_performed": False,
        "config_sha256": config_hash, "collection_config": config,
        "source_proteins": source_proteins, "effective_proteins": effective_proteins,
        "implicit_zero_proteins": source_proteins - effective_proteins,
        "nonpad_states": states, "replay_stats": stat_totals,
        "decoder_fingerprint": fingerprint, "feature_ids": None if feature_ids is None else feature_ids.tolist(),
        "files": files, "elapsed_seconds": time.time() - started,
    })


def load_effective_maxima(output: Path, manifest: dict, row_index: dict[str, int], width: int):
    rows_out = []
    values_out = []
    seen: set[str] = set()
    for item in manifest["files"]:
        path = output / item["npz"]
        if sha256(path) != item["npz_sha256"]:
            raise RuntimeError(f"feature cache hash mismatch: {path}")
        with np.load(path, allow_pickle=False) as data:
            accessions = data["accessions"].astype(str).tolist()
            values = data["maxima"].astype(np.float32)
        if values.shape != (len(accessions), width) or seen.intersection(accessions):
            raise RuntimeError("invalid or duplicate effective maxima")
        seen.update(accessions)
        rows_out.extend(row_index[a] for a in accessions)
        values_out.append(values)
    matrix = np.concatenate(values_out, axis=0) if values_out else np.empty((0, width), np.float32)
    return np.asarray(rows_out, dtype=np.int64), matrix


def lock_validation() -> None:
    token, train = check_common("validation")
    if (VALID_OUTPUT / "lock_manifest.json").exists():
        raise RuntimeError("random-self validation lock already exists")
    manifest = read_json(VALID_OUTPUT / "manifest.json")
    targets_manifest = read_json(VALID_TARGETS / "manifest.json")
    if (manifest.get("status") != "complete" or manifest.get("split") != "validation"
            or manifest.get("source_proteins") != 21_045 or manifest.get("effective_proteins") != 1_474
            or manifest.get("test_labels_accessed_during_extraction") is not False
            or targets_manifest.get("proteins") != 21_045 or targets_manifest.get("concepts") != 449):
        raise RuntimeError("validation feature or target cache is incomplete")
    proteins = pd.read_csv(VALID_TARGETS / "proteins.tsv", sep="\t")
    concepts = pd.read_csv(VALID_TARGETS / "concept_metadata.tsv", sep="\t")
    truth = sparse.load_npz(VALID_TARGETS / "protein_concepts.npz").tocsr()
    if truth.shape != (21_045, 449) or len(proteins) != 21_045 or len(concepts) != 449:
        raise RuntimeError("validation target dimensions differ")
    row_index = {str(a): i for i, a in enumerate(proteins["accession"])}
    effective_rows, maxima = load_effective_maxima(VALID_OUTPUT, manifest, row_index, WIDTH)
    if len(effective_rows) != 1_474 or len(set(effective_rows.tolist())) != 1_474:
        raise RuntimeError("effective validation row inventory differs")
    raw_max = maxima.max(axis=0) if len(maxima) else np.zeros(WIDTH, np.float32)
    denominator = np.maximum(raw_max, np.float32(1e-12))
    normalized = maxima / denominator
    protocol = read_json(PROTOCOL)
    thresholds = np.asarray(protocol["feature_scoring"]["thresholds"], dtype=np.float32)
    if not np.allclose(thresholds, [0, 0.15, 0.5, 0.6, 0.8], rtol=0, atol=1e-7):
        raise RuntimeError("threshold grid differs from frozen protocol")
    positive = np.asarray(truth.sum(axis=0)).ravel().astype(np.int64)
    negative = len(proteins) - positive
    eligible = boolean_values(concepts["official_eligible"])
    aa_level = boolean_values(concepts["aa_level"])
    score_eligible = eligible & (positive > 0) & (negative > 0)
    if eligible.sum() != 335 or score_eligible.sum() != 335 or (score_eligible & ~aa_level).sum() != 224:
        raise RuntimeError("validation eligibility differs from the frozen 335/224 inventory")
    truth_effective = truth[effective_rows]
    best_f1 = np.full(449, -1.0, np.float32)
    best_feature = np.full(449, -1, np.int32)
    best_threshold = np.full(449, np.nan, np.float32)
    best_precision = np.zeros(449, np.float32)
    best_recall = np.zeros(449, np.float32)
    for threshold in thresholds:
        predicted = normalized > threshold
        predicted_positive = predicted.sum(axis=0, dtype=np.int64)
        tp = np.asarray(truth_effective.T @ predicted.astype(np.int32), dtype=np.int64)
        f1 = np.divide(2 * tp, positive[:, None] + predicted_positive[None, :],
                       out=np.zeros((449, WIDTH), np.float32),
                       where=(positive[:, None] + predicted_positive[None, :]) > 0)
        chosen = f1.argmax(axis=1)
        score = f1[np.arange(449), chosen]
        improve = score > best_f1
        best_f1[improve] = score[improve]
        best_feature[improve] = chosen[improve]
        best_threshold[improve] = threshold
        tp_chosen = tp[np.arange(449), chosen]
        pred_chosen = predicted_positive[chosen]
        precision = np.divide(tp_chosen, pred_chosen, out=np.zeros(449, np.float32), where=pred_chosen > 0)
        recall = np.divide(tp_chosen, positive, out=np.zeros(449, np.float32), where=positive > 0)
        best_precision[improve] = precision[improve]
        best_recall[improve] = recall[improve]
        print(json.dumps({"event": "random_validation_threshold_scored", "threshold": float(threshold),
                          "eligible_mean_best_f1": float(best_f1[score_eligible].mean())}), flush=True)

    norm_path = VALID_OUTPUT / "locked_validation_feature_maxima.npz"
    with norm_path.with_suffix(".npz.tmp").open("wb") as stream:
        np.savez_compressed(stream, raw_max=raw_max, denominator=denominator)
    os.replace(norm_path.with_suffix(".npz.tmp"), norm_path)
    rows = []
    for i, item in concepts.iterrows():
        rows.append({
            "concept": item["concept"], "eligible": bool(score_eligible[i]), "aa_level": bool(aa_level[i]),
            "positive_proteins": int(positive[i]), "negative_proteins": int(negative[i]),
            "feature": int(best_feature[i]) if score_eligible[i] else "",
            "threshold": float(best_threshold[i]) if score_eligible[i] else "",
            "precision": float(best_precision[i]) if score_eligible[i] else "",
            "recall": float(best_recall[i]) if score_eligible[i] else "",
            "f1": float(best_f1[i]) if score_eligible[i] else "",
        })
    all_path = VALID_OUTPUT / "all_449_concepts.tsv"
    locked_path = VALID_OUTPUT / "locked_335_feature_concept_threshold.tsv"
    write_tsv(all_path, rows)
    write_tsv(locked_path, [row for row in rows if row["eligible"]])
    lock = {
        "status": "locked_on_full_validation", "scope": "random_self_nonpad_validation_full",
        "split": "validation", "test_accessed": False,
        "proteins": 21_045, "effective_proteins": 1_474, "implicit_zero_proteins": 19_571,
        "official_concepts": 449, "locked_eligible_concepts": 335, "locked_non_aa_concepts": 224,
        "candidate_sha256": train["candidate_sha256"], "normalization_sha256": train["normalization_sha256"],
        "token_manifest_sha256": sha256(TOKENS["validation"] / "token_corpus_manifest.json"),
        "target_manifest_sha256": sha256(VALID_TARGETS / "manifest.json"),
        "feature_cache_manifest_sha256": sha256(VALID_OUTPUT / "manifest.json"),
        "validation_protocol_sha256": sha256(PROTOCOL), "selection_code_sha256": sha256(Path(__file__)),
        "feature_activation": "per-protein max over random-self non-PAD/non-EOS positions; all-PAD proteins fixed to zero",
        "feature_normalization": "divide by feature-specific full-validation maximum; denominator clamp 1e-12",
        "threshold_operator": ">", "thresholds": [float(x) for x in thresholds],
        "tie_break": "lowest feature ID, then lowest threshold in ascending grid",
        "normalization_file": norm_path.name, "normalization_file_sha256": sha256(norm_path),
        "all_concepts_file": all_path.name, "all_concepts_sha256": sha256(all_path),
        "locked_concepts_file": locked_path.name, "locked_concepts_sha256": sha256(locked_path),
        "validation_mean_selected_f1": float(best_f1[score_eligible].mean()),
        "validation_mean_selected_f1_non_aa": float(best_f1[score_eligible & ~aa_level].mean()),
        "warning": "selected validation F1 is optimistic; test must apply this lock without selection",
    }
    atomic_json(VALID_OUTPUT / "lock_manifest.json", lock)
    print(json.dumps({"event": "random_self_full_validation_locked", **lock}), flush=True)


def authorize_test() -> None:
    token, _ = check_common("test")
    lock = read_json(VALID_OUTPUT / "lock_manifest.json")
    target_manifest = read_json(TEST_TARGETS / "manifest.json")
    if (lock.get("status") != "locked_on_full_validation" or lock.get("locked_eligible_concepts") != 335
            or target_manifest.get("status") != "complete" or target_manifest.get("proteins") != 20_897
            or target_manifest.get("test_feature_selection_performed") is not False):
        raise RuntimeError("validation lock or locked test target cache is incomplete")
    payload = {
        "status": "frozen_before_random_self_locked_test_application",
        "user_authorization": "2026-09-15 request to download completed random tokens and perform random-weight analysis",
        "allow_test_sequence_replay": True, "allow_test_label_access_after_feature_extraction": True,
        "allow_test_feature_selection": False,
        "evaluator_sha256": sha256(Path(__file__)),
        "test_token_manifest_sha256": sha256(TOKENS["test"] / "token_corpus_manifest.json"),
        "validation_lock_manifest_sha256": sha256(VALID_OUTPUT / "lock_manifest.json"),
        "test_target_manifest_sha256": sha256(TEST_TARGETS / "manifest.json"),
        "random_decoder_fp16_fingerprint_sha256": FP,
        "test_token_proteins": token["proteins"],
    }
    if AUTH.exists() and read_json(AUTH) != payload:
        raise RuntimeError("existing random-self test authorization differs")
    atomic_json(AUTH, payload)


def score_test() -> None:
    check_common("test")
    auth = read_json(AUTH)
    lock_manifest = read_json(VALID_OUTPUT / "lock_manifest.json")
    feature_manifest = read_json(TEST_OUTPUT / "feature_manifest.json")
    if (auth.get("allow_test_feature_selection") is not False
            or auth.get("evaluator_sha256") != sha256(Path(__file__))
            or auth.get("validation_lock_manifest_sha256") != sha256(VALID_OUTPUT / "lock_manifest.json")
            or auth.get("test_token_manifest_sha256") != sha256(TOKENS["test"] / "token_corpus_manifest.json")):
        raise RuntimeError("random-self locked-test authorization differs")
    if (feature_manifest.get("status") != "complete" or feature_manifest.get("source_proteins") != 20_897
            or feature_manifest.get("effective_proteins") != 1_395
            or feature_manifest.get("test_labels_accessed_during_extraction") is not False
            or feature_manifest.get("test_feature_selection_performed") is not False):
        raise RuntimeError("random-self test feature cache is incomplete")
    locks = pd.read_csv(VALID_OUTPUT / lock_manifest["locked_concepts_file"], sep="\t")
    with np.load(VALID_OUTPUT / lock_manifest["normalization_file"], allow_pickle=False) as data:
        denominator = data["denominator"].astype(np.float32)
    proteins = pd.read_csv(TEST_TARGETS / "proteins.tsv", sep="\t")
    concepts = pd.read_csv(TEST_TARGETS / "concept_metadata.tsv", sep="\t")
    truth_all = sparse.load_npz(TEST_TARGETS / "protein_concepts.npz").tocsr()
    if len(locks) != 335 or truth_all.shape != (20_897, 449):
        raise RuntimeError("locked test dimensions differ")
    feature_ids = np.asarray(feature_manifest["feature_ids"], np.int32)
    row_index = {str(a): i for i, a in enumerate(proteins["accession"])}
    effective_rows, effective_maxima = load_effective_maxima(TEST_OUTPUT, feature_manifest, row_index, len(feature_ids))
    maxima = np.zeros((20_897, len(feature_ids)), np.float32)
    maxima[effective_rows] = effective_maxima
    feature_column = {int(f): i for i, f in enumerate(feature_ids)}
    concept_column = {str(c): i for i, c in enumerate(concepts["concept"])}
    results = []
    for item in locks.itertuples(index=False):
        feature = int(item.feature)
        concept = str(item.concept)
        prediction = maxima[:, feature_column[feature]] / denominator[feature] > float(item.threshold)
        truth = truth_all[:, concept_column[concept]].toarray().ravel().astype(bool)
        tp = int((prediction & truth).sum()); fp = int((prediction & ~truth).sum())
        fn = int((~prediction & truth).sum()); tn = int((~prediction & ~truth).sum())
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        results.append({
            "concept": concept, "aa_level": bool(item.aa_level), "locked_feature": feature,
            "locked_threshold": float(item.threshold), "validation_precision": float(item.precision),
            "validation_recall": float(item.recall), "validation_f1": float(item.f1),
            "test_positive_proteins": int(truth.sum()), "test_predicted_positive": int(prediction.sum()),
            "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "test_precision": precision, "test_recall": recall, "test_f1": f1,
            "test_minus_validation_f1": f1 - float(item.f1),
        })
    path = TEST_OUTPUT / "locked_test_results_335.tsv"
    write_tsv(path, results)
    frame = pd.DataFrame(results)
    non_aa = ~frame["aa_level"]
    supported = frame["test_positive_proteins"] > 0
    result_manifest = {
        "status": "complete_locked_test_evaluation", "scope": "random_self_nonpad",
        "split": "test", "test_sequence_accessed": True, "test_labels_accessed": True,
        "test_biology_metrics_computed": True, "test_feature_selection_performed": False,
        "proteins": 20_897, "effective_proteins": 1_395, "implicit_zero_proteins": 19_502,
        "locked_concepts": 335, "locked_non_aa_concepts": 224,
        "concepts_with_test_positive_support": int(supported.sum()),
        "non_aa_concepts_with_test_positive_support": int((supported & non_aa).sum()),
        "mean_test_f1_all_locked": float(frame["test_f1"].mean()),
        "median_test_f1_all_locked": float(frame["test_f1"].median()),
        "mean_test_f1_non_aa": float(frame.loc[non_aa, "test_f1"].mean()),
        "median_test_f1_non_aa": float(frame.loc[non_aa, "test_f1"].median()),
        "mean_test_f1_positive_support_only": float(frame.loc[supported, "test_f1"].mean()),
        "mean_test_f1_non_aa_positive_support_only": float(frame.loc[supported & non_aa, "test_f1"].mean()),
        "mean_validation_f1_same_locks": float(frame["validation_f1"].mean()),
        "mean_test_minus_validation_f1": float(frame["test_minus_validation_f1"].mean()),
        "results_file": path.name, "results_sha256": sha256(path),
        "feature_manifest_sha256": sha256(TEST_OUTPUT / "feature_manifest.json"),
        "target_manifest_sha256": sha256(TEST_TARGETS / "manifest.json"),
        "validation_lock_manifest_sha256": sha256(VALID_OUTPUT / "lock_manifest.json"),
        "authorization_sha256": sha256(AUTH), "evaluator_sha256": sha256(Path(__file__)),
        "selection_rule": "none: apply validation-locked random feature, denominator, threshold, and strict > operator",
    }
    atomic_json(TEST_OUTPUT / "test_results_manifest.json", result_manifest)
    print(json.dumps({"event": "random_self_locked_test_complete", **result_manifest}), flush=True)


def bootstrap_mean_ci(values: np.ndarray, seed: int = 1701, draws: int = 10_000) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    sampled = rng.choice(values, size=(draws, len(values)), replace=True).mean(axis=1)
    return tuple(float(x) for x in np.quantile(sampled, [0.025, 0.975]))


def compare_report() -> None:
    import matplotlib.pyplot as plt

    random = pd.read_csv(TEST_OUTPUT / "locked_test_results_335.tsv", sep="\t").rename(
        columns={"test_f1": "random_test_f1", "validation_f1": "random_validation_f1"})
    real = pd.read_csv(REAL_RESULTS, sep="\t").rename(
        columns={"test_f1": "real_test_f1", "validation_f1": "real_validation_f1"})
    keep = ["concept", "aa_level", "real_test_f1", "real_validation_f1"]
    paired = random.merge(real[keep], on=["concept", "aa_level"], validate="one_to_one")
    paired["test_f1_difference_real_minus_random"] = paired["real_test_f1"] - paired["random_test_f1"]
    paired["non_aa"] = ~boolean_values(paired["aa_level"])
    REPORT.mkdir(parents=True, exist_ok=True)
    paired_path = REPORT / "paired_real_random_335.tsv"
    paired.to_csv(paired_path, sep="\t", index=False)

    groups = {"all_335": np.ones(len(paired), bool), "non_aa_224": paired["non_aa"].to_numpy()}
    summaries = []
    for name, mask in groups.items():
        diff = paired.loc[mask, "test_f1_difference_real_minus_random"].to_numpy(float)
        nonzero = diff[diff != 0]
        wilcoxon = stats.wilcoxon(diff, alternative="greater", zero_method="pratt", method="approx")
        sign = stats.binomtest(int((nonzero > 0).sum()), len(nonzero), 0.5, alternative="greater") if len(nonzero) else None
        lo, hi = bootstrap_mean_ci(diff)
        summaries.append({
            "group": name, "n_concepts": len(diff),
            "real_mean_test_f1": float(paired.loc[mask, "real_test_f1"].mean()),
            "random_mean_test_f1": float(paired.loc[mask, "random_test_f1"].mean()),
            "mean_difference": float(diff.mean()), "median_difference": float(np.median(diff)),
            "bootstrap_95ci_low": lo, "bootstrap_95ci_high": hi,
            "real_higher": int((diff > 0).sum()), "ties": int((diff == 0).sum()),
            "random_higher": int((diff < 0).sum()),
            "wilcoxon_greater_statistic": float(wilcoxon.statistic),
            "wilcoxon_greater_p": float(wilcoxon.pvalue),
            "sign_test_greater_p": None if sign is None else float(sign.pvalue),
        })
    summary_frame = pd.DataFrame(summaries)
    summary_frame.to_csv(REPORT / "statistical_summary.tsv", sep="\t", index=False)

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.7))
    for mask, color, label in [(paired["non_aa"], "#6A3D9A", "non-AA"), (~paired["non_aa"], "#1F78B4", "AA-level")]:
        axes[0].scatter(paired.loc[mask, "random_test_f1"], paired.loc[mask, "real_test_f1"],
                        s=15, alpha=0.7, color=color, label=label, edgecolors="none")
    axes[0].plot([0, 1], [0, 1], ls="--", lw=1, color="0.45")
    axes[0].set(xlabel="Random-self test F1", ylabel="Real test F1", xlim=(-0.02, 1), ylim=(-0.02, 1))
    axes[0].legend(frameon=False, fontsize=8)
    bins = np.linspace(0, 1, 31)
    axes[1].hist(paired["random_test_f1"], bins=bins, alpha=0.65, color="#E31A1C", label="random-self")
    axes[1].hist(paired["real_test_f1"], bins=bins, alpha=0.55, color="#1F78B4", label="real")
    axes[1].set(xlabel="Test F1", ylabel="Concept count")
    axes[1].legend(frameon=False, fontsize=8)
    diff = paired["test_f1_difference_real_minus_random"].to_numpy()
    axes[2].hist(diff, bins=np.linspace(-0.5, 1, 31), color="#33A02C", alpha=0.8)
    axes[2].axvline(0, color="0.3", lw=1)
    axes[2].axvline(diff.mean(), color="#B2182B", lw=1.5, ls="--", label=f"mean={diff.mean():.3f}")
    axes[2].set(xlabel="Test F1 difference (real − random)", ylabel="Concept count")
    axes[2].legend(frameon=False, fontsize=8)
    for label, ax in zip("abc", axes):
        ax.text(-0.16, 1.05, label, transform=ax.transAxes, fontweight="bold")
    fig.tight_layout()
    figure_path = REPORT / "real_vs_random_test_f1.png"
    fig.savefig(figure_path, dpi=240, bbox_inches="tight")
    plt.close(fig)

    val_manifest = read_json(VALID_OUTPUT / "lock_manifest.json")
    test_manifest = read_json(TEST_OUTPUT / "test_results_manifest.json")
    top = paired.sort_values("test_f1_difference_real_minus_random", ascending=False).head(20)
    rows_html = "".join(
        f"<tr><td>{r.concept}</td><td>{r.real_test_f1:.4f}</td><td>{r.random_test_f1:.4f}</td>"
        f"<td>{r.test_f1_difference_real_minus_random:.4f}</td></tr>" for r in top.itertuples()
    )
    s_all, s_non = summaries
    html = f"""<!doctype html><html><head><meta charset='utf-8'><title>Random-self decoder SAE locked test</title>
<style>body{{font-family:Arial,sans-serif;max-width:1120px;margin:32px auto;color:#17202a;line-height:1.5}}
table{{border-collapse:collapse;width:100%}}th,td{{padding:7px;border-bottom:1px solid #ccd6e0;text-align:right}}
th:first-child,td:first-child{{text-align:left}}code{{background:#eef2f5;padding:2px 5px}}.note{{background:#f4f7fa;padding:14px;border-left:4px solid #6a3d9a}}</style></head><body>
<h1>Random-self decoder SAE: validation lock and locked test</h1>
<p>Random decoder fingerprint: <code>{FP}</code>. Validation selected each random SAE feature and threshold independently; test applied those locks without search.</p>
<div class='note'><b>Primary population:</b> all eligible proteins. Random outputs with no non-PAD/non-EOS token are assigned zero feature maxima. Validation coverage was 1,474/21,045 ({1474/21045:.2%}); test coverage was 1,395/20,897 ({1395/20897:.2%}).</div>
<h2>Paired real–random result</h2><p>Across 335 concepts, mean test F1 was {s_all['real_mean_test_f1']:.4f} for real and {s_all['random_mean_test_f1']:.4f} for random-self; paired mean difference {s_all['mean_difference']:.4f} (10,000-concept-bootstrap 95% CI {s_all['bootstrap_95ci_low']:.4f} to {s_all['bootstrap_95ci_high']:.4f}; one-sided paired Wilcoxon p={s_all['wilcoxon_greater_p']:.3g}).</p>
<p>For 224 non-AA concepts, mean test F1 was {s_non['real_mean_test_f1']:.4f} versus {s_non['random_mean_test_f1']:.4f}; mean difference {s_non['mean_difference']:.4f} (95% CI {s_non['bootstrap_95ci_low']:.4f} to {s_non['bootstrap_95ci_high']:.4f}; Wilcoxon p={s_non['wilcoxon_greater_p']:.3g}).</p>
<img src='real_vs_random_test_f1.png' style='max-width:100%'>
<h2>Highest real-minus-random concepts</h2><table><tr><th>Concept</th><th>Real test F1</th><th>Random test F1</th><th>Difference</th></tr>{rows_html}</table>
<h2>Protocol audit</h2><ul><li>Validation lock: {val_manifest['locked_eligible_concepts']} concepts; thresholds {val_manifest['thresholds']}; strict <code>&gt;</code>.</li>
<li>Test feature selection performed: {str(test_manifest['test_feature_selection_performed']).lower()}.</li><li>Independent unit for the paired comparison: one official concept (n=335; non-AA n=224), not individual proteins.</li>
<li>Inference is descriptive across this fixed concept inventory; concepts are heterogeneous and not biological replicates.</li></ul>
</body></html>"""
    (REPORT / "report.html").write_text(html, encoding="utf-8")
    atomic_json(REPORT / "report_manifest.json", {
        "status": "complete", "paired_concepts": 335, "paired_non_aa_concepts": 224,
        "validation_lock_sha256": sha256(VALID_OUTPUT / "lock_manifest.json"),
        "random_test_manifest_sha256": sha256(TEST_OUTPUT / "test_results_manifest.json"),
        "real_results_sha256": sha256(REAL_RESULTS), "paired_table_sha256": sha256(paired_path),
        "statistical_summary_sha256": sha256(REPORT / "statistical_summary.tsv"),
        "figure_sha256": sha256(figure_path), "report_sha256": sha256(REPORT / "report.html"),
        "bootstrap_draws": 10_000, "bootstrap_seed": 1701,
        "analysis_unit": "official concept", "multiplicity": "no per-concept hypothesis tests performed",
    })
    print(json.dumps({"event": "random_vs_real_report_complete", "summary": summaries}, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=(
        "collect-validation", "lock-validation", "authorize-test",
        "collect-test", "score-test", "compare-report",
    ))
    parser.add_argument("--replay-batch-size", type=int, default=8)
    parser.add_argument("--max-chunks", type=int)
    args = parser.parse_args()
    if args.replay_batch_size < 1 or (args.max_chunks is not None and args.max_chunks < 1):
        raise ValueError("batch size and optional chunk count must be positive")
    if args.mode == "collect-validation":
        collect("validation", args)
    elif args.mode == "lock-validation":
        lock_validation()
    elif args.mode == "authorize-test":
        authorize_test()
    elif args.mode == "collect-test":
        collect("test", args)
    elif args.mode == "score-test":
        score_test()
    else:
        compare_report()


if __name__ == "__main__":
    main()
