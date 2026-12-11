"""Real-only Layer-24 SAE full-validation maxima collection and biology lock.

No random decoder, reference text, or test data is read by this program.
Run `collect` on the local GPU, then `lock` on CPU. Both stages are resumable
up to (but not beyond) a completed, immutable validation lock.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import sparse

ROOT = Path(__file__).resolve().parent
WORKSPACE = ROOT.parent
sys.path.insert(0, str(ROOT / "server_bundle_v1" / "scripts"))

from collect_validation_feature_maxima import (  # noqa: E402
    FeatureEncoder,
    load_normalization,
    protein_feature_maxima,
)
from local_replay_train_sae import load_sequence_shard, saved_token_rows  # noqa: E402
from server_generate_layer24 import (  # noqa: E402
    atomic_json,
    atomic_npz,
    load_model,
    protein_memory,
    sha256,
)
from train_layer24_dual_arm import replay_from_shared_memory  # noqa: E402

TOKENS = ROOT / "server_tokens" / "decoder_layer24_validation_tokens_v1_b512"
TARGETS = ROOT / "cache" / "validation_protein_concepts_v2"
SEQUENCES = ROOT / "server_validation_bundle_v1"
RUN = ROOT / "runs" / "layer24_full_real_v1" / "train"
NORMALIZATION = ROOT / "runs" / "layer24_normalization_hash10000" / "layer24_normalization.npz"
OUTPUT = ROOT / "runs" / "layer24_full_real_v1" / "validation_full_real_v1"
CHECKPOINT = WORKSPACE / "model_weights" / "dual_t5_large_newds_v5" / "best_recovery" / "dual_model.pt"
WIDTH = 10_240


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def check_inputs() -> tuple[dict, dict, dict, dict]:
    token_manifest = read_json(TOKENS / "token_corpus_manifest.json")
    target_manifest = read_json(TARGETS / "manifest.json")
    train_manifest = read_json(RUN / "manifest.json")
    lock = read_json(ROOT / "VALIDATION_EVALUATION_LOCK_v2.json")
    if (token_manifest.get("status") != "complete"
            or token_manifest.get("split") != "validation"
            or token_manifest.get("proteins") != 21_045
            or token_manifest.get("test_accessed") is not False):
        raise RuntimeError("validation token corpus is not complete and sealed")
    if (target_manifest.get("status") != "complete"
            or target_manifest.get("source_split") != "validation only"
            or target_manifest.get("proteins") != 21_045
            or target_manifest.get("concepts") != 449
            or target_manifest.get("test_accessed") is not False):
        raise RuntimeError("validation concept cache is not complete and sealed")
    if (train_manifest.get("status") != "complete"
            or train_manifest.get("representation_arm") != "real"
            or train_manifest.get("step") != 293_802
            or train_manifest.get("data_state", {}).get("proteins") != 4_393_928
            or train_manifest.get("test_accessed") is not False):
        raise RuntimeError("full real SAE has not completed the locked training run")
    if (lock.get("status") != "frozen_before_validation_feature_scoring"
            or lock.get("test_accessed") is not False
            or lock["biology_targets"]["target_cache_manifest_sha256"] != sha256(TARGETS / "manifest.json")
            or lock["sequence_scope"]["sequence_bundle_manifest_sha256"]
            != sha256(SEQUENCES / "data" / "eligible_sequences" / "sequence_bundle_manifest.json")):
        raise RuntimeError("frozen validation protocol or target hash mismatch")
    full_train_lock = read_json(RUN.parent / "FULL_REAL_LOCK.json")
    if (sha256(RUN / "candidate.pt") != train_manifest["candidate_sha256"]
            or sha256(NORMALIZATION) != train_manifest["normalization_sha256"]
            or sha256(CHECKPOINT) != full_train_lock["checkpoint_sha256"]):
        raise RuntimeError("candidate, normalization, or dual checkpoint hash mismatch")
    return token_manifest, target_manifest, train_manifest, lock


def collection_config(token_manifest: dict, target_manifest: dict, train_manifest: dict) -> dict:
    return {
        "status": "frozen_before_full_validation_replay",
        "scope": "real_only_validation_full",
        "split": "validation",
        "test_accessed": False,
        "proteins": 21_045,
        "layer": 24,
        "dictionary_size": WIDTH,
        "aggregation": "per-protein maximum over emitted non-EOS token states",
        "stored_maxima_dtype": "float16",
        "replay_mismatch_policy": "keep saved real-generated prefixes; count argmax mismatches",
        "collector_sha256": sha256(Path(__file__)),
        "replay_helper_sha256": sha256(ROOT / "train_layer24_dual_arm.py"),
        "feature_encoder_helper_sha256": sha256(ROOT / "collect_validation_feature_maxima.py"),
        "token_manifest_sha256": sha256(TOKENS / "token_corpus_manifest.json"),
        "target_manifest_sha256": sha256(TARGETS / "manifest.json"),
        "train_manifest_sha256": sha256(RUN / "manifest.json"),
        "candidate_sha256": train_manifest["candidate_sha256"],
        "normalization_sha256": train_manifest["normalization_sha256"],
        "checkpoint_sha256": read_json(RUN.parent / "FULL_REAL_LOCK.json")["checkpoint_sha256"],
        "validation_protocol_sha256": sha256(ROOT / "VALIDATION_EVALUATION_LOCK_v2.json"),
        "validation_tokens": token_manifest["proteins"],
        "validation_concepts": target_manifest["concepts"],
    }


def write_tsv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def collect(args: argparse.Namespace) -> None:
    token_manifest, target_manifest, train_manifest, _ = check_inputs()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for real-only validation replay")
    torch.backends.cuda.matmul.allow_tf32 = True
    config = collection_config(token_manifest, target_manifest, train_manifest)
    if (OUTPUT / "manifest.json").exists() or (OUTPUT / "lock_manifest.json").exists():
        raise RuntimeError("full validation already completed; refusing to overwrite it")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "chunks").mkdir(exist_ok=True)
    config_path = OUTPUT / "collection_config.json"
    if config_path.exists() and read_json(config_path) != config:
        raise RuntimeError("partial validation cache was made with a different configuration")
    atomic_json(config_path, config)
    config_hash = sha256(config_path)

    candidate = torch.load(RUN / "candidate.pt", map_location="cpu", weights_only=False)
    if (candidate.get("status") != "complete"
            or candidate.get("representation_arm") != "real"
            or candidate.get("step") != 293_802
            or candidate.get("normalization_sha256") != config["normalization_sha256"]):
        raise RuntimeError("final candidate is incompatible with real-only validation")
    center, scale = load_normalization(NORMALIZATION)
    encoder = FeatureEncoder(candidate["model"], center, scale).cuda().eval()
    if encoder.width != WIDTH:
        raise RuntimeError("unexpected real SAE dictionary width")
    del candidate
    model, _ = load_model(
        WORKSPACE / "dual_training_t5", CHECKPOINT,
        WORKSPACE / "hf_weights" / "prot_t5_xl_uniref50",
        WORKSPACE / "hf_weights" / "t5-base",
    )
    if model.text_decoder_randomization_info.get("randomized") is not False:
        raise RuntimeError("collector loaded a randomized decoder")

    target_accessions = set(pd.read_csv(TARGETS / "proteins.tsv", sep="\t")["accession"].astype(str))
    if len(target_accessions) != 21_045:
        raise RuntimeError("validation target accession inventory is incomplete")
    seen: set[str] = set()
    files = []
    proteins = states = mismatches = mismatch_proteins = 0
    current_shard = None
    sequence_map = None
    started = time.time()
    for index, item in enumerate(token_manifest["files"]):
        npz_path = TOKENS / item["npz"]
        meta_path = TOKENS / item["metadata"]
        if (sha256(npz_path) != item["npz_sha256"]
                or sha256(meta_path) != item["metadata_sha256"]):
            raise RuntimeError(f"validation token hash mismatch: {npz_path}")
        metadata = read_json(meta_path)
        if metadata.get("status") != "complete" or metadata.get("test_accessed") is not False:
            raise RuntimeError(f"invalid validation token chunk: {meta_path}")
        out_npz = OUTPUT / "chunks" / f"input_{index:04d}.npz"
        out_meta = out_npz.with_suffix(".json")
        if out_meta.exists():
            prior = read_json(out_meta)
            if (prior.get("status") != "complete"
                    or prior.get("config_sha256") != config_hash
                    or prior.get("input_npz_sha256") != item["npz_sha256"]
                    or prior.get("npz_sha256") != sha256(out_npz)):
                raise RuntimeError(f"incompatible cached validation maxima: {out_meta}")
            chunk_accessions = prior["accessions"]
            chunk_proteins = prior["proteins"]
            chunk_states = prior["content_states"]
            chunk_mismatches = prior["replay_mismatches"]
            chunk_mismatch_proteins = prior["mismatch_proteins"]
        else:
            shard = int(metadata["shard"])
            if shard != current_shard:
                sequence_map = load_sequence_shard(SEQUENCES, shard)
                current_shard = shard
            records = metadata["records"]
            token_rows = saved_token_rows(npz_path, metadata)
            chunk_accessions = []
            maxima_parts = []
            chunk_states = chunk_mismatches = chunk_mismatch_proteins = 0
            for begin in range(0, len(records), args.replay_batch_size):
                batch_records = records[begin:begin + args.replay_batch_size]
                batch_tokens = token_rows[begin:begin + args.replay_batch_size]
                sequences = [sequence_map[row["accession"]] for row in batch_records]
                for record, sequence in zip(batch_records, sequences):
                    if hashlib.sha256(sequence.encode("ascii")).hexdigest() != record["normalized_sequence_sha256"]:
                        raise RuntimeError(f"sequence hash mismatch: {record['accession']}")
                memory = protein_memory(model, sequences)
                raw, count, affected = replay_from_shared_memory(model, memory, batch_tokens, batch_records)
                lengths = [int(row["content_tokens"]) for row in batch_records]
                if sum(lengths) != len(raw):
                    raise RuntimeError("replayed state count differs from saved content lengths")
                maxima_parts.append(protein_feature_maxima(encoder, raw, lengths, torch.device("cuda:0")))
                chunk_accessions.extend(str(row["accession"]) for row in batch_records)
                chunk_states += len(raw)
                chunk_mismatches += count
                chunk_mismatch_proteins += affected
                del memory, raw
            values = np.concatenate(maxima_parts, axis=0)
            chunk_proteins = len(chunk_accessions)
            if values.shape != (chunk_proteins, WIDTH) or not np.isfinite(values).all():
                raise RuntimeError("invalid feature maxima matrix")
            atomic_npz(out_npz, accessions=np.asarray(chunk_accessions), maxima=values)
            chunk_result = {
                "status": "complete", "split": "validation", "test_accessed": False,
                "config_sha256": config_hash, "input_npz_sha256": item["npz_sha256"],
                "accessions": chunk_accessions, "proteins": chunk_proteins,
                "content_states": chunk_states, "replay_mismatches": chunk_mismatches,
                "mismatch_proteins": chunk_mismatch_proteins, "npz_sha256": sha256(out_npz),
            }
            atomic_json(out_meta, chunk_result)
        if set(chunk_accessions).intersection(seen) or len(chunk_accessions) != len(set(chunk_accessions)):
            raise RuntimeError("duplicate validation accession in maxima cache")
        seen.update(chunk_accessions)
        proteins += chunk_proteins
        states += chunk_states
        mismatches += chunk_mismatches
        mismatch_proteins += chunk_mismatch_proteins
        files.append({
            "npz": str(out_npz.relative_to(OUTPUT)).replace("\\", "/"),
            "metadata": str(out_meta.relative_to(OUTPUT)).replace("\\", "/"),
            "npz_sha256": sha256(out_npz), "proteins": chunk_proteins,
        })
        print(json.dumps({"event": "validation_real_maxima_chunk", "index": index,
                          "chunks_total": len(token_manifest["files"]), "proteins": proteins,
                          "content_states": states, "elapsed_seconds": time.time() - started}), flush=True)
        if args.max_chunks is not None and index + 1 >= args.max_chunks:
            return
    if seen != target_accessions or proteins != 21_045 or states != token_manifest["content_tokens"]:
        raise RuntimeError("validation feature cache does not cover exactly the full eligible validation set")
    atomic_json(OUTPUT / "manifest.json", {
        "status": "complete", "purpose": "real-only full-validation per-protein decoder-SAE maxima",
        "split": "validation", "scope": "validation_full", "test_accessed": False,
        "config_sha256": config_hash, "collection_config": config,
        "proteins": proteins, "content_states": states,
        "replay_mismatches": mismatches, "mismatch_proteins": mismatch_proteins,
        "files": files, "elapsed_seconds": time.time() - started,
    })


def lock() -> None:
    token_manifest, target_manifest, train_manifest, protocol = check_inputs()
    if (OUTPUT / "lock_manifest.json").exists():
        raise RuntimeError("validation feature-concept-threshold lock already exists")
    feature_manifest = read_json(OUTPUT / "manifest.json")
    config = collection_config(token_manifest, target_manifest, train_manifest)
    if (feature_manifest.get("status") != "complete"
            or feature_manifest.get("split") != "validation"
            or feature_manifest.get("scope") != "validation_full"
            or feature_manifest.get("test_accessed") is not False
            or feature_manifest.get("proteins") != 21_045
            or feature_manifest.get("config_sha256") != sha256(OUTPUT / "collection_config.json")
            or read_json(OUTPUT / "collection_config.json") != config):
        raise RuntimeError("real-only full-validation feature cache is incomplete or changed")
    protein_rows = pd.read_csv(TARGETS / "proteins.tsv", sep="\t")
    concept_rows = pd.read_csv(TARGETS / "concept_metadata.tsv", sep="\t")
    truth = sparse.load_npz(TARGETS / "protein_concepts.npz").tocsr()
    if len(protein_rows) != 21_045 or len(concept_rows) != 449 or truth.shape != (21_045, 449):
        raise RuntimeError("validation concept matrix dimensions differ from the frozen inventory")
    row_for_accession = {str(accession): i for i, accession in enumerate(protein_rows["accession"])}
    if len(row_for_accession) != 21_045:
        raise RuntimeError("duplicate validation target accession")
    maxima = np.empty((21_045, WIDTH), dtype=np.float32)
    seen = np.zeros(21_045, dtype=bool)
    for item in feature_manifest["files"]:
        path = OUTPUT / item["npz"]
        if sha256(path) != item["npz_sha256"]:
            raise RuntimeError(f"feature maxima hash mismatch: {path}")
        with np.load(path, allow_pickle=False) as data:
            accessions = data["accessions"].astype(str).tolist()
            values = data["maxima"].astype(np.float32)
        rows = np.asarray([row_for_accession[accession] for accession in accessions], dtype=np.int64)
        if values.shape != (len(rows), WIDTH) or seen[rows].any() or not np.isfinite(values).all():
            raise RuntimeError(f"invalid or duplicate feature-maxima rows: {path}")
        seen[rows] = True
        maxima[rows] = values
    if not seen.all():
        raise RuntimeError("not every eligible validation protein has feature maxima")
    raw_feature_max = maxima.max(axis=0)
    denominator = np.maximum(raw_feature_max, np.float32(1e-12))
    maxima /= denominator
    thresholds = np.asarray(protocol["feature_scoring"]["thresholds"], dtype=np.float32)
    if thresholds.tolist() != [0.0, 0.15, 0.5, 0.6, 0.8]:
        # Float32 decimal representation is not exactly the source JSON.
        if not np.allclose(thresholds, [0, 0.15, 0.5, 0.6, 0.8], rtol=0, atol=1e-7):
            raise RuntimeError("unexpected frozen threshold grid")
    positive = np.asarray(truth.sum(axis=0)).ravel().astype(np.int64)
    negative = len(protein_rows) - positive
    eligible = concept_rows["official_eligible"].astype(str).str.lower().eq("true").to_numpy()
    aa_level = concept_rows["aa_level"].astype(str).str.lower().eq("true").to_numpy()
    score_eligible = eligible & (positive > 0) & (negative > 0)
    if (eligible.sum() != 335 or score_eligible.sum() != 335
            or (score_eligible & ~aa_level).sum() != 224):
        raise RuntimeError("official validation concept eligibility differs from frozen protocol")

    best_f1 = np.full(449, -1.0, dtype=np.float32)
    best_feature = np.full(449, -1, dtype=np.int32)
    best_threshold = np.full(449, np.nan, dtype=np.float32)
    best_precision = np.zeros(449, dtype=np.float32)
    best_recall = np.zeros(449, dtype=np.float32)
    for threshold in thresholds:
        predicted = maxima > threshold
        predicted_positive = predicted.sum(axis=0, dtype=np.int64)
        true_positive = np.asarray(truth.T @ predicted.astype(np.int32), dtype=np.int64)
        f1 = np.divide(
            2 * true_positive,
            positive[:, None] + predicted_positive[None, :],
            out=np.zeros((449, WIDTH), dtype=np.float32),
            where=(positive[:, None] + predicted_positive[None, :]) > 0,
        )
        chosen = f1.argmax(axis=1)
        score = f1[np.arange(449), chosen]
        improve = score > best_f1
        best_f1[improve] = score[improve]
        best_feature[improve] = chosen[improve]
        best_threshold[improve] = threshold
        tp_chosen = true_positive[np.arange(449), chosen]
        pred_chosen = predicted_positive[chosen]
        best_precision[improve] = np.divide(tp_chosen, pred_chosen,
                                             out=np.zeros(449, dtype=np.float32),
                                             where=pred_chosen > 0)[improve]
        best_recall[improve] = np.divide(tp_chosen, positive,
                                          out=np.zeros(449, dtype=np.float32),
                                          where=positive > 0)[improve]
        print(json.dumps({"event": "threshold_scored", "threshold": float(threshold),
                          "eligible_mean_best_f1_so_far": float(best_f1[score_eligible].mean())}), flush=True)

    normalization_path = OUTPUT / "locked_validation_feature_maxima.npz"
    with normalization_path.with_suffix(".npz.tmp").open("wb") as stream:
        np.savez_compressed(stream, raw_max=raw_feature_max, denominator=denominator)
    os.replace(normalization_path.with_suffix(".npz.tmp"), normalization_path)
    rows = []
    for i, row in concept_rows.iterrows():
        rows.append({
            "concept": row["concept"], "eligible": bool(score_eligible[i]),
            "aa_level": bool(aa_level[i]),
            "positive_proteins": int(positive[i]), "negative_proteins": int(negative[i]),
            "feature": int(best_feature[i]) if score_eligible[i] else "",
            "threshold": float(best_threshold[i]) if score_eligible[i] else "",
            "precision": float(best_precision[i]) if score_eligible[i] else "",
            "recall": float(best_recall[i]) if score_eligible[i] else "",
            "f1": float(best_f1[i]) if score_eligible[i] else "",
        })
    all_path = OUTPUT / "all_449_concepts.tsv"
    eligible_path = OUTPUT / "locked_335_feature_concept_threshold.tsv"
    write_tsv(all_path, rows)
    write_tsv(eligible_path, [row for row in rows if row["eligible"]])
    lock_manifest = {
        "status": "locked_on_full_validation", "scope": "real_only_validation_full",
        "split": "validation", "test_accessed": False,
        "proteins": 21_045, "official_concepts": 449,
        "locked_eligible_concepts": 335, "locked_non_aa_concepts": 224,
        "candidate_sha256": train_manifest["candidate_sha256"],
        "normalization_sha256": train_manifest["normalization_sha256"],
        "token_manifest_sha256": sha256(TOKENS / "token_corpus_manifest.json"),
        "target_manifest_sha256": sha256(TARGETS / "manifest.json"),
        "feature_cache_manifest_sha256": sha256(OUTPUT / "manifest.json"),
        "validation_protocol_sha256": sha256(ROOT / "VALIDATION_EVALUATION_LOCK_v2.json"),
        "selection_code_sha256": sha256(Path(__file__)),
        "feature_activation": "per-protein max over saved real-generated non-EOS decoder positions",
        "feature_normalization": "divide by feature-specific maximum of float16 maxima on full validation; clamp denominator to 1e-12",
        "threshold_operator": ">", "thresholds": [float(x) for x in thresholds],
        "tie_break": "lowest feature ID, then lowest threshold in frozen ascending grid",
        "normalization_file": normalization_path.name,
        "normalization_file_sha256": sha256(normalization_path),
        "all_concepts_file": all_path.name, "all_concepts_sha256": sha256(all_path),
        "locked_concepts_file": eligible_path.name,
        "locked_concepts_sha256": sha256(eligible_path),
        "validation_mean_selected_f1": float(best_f1[score_eligible].mean()),
        "validation_mean_selected_f1_non_aa": float(best_f1[score_eligible & ~aa_level].mean()),
        "warning": "selected validation F1 is optimistic; test must apply this lock without selection",
    }
    atomic_json(OUTPUT / "lock_manifest.json", lock_manifest)
    print(json.dumps({"event": "real_full_validation_locked", **lock_manifest}), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("collect", "lock"))
    parser.add_argument("--replay-batch-size", type=int, default=16)
    parser.add_argument("--max-chunks", type=int)
    args = parser.parse_args()
    if args.replay_batch_size < 1 or args.max_chunks is not None and args.max_chunks < 1:
        raise ValueError("batch size and optional chunk count must be positive")
    if args.mode == "collect":
        collect(args)
    else:
        if args.max_chunks is not None:
            raise ValueError("lock mode does not accept --max-chunks")
        lock()


if __name__ == "__main__":
    main()
