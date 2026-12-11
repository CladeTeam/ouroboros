"""Apply the frozen real-decoder validation lock to test without selection."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy import sparse

ROOT = Path(__file__).resolve().parent
WORKSPACE = ROOT.parent
sys.path.insert(0, str(ROOT / "server_bundle_v1" / "scripts"))
from collect_validation_feature_maxima import load_normalization, protein_feature_maxima  # noqa: E402
from local_replay_train_sae import load_sequence_shard, saved_token_rows  # noqa: E402
from server_generate_layer24 import atomic_json, atomic_npz, load_model, protein_memory, sha256  # noqa: E402
from train_layer24_dual_arm import replay_from_shared_memory  # noqa: E402

AUTH = ROOT / "REAL_ONLY_LOCKED_TEST_AUTHORIZATION_2026-09-15.json"
TOKENS = ROOT / "server_tokens" / "decoder_layer24_test_tokens_v1_local_b48"
SEQUENCES = ROOT / "local_test_bundle_v1"
TARGETS = ROOT / "cache" / "test_protein_concepts_locked449_v1"
VALID_LOCK_DIR = ROOT / "runs" / "layer24_full_real_v1" / "validation_full_real_v1"
TRAIN = ROOT / "runs" / "layer24_full_real_v1" / "train"
NORMALIZATION = ROOT / "runs" / "layer24_normalization_hash10000" / "layer24_normalization.npz"
CHECKPOINT = WORKSPACE / "model_weights" / "dual_t5_large_newds_v5" / "best_recovery" / "dual_model.pt"
OUTPUT = ROOT / "runs" / "layer24_full_real_v1" / "test_locked_real_v1"


class SelectedFeatureEncoder(torch.nn.Module):
    def __init__(self, state: dict[str, torch.Tensor], center: np.ndarray, scale: float, feature_ids: np.ndarray):
        super().__init__()
        selected = torch.from_numpy(feature_ids.astype(np.int64, copy=False))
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


def check_inputs(require_targets: bool) -> tuple[dict, dict, pd.DataFrame, np.ndarray]:
    auth = read_json(AUTH)
    token_manifest = read_json(TOKENS / "token_corpus_manifest.json")
    validation_lock = read_json(VALID_LOCK_DIR / "lock_manifest.json")
    locks = pd.read_csv(VALID_LOCK_DIR / validation_lock["locked_concepts_file"], sep="\t")
    with np.load(VALID_LOCK_DIR / validation_lock["normalization_file"], allow_pickle=False) as data:
        denominator = data["denominator"].astype(np.float32)
    if (auth.get("status") != "frozen_before_test_label_access"
            or auth.get("allow_locked_test_evaluation") is not True
            or auth.get("allow_test_feature_selection") is not False
            or auth["locked_test_evaluator_sha256"] != sha256(Path(__file__))
            or auth["test_token_manifest_sha256"] != sha256(TOKENS / "token_corpus_manifest.json")
            or auth["real_full_validation_lock_sha256"] != sha256(VALID_LOCK_DIR / "lock_manifest.json")):
        raise RuntimeError("locked-test authorization does not match evaluator or frozen inputs")
    if (token_manifest.get("status") != "complete" or token_manifest.get("split") != "test"
            or token_manifest.get("proteins") != 20_897
            or token_manifest.get("test_labels_accessed") is not False
            or token_manifest.get("test_feature_selection_performed") is not False):
        raise RuntimeError("test token corpus is incomplete or contaminated")
    if (validation_lock.get("status") != "locked_on_full_validation"
            or validation_lock.get("test_accessed") is not False
            or validation_lock.get("locked_eligible_concepts") != 335
            or sha256(VALID_LOCK_DIR / validation_lock["locked_concepts_file"])
            != validation_lock["locked_concepts_sha256"]
            or sha256(VALID_LOCK_DIR / validation_lock["normalization_file"])
            != validation_lock["normalization_file_sha256"]):
        raise RuntimeError("real validation lock is incomplete or changed")
    if len(locks) != 335 or len(denominator) != 10_240 or (denominator <= 0).any():
        raise RuntimeError("locked table or validation denominators have invalid dimensions")
    if require_targets:
        target_manifest = read_json(TARGETS / "manifest.json")
        if (target_manifest.get("status") != "complete"
                or target_manifest.get("source_split") != "test only"
                or target_manifest.get("test_labels_accessed") is not True
                or target_manifest.get("test_feature_selection_performed") is not False
                or target_manifest.get("proteins") != 20_897
                or target_manifest.get("concepts") != 449
                or auth["test_target_builder_sha256"] != target_manifest["builder_sha256"]):
            raise RuntimeError("locked test target cache is incomplete or unauthorized")
    return auth, token_manifest, locks, denominator


def extraction_config(token_manifest: dict, locks: pd.DataFrame, feature_ids: np.ndarray) -> dict:
    return {
        "status": "frozen_locked_test_application", "split": "test", "arm": "real",
        "test_sequence_accessed": True, "test_labels_accessed_during_extraction": False,
        "test_feature_selection_performed": False,
        "proteins": 20_897, "layer": 24,
        "aggregation": "per-protein maximum over emitted non-EOS token states",
        "selected_feature_ids": feature_ids.tolist(),
        "selected_feature_count": len(feature_ids), "locked_concepts": len(locks),
        "stored_dtype": "float16", "replay_mismatch_policy": "keep and count",
        "token_manifest_sha256": sha256(TOKENS / "token_corpus_manifest.json"),
        "sequence_bundle_manifest_sha256": sha256(SEQUENCES / "data" / "eligible_sequences" / "sequence_bundle_manifest.json"),
        "validation_lock_manifest_sha256": sha256(VALID_LOCK_DIR / "lock_manifest.json"),
        "locked_table_sha256": sha256(VALID_LOCK_DIR / "locked_335_feature_concept_threshold.tsv"),
        "validation_denominator_sha256": sha256(VALID_LOCK_DIR / "locked_validation_feature_maxima.npz"),
        "candidate_sha256": sha256(TRAIN / "candidate.pt"),
        "activation_normalization_sha256": sha256(NORMALIZATION),
        "model_checkpoint_sha256": sha256(CHECKPOINT),
        "authorization_sha256": sha256(AUTH), "evaluator_sha256": sha256(Path(__file__)),
        "content_states_expected": token_manifest["content_tokens"],
    }


def collect(args: argparse.Namespace) -> None:
    _, token_manifest, locks, _ = check_inputs(require_targets=False)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for locked test replay")
    feature_ids = np.sort(locks["feature"].astype(int).unique()).astype(np.int32)
    config = extraction_config(token_manifest, locks, feature_ids)
    if (OUTPUT / "feature_manifest.json").exists() or (OUTPUT / "test_results_manifest.json").exists():
        raise RuntimeError("locked test extraction/evaluation already completed")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "chunks").mkdir(exist_ok=True)
    config_path = OUTPUT / "extraction_config.json"
    if config_path.exists() and read_json(config_path) != config:
        raise RuntimeError("existing partial locked-test extraction has a different configuration")
    atomic_json(config_path, config)
    config_hash = sha256(config_path)

    candidate = torch.load(TRAIN / "candidate.pt", map_location="cpu", weights_only=False)
    if (candidate.get("status") != "complete" or candidate.get("representation_arm") != "real"
            or candidate.get("normalization_sha256") != sha256(NORMALIZATION)):
        raise RuntimeError("real SAE candidate is incompatible")
    center, scale = load_normalization(NORMALIZATION)
    encoder = SelectedFeatureEncoder(candidate["model"], center, scale, feature_ids).cuda().eval()
    del candidate
    model, _ = load_model(
        WORKSPACE / "dual_training_t5", CHECKPOINT,
        WORKSPACE / "hf_weights" / "prot_t5_xl_uniref50",
        WORKSPACE / "hf_weights" / "t5-base",
    )
    if model.text_decoder_randomization_info.get("randomized") is not False:
        raise RuntimeError("locked real test unexpectedly loaded randomized decoder")
    target_accessions = set()
    import gzip
    with gzip.open(SEQUENCES / "data" / "eligible_sequences" / "eligible_index.tsv.gz", "rt") as stream:
        next(stream)
        for line in stream:
            target_accessions.add(line.split("\t", 1)[0])
    if len(target_accessions) != 20_897:
        raise RuntimeError("test sequence accession inventory is incomplete")

    seen: set[str] = set()
    files = []
    proteins = states = mismatches = mismatch_proteins = 0
    current_shard = None
    sequence_map = None
    started = time.time()
    for index, item in enumerate(token_manifest["files"]):
        npz_path = TOKENS / item["npz"]
        meta_path = TOKENS / item["metadata"]
        if sha256(npz_path) != item["npz_sha256"] or sha256(meta_path) != item["metadata_sha256"]:
            raise RuntimeError(f"test token chunk hash mismatch: {npz_path}")
        metadata = read_json(meta_path)
        out_npz = OUTPUT / "chunks" / f"input_{index:04d}.npz"
        out_meta = out_npz.with_suffix(".json")
        if out_meta.exists():
            prior = read_json(out_meta)
            if (prior.get("status") != "complete" or prior.get("config_sha256") != config_hash
                    or prior.get("input_npz_sha256") != item["npz_sha256"]
                    or prior.get("npz_sha256") != sha256(out_npz)):
                raise RuntimeError(f"incompatible partial test feature cache: {out_meta}")
            accessions = prior["accessions"]
            cp, cs, cm, cmp = (prior[k] for k in (
                "proteins", "content_states", "replay_mismatches", "mismatch_proteins"))
        else:
            shard = int(metadata["shard"])
            if shard != current_shard:
                sequence_map = load_sequence_shard(SEQUENCES, shard)
                current_shard = shard
            records = metadata["records"]
            token_rows = saved_token_rows(npz_path, metadata)
            accessions = []
            blocks = []
            cs = cm = cmp = 0
            for begin in range(0, len(records), args.replay_batch_size):
                batch_records = records[begin:begin + args.replay_batch_size]
                batch_tokens = token_rows[begin:begin + args.replay_batch_size]
                sequences = [sequence_map[row["accession"]] for row in batch_records]
                for record, sequence in zip(batch_records, sequences):
                    if hashlib.sha256(sequence.encode("ascii")).hexdigest() != record["normalized_sequence_sha256"]:
                        raise RuntimeError(f"test sequence hash mismatch: {record['accession']}")
                memory = protein_memory(model, sequences)
                raw, count, affected = replay_from_shared_memory(model, memory, batch_tokens, batch_records)
                lengths = [int(row["content_tokens"]) for row in batch_records]
                if sum(lengths) != len(raw):
                    raise RuntimeError("test replay state count differs from saved token metadata")
                blocks.append(protein_feature_maxima(encoder, raw, lengths, torch.device("cuda:0")))
                accessions.extend(str(row["accession"]) for row in batch_records)
                cs += len(raw); cm += count; cmp += affected
                del memory, raw
            values = np.concatenate(blocks, axis=0)
            cp = len(accessions)
            if values.shape != (cp, len(feature_ids)) or not np.isfinite(values).all():
                raise RuntimeError("test selected-feature maxima have invalid shape or values")
            atomic_npz(out_npz, accessions=np.asarray(accessions), maxima=values)
            atomic_json(out_meta, {
                "status": "complete", "split": "test", "test_labels_accessed": False,
                "test_feature_selection_performed": False, "config_sha256": config_hash,
                "input_npz_sha256": item["npz_sha256"], "accessions": accessions,
                "proteins": cp, "content_states": cs, "replay_mismatches": cm,
                "mismatch_proteins": cmp, "npz_sha256": sha256(out_npz),
            })
        if seen.intersection(accessions) or len(accessions) != len(set(accessions)):
            raise RuntimeError("duplicate accession in test feature cache")
        seen.update(accessions)
        proteins += cp; states += cs; mismatches += cm; mismatch_proteins += cmp
        files.append({"npz": str(out_npz.relative_to(OUTPUT)).replace("\\", "/"),
                      "metadata": str(out_meta.relative_to(OUTPUT)).replace("\\", "/"),
                      "npz_sha256": sha256(out_npz), "proteins": cp})
        print(json.dumps({"event": "locked_test_feature_chunk", "index": index,
                          "chunks_total": len(token_manifest["files"]), "proteins": proteins,
                          "content_states": states, "elapsed_seconds": time.time() - started}), flush=True)
        if args.max_chunks is not None and index + 1 >= args.max_chunks:
            return
    if seen != target_accessions or proteins != 20_897 or states != token_manifest["content_tokens"]:
        raise RuntimeError("locked test feature cache is incomplete")
    atomic_json(OUTPUT / "feature_manifest.json", {
        "status": "complete", "purpose": "locked real-decoder selected-feature test maxima",
        "split": "test", "test_sequence_accessed": True,
        "test_labels_accessed_during_extraction": False,
        "test_feature_selection_performed": False,
        "config_sha256": config_hash, "extraction_config": config,
        "proteins": proteins, "content_states": states,
        "replay_mismatches": mismatches, "mismatch_proteins": mismatch_proteins,
        "feature_ids": feature_ids.tolist(), "files": files,
        "elapsed_seconds": time.time() - started,
    })


def score() -> None:
    _, _, locks, denominator = check_inputs(require_targets=True)
    if (OUTPUT / "test_results_manifest.json").exists():
        raise RuntimeError("locked test results already exist; refusing to recompute/overwrite")
    feature_manifest = read_json(OUTPUT / "feature_manifest.json")
    if (feature_manifest.get("status") != "complete" or feature_manifest.get("split") != "test"
            or feature_manifest.get("test_feature_selection_performed") is not False
            or feature_manifest.get("proteins") != 20_897):
        raise RuntimeError("locked test feature cache is incomplete")
    target_manifest = read_json(TARGETS / "manifest.json")
    proteins = pd.read_csv(TARGETS / "proteins.tsv", sep="\t")
    concepts = pd.read_csv(TARGETS / "concept_metadata.tsv", sep="\t")
    truth_all = sparse.load_npz(TARGETS / "protein_concepts.npz").tocsr()
    if truth_all.shape != (20_897, 449) or len(proteins) != 20_897 or len(concepts) != 449:
        raise RuntimeError("test truth dimensions are invalid")
    concept_index = {str(name): i for i, name in enumerate(concepts["concept"])}
    row_index = {str(accession): i for i, accession in enumerate(proteins["accession"])}
    feature_ids = np.asarray(feature_manifest["feature_ids"], dtype=np.int32)
    feature_column = {int(feature): i for i, feature in enumerate(feature_ids)}
    maxima = np.empty((20_897, len(feature_ids)), dtype=np.float32)
    seen = np.zeros(20_897, dtype=bool)
    for item in feature_manifest["files"]:
        path = OUTPUT / item["npz"]
        if sha256(path) != item["npz_sha256"]:
            raise RuntimeError(f"test feature cache hash mismatch: {path}")
        with np.load(path, allow_pickle=False) as data:
            accessions = data["accessions"].astype(str).tolist()
            values = data["maxima"].astype(np.float32)
        rows = np.asarray([row_index[a] for a in accessions], dtype=np.int64)
        if seen[rows].any() or values.shape != (len(rows), len(feature_ids)):
            raise RuntimeError("duplicate or invalid test maxima rows")
        seen[rows] = True
        maxima[rows] = values
    if not seen.all():
        raise RuntimeError("test maxima do not cover all eligible test proteins")

    results = []
    for item in locks.itertuples(index=False):
        feature = int(item.feature)
        threshold = float(item.threshold)
        concept = str(item.concept)
        values = maxima[:, feature_column[feature]] / denominator[feature]
        prediction = values > threshold
        truth = truth_all[:, concept_index[concept]].toarray().ravel().astype(bool)
        tp = int((prediction & truth).sum())
        fp = int((prediction & ~truth).sum())
        fn = int((~prediction & truth).sum())
        tn = int((~prediction & ~truth).sum())
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        results.append({
            "concept": concept, "aa_level": bool(item.aa_level),
            "locked_feature": feature, "locked_threshold": threshold,
            "validation_precision": float(item.precision), "validation_recall": float(item.recall),
            "validation_f1": float(item.f1), "test_positive_proteins": int(truth.sum()),
            "test_predicted_positive": int(prediction.sum()), "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "test_precision": precision, "test_recall": recall, "test_f1": f1,
            "test_minus_validation_f1": f1 - float(item.f1),
        })
    result_path = OUTPUT / "locked_test_results_335.tsv"
    write_tsv(result_path, results)
    frame = pd.DataFrame(results)
    non_aa = ~frame["aa_level"]
    supported = frame["test_positive_proteins"] > 0
    manifest = {
        "status": "complete_locked_test_evaluation", "scope": "real_only",
        "split": "test", "test_sequence_accessed": True, "test_labels_accessed": True,
        "test_biology_metrics_computed": True, "test_feature_selection_performed": False,
        "proteins": 20_897, "locked_concepts": 335, "locked_non_aa_concepts": 224,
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
        "results_file": result_path.name, "results_sha256": sha256(result_path),
        "feature_manifest_sha256": sha256(OUTPUT / "feature_manifest.json"),
        "target_manifest_sha256": sha256(TARGETS / "manifest.json"),
        "validation_lock_manifest_sha256": sha256(VALID_LOCK_DIR / "lock_manifest.json"),
        "authorization_sha256": sha256(AUTH), "evaluator_sha256": sha256(Path(__file__)),
        "selection_rule": "none: apply validation-locked concept, feature, denominator, threshold, and strict > operator",
    }
    atomic_json(OUTPUT / "test_results_manifest.json", manifest)
    print(json.dumps({"event": "locked_test_complete", **manifest}), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("collect", "score"))
    parser.add_argument("--replay-batch-size", type=int, default=16)
    parser.add_argument("--max-chunks", type=int)
    args = parser.parse_args()
    if args.replay_batch_size < 1 or args.max_chunks is not None and args.max_chunks < 1:
        raise ValueError("batch size and max chunks must be positive")
    if args.mode == "collect":
        collect(args)
    elif args.max_chunks is not None:
        raise ValueError("score mode does not accept --max-chunks")
    else:
        score()


if __name__ == "__main__":
    main()
