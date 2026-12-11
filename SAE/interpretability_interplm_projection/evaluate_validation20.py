"""Select screened SAE candidates on the locked 20% validation subset.

The implementation follows InterPLM's residue precision/domain recall metric.
Feature maxima, eligibility, feature IDs, and thresholds are derived only from
Swiss-Prot validation shards 0-4.  Test paths are never opened.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from scipy import sparse

from train_screen import InterPLMReLUSAE, WORK


CACHE = WORK / "interpretability_interplm_projection/cache/validation20"
THRESHOLDS = np.asarray([0.0, 0.15, 0.5, 0.6, 0.8], dtype=np.float32)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--candidates", nargs="+")
    parser.add_argument("--activation-batch-size", type=int, default=2_048)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--cache-dir", type=Path, default=CACHE)
    return parser.parse_args()


def is_aa_level(name: str) -> bool:
    return any(
        token in name
        for token in ("Active site", "Cofactor", "Glycosylation", "Modified residue", "amino_acid", "Disulfide bond")
    )


def load_model(candidate_path: Path, device: torch.device) -> tuple[InterPLMReLUSAE, dict]:
    payload = torch.load(candidate_path, map_location="cpu", weights_only=False)
    config = payload["config"]
    model = InterPLMReLUSAE(1024, int(config["dictionary_size"]), int(config["seed"]))
    model.load_state_dict(payload["model"], strict=True)
    model.to(device).eval()
    return model, config


@torch.inference_mode()
def feature_maxima(model: InterPLMReLUSAE, shard_paths: list[Path], batch_size: int, device: torch.device) -> np.ndarray:
    maxima = torch.zeros(model.encoder.out_features, device=device)
    for path in shard_paths:
        activations = np.load(path, mmap_mode="r")
        for start in range(0, len(activations), batch_size):
            x = torch.from_numpy(np.asarray(activations[start : start + batch_size])).to(device=device, dtype=torch.float32)
            features = torch.relu(model.encoder(x - model.bias))
            maxima = torch.maximum(maxima, features.amax(dim=0))
    return maxima.cpu().numpy()


@torch.inference_mode()
def sparse_features(
    model: InterPLMReLUSAE,
    activation_path: Path,
    maxima: np.ndarray,
    batch_size: int,
    device: torch.device,
) -> sparse.csr_matrix:
    activations = np.load(activation_path, mmap_mode="r")
    scale = torch.from_numpy(maxima).to(device=device, dtype=torch.float32).clamp_min(1e-12)
    blocks = []
    for start in range(0, len(activations), batch_size):
        x = torch.from_numpy(np.asarray(activations[start : start + batch_size])).to(device=device, dtype=torch.float32)
        features = torch.relu(model.encoder(x - model.bias)) / scale
        block = sparse.csr_matrix(features.cpu().numpy())
        block.eliminate_zeros()
        blocks.append(block)
    return sparse.vstack(blocks, format="csr")


def domain_incidence(labels: sparse.csr_matrix, aa_level: np.ndarray) -> tuple[sparse.csr_matrix, list[tuple[int, int, int]]]:
    domain_rows = []
    residue_rows = []
    groups: list[tuple[int, int, int]] = []
    offset = 0
    for concept in range(labels.shape[1]):
        if aa_level[concept]:
            groups.append((concept, offset, offset))
            continue
        column = labels.getcol(concept).tocoo()
        if len(column.data) == 0:
            groups.append((concept, offset, offset))
            continue
        _, inverse = np.unique(column.data, return_inverse=True)
        count = int(inverse.max()) + 1
        domain_rows.append(inverse.astype(np.int64) + offset)
        residue_rows.append(column.row.astype(np.int64))
        groups.append((concept, offset, offset + count))
        offset += count
    if offset == 0:
        return sparse.csr_matrix((0, labels.shape[0]), dtype=np.int32), groups
    rows = np.concatenate(domain_rows)
    cols = np.concatenate(residue_rows)
    incidence = sparse.csr_matrix(
        (np.ones(len(rows), dtype=np.int32), (rows, cols)),
        shape=(offset, labels.shape[0]),
    )
    return incidence, groups


def evaluate_candidate(
    candidate_path: Path,
    cache_shards: list[Path],
    concept_names: list[str],
    batch_size: int,
    device: torch.device,
) -> tuple[dict, list[dict]]:
    model, config = load_model(candidate_path, device)
    width = int(config["dictionary_size"])
    activation_paths = [path / "projected_fp16.npy" for path in cache_shards]
    maxima = feature_maxima(model, activation_paths, batch_size, device)
    aa_level = np.asarray([is_aa_level(name) for name in concept_names], dtype=bool)

    shape = (len(concept_names), width, len(THRESHOLDS))
    tp_total = np.zeros(shape, dtype=np.int32)
    fp_total = np.zeros(shape, dtype=np.int32)
    domain_tp_total = np.zeros(shape, dtype=np.int32)
    positive_residues = np.zeros(len(concept_names), dtype=np.int64)
    positive_domains = np.zeros(len(concept_names), dtype=np.int64)

    for shard_path in cache_shards:
        labels = sparse.load_npz(shard_path / "labels_instances.npz").tocsr()
        label_binary = labels.copy().astype(np.int32)
        label_binary.data[:] = 1
        positive_residues += np.asarray(label_binary.sum(axis=0)).ravel()
        incidence, groups = domain_incidence(labels, aa_level)
        for concept, begin, end in groups:
            positive_domains[concept] += positive_residues[concept] if aa_level[concept] else end - begin

        features = sparse_features(model, shard_path / "projected_fp16.npy", maxima, batch_size, device)
        for threshold_index, threshold in enumerate(THRESHOLDS):
            binary = features.copy()
            binary.data = (binary.data > threshold).astype(np.int32)
            binary.eliminate_zeros()
            feature_positive = np.asarray(binary.sum(axis=0)).ravel().astype(np.int32)
            tp = label_binary.T.dot(binary).toarray().astype(np.int32)
            tp_total[:, :, threshold_index] += tp
            fp_total[:, :, threshold_index] += feature_positive[None, :] - tp

            if incidence.shape[0]:
                hits = incidence.dot(binary).tocsr()
                hits.data[:] = 1
                for concept, begin, end in groups:
                    if begin != end:
                        domain_tp_total[concept, :, threshold_index] += np.asarray(
                            hits[begin:end].sum(axis=0)
                        ).ravel().astype(np.int32)
            domain_tp_total[aa_level, :, threshold_index] = tp_total[aa_level, :, threshold_index]
        del features

    # Fix AA-level denominator after per-shard accumulation.
    positive_domains[aa_level] = positive_residues[aa_level]
    precision = np.divide(
        tp_total,
        tp_total + fp_total,
        out=np.zeros_like(tp_total, dtype=np.float32),
        where=(tp_total + fp_total) > 0,
    )
    recall_domain = np.divide(
        domain_tp_total,
        positive_domains[:, None, None],
        out=np.zeros_like(domain_tp_total, dtype=np.float32),
        where=positive_domains[:, None, None] > 0,
    )
    f1 = np.divide(
        2 * precision * recall_domain,
        precision + recall_domain,
        out=np.zeros_like(precision),
        where=(precision + recall_domain) > 0,
    )
    eligible = (positive_domains > 10) | (positive_residues > 1_500)
    best_rows = []
    best_scores = np.zeros(len(concept_names), dtype=np.float32)
    for concept, name in enumerate(concept_names):
        flat = int(np.argmax(f1[concept]))
        feature, threshold_index = np.unravel_index(flat, f1[concept].shape)
        best_scores[concept] = f1[concept, feature, threshold_index]
        best_rows.append(
            {
                "concept": name,
                "eligible": bool(eligible[concept]),
                "aa_level": bool(aa_level[concept]),
                "positive_residues": int(positive_residues[concept]),
                "positive_domains": int(positive_domains[concept]),
                "feature": int(feature),
                "threshold": float(THRESHOLDS[threshold_index]),
                "precision": float(precision[concept, feature, threshold_index]),
                "domain_recall": float(recall_domain[concept, feature, threshold_index]),
                "f1": float(best_scores[concept]),
            }
        )
    eligible_non_aa = eligible & ~aa_level
    summary = {
        "candidate": candidate_path.parent.name,
        "width": width,
        "learning_rate": float(config["learning_rate"]),
        "l1_penalty": float(config["l1_penalty"]),
        "eligible_concepts": int(eligible.sum()),
        "eligible_non_aa_concepts": int(eligible_non_aa.sum()),
        "mean_best_f1": float(best_scores[eligible].mean()) if eligible.any() else 0.0,
        "mean_best_f1_non_aa": float(best_scores[eligible_non_aa].mean()) if eligible_non_aa.any() else 0.0,
        "features_with_zero_validation_max": int((maxima <= 0).sum()),
        "test_accessed": False,
    }
    del model
    torch.cuda.empty_cache()
    return summary, best_rows


def write_tsv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    cache_manifest = json.loads((args.cache_dir / "manifest.json").read_text())
    if cache_manifest.get("status") != "complete" or cache_manifest.get("test_accessed") is not False:
        raise RuntimeError("validation cache is incomplete or violates test sealing")
    if cache_manifest.get("source_split") != "validation only":
        raise RuntimeError("only the validation split may be used by this evaluator")
    concept_names = (args.cache_dir / "concept_names.txt").read_text().splitlines()
    shard_paths = [
        args.cache_dir / f"shard_{shard}"
        for shard in cache_manifest["source_shards"]
    ]
    candidates = args.candidates or [path.name for path in sorted(args.run_dir.iterdir()) if path.is_dir()]
    output_dir = args.output_dir or args.run_dir / "validation20"
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")
    summaries = []
    for candidate in candidates:
        print(f"evaluating {candidate}", flush=True)
        summary, rows = evaluate_candidate(
            args.run_dir / candidate / "candidate.pt",
            shard_paths,
            concept_names,
            args.activation_batch_size,
            device,
        )
        write_tsv(output_dir / f"{candidate}_best_concepts.tsv", rows)
        summaries.append(summary)
        print(json.dumps(summary), flush=True)
    # The locked primary metric covers all eligible official concepts.  The
    # non-AA subset is a diagnostic/tie-breaker, not the ranking objective.
    summaries.sort(key=lambda row: (-row["mean_best_f1"], -row["mean_best_f1_non_aa"]))
    write_tsv(output_dir / "candidate_ranking.tsv", summaries)
    (output_dir / "manifest.json").write_text(
        json.dumps(
            {
                "status": "complete",
                "selection_split": cache_manifest["purpose"],
                "source_shards": cache_manifest["source_shards"],
                "thresholds": THRESHOLDS.tolist(),
                "test_accessed": False,
                "ranking": summaries,
            },
            indent=2,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
