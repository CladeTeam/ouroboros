"""Paired full-validation comparison of the real and random-model SAEs."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def write_tsv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def bootstrap_ci(values: np.ndarray, rng: np.random.Generator) -> list[float]:
    if len(values) == 0:
        return [float("nan"), float("nan")]
    draws = rng.integers(0, len(values), size=(20_000, len(values)))
    return np.quantile(values[draws].mean(axis=1), [0.025, 0.975]).tolist()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--real-tsv", type=Path, required=True)
    parser.add_argument("--random-tsv", type=Path, required=True)
    parser.add_argument("--real-eval-manifest", type=Path, required=True)
    parser.add_argument("--random-eval-manifest", type=Path, required=True)
    parser.add_argument("--real-cache-manifest", type=Path, required=True)
    parser.add_argument("--random-cache-manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()

    real_rows = read_tsv(args.real_tsv)
    random_rows = read_tsv(args.random_tsv)
    if len(real_rows) != 449 or len(random_rows) != 449:
        raise RuntimeError("expected exactly 449 official concept rows per model")
    identity_fields = (
        "concept", "eligible", "aa_level", "positive_residues", "positive_domains"
    )
    for real, random in zip(real_rows, random_rows):
        if any(real[field] != random[field] for field in identity_fields):
            raise RuntimeError(f"validation concept/support mismatch at {real['concept']}")

    real_eval = json.loads(args.real_eval_manifest.read_text(encoding="utf-8"))
    random_eval = json.loads(args.random_eval_manifest.read_text(encoding="utf-8"))
    real_cache = json.loads(args.real_cache_manifest.read_text(encoding="utf-8"))
    random_cache = json.loads(args.random_cache_manifest.read_text(encoding="utf-8"))
    for manifest in (real_eval, random_eval, real_cache, random_cache):
        if manifest.get("status") != "complete" or manifest.get("test_accessed") is not False:
            raise RuntimeError("an input is incomplete or violates test sealing")
    if real_cache["source_shards"] != random_cache["source_shards"]:
        raise RuntimeError("real/random caches do not use identical validation shards")
    if real_cache["proteins"] != random_cache["proteins"] or real_cache["residues"] != random_cache["residues"]:
        raise RuntimeError("real/random caches do not contain identical validation proteins")
    if real_cache["representation_randomization"].get("randomized") is not False:
        raise RuntimeError("real cache unexpectedly uses randomized representations")
    randomization = random_cache["representation_randomization"]
    if randomization.get("randomized") is not True or randomization.get("seed") != 1701:
        raise RuntimeError("random cache is not the locked seed-1701 representation baseline")
    if real_eval["thresholds"] != random_eval["thresholds"]:
        raise RuntimeError("real/random threshold searches differ")

    paired_rows = []
    for real, random in zip(real_rows, random_rows):
        paired_rows.append(
            {
                "concept": real["concept"],
                "eligible": real["eligible"],
                "aa_level": real["aa_level"],
                "positive_residues": int(real["positive_residues"]),
                "positive_domains": int(real["positive_domains"]),
                "real_feature": int(real["feature"]),
                "real_threshold": float(real["threshold"]),
                "real_precision": float(real["precision"]),
                "real_domain_recall": float(real["domain_recall"]),
                "real_f1": float(real["f1"]),
                "random_feature": int(random["feature"]),
                "random_threshold": float(random["threshold"]),
                "random_precision": float(random["precision"]),
                "random_domain_recall": float(random["domain_recall"]),
                "random_f1": float(random["f1"]),
                "f1_difference_real_minus_random": float(real["f1"]) - float(random["f1"]),
            }
        )
    eligible = [row for row in paired_rows if row["eligible"] == "True"]
    non_aa = [row for row in eligible if row["aa_level"] == "False"]
    real_scores = np.asarray([row["real_f1"] for row in eligible])
    random_scores = np.asarray([row["random_f1"] for row in eligible])
    differences = real_scores - random_scores
    non_aa_differences = np.asarray(
        [row["f1_difference_real_minus_random"] for row in non_aa]
    )
    aa = [row for row in eligible if row["aa_level"] == "True"]
    non_aa_real = np.asarray([row["real_f1"] for row in non_aa])
    non_aa_random = np.asarray([row["random_f1"] for row in non_aa])
    aa_real = np.asarray([row["real_f1"] for row in aa])
    aa_random = np.asarray([row["random_f1"] for row in aa])
    aa_differences = aa_real - aa_random
    rng = np.random.default_rng(args.seed)
    cutoffs = (0.2, 0.4, 0.5, 0.6, 0.8)
    report = {
        "status": "complete",
        "comparison": "paired real SAE versus seed-1701 random-representation SAE",
        "validation_scope": "all 25 validation shards; complete proteins with 0 < length < 511",
        "concept_semantics": "official InterPLM 449 concepts",
        "normalization": "each SAE feature divided by its own maximum on its matching full-validation representation cache",
        "thresholds": real_eval["thresholds"],
        "test_accessed": False,
        "proteins": real_cache["proteins"],
        "residues": real_cache["residues"],
        "eligible_concepts": len(eligible),
        "eligible_non_aa_concepts": len(non_aa),
        "eligible_aa_or_residue_concepts": len(aa),
        "mean_f1_real": float(real_scores.mean()),
        "mean_f1_random": float(random_scores.mean()),
        "paired_mean_difference_real_minus_random": float(differences.mean()),
        "paired_median_difference_real_minus_random": float(np.median(differences)),
        "paired_bootstrap_ci95": bootstrap_ci(differences, rng),
        "non_aa_mean_difference_real_minus_random": float(non_aa_differences.mean()),
        "non_aa_bootstrap_ci95": bootstrap_ci(non_aa_differences, rng),
        "mean_f1_real_non_aa": float(non_aa_real.mean()),
        "mean_f1_random_non_aa": float(non_aa_random.mean()),
        "non_aa_real_wins": int((non_aa_differences > 1e-9).sum()),
        "non_aa_random_wins": int((non_aa_differences < -1e-9).sum()),
        "non_aa_ties": int((np.abs(non_aa_differences) <= 1e-9).sum()),
        "mean_f1_real_aa_or_residue": float(aa_real.mean()),
        "mean_f1_random_aa_or_residue": float(aa_random.mean()),
        "aa_or_residue_mean_difference_real_minus_random": float(aa_differences.mean()),
        "aa_or_residue_real_wins": int((aa_differences > 1e-9).sum()),
        "aa_or_residue_random_wins": int((aa_differences < -1e-9).sum()),
        "aa_or_residue_ties": int((np.abs(aa_differences) <= 1e-9).sum()),
        "real_wins": int((differences > 1e-9).sum()),
        "random_wins": int((differences < -1e-9).sum()),
        "ties": int((np.abs(differences) <= 1e-9).sum()),
        "median_f1_real": float(np.median(real_scores)),
        "median_f1_random": float(np.median(random_scores)),
        "threshold_counts_real": {
            str(cutoff): int((real_scores >= cutoff).sum()) for cutoff in cutoffs
        },
        "threshold_counts_random": {
            str(cutoff): int((random_scores >= cutoff).sum()) for cutoff in cutoffs
        },
        "unique_best_features_real": len({row["real_feature"] for row in eligible}),
        "unique_best_features_random": len({row["random_feature"] for row in eligible}),
        "features_with_zero_validation_max_real": real_eval["ranking"][0]["features_with_zero_validation_max"],
        "features_with_zero_validation_max_random": random_eval["ranking"][0]["features_with_zero_validation_max"],
        "randomization": randomization,
        "bootstrap_seed": args.seed,
        "bootstrap_replicates": 20_000,
        "multiple_search_note": "Both arms maximize over all dictionary features and the same five thresholds; the paired random arm estimates this search bias.",
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_tsv(
        args.output_dir / "paired_concepts.tsv",
        sorted(paired_rows, key=lambda row: row["f1_difference_real_minus_random"], reverse=True),
    )
    (args.output_dir / "summary.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    top_real = sorted(
        non_aa, key=lambda row: row["f1_difference_real_minus_random"], reverse=True
    )[:10]
    top_random = sorted(
        non_aa, key=lambda row: row["f1_difference_real_minus_random"]
    )[:10]
    markdown = [
        "# Full-validation real vs random SAE comparison",
        "",
        f"- Proteins/residues: {report['proteins']:,} / {report['residues']:,}",
        f"- Eligible concepts: {report['eligible_concepts']} ({report['eligible_non_aa_concepts']} non-AA)",
        f"- Mean best F1: real {report['mean_f1_real']:.4f}, random {report['mean_f1_random']:.4f}",
        f"- Paired mean difference: {report['paired_mean_difference_real_minus_random']:.4f} (95% bootstrap CI {report['paired_bootstrap_ci95'][0]:.4f}, {report['paired_bootstrap_ci95'][1]:.4f})",
        f"- Non-AA paired mean difference: {report['non_aa_mean_difference_real_minus_random']:.4f} (95% bootstrap CI {report['non_aa_bootstrap_ci95'][0]:.4f}, {report['non_aa_bootstrap_ci95'][1]:.4f})",
        f"- Wins: real {report['real_wins']}, random {report['random_wins']}, ties {report['ties']}",
        f"- Non-AA wins: real {report['non_aa_real_wins']}, random {report['non_aa_random_wins']}, ties {report['non_aa_ties']}",
        f"- AA/residue mean best F1: real {report['mean_f1_real_aa_or_residue']:.4f}, random {report['mean_f1_random_aa_or_residue']:.4f}",
        f"- Zero-max features: real {report['features_with_zero_validation_max_real']:,}, random {report['features_with_zero_validation_max_random']:,}",
        "- Test split accessed: no",
        "",
        "The best score for every concept is selected over all 10,240 features and the same normalized thresholds in both arms.",
        "The random network can still preserve residue identity because distinct input-token rows remain distinguishable after parameter permutation; non-AA results are therefore the more informative biological comparison.",
        "",
        "## Largest real-model advantages among non-AA concepts",
        "",
        "| Concept | Real F1 | Random F1 | Difference | Real feature | Threshold |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    markdown.extend(
        f"| {row['concept']} | {row['real_f1']:.4f} | {row['random_f1']:.4f} | {row['f1_difference_real_minus_random']:+.4f} | {row['real_feature']} | {row['real_threshold']:.2f} |"
        for row in top_real
    )
    markdown.extend(
        [
            "",
            "## Largest random-model advantages among non-AA concepts",
            "",
            "| Concept | Real F1 | Random F1 | Difference | Random feature | Threshold |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    markdown.extend(
        f"| {row['concept']} | {row['real_f1']:.4f} | {row['random_f1']:.4f} | {row['f1_difference_real_minus_random']:+.4f} | {row['random_feature']} | {row['random_threshold']:.2f} |"
        for row in top_random
    )
    (args.output_dir / "report.md").write_text("\n".join(markdown) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
