"""Compare real and random SAEs on validation-locked one-shot test metrics."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.stats import pearsonr, spearmanr


def sha256(path: Path, block_size: int = 8 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(block_size):
            digest.update(block)
    return digest.hexdigest()


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def write_tsv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def bootstrap_ci(values: np.ndarray, rng: np.random.Generator) -> list[float]:
    draws = rng.integers(0, len(values), size=(20_000, len(values)))
    return np.quantile(values[draws].mean(axis=1), [0.025, 0.975]).tolist()


def corr(x: np.ndarray, y: np.ndarray) -> dict[str, float]:
    return {
        "pearson_r": float(pearsonr(x, y).statistic),
        "spearman_rho": float(spearmanr(x, y).statistic),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--real-dir", type=Path, required=True)
    parser.add_argument("--random-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()

    real_path = args.real_dir / "locked_test_concepts.tsv"
    random_path = args.random_dir / "locked_test_concepts.tsv"
    real_manifest = json.loads((args.real_dir / "manifest.json").read_text(encoding="utf-8"))
    random_manifest = json.loads((args.random_dir / "manifest.json").read_text(encoding="utf-8"))
    for manifest, path in ((real_manifest, real_path), (random_manifest, random_path)):
        if manifest.get("status") != "complete" or manifest.get("test_accessed") is not True:
            raise RuntimeError("locked test evaluation is incomplete")
        if manifest.get("selection_performed_on_test") is not False:
            raise RuntimeError("test selection leakage detected")
        if manifest.get("thresholds_changed_on_test") is not False:
            raise RuntimeError("test threshold leakage detected")
        if manifest.get("normalization_source") != "locked full-validation feature maxima":
            raise RuntimeError("test normalization did not use validation maxima")
        if manifest.get("result_sha256") != sha256(path):
            raise RuntimeError("locked test result hash mismatch")

    real_rows = read_tsv(real_path)
    random_rows = read_tsv(random_path)
    identity = (
        "concept", "eligible_validation", "aa_level", "test_positive_residues", "test_positive_domains"
    )
    if len(real_rows) != 449 or len(random_rows) != 449:
        raise RuntimeError("expected 449 test concept rows")
    for real, random in zip(real_rows, random_rows):
        if any(real[field] != random[field] for field in identity):
            raise RuntimeError(f"real/random test rows differ at {real['concept']}")

    paired = []
    for real, random in zip(real_rows, random_rows):
        paired.append(
            {
                "concept": real["concept"],
                "eligible_validation": real["eligible_validation"],
                "aa_level": real["aa_level"],
                "test_positive_residues": int(real["test_positive_residues"]),
                "test_positive_domains": int(real["test_positive_domains"]),
                "real_locked_feature": int(real["locked_feature"]),
                "real_locked_threshold": float(real["locked_threshold"]),
                "real_validation_f1": float(real["validation_f1"]),
                "real_test_precision": float(real["test_precision"]),
                "real_test_domain_recall": float(real["test_domain_recall"]),
                "real_test_f1": float(real["test_f1"]),
                "real_test_minus_validation_f1": float(real["test_minus_validation_f1"]),
                "random_locked_feature": int(random["locked_feature"]),
                "random_locked_threshold": float(random["locked_threshold"]),
                "random_validation_f1": float(random["validation_f1"]),
                "random_test_precision": float(random["test_precision"]),
                "random_test_domain_recall": float(random["test_domain_recall"]),
                "random_test_f1": float(random["test_f1"]),
                "random_test_minus_validation_f1": float(random["test_minus_validation_f1"]),
                "validation_difference_real_minus_random": float(real["validation_f1"]) - float(random["validation_f1"]),
                "test_difference_real_minus_random": float(real["test_f1"]) - float(random["test_f1"]),
            }
        )
    eligible = [row for row in paired if row["eligible_validation"] == "True"]
    non_aa = [row for row in eligible if row["aa_level"] == "False"]
    aa = [row for row in eligible if row["aa_level"] == "True"]

    def values(rows: list[dict], field: str) -> np.ndarray:
        return np.asarray([row[field] for row in rows], dtype=np.float64)

    real_test = values(eligible, "real_test_f1")
    random_test = values(eligible, "random_test_f1")
    differences = real_test - random_test
    non_aa_real = values(non_aa, "real_test_f1")
    non_aa_random = values(non_aa, "random_test_f1")
    non_aa_differences = non_aa_real - non_aa_random
    aa_real = values(aa, "real_test_f1")
    aa_random = values(aa, "random_test_f1")
    aa_differences = aa_real - aa_random
    real_valid = values(eligible, "real_validation_f1")
    random_valid = values(eligible, "random_validation_f1")
    validation_differences = real_valid - random_valid
    rng = np.random.default_rng(args.seed)
    cutoffs = (0.2, 0.4, 0.5, 0.6, 0.8)
    summary = {
        "status": "complete",
        "comparison": "one-shot test of independently validation-locked real and seed-1701 random SAE mappings",
        "test_selection_performed": False,
        "normalization": "frozen per-feature maxima computed only on full validation",
        "test_accessed": True,
        "test_proteins": real_manifest["test_proteins"],
        "test_residues": real_manifest["test_residues"],
        "eligible_concepts_from_validation": len(eligible),
        "eligible_non_aa_concepts_from_validation": len(non_aa),
        "eligible_aa_or_residue_concepts_from_validation": len(aa),
        "mean_test_f1_real": float(real_test.mean()),
        "mean_test_f1_random": float(random_test.mean()),
        "paired_test_mean_difference_real_minus_random": float(differences.mean()),
        "paired_test_median_difference_real_minus_random": float(np.median(differences)),
        "paired_test_bootstrap_ci95": bootstrap_ci(differences, rng),
        "test_real_wins": int((differences > 1e-9).sum()),
        "test_random_wins": int((differences < -1e-9).sum()),
        "test_ties": int((np.abs(differences) <= 1e-9).sum()),
        "mean_test_f1_real_non_aa": float(non_aa_real.mean()),
        "mean_test_f1_random_non_aa": float(non_aa_random.mean()),
        "paired_test_non_aa_mean_difference": float(non_aa_differences.mean()),
        "paired_test_non_aa_bootstrap_ci95": bootstrap_ci(non_aa_differences, rng),
        "test_non_aa_real_wins": int((non_aa_differences > 1e-9).sum()),
        "test_non_aa_random_wins": int((non_aa_differences < -1e-9).sum()),
        "test_non_aa_ties": int((np.abs(non_aa_differences) <= 1e-9).sum()),
        "mean_test_f1_real_aa_or_residue": float(aa_real.mean()),
        "mean_test_f1_random_aa_or_residue": float(aa_random.mean()),
        "paired_test_aa_or_residue_mean_difference": float(aa_differences.mean()),
        "validation_to_test_correlation_real": corr(real_valid, real_test),
        "validation_to_test_correlation_random": corr(random_valid, random_test),
        "validation_to_test_correlation_real_non_aa": corr(
            values(non_aa, "real_validation_f1"), non_aa_real
        ),
        "validation_to_test_correlation_random_non_aa": corr(
            values(non_aa, "random_validation_f1"), non_aa_random
        ),
        "validation_vs_test_real_random_advantage_correlation": corr(
            validation_differences, differences
        ),
        "mean_generalization_change_real": float((real_test - real_valid).mean()),
        "mean_generalization_change_random": float((random_test - random_valid).mean()),
        "mean_generalization_change_real_non_aa": float(
            (non_aa_real - values(non_aa, "real_validation_f1")).mean()
        ),
        "mean_generalization_change_random_non_aa": float(
            (non_aa_random - values(non_aa, "random_validation_f1")).mean()
        ),
        "test_f1_cutoff_counts_real": {
            str(cutoff): int((real_test >= cutoff).sum()) for cutoff in cutoffs
        },
        "test_f1_cutoff_counts_random": {
            str(cutoff): int((random_test >= cutoff).sum()) for cutoff in cutoffs
        },
        "test_f1_cutoff_counts_real_non_aa": {
            str(cutoff): int((non_aa_real >= cutoff).sum()) for cutoff in cutoffs
        },
        "test_f1_cutoff_counts_random_non_aa": {
            str(cutoff): int((non_aa_random >= cutoff).sum()) for cutoff in cutoffs
        },
        "real_lock_id": real_manifest["selection_lock_id"],
        "random_lock_id": random_manifest["selection_lock_id"],
        "bootstrap_seed": args.seed,
        "bootstrap_replicates": 20_000,
        "inference_note": "Bootstrap resamples concepts; it does not quantify uncertainty across SAE or randomized-model seeds.",
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    paired_path = args.output_dir / "paired_locked_test_concepts.tsv"
    write_tsv(
        paired_path,
        sorted(paired, key=lambda row: row["test_difference_real_minus_random"], reverse=True),
    )
    summary["paired_result_sha256"] = sha256(paired_path)
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
