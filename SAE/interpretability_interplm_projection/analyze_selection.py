"""Create the auditable validation-20 candidate selection report."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--candidate-a", required=True)
    parser.add_argument("--candidate-b", required=True)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()

    validation_dir = args.run_dir / "validation20"
    rows_a = [
        row
        for row in read_tsv(validation_dir / f"{args.candidate_a}_best_concepts.tsv")
        if row["eligible"] == "True"
    ]
    rows_b = [
        row
        for row in read_tsv(validation_dir / f"{args.candidate_b}_best_concepts.tsv")
        if row["eligible"] == "True"
    ]
    if [row["concept"] for row in rows_a] != [row["concept"] for row in rows_b]:
        raise RuntimeError("candidate concept rows do not align")

    scores_a = np.asarray([float(row["f1"]) for row in rows_a])
    scores_b = np.asarray([float(row["f1"]) for row in rows_b])
    non_aa = np.asarray([row["aa_level"] == "False" for row in rows_a])
    differences = scores_a - scores_b
    rng = np.random.default_rng(args.seed)
    samples = rng.integers(0, len(differences), size=(20_000, len(differences)))
    bootstraps = differences[samples].mean(axis=1)

    report = {
        "selection_split": "validation shards 0-4 only",
        "test_accessed": False,
        "candidate_a": args.candidate_a,
        "candidate_b": args.candidate_b,
        "eligible_concepts": len(differences),
        "mean_f1_a": float(scores_a.mean()),
        "mean_f1_b": float(scores_b.mean()),
        "paired_mean_difference_a_minus_b": float(differences.mean()),
        "paired_bootstrap_ci95": np.quantile(bootstraps, [0.025, 0.975]).tolist(),
        "a_wins": int((differences > 1e-9).sum()),
        "b_wins": int((differences < -1e-9).sum()),
        "ties": int((np.abs(differences) <= 1e-9).sum()),
        "non_aa_concepts": int(non_aa.sum()),
        "non_aa_difference_a_minus_b": float(differences[non_aa].mean()),
        "median_f1_a": float(np.median(scores_a)),
        "median_f1_b": float(np.median(scores_b)),
        "threshold_counts_a": {
            str(threshold): int((scores_a >= threshold).sum())
            for threshold in (0.2, 0.4, 0.6, 0.8)
        },
        "threshold_counts_b": {
            str(threshold): int((scores_b >= threshold).sum())
            for threshold in (0.2, 0.4, 0.6, 0.8)
        },
        "unique_best_features_a": len({row["feature"] for row in rows_a}),
        "unique_best_features_b": len({row["feature"] for row in rows_b}),
    }
    output = validation_dir / "paired_top_candidate_analysis.json"
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
