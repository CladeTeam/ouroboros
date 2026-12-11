"""Sequence-level activation-pattern statistics for every extracted case.

For each (concept, protein) case this computes, over ALL threshold-positive
residues of the chain:

  * residue-level precision against the annotation, and how much of the chain
    the annotation covers (a localization claim is vacuous when the annotation
    already spans the chain);
  * a sequential clustering effect size: the observed mean pairwise separation
    of positive residues along the sequence, compared with 2,000 size-matched
    random residue sets drawn from the same chain, reported as a z score and an
    empirical p;
  * run structure (number of maximal runs, longest run) and periodicity
    (autocorrelation of the positive indicator at lags 2-10), which separates
    contiguous motifs from periodic repeats;
  * a pattern class derived from those numbers.

Mean pairwise separation is computed in O(n log n) from the sorted positions,
so the permutation null is cheap enough to run on every case.

Nothing here re-selects features or thresholds: both come from the frozen
validation lock, and the activations were verified against the sealed-test table
by showcase_00_verify.py.
"""

from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results/showcase_search"
RNG = np.random.default_rng(20261007)
DRAWS = 2000
MIN_POSITIVES_FOR_TEST = 3


def mean_pairwise_gap(sorted_positions: np.ndarray) -> float:
    """Mean |xi - xj| over all pairs, in O(n) from sorted input."""
    n = len(sorted_positions)
    if n < 2:
        return np.nan
    k = np.arange(1, n + 1, dtype=np.float64)
    total = float(np.sum(sorted_positions * (2 * k - n - 1)))
    return total / (n * (n - 1) / 2)


def sequential_null(length: int, n: int, draws: int = DRAWS) -> np.ndarray:
    out = np.empty(draws)
    for i in range(draws):
        pick = np.sort(RNG.choice(length, size=n, replace=False))
        out[i] = mean_pairwise_gap(pick.astype(np.float64))
    return out


def run_structure(flags: np.ndarray) -> tuple[int, int, float]:
    if not flags.any():
        return 0, 0, 0.0
    padded = np.r_[False, flags, False]
    edges = np.flatnonzero(padded[1:] != padded[:-1])
    starts, ends = edges[0::2], edges[1::2]
    lengths = ends - starts
    long_runs = lengths[lengths >= 3].sum()
    return int(len(lengths)), int(lengths.max()), float(long_runs / flags.sum())


def periodicity(flags: np.ndarray) -> tuple[int, float]:
    x = flags.astype(np.float64)
    x = x - x.mean()
    denom = float(np.dot(x, x))
    if denom <= 0 or len(x) < 24:
        return 0, 0.0
    best_lag, best = 0, 0.0
    for lag in range(2, 11):
        value = float(np.dot(x[:-lag], x[lag:]) / denom)
        if value > best:
            best, best_lag = value, lag
    return best_lag, best


def classify(n_pos, longest_run, n_runs, frac_in_runs, period_r, span_frac) -> str:
    if n_pos <= 4 and longest_run <= 2:
        return "point"
    if period_r >= 0.25 and longest_run <= 3:
        return "periodic"
    if longest_run >= 15 or span_frac >= 0.5 and frac_in_runs >= 0.6:
        return "block"
    if frac_in_runs >= 0.5 and longest_run >= 3:
        return "motif"
    return "dispersed"


def main() -> None:
    store = pickle.loads((OUT / "profiles_store.pkl").read_bytes())["store"]
    candidates = pd.read_csv(OUT / "candidate_concepts.tsv", sep="\t")
    thresholds = dict(zip(candidates.concept, candidates.locked_threshold))

    rows = []
    for concept, bucket in store.items():
        thr = float(thresholds[concept])
        for rec in bucket:
            act = np.asarray(rec["activation"], dtype=np.float32)
            ann = np.asarray(rec["annotation"], dtype=bool)
            inst = np.asarray(rec["instance"])
            length = len(act)
            flags = act >= thr
            pos = np.flatnonzero(flags)
            n_pos = int(flags.sum())
            n_in = int((flags & ann).sum())

            n_runs, longest, frac_runs = run_structure(flags)
            lag, period_r = periodicity(flags)
            span_frac = float((pos.max() - pos.min() + 1) / length) if n_pos else 0.0

            z = p = obs = np.nan
            if n_pos >= MIN_POSITIVES_FOR_TEST and length > n_pos:
                obs = mean_pairwise_gap(pos.astype(np.float64))
                null = sequential_null(length, n_pos)
                sd = null.std(ddof=1)
                z = float((obs - null.mean()) / sd) if sd > 0 else np.nan
                p = float((null <= obs).mean())

            # Localization against the only honest baseline: the chance that a
            # randomly placed residue lands inside the annotation, which is the
            # annotation's own coverage of the chain. Without this, a feature
            # that fires anywhere on a protein whose annotation spans the whole
            # chain looks perfectly specific.
            enrichment = loc_p = np.nan
            coverage = float(ann.sum() / length)
            if n_pos > 0 and 0 < coverage < 1:
                enrichment = float((n_in / n_pos) / coverage)
                loc_p = float(binomtest(n_in, n_pos, coverage, alternative="greater").pvalue)

            instances_total = int(len(np.unique(inst[ann])))
            instances_hit = int(len(np.unique(inst[ann & flags])))

            rows.append({
                "concept": concept, "entry": rec["entry"], "shard": rec["shard"],
                "length": length, "peak_activation": rec["peak"],
                "annotated_residues": int(ann.sum()),
                "annotation_coverage": float(ann.sum() / length),
                "n_positive": n_pos,
                "n_positive_in_annotation": n_in,
                "n_positive_outside": n_pos - n_in,
                "residue_precision": float(n_in / n_pos) if n_pos else np.nan,
                "localization_enrichment": enrichment,
                "localization_p": loc_p,
                "annotation_recall": float(n_in / ann.sum()) if ann.sum() else np.nan,
                "instances_total": instances_total, "instances_hit": instances_hit,
                "n_runs": n_runs, "longest_run": longest, "fraction_in_runs_ge3": frac_runs,
                "span_fraction": span_frac,
                "best_period_lag": lag, "period_autocorrelation": period_r,
                "mean_pairwise_gap": obs,
                "sequential_z": z, "sequential_p": p,
                "pattern_class": classify(n_pos, longest, n_runs, frac_runs, period_r, span_frac),
                "sequence": rec["sequence"][:length],
            })

    frame = pd.DataFrame(rows)

    # Benjamini-Hochberg over every testable case
    testable = frame.sequential_p.notna()
    pv = frame.loc[testable, "sequential_p"].to_numpy()
    order = np.argsort(pv)
    m = len(pv)
    adjusted = np.empty(m)
    running = 1.0
    for rank in range(m - 1, -1, -1):
        idx = order[rank]
        running = min(running, pv[idx] * m / (rank + 1))
        adjusted[idx] = running
    frame.loc[testable, "sequential_q_bh"] = adjusted

    loc_ok = frame.localization_p.notna()
    lp = frame.loc[loc_ok, "localization_p"].to_numpy()
    lorder = np.argsort(lp)
    lm = len(lp)
    ladj = np.empty(lm)
    running = 1.0
    for rank in range(lm - 1, -1, -1):
        idx = lorder[rank]
        running = min(running, lp[idx] * lm / (rank + 1))
        ladj[idx] = running
    frame.loc[loc_ok, "localization_q_bh"] = ladj
    frame.to_csv(OUT / "case_pattern_statistics.tsv", sep="\t", index=False)

    per_concept = frame.groupby("concept").agg(
        cases=("entry", "size"),
        median_precision=("residue_precision", "median"),
        median_coverage=("annotation_coverage", "median"),
        median_positives=("n_positive", "median"),
        median_longest_run=("longest_run", "median"),
        median_sequential_z=("sequential_z", "median"),
        median_enrichment=("localization_enrichment", "median"),
        cases_localized=("localization_q_bh", lambda s: int((s < 0.05).sum())),
        cases_with_positives=("n_positive", lambda s: int((s > 0).sum())),
        cases_sequentially_clustered=("sequential_q_bh", lambda s: int((s < 0.05).sum())),
        dominant_class=("pattern_class", lambda s: s.value_counts().idxmax()),
        class_purity=("pattern_class", lambda s: s.value_counts().iloc[0] / len(s)),
    ).reset_index()
    per_concept = per_concept.merge(
        candidates[["concept", "type", "locked_feature", "locked_threshold",
                    "test_precision", "test_domain_recall", "test_f1", "residue_level"]],
        on="concept", how="left").sort_values(["type", "test_f1"], ascending=[True, False])
    per_concept.to_csv(OUT / "concept_pattern_summary.tsv", sep="\t", index=False)

    summary = {
        "concepts": int(frame.concept.nunique()),
        "cases": int(len(frame)),
        "testable_cases": int(testable.sum()),
        "cases_sequentially_clustered_q05": int((frame.sequential_q_bh < 0.05).sum()),
        "cases_localized_q05": int((frame.localization_q_bh < 0.05).sum()),
        "class_counts": frame.pattern_class.value_counts().to_dict(),
        "permutation_draws": DRAWS,
        "rng_seed": 20261007,
    }
    (OUT / "pattern_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print()
    cols = ["concept", "type", "test_f1", "cases_with_positives", "median_precision",
            "median_coverage", "median_enrichment", "cases_localized",
            "dominant_class", "class_purity", "cases_sequentially_clustered"]
    ranked = per_concept.sort_values(["cases_localized", "median_enrichment"], ascending=False)
    print("TOP BY LOCALIZATION AGAINST THE COVERAGE BASELINE")
    print(ranked.head(30)[cols].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
