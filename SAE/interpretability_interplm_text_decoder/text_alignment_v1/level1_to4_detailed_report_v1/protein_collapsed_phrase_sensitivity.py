"""Post-hoc, protein-collapsed sensitivity check of the frozen Level-4 phrase endpoint.

This does not replace the locked occurrence-level analysis or select features.
Each protein contributes one mean phrase-minus-background value per concept.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from statsmodels.stats.multitest import multipletests


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = Path(__file__).resolve().parent
SPLITS = {
    "validation_eval80": ROOT / "level4_validation_eval80_v1",
    "locked_test": ROOT / "level4_test_locked_v1",
}


def evaluate(split: str, source: Path) -> list[dict]:
    associations = pd.read_csv(source / "feature_text_alignment_summary.tsv", sep="\t")
    occurrences = pd.read_csv(source / "phrase_occurrences.tsv.gz", sep="\t")
    occurrences = occurrences.loc[occurrences["official_truth"].eq(True)].copy()
    occurrences["difference"] = occurrences["phrase_mean"] - occurrences["background_mean"]
    # Drop undefined background (e.g. a phrase spanning nearly all content).
    occurrences = occurrences.loc[np.isfinite(occurrences["difference"])].copy()
    protein = occurrences.groupby(["concept", "accession"], as_index=False)["difference"].mean()
    rows: list[dict] = []
    for association in associations.itertuples(index=False):
        values = protein.loc[protein["concept"].eq(association.concept), "difference"].to_numpy()
        p = float(wilcoxon(values, alternative="two-sided").pvalue) if len(values) >= 2 and np.any(values != 0) else np.nan
        rows.append({
            "split": split,
            "concept": association.concept,
            "feature": int(association.feature),
            "n_independent_proteins_with_finite_pair": len(values),
            "median_protein_phrase_minus_background": float(np.median(values)) if len(values) else np.nan,
            "wilcoxon_two_sided_p": p,
        })
    frame = pd.DataFrame(rows)
    frame["bh_q_finite_81_row_family"] = np.nan
    finite = frame["wilcoxon_two_sided_p"].notna()
    if finite.any():
        frame.loc[finite, "bh_q_finite_81_row_family"] = multipletests(
            frame.loc[finite, "wilcoxon_two_sided_p"].to_numpy(), method="fdr_bh"
        )[1]
    return frame.to_dict(orient="records")


def main() -> None:
    all_rows = [row for split, source in SPLITS.items() for row in evaluate(split, source)]
    frame = pd.DataFrame(all_rows)
    OUTPUT.mkdir(exist_ok=True)
    frame.to_csv(OUTPUT / "protein_collapsed_phrase_sensitivity.tsv", sep="\t", index=False, na_rep="NA")
    summary = {}
    for split in SPLITS:
        subset = frame.loc[frame["split"].eq(split)]
        finite = subset["bh_q_finite_81_row_family"].notna()
        positive = finite & subset["median_protein_phrase_minus_background"].gt(0) & subset["bh_q_finite_81_row_family"].lt(0.05)
        summary[split] = {
            "concept_rows": len(subset),
            "finite_tests": int(finite.sum()),
            "positive_bh_q_below_0_05": int(positive.sum()),
            "positive_concepts": subset.loc[positive, "concept"].tolist(),
        }
    (OUTPUT / "protein_collapsed_phrase_sensitivity.json").write_text(
        json.dumps({"status": "post_hoc_sensitivity", "unit": "protein per concept", "summary": summary}, indent=2) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
