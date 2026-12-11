"""Choose the showcase set and write a ChimeraX script that fetches the needed
AlphaFold models.

Selection rule (stated here, applied without exception):
  * the concept must have at least MIN_LOCALIZED proteins whose positive
    residues fall inside the annotation more often than the annotation's own
    coverage of the chain would give by chance (BH q < 0.05);
  * within a concept, proteins are ranked by that q, then by enrichment;
  * a protein needs at least MIN_POSITIVES threshold-positive residues.

This writes no structures itself: ChimeraX has to run the generated script,
because the network here cannot reach the AlphaFold database.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results/showcase_search"
STRUCT = OUT / "structures"
WIN_ROOT = "D:/dual_t5_workspace/interpretability_interplm_projection/results/showcase_search"

MIN_LOCALIZED = 2
MIN_POSITIVES = 3
PER_CONCEPT = 4
Q_CUT = 0.05


def main() -> None:
    cases = pd.read_csv(OUT / "case_pattern_statistics.tsv", sep="\t")
    summary = pd.read_csv(OUT / "concept_pattern_summary.tsv", sep="\t")

    good = cases[(cases.localization_q_bh < Q_CUT) & (cases.n_positive >= MIN_POSITIVES)]
    counts = good.groupby("concept").entry.size()
    keep_concepts = counts[counts >= MIN_LOCALIZED].index.tolist()

    chosen = []
    for concept in keep_concepts:
        sub = good[good.concept == concept].sort_values(
            ["localization_q_bh", "localization_enrichment"], ascending=[True, False])
        chosen.append(sub.head(PER_CONCEPT))
    selected = pd.concat(chosen, ignore_index=True)
    selected = selected.merge(summary[["concept", "type", "locked_feature",
                                       "locked_threshold", "test_f1"]],
                              on="concept", how="left")
    selected["display_rank"] = selected.groupby("concept").cumcount() + 1
    selected.to_csv(OUT / "showcase_selection.tsv", sep="\t", index=False)

    STRUCT.mkdir(parents=True, exist_ok=True)
    entries = sorted(selected.entry.unique())
    lines = []
    for entry in entries:
        lines.append(f"alphafold fetch {entry}")
        lines.append(f"save {WIN_ROOT}/structures/{entry}.pdb format pdb")
        lines.append("close session")
    (OUT / "fetch_structures.cxc").write_text("\n".join(lines) + "\n", encoding="utf-8")

    manifest = {
        "selection_rule": {
            "min_localized_proteins_per_concept": MIN_LOCALIZED,
            "min_threshold_positive_residues": MIN_POSITIVES,
            "proteins_per_concept": PER_CONCEPT,
            "localization_q_cut": Q_CUT,
            "localization_test": "one-sided exact binomial, positives inside the "
                                 "annotation vs the annotation's coverage of the chain, "
                                 "Benjamini-Hochberg over all 2,434 cases",
        },
        "concepts": len(keep_concepts),
        "cases": int(len(selected)),
        "unique_structures": len(entries),
    }
    (OUT / "showcase_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print(json.dumps(manifest, indent=2))
    print()
    cols = ["concept", "type", "entry", "n_positive", "n_positive_in_annotation",
            "annotation_coverage", "localization_enrichment", "localization_q_bh",
            "pattern_class"]
    print(selected[cols].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
