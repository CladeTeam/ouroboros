"""Verify archived SAE counts, kinase activations, and paper geometry on CPU.

Run `python verify_scores.py` from any directory. Requires numpy, pandas, scipy.
All inputs are contained in this SAE archive. No model weights are loaded.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, wilcoxon


def divide(numerator, denominator):
    numerator = np.asarray(numerator, dtype=float)
    denominator = np.asarray(denominator, dtype=float)
    return np.divide(numerator, denominator, out=np.zeros_like(numerator), where=denominator > 0)


def require(condition, description):
    if not condition:
        raise ValueError(description)


def count_scores(evidence):
    summaries, concept_scores = {}, {}
    for family in ("projection", "decoder"):
        for model in ("real", "random"):
            arm = family + "_" + model
            path = evidence / (arm + "_counts.tsv")
            frame = pd.read_csv(path, sep="\t")
            if family == "projection":
                precision = divide(frame.test_true_positive_residues, frame.test_true_positive_residues + frame.test_false_positive_residues)
                recall = divide(frame.test_true_positive_domains, frame.test_positive_domains)
                scores = divide(2 * precision * recall, precision + recall)
                eligible = frame.eligible_validation.to_numpy()
            else:
                scores = divide(2 * frame.tp, 2 * frame.tp + frame.fp + frame.fn)
                eligible = np.ones(len(frame), dtype=bool)
            error = float(np.max(np.abs(scores - frame.test_f1)))
            require(error < 1e-12, arm + " stored F1 differs from count reconstruction")
            require(int(eligible.sum()) == 335, arm + " eligible concept count differs")
            non_residue = eligible & ~frame.aa_level.to_numpy()
            require(int(non_residue.sum()) == 224, arm + " non-residue concept count differs")
            concept_scores[arm] = pd.Series(scores[non_residue], index=frame.loc[non_residue, "concept"])
            summaries[arm] = {"count_table": path.name, "all_rows": len(frame), "eligible_concepts": int(eligible.sum()),
                              "non_residue_concepts": int(non_residue.sum()), "mean_f1_335": float(scores[eligible].mean()),
                              "mean_f1_224": float(scores[non_residue].mean()), "maximum_saved_f1_error": error}
    comparisons = {}
    for family in ("projection", "decoder"):
        real = concept_scores[family + "_real"].sort_index()
        random = concept_scores[family + "_random"].reindex(real.index)
        require(random.notna().all(), family + " concept keys differ between arms")
        differences = (real - random).to_numpy()
        nonzero = differences[differences != 0]
        ranks = rankdata(abs(nonzero))
        positive, negative = ranks[nonzero > 0].sum(), ranks[nonzero < 0].sum()
        test = wilcoxon(real, random, alternative="two-sided")
        rng = np.random.default_rng(42)
        resampled = np.empty(20000)
        for start in range(0, len(resampled), 1000):
            indices = rng.integers(0, len(differences), size=(1000, len(differences)))
            resampled[start:start + 1000] = differences[indices].mean(axis=1)
        comparisons[family] = {"mean_difference": float(differences.mean()),
                               "wilcoxon_statistic": float(test.statistic), "wilcoxon_p_two_sided": float(test.pvalue),
                               "paired_rank_biserial": float((positive - negative) / (positive + negative)),
                               "concept_bootstrap_95_percentile_ci": np.quantile(resampled, [0.025, 0.975]).tolist(),
                               "bootstrap_replicates": len(resampled), "bootstrap_seed": 42,
                               "bootstrap_scope": "New deterministic resampling over 224 concepts. Related concepts are treated as sampling units. This does not estimate training-seed variation."}
    return summaries, comparisons


def kinase_scores(evidence):
    with np.load(evidence / "kinase_test_maxima.npz") as data:
        require(int(data["feature_id"]) == 6919, "Unexpected feature for kinase maxima")
        values, labels = data["normalized_maxima"], data["positive"]
        accessions = data["accessions"].astype(str)
    require(len(set(accessions)) == len(accessions) == 20897, "Kinase accession coverage differs")
    positives, negatives = int(labels.sum()), int((~labels).sum())
    require((positives, negatives) == (72, 20825), "Kinase truth counts differ")
    ranks = rankdata(values)
    auc = (ranks[labels].sum() - positives * (positives + 1) / 2) / (positives * negatives)
    require(abs(auc - 0.9874703214619182) < 1e-12, "Kinase AUC differs")
    matches = json.loads((evidence / "kinase_positive_mentions.json").read_text(encoding="utf-8"))
    by_accession = {row["accession"]: row for row in matches}
    positive_ids = set(accessions[labels])
    cases = []
    with np.load(evidence / "kinase_positive_token_curves.npz") as data:
        require(int(data["feature_id"]) == 6919, "Unexpected feature for kinase curves")
        for index, accession in enumerate(data["accessions"].astype(str)):
            require(accession in positive_ids, "Mention case has no kinase truth annotation")
            curve = data["activations"][int(data["offsets"][index]):int(data["offsets"][index + 1])]
            peak = int(curve.argmax())
            spans = [(max(0, int(match["start"])), min(len(curve), int(match["end"])))
                     for match in by_accession[accession]["matches"]]
            cases.append({"accession": accession, "tokens": len(curve), "peak_token_index_zero_based": peak,
                          "peak_activation": float(curve[peak]), "phrase_spans_half_open": spans,
                          "peak_in_phrase_union": any(start <= peak < end for start, end in spans)})
    require(len(cases) == len(by_accession) == 68, "Kinase mention count differs")
    hits = sum(row["peak_in_phrase_union"] for row in cases)
    require(hits == 68, "Kinase phrase-union peak count differs")
    ordered = sorted(cases, key=lambda row: row["peak_activation"])
    median = ordered[len(ordered) // 2]
    require(median["accession"] == "P00540" and median["peak_token_index_zero_based"] == 11, "Median-ranked case differs")
    return {"feature": 6919, "positive_proteins": positives, "negative_proteins": negatives,
            "auc": float(auc), "positive_proteins_with_mentions": len(cases), "peak_in_phrase_union": hits,
            "median_ranked_example": median, "cases": cases}


def main():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=root / "verification_latest.json")
    args = parser.parse_args()
    evidence = root / "evidence"
    provenance = json.loads((evidence / "extraction_provenance.json").read_text(encoding="utf-8"))
    for entry in provenance["artifacts"]:
        path = evidence / entry["path"]
        require(hashlib.sha256(path.read_bytes()).hexdigest() == entry["sha256"], "Evidence hash differs for " + entry["path"])
    arms, comparisons = count_scores(evidence)
    kinase = kinase_scores(evidence)
    geometry_script = root / "interpretability_interplm_projection/verify_paper_cases.py"
    spec = importlib.util.spec_from_file_location("projection_geometry_audit", geometry_script)
    geometry_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(geometry_module)
    geometry = geometry_module.verify_structures(geometry_script.parent)
    require(len(geometry["Q9SUV6"]["short_predicted_contacts"]) == 4, "Disulfide short-contact count differs")
    require(geometry["Q9SUV6"]["short_contacts_matching_annotated_pairs"] == 2, "Disulfide annotated-pair overlap differs")
    result = {"status": "passed", "scope": "CPU recomputation from archived counts, selected saved activations, frozen mention spans, labels, and PDB coordinates.",
              "evidence_files_hash_verified": len(provenance["artifacts"]), "arms": arms, "comparisons": comparisons,
              "kinase": kinase, "geometry": geometry}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print("PASS - four F1 count tables, paired comparisons, kinase AUC and 68/68 phrase peaks, median P00540, and structure geometry")
    print("Q9SUV6 - four short predicted S-S contacts, two matching annotated pairs")
    print("Verification written to", args.output)


if __name__ == "__main__":
    main()
