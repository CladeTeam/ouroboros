"""Exhaustive sweep for decoder-SAE text case studies.

The question is the one the panel-c figure poses: does a feature's activation,
read over the tokens of a description the model generated itself, peak exactly
where that description names the annotated domain?

The delivered Level-4 analysis answers it for 81 pre-registered
(feature, concept) rows, of which only 9 are testable on the test split,
because `load_events` keeps only the 81 high-value concepts. That gate is the
binding constraint, not the data: the frozen text rules produce mentions for
61 concepts on test and 56 on validation. This sweep removes the gate and
crosses every concept that is ever mentioned against every feature whose
token curves were extracted, which is the full set computable without a GPU
replay:

    61 concepts x 57 features on test, 56 x 57 on validation.

Two changes to how a hit is scored, both of which make the claim harder:

1. **A null for "the peak lands in the phrase."** The delivered analysis
   reports `peak_phrase_fraction` with nothing to compare it against, but a
   long phrase in a short description catches a uniformly random peak often.
   Here each protein contributes a Bernoulli trial whose success probability
   is that protein's own phrase-token share, and the count is tested against
   the exact Poisson-binomial distribution of those per-protein
   probabilities. A feature has to beat the share of the text its phrase
   occupies, not 0.

2. **One trial per protein, not per occurrence.** A description that says
   "protein kinase" three times contributed three rows to the delivered
   per-occurrence statistics while sharing one background, which inflated
   the Wilcoxon n. Here the unit is the protein: the phrase region is the
   union of that concept's spans in that protein, and the peak either falls
   in that union or it does not.

Search and confirmation are kept apart. Validation is searched freely; the
test split is then read for the candidates validation nominated, and the
two are reported side by side. Nothing here re-reads a locked artifact or
writes into one.
"""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

import math
from collections import Counter

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import rankdata, wilcoxon

ROOT = Path(__file__).resolve().parent
TA = ROOT / "text_alignment_v1"
OUT = ROOT / "results/decoder_case_sweep"

PRE_WINDOW = POST_WINDOW = 10        # same windows as the delivered Level 4

SPLITS = {
    "validation": {
        "events": TA / "validation_eval80_v1_1/positive_text_matches.jsonl.gz",
        "curves": TA / "token_curves_validation_v1",
        "truth": ROOT / "cache/validation_protein_concepts_v2",
        "decoded": TA / "decoded/validation_generated_text.jsonl.gz",
        "maxima": TA / "level4_validation_eval80_v1/protein_feature_maxima.npz",
    },
    "test": {
        "events": TA / "test_text_evaluation_v1/positive_text_matches.jsonl.gz",
        "curves": TA / "token_curves_test_v1",
        "truth": ROOT / "cache/test_protein_concepts_locked449_v1",
        "decoded": TA / "decoded_test_v1/test_generated_text.jsonl.gz",
        "maxima": TA / "level4_test_locked_v1/protein_feature_maxima.npz",
    },
}

# Words that frame a domain name rather than naming it. A feature that peaks
# on one of these is tracking the sentence pattern, not the concept, and will
# land "inside the phrase" for every concept whose phrase carries the same
# frame -- the artifact this sweep has to be able to see.
FRAME_PIECES = {
    "domain", "family", "super", "superfamily", "type", "like", "terminal",
    "subfamily", "class", "group", "protein", "region", "motif", "repeat",
    "containing", "contains", "contain", "belongs", "to", "the", "of", "and",
    "a", "an", "is", "are", "this", "its", "in", "at", "by", "with", "it",
}


def piece_is_frame(piece: str) -> bool:
    return piece.lstrip("\u2581").strip().lower() in FRAME_PIECES


# ---------------------------------------------------------------- loading
def load_truth(cache: Path):
    proteins = pd.read_csv(cache / "proteins.tsv", sep="\t")
    accessions = proteins["accession"].astype(str).to_numpy()
    concepts = (cache / "concept_names.txt").read_text(encoding="utf-8").splitlines()
    matrix = sparse.load_npz(cache / "protein_concepts.npz").tocsr()
    if matrix.shape != (len(accessions), len(concepts)):
        raise RuntimeError(f"truth shape {matrix.shape} does not match the index")
    return {a: i for i, a in enumerate(accessions)}, {c: i for i, c in enumerate(concepts)}, matrix


def load_curves(directory: Path):
    """accession -> (chunk index, first token, last token); plus the chunk arrays."""
    manifest = json.loads((directory / "manifest.json").read_text())
    if manifest.get("status") != "complete":
        raise RuntimeError(f"{directory} is not complete")
    chunks, index = [], {}
    for entry in manifest["files"]:
        npz = np.load(directory / entry["npz"])
        offsets = npz["token_offsets"].astype(np.int64)
        activations = npz["normalized_activations"].astype(np.float32)
        chunk_id = len(chunks)
        for row, accession in enumerate(npz["accessions"]):
            index[str(accession)] = (chunk_id, int(offsets[row]), int(offsets[row + 1]))
        chunks.append(activations)
        features = npz["feature_ids"].astype(np.int64)
    return index, chunks, features, manifest


def load_token_pieces(path: Path, wanted: set) -> dict:
    """token_pieces for just the proteins the sweep touches."""
    pieces = {}
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            record = json.loads(line)
            if record["accession"] in wanted:
                pieces[record["accession"]] = record["token_pieces"]
    return pieces


def concept_auc(maxima: np.ndarray, labels: np.ndarray) -> tuple[float, float]:
    """Rank AUC of one feature's per-protein maximum against one concept's
    labels, over every protein in the split, plus the Mann-Whitney P.

    This is the axis the peak-position test cannot see: whether the feature
    is on for this concept's proteins and off for everyone else's. A feature
    can peak on the right word in every protein that mentions the concept and
    still be worthless if it also fires on the whole rest of the split.
    """
    positive, negative = int(labels.sum()), int((~labels).sum())
    if positive == 0 or negative == 0:
        return float("nan"), float("nan")
    ranks = rankdata(maxima)
    u = ranks[labels].sum() - positive * (positive + 1) / 2
    auc = u / (positive * negative)
    mean = positive * negative / 2
    sd = math.sqrt(positive * negative * (positive + negative + 1) / 12)
    if sd == 0:
        return float(auc), float("nan")
    z = (u - mean) / sd
    return float(auc), float(math.erfc(z / math.sqrt(2)) / 2)


def load_events(path: Path):
    records = []
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            record = json.loads(line)
            spans = [(int(m["start"]), int(m["end"])) for m in record["matches"]]
            if spans:
                records.append({"accession": record["accession"],
                                "concept": record["concept"],
                                "spans": spans,
                                "phrases": sorted({m["phrase"] for m in record["matches"]}),
                                "generated_text": record["generated_text"]})
    return records


# ---------------------------------------------------------------- statistics
def poisson_binomial_sf(probabilities: np.ndarray, k: int) -> float:
    """P(X >= k) for independent Bernoulli trials with different probabilities.

    Exact, by convolution. n here is at most a few hundred, so the O(n^2) DP
    is far cheaper than a permutation and has no Monte-Carlo error.
    """
    probabilities = np.asarray(probabilities, dtype=float)
    distribution = np.zeros(len(probabilities) + 1)
    distribution[0] = 1.0
    for p in probabilities:
        distribution[1:] = distribution[1:] * (1 - p) + distribution[:-1] * p
        distribution[0] *= (1 - p)
    return float(distribution[k:].sum())


def bh(pvalues: np.ndarray) -> np.ndarray:
    p = np.asarray(pvalues, dtype=float)
    out = np.full(p.shape, np.nan)
    finite = np.isfinite(p)
    if not finite.any():
        return out
    values = p[finite]
    order = np.argsort(values)
    ranked = values[order]
    n = len(ranked)
    q = ranked * n / np.arange(1, n + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    adjusted = np.empty(n)
    adjusted[order] = np.clip(q, 0, 1)
    out[finite] = adjusted
    return out


# ---------------------------------------------------------------- the sweep
def sweep_split(name: str, paths: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    accession_row, concept_column, truth = load_truth(paths["truth"])
    index, chunks, features, manifest = load_curves(paths["curves"])
    events = load_events(paths["events"])
    pieces = load_token_pieces(paths["decoded"], {e["accession"] for e in events})
    maxima_npz = np.load(paths["maxima"])
    maxima = maxima_npz["normalized_maxima"]
    maxima_rows = {str(a): i for i, a in enumerate(maxima_npz["accessions"])}
    if not np.array_equal(maxima_npz["feature_ids"].astype(np.int64), features):
        raise RuntimeError("feature order differs between curves and maxima")
    print(f"  {name}: {len(events)} mention events, {len({e['concept'] for e in events})} "
          f"concepts, {manifest['proteins']} proteins, {len(features)} features")

    rows = []
    for event in events:
        accession, concept = event["accession"], event["concept"]
        if accession not in index or concept not in concept_column:
            continue
        if accession not in accession_row:
            continue
        column = concept_column[concept]
        official = bool(truth[accession_row[accession], column])
        if not official:
            continue                      # a mention of a concept the protein lacks

        chunk, lo, hi = index[accession]
        curve = chunks[chunk][lo:hi]      # (tokens, features)
        length = curve.shape[0]
        if length == 0:
            continue

        phrase_mask = np.zeros(length, dtype=bool)
        near_mask = np.zeros(length, dtype=bool)
        for start, end in event["spans"]:
            start, end = max(0, start), min(length, end)
            if end <= start:
                continue
            phrase_mask[start:end] = True
            near_mask[max(0, start - PRE_WINDOW):min(length, end + POST_WINDOW)] = True
        if not phrase_mask.any():
            continue
        background_mask = ~near_mask

        peak = curve.argmax(axis=0)                       # (features,)
        protein_pieces = pieces.get(accession)
        peak_pieces = ([protein_pieces[int(i)] if int(i) < len(protein_pieces) else ""
                        for i in peak] if protein_pieces else [""] * len(features))
        rows.append({
            "peak_piece": peak_pieces,
            "accession": accession, "concept": concept, "tokens": length,
            "phrase_tokens": int(phrase_mask.sum()),
            "near_tokens": int(near_mask.sum()),
            "spans": len(event["spans"]),
            "phrase_share": float(phrase_mask.sum() / length),
            "near_share": float(near_mask.sum() / length),
            "peak": peak,
            "hit_phrase": phrase_mask[peak],              # (features,) bool
            "hit_near": near_mask[peak],
            "phrase_mean": curve[phrase_mask].mean(axis=0),
            "background_mean": (curve[background_mask].mean(axis=0)
                                if background_mask.any()
                                else np.full(len(features), np.nan)),
            "phrase_max": curve[phrase_mask].max(axis=0),
            "global_max": curve.max(axis=0),
        })

    if not rows:
        return pd.DataFrame(), pd.DataFrame()

    # ---- per (feature, concept) aggregation ------------------------------
    summaries, details = [], []
    concepts = sorted({r["concept"] for r in rows})
    # labels aligned to the maxima matrix's own protein order
    maxima_accessions = [str(a) for a in maxima_npz["accessions"]]
    maxima_truth_rows = np.array([accession_row[a] for a in maxima_accessions])
    split_labels = {}
    for concept in concepts:
        column = np.asarray(truth[:, concept_column[concept]].todense()).ravel()
        split_labels[concept] = column[maxima_truth_rows].astype(bool)

    # For each feature, how every one of the 449 concepts ranks by AUC. A case
    # is far stronger when the concept it is being shown for is the concept the
    # feature separates best, rather than one of many it happens to clear 0.9 on.
    print("    ranking all concepts per feature ...", flush=True)
    all_labels = {}
    for name, col in concept_column.items():
        column = np.asarray(truth[:, col].todense()).ravel()[maxima_truth_rows].astype(bool)
        if column.sum() >= 5:
            all_labels[name] = column
    auc_rank, top_concept = {}, {}
    for fi in range(len(features)):
        ranks = rankdata(maxima[:, fi])
        scores = []
        for name, labels in all_labels.items():
            positive = int(labels.sum())
            negative = len(labels) - positive
            u = ranks[labels].sum() - positive * (positive + 1) / 2
            scores.append((u / (positive * negative), name))
        scores.sort(reverse=True)
        top_concept[fi] = scores[0][1]
        for position, (_, name) in enumerate(scores, start=1):
            auc_rank[(fi, name)] = position
    for concept in concepts:
        group = [r for r in rows if r["concept"] == concept]
        n = len(group)
        phrase_share = np.array([r["phrase_share"] for r in group])
        near_share = np.array([r["near_share"] for r in group])
        for fi, feature in enumerate(features):
            auc, auc_p = concept_auc(maxima[:, fi], split_labels[concept])
            hit_phrase = np.array([r["hit_phrase"][fi] for r in group])
            hit_near = np.array([r["hit_near"][fi] for r in group])
            phrase_mean = np.array([r["phrase_mean"][fi] for r in group])
            background_mean = np.array([r["background_mean"][fi] for r in group])
            phrase_max = np.array([r["phrase_max"][fi] for r in group])
            global_max = np.array([r["global_max"][fi] for r in group])

            peak_pieces = [r["peak_piece"][fi] for r in group]
            in_phrase_pieces = [p for p, h in zip(peak_pieces, hit_phrase) if h]
            modal_piece, modal_count = (Counter(in_phrase_pieces).most_common(1)[0]
                                        if in_phrase_pieces else ("", 0))

            paired = np.isfinite(phrase_mean) & np.isfinite(background_mean)
            if paired.sum() >= 3 and np.any(phrase_mean[paired] != background_mean[paired]):
                contrast_p = float(wilcoxon(phrase_mean[paired], background_mean[paired],
                                            alternative="greater").pvalue)
            else:
                contrast_p = np.nan

            summaries.append({
                "split": name, "concept": concept, "feature": int(feature),
                "proteins": n,
                "peak_in_phrase": int(hit_phrase.sum()),
                "peak_in_phrase_rate": float(hit_phrase.mean()),
                "peak_in_phrase_expected": float(phrase_share.sum()),
                "peak_in_phrase_p": poisson_binomial_sf(phrase_share, int(hit_phrase.sum())),
                "peak_near_phrase": int(hit_near.sum()),
                "peak_near_phrase_rate": float(hit_near.mean()),
                "peak_near_phrase_expected": float(near_share.sum()),
                "peak_near_phrase_p": poisson_binomial_sf(near_share, int(hit_near.sum())),
                "phrase_mean_mean": float(np.nanmean(phrase_mean)),
                "background_mean_mean": float(np.nanmean(background_mean)),
                "phrase_minus_background_median": float(np.nanmedian(phrase_mean - background_mean)),
                "phrase_vs_background_p": contrast_p,
                "phrase_max_median": float(np.nanmedian(phrase_max)),
                "phrase_is_global_max_rate": float(np.mean(phrase_max >= global_max - 1e-6)),
                "median_phrase_share": float(np.median(phrase_share)),
                "median_tokens": float(np.median([r["tokens"] for r in group])),
                "modal_peak_piece": modal_piece,
                "modal_peak_piece_share": (float(modal_count / len(in_phrase_pieces))
                                           if in_phrase_pieces else np.nan),
                "modal_peak_piece_is_frame": (bool(piece_is_frame(modal_piece))
                                              if modal_piece else None),
                "concept_auc": auc, "concept_auc_p": auc_p,
                "concept_auc_rank": auc_rank.get((fi, concept)),
                "concepts_ranked": len(all_labels),
                "feature_top_concept": top_concept[fi],
            })
            for r, hp, hn, pm, bm, px in zip(group, hit_phrase, hit_near,
                                             phrase_mean, background_mean, phrase_max):
                details.append({
                    "split": name, "concept": concept, "feature": int(feature),
                    "accession": r["accession"], "tokens": r["tokens"],
                    "phrase_tokens": r["phrase_tokens"], "spans": r["spans"],
                    "phrase_share": r["phrase_share"],
                    "peak_token_index": int(r["peak"][fi]),
                    "peak_token_piece": r["peak_piece"][fi],
                    "peak_in_phrase": bool(hp), "peak_near_phrase": bool(hn),
                    "phrase_mean": float(pm), "background_mean": float(bm),
                    "phrase_max": float(px),
                    "global_max": float(r["global_max"][fi]),
                })

    summary = pd.DataFrame(summaries)
    for column in ("peak_in_phrase_p", "peak_near_phrase_p", "phrase_vs_background_p"):
        summary[column[:-2] + "_q"] = bh(summary[column].to_numpy())   # trailing _p only
    return summary, pd.DataFrame(details)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--min-proteins", type=int, default=5,
                        help="minimum truth-positive mentioning proteins to report")
    args = parser.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    print("exhaustive decoder case sweep:")
    summaries, details = {}, {}
    for name, paths in SPLITS.items():
        summary, detail = sweep_split(name, paths)
        summaries[name] = summary
        details[name] = detail
        print(f"    -> {len(summary)} (feature, concept) rows, "
              f"{len(detail)} (feature, concept, protein) rows")

    allsummary = pd.concat(summaries.values(), ignore_index=True)
    allsummary.to_csv(OUT / "sweep_by_split.tsv", sep="\t", index=False)
    pd.concat(details.values(), ignore_index=True).to_csv(
        OUT / "sweep_occurrences.tsv.gz", sep="\t", index=False, compression="gzip")

    # ---- discovery on validation, confirmation on test --------------------
    val = summaries["validation"]
    test = summaries["test"]
    joined = val.merge(test, on=["concept", "feature"], suffixes=("_val", "_test"),
                       how="inner")
    joined = joined[(joined.proteins_val >= args.min_proteins)
                    & (joined.proteins_test >= args.min_proteins)].copy()
    # Four independent things have to be true before a pair is worth showing.
    joined["beats_null"] = ((joined.peak_in_phrase_q_val < 0.05)
                            & (joined.peak_in_phrase_q_test < 0.05)
                            & (joined.peak_in_phrase_rate_val
                               > joined.median_phrase_share_val)
                            & (joined.peak_in_phrase_rate_test
                               > joined.median_phrase_share_test))
    # visible to the eye, not just significant
    joined["majority_peak"] = ((joined.peak_in_phrase_rate_val >= 0.5)
                               & (joined.peak_in_phrase_rate_test >= 0.5))
    # Whether the peak sits on a word that names the concept or on the frame
    # the sentence is built from. Reported, not gated: "superfamily" is how
    # UniProt phrases a kinase, so a frame-ish token can still belong to a
    # concept-specific feature -- which is what the selectivity axis settles.
    frame_val = joined.modal_peak_piece_is_frame_val.fillna(True).astype(bool)
    frame_test = joined.modal_peak_piece_is_frame_test.fillna(True).astype(bool)
    joined["content_token"] = ~(frame_val | frame_test)
    # The load-bearing criterion. A feature that peaks on the right word in
    # every protein that mentions the concept is still worthless if it fires
    # just as hard on the rest of the split; only the AUC can see that.
    joined["selective"] = ((joined.concept_auc_val >= 0.90)
                           & (joined.concept_auc_test >= 0.90))
    # the strongest statement a case can make: of all 449 concepts, this is the
    # one the feature separates best, on both splits independently
    joined["best_concept_for_feature"] = ((joined.concept_auc_rank_val == 1)
                                          & (joined.concept_auc_rank_test == 1))
    joined["replicates"] = joined.beats_null
    joined["case_grade"] = np.where(
        joined.beats_null & joined.majority_peak & joined.selective
        & joined.best_concept_for_feature, "A",
        np.where(joined.beats_null & joined.majority_peak & joined.selective, "B",
                 np.where(joined.beats_null & joined.majority_peak, "C",
                          np.where(joined.beats_null, "D", "-"))))
    joined["rank_score"] = (joined.peak_in_phrase_rate_val
                            + joined.peak_in_phrase_rate_test) / 2
    joined = joined.sort_values(
        ["case_grade", "rank_score"], ascending=[True, False])
    joined.to_csv(OUT / "sweep_both_splits.tsv", sep="\t", index=False)

    summary = {
        "features_swept": int(allsummary.feature.nunique()),
        "concepts_validation": int(val.concept.nunique()),
        "concepts_test": int(test.concept.nunique()),
        "feature_concept_rows_validation": int(len(val)),
        "feature_concept_rows_test": int(len(test)),
        "testable_both_splits": int(len(joined)),
        "min_proteins": args.min_proteins,
        "replicating_pairs": int(joined.replicates.sum()),
        "grade_A": int((joined.case_grade == "A").sum()),
        "grade_B": int((joined.case_grade == "B").sum()),
        "grade_C": int((joined.case_grade == "C").sum()),
        "grade_D": int((joined.case_grade == "D").sum()),
        "grade_criteria": {
            "beats_null": "peak-in-phrase BH q < 0.05 on both splits and above "
                          "the median phrase-token share",
            "majority_peak": "peak lands in the phrase for >= 50% of proteins "
                             "on both splits",
            "selective": "per-protein feature maximum separates the concept "
                         "with AUC >= 0.90 on both splits",
            "best_concept_for_feature": "of all 449 concepts, this is the one "
                                        "the feature separates best, on both splits",
            "A": "all four: beats_null, majority_peak, selective, and the "
                 "feature's own best concept",
            "B": "beats_null, majority_peak, selective, but the feature is "
                 "better at some other concept",
            "C": "beats_null and majority_peak, but not selective",
            "D": "beats_null only",
            "content_token": "reported alongside, not graded on: whether the "
                             "modal in-phrase peak token names the concept or "
                             "frames it"},
        "null": "per-protein Bernoulli with p = that protein's phrase-token share; "
                "exact Poisson-binomial tail",
        "unit": "protein (phrase region = union of that concept's spans in that protein)",
    }
    (OUT / "sweep_summary.json").write_text(json.dumps(summary, indent=2))
    print()
    print(json.dumps(summary, indent=2))
    print()
    columns = ["case_grade", "concept", "feature", "modal_peak_piece_test",
               "content_token", "proteins_val", "peak_in_phrase_rate_val",
               "peak_in_phrase_q_val", "proteins_test", "peak_in_phrase_rate_test",
               "peak_in_phrase_q_test", "concept_auc_val", "concept_auc_test",
               "concept_auc_rank_val", "concept_auc_rank_test",
               "feature_top_concept_test"]
    shown = joined[joined.case_grade != "-"]
    with pd.option_context("display.width", 260):
        print(shown.head(30)[columns].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
