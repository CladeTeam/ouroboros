"""Independent audit plus random-active-subset sensitivity analysis.

This program never selects on test. It independently reconstructs the validation
argmax/threshold search, recomputes the primary locked-test contingency tables,
and applies both frozen arms to the same random-active test subset as a labelled
sensitivity analysis.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse, stats

ROOT = Path(__file__).resolve().parent
RANDOM_RUN = ROOT / "runs" / "random_self_nonpad_layer24_full_v1"
RANDOM_VALID = RANDOM_RUN / "validation_full_random_self_v1"
RANDOM_TEST = RANDOM_RUN / "test_locked_random_self_v1"
REAL_VALID = ROOT / "runs" / "layer24_full_real_v1" / "validation_full_real_v1"
REAL_TEST = ROOT / "runs" / "layer24_full_real_v1" / "test_locked_real_v1"
VALID_TARGETS = ROOT / "cache" / "validation_protein_concepts_v2"
TEST_TARGETS = ROOT / "cache" / "test_protein_concepts_locked449_v1"
OUTPUT = RANDOM_RUN / "random_vs_real_report_v2"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def bools(series: pd.Series) -> np.ndarray:
    if series.dtype == bool:
        return series.to_numpy(bool)
    return series.astype(str).str.lower().eq("true").to_numpy(bool)


def load_sparse_effective(output: Path, manifest_name: str, row_index: dict[str, int], width: int):
    manifest = read_json(output / manifest_name)
    rows, blocks = [], []
    for item in manifest["files"]:
        path = output / item["npz"]
        assert sha256(path) == item["npz_sha256"]
        with np.load(path, allow_pickle=False) as data:
            accessions = data["accessions"].astype(str).tolist()
            values = data["maxima"].astype(np.float32)
        assert values.shape == (len(accessions), width)
        rows.extend(row_index[a] for a in accessions)
        blocks.append(values)
    rows = np.asarray(rows, np.int64)
    values = np.concatenate(blocks, axis=0)
    assert len(np.unique(rows)) == len(rows)
    return manifest, rows, values


def load_dense(output: Path, manifest_name: str, row_index: dict[str, int]):
    manifest = read_json(output / manifest_name)
    feature_ids = np.asarray(manifest["feature_ids"], np.int32)
    dense = np.zeros((len(row_index), len(feature_ids)), np.float32)
    seen = np.zeros(len(row_index), bool)
    for item in manifest["files"]:
        path = output / item["npz"]
        assert sha256(path) == item["npz_sha256"]
        with np.load(path, allow_pickle=False) as data:
            accessions = data["accessions"].astype(str).tolist()
            values = data["maxima"].astype(np.float32)
        rows = np.asarray([row_index[a] for a in accessions], np.int64)
        assert values.shape == (len(rows), len(feature_ids)) and not seen[rows].any()
        dense[rows] = values
        seen[rows] = True
    return manifest, feature_ids, dense, seen


def evaluate(locks: pd.DataFrame, denominator: np.ndarray, feature_ids: np.ndarray,
             maxima: np.ndarray, truth_all, concept_index: dict[str, int], mask: np.ndarray):
    feature_column = {int(f): i for i, f in enumerate(feature_ids)}
    rows = []
    for item in locks.itertuples(index=False):
        feature = int(item.feature)
        concept = str(item.concept)
        prediction = maxima[mask, feature_column[feature]] / denominator[feature] > float(item.threshold)
        truth = truth_all[mask, concept_index[concept]].toarray().ravel().astype(bool)
        tp = int((prediction & truth).sum()); fp = int((prediction & ~truth).sum())
        fn = int((~prediction & truth).sum()); tn = int((~prediction & ~truth).sum())
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        rows.append({"concept": concept, "aa_level": bool(item.aa_level), "positive": int(truth.sum()),
                     "predicted_positive": int(prediction.sum()), "tp": tp, "fp": fp, "fn": fn, "tn": tn,
                     "precision": precision, "recall": recall, "f1": f1})
    return pd.DataFrame(rows)


def audit_validation_lock():
    proteins = pd.read_csv(VALID_TARGETS / "proteins.tsv", sep="\t")
    concepts = pd.read_csv(VALID_TARGETS / "concept_metadata.tsv", sep="\t")
    truth = sparse.load_npz(VALID_TARGETS / "protein_concepts.npz").tocsr()
    row_index = {str(a): i for i, a in enumerate(proteins["accession"])}
    manifest, rows, maxima = load_sparse_effective(RANDOM_VALID, "manifest.json", row_index, 10_240)
    assert len(rows) == manifest["effective_proteins"] == 1_474
    denominator = np.maximum(maxima.max(axis=0), np.float32(1e-12))
    normalized = maxima / denominator
    positive = np.asarray(truth.sum(axis=0)).ravel().astype(np.int64)
    truth_effective = truth[rows]
    best_f1 = np.full(449, -1.0, np.float32)
    best_feature = np.full(449, -1, np.int32)
    best_threshold = np.full(449, np.nan, np.float32)
    best_precision = np.zeros(449, np.float32)
    best_recall = np.zeros(449, np.float32)
    for threshold in np.asarray([0, 0.15, 0.5, 0.6, 0.8], np.float32):
        predicted = normalized > threshold
        predicted_positive = predicted.sum(axis=0, dtype=np.int64)
        tp = np.asarray(truth_effective.T @ predicted.astype(np.int32), dtype=np.int64)
        f1 = np.divide(2 * tp, positive[:, None] + predicted_positive[None, :],
                       out=np.zeros((449, 10_240), np.float32),
                       where=(positive[:, None] + predicted_positive[None, :]) > 0)
        chosen = f1.argmax(axis=1); score = f1[np.arange(449), chosen]
        improve = score > best_f1
        best_f1[improve] = score[improve]; best_feature[improve] = chosen[improve]
        best_threshold[improve] = threshold
        tp_chosen = tp[np.arange(449), chosen]; pp = predicted_positive[chosen]
        precision = np.divide(tp_chosen, pp, out=np.zeros(449, np.float32), where=pp > 0)
        recall = np.divide(tp_chosen, positive, out=np.zeros(449, np.float32), where=positive > 0)
        best_precision[improve] = precision[improve]; best_recall[improve] = recall[improve]
    locked = pd.read_csv(RANDOM_VALID / "locked_335_feature_concept_threshold.tsv", sep="\t")
    concept_row = {str(c): i for i, c in enumerate(concepts["concept"])}
    ids = np.asarray([concept_row[c] for c in locked["concept"]], np.int64)
    assert np.array_equal(best_feature[ids], locked["feature"].to_numpy(np.int32))
    assert np.allclose(best_threshold[ids], locked["threshold"], atol=1e-7, rtol=0)
    assert np.allclose(best_f1[ids], locked["f1"], atol=1e-7, rtol=0)
    assert np.allclose(best_precision[ids], locked["precision"], atol=1e-7, rtol=0)
    assert np.allclose(best_recall[ids], locked["recall"], atol=1e-7, rtol=0)
    with np.load(RANDOM_VALID / "locked_validation_feature_maxima.npz", allow_pickle=False) as data:
        assert np.array_equal(data["denominator"].astype(np.float32), denominator)
    return {"validation_lock_recomputed": True, "locked_concepts": len(locked),
            "max_f1_error": float(np.max(np.abs(best_f1[ids] - locked["f1"].to_numpy())))}


def paired_summary(frame: pd.DataFrame, prefix: str):
    mask = frame["positive"] > 0
    diff = frame.loc[mask, "real_f1"].to_numpy() - frame.loc[mask, "random_f1"].to_numpy()
    rng = np.random.default_rng(1701)
    bootstrap = rng.choice(diff, size=(10_000, len(diff)), replace=True).mean(axis=1)
    wilcoxon = stats.wilcoxon(diff, alternative="greater", zero_method="pratt", method="approx")
    return {
        "group": prefix, "n_concepts_with_positive_support": int(mask.sum()),
        "real_mean_f1": float(frame.loc[mask, "real_f1"].mean()),
        "random_mean_f1": float(frame.loc[mask, "random_f1"].mean()),
        "mean_difference": float(diff.mean()),
        "bootstrap_95ci": [float(x) for x in np.quantile(bootstrap, [0.025, 0.975])],
        "real_higher": int((diff > 0).sum()), "ties": int((diff == 0).sum()),
        "random_higher": int((diff < 0).sum()), "wilcoxon_greater_p": float(wilcoxon.pvalue),
    }


def main():
    import matplotlib.pyplot as plt

    validation_audit = audit_validation_lock()
    proteins = pd.read_csv(TEST_TARGETS / "proteins.tsv", sep="\t")
    concepts = pd.read_csv(TEST_TARGETS / "concept_metadata.tsv", sep="\t")
    truth = sparse.load_npz(TEST_TARGETS / "protein_concepts.npz").tocsr()
    row_index = {str(a): i for i, a in enumerate(proteins["accession"])}
    concept_index = {str(c): i for i, c in enumerate(concepts["concept"])}
    random_manifest, random_ids, random_maxima, random_active = load_dense(
        RANDOM_TEST, "feature_manifest.json", row_index)
    real_manifest, real_ids, real_maxima, real_seen = load_dense(
        REAL_TEST, "feature_manifest.json", row_index)
    assert random_active.sum() == 1_395 and real_seen.all()

    random_lock_manifest = read_json(RANDOM_VALID / "lock_manifest.json")
    real_lock_manifest = read_json(REAL_VALID / "lock_manifest.json")
    random_locks = pd.read_csv(RANDOM_VALID / random_lock_manifest["locked_concepts_file"], sep="\t")
    real_locks = pd.read_csv(REAL_VALID / real_lock_manifest["locked_concepts_file"], sep="\t")
    with np.load(RANDOM_VALID / random_lock_manifest["normalization_file"], allow_pickle=False) as data:
        random_den = data["denominator"].astype(np.float32)
    with np.load(REAL_VALID / real_lock_manifest["normalization_file"], allow_pickle=False) as data:
        real_den = data["denominator"].astype(np.float32)

    all_mask = np.ones(len(proteins), bool)
    primary_random = evaluate(random_locks, random_den, random_ids, random_maxima, truth, concept_index, all_mask)
    primary_reported = pd.read_csv(RANDOM_TEST / "locked_test_results_335.tsv", sep="\t")
    joined = primary_random.merge(primary_reported, on="concept", validate="one_to_one")
    metric_error = float(max(np.max(np.abs(joined["precision"] - joined["test_precision"])),
                             np.max(np.abs(joined["recall"] - joined["test_recall"])),
                             np.max(np.abs(joined["f1"] - joined["test_f1"]))))
    count_match = bool((joined["tp_x"] == joined["tp_y"]).all()
                       and (joined["fp_x"] == joined["fp_y"]).all()
                       and (joined["fn_x"] == joined["fn_y"]).all()
                       and (joined["tn_x"] == joined["tn_y"]).all())
    assert metric_error < 1e-12 and count_match

    conditional_random = evaluate(random_locks, random_den, random_ids, random_maxima,
                                  truth, concept_index, random_active)
    conditional_real = evaluate(real_locks, real_den, real_ids, real_maxima,
                                truth, concept_index, random_active)
    conditional = conditional_random.rename(columns={
        "f1": "random_f1", "precision": "random_precision", "recall": "random_recall",
        "predicted_positive": "random_predicted_positive", "tp": "random_tp", "fp": "random_fp",
        "fn": "random_fn", "tn": "random_tn",
    }).merge(conditional_real[["concept", "f1", "precision", "recall", "predicted_positive",
                               "tp", "fp", "fn", "tn"]].rename(columns={
        "f1": "real_f1", "precision": "real_precision", "recall": "real_recall",
        "predicted_positive": "real_predicted_positive", "tp": "real_tp", "fp": "real_fp",
        "fn": "real_fn", "tn": "real_tn",
    }), on="concept", validate="one_to_one")
    conditional["non_aa"] = ~bools(conditional["aa_level"])
    OUTPUT.mkdir(parents=True, exist_ok=True)
    conditional.to_csv(OUTPUT / "random_active_subset_locked_metrics.tsv", sep="\t", index=False)

    primary = primary_reported[["concept", "aa_level", "test_f1"]].rename(columns={"test_f1": "random_f1"}).merge(
        pd.read_csv(REAL_TEST / "locked_test_results_335.tsv", sep="\t")[["concept", "test_f1"]].rename(
            columns={"test_f1": "real_f1"}), on="concept", validate="one_to_one")
    primary["positive"] = primary_random["positive"]
    primary["non_aa"] = ~bools(primary["aa_level"])
    summaries = {
        "primary_all": paired_summary(primary, "primary_all_eligible"),
        "primary_non_aa": paired_summary(primary[primary["non_aa"]], "primary_non_aa"),
        "random_active_all": paired_summary(conditional, "random_active_all"),
        "random_active_non_aa": paired_summary(conditional[conditional["non_aa"]], "random_active_non_aa"),
    }
    (OUTPUT / "sensitivity_summary.json").write_text(json.dumps(summaries, indent=2), encoding="utf-8")

    fig, axes = plt.subplots(2, 2, figsize=(10.5, 8.2))
    axes[0, 0].scatter(primary["random_f1"], primary["real_f1"], s=13, alpha=.65, color="#4C78A8")
    axes[0, 0].plot([0, 1], [0, 1], "--", color="0.45", lw=1)
    axes[0, 0].set(xlabel="Random-self F1", ylabel="Real F1", title="All 20,897 test proteins")
    supported = conditional["positive"] > 0
    axes[0, 1].scatter(conditional.loc[supported, "random_f1"], conditional.loc[supported, "real_f1"],
                       s=14, alpha=.65, color="#7A5195")
    axes[0, 1].plot([0, 1], [0, 1], "--", color="0.45", lw=1)
    axes[0, 1].set(xlabel="Random-self F1", ylabel="Real F1", title=f"Same random-active proteins (n=1,395)\nconcepts with support={supported.sum()}")
    axes[1, 0].hist(primary["real_f1"], bins=np.linspace(0, 1, 31), alpha=.6, label="real", color="#1F77B4")
    axes[1, 0].hist(primary["random_f1"], bins=np.linspace(0, 1, 31), alpha=.65, label="random-self", color="#D62728")
    axes[1, 0].set(xlabel="Locked test F1", ylabel="Concept count", title="Primary F1 distributions")
    axes[1, 0].legend(frameon=False)
    coverage = [1, 1474 / 21045, 1, 1395 / 20897]
    axes[1, 1].bar([0, 1, 3, 4], coverage, color=["#1F77B4", "#D62728", "#1F77B4", "#D62728"])
    axes[1, 1].set_xticks([.5, 3.5], ["Validation", "Test"])
    axes[1, 1].set(ylabel="Proteins with evaluated token states / eligible proteins", ylim=(0, 1.08), title="Decoder output coverage")
    axes[1, 1].text(1, coverage[1] + .03, f"{coverage[1]:.1%}", ha="center")
    axes[1, 1].text(4, coverage[3] + .03, f"{coverage[3]:.1%}", ha="center")
    for label, ax in zip("abcd", axes.ravel()):
        ax.text(-.14, 1.05, label, transform=ax.transAxes, fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUTPUT / "primary_and_sensitivity.png", dpi=240, bbox_inches="tight")
    plt.close(fig)

    pa = summaries["primary_all"]; pn = summaries["primary_non_aa"]
    ca = summaries["random_active_all"]; cn = summaries["random_active_non_aa"]
    html = f"""<!doctype html><html><head><meta charset='utf-8'><title>Random decoder SAE audit</title>
<style>body{{font-family:Arial,sans-serif;max-width:1100px;margin:32px auto;line-height:1.55;color:#17202a}}code{{background:#eef2f5;padding:2px 5px}}.box{{padding:14px;background:#f4f7fa;border-left:4px solid #7a5195}}table{{border-collapse:collapse;width:100%}}td,th{{border-bottom:1px solid #ccd6e0;padding:7px;text-align:right}}th:first-child,td:first-child{{text-align:left}}</style></head><body>
<h1>Random-self decoder SAE: independent audit and sensitivity analysis</h1>
<div class='box'><b>Audit passed.</b> The 335 validation feature–concept–threshold locks were independently reconstructed exactly (maximum F1 error {validation_audit['max_f1_error']:.2g}). Test TP/FP/FN/TN and F1 were independently reproduced (maximum error {metric_error:.2g}). No test feature or threshold search was performed.</div>
<h2>Primary comparison</h2><p>The independent unit is one locked official concept. Across 335 concepts, real mean F1={pa['real_mean_f1']:.4f}, random-self={pa['random_mean_f1']:.4f}, paired difference={pa['mean_difference']:.4f} (concept bootstrap 95% CI {pa['bootstrap_95ci'][0]:.4f}–{pa['bootstrap_95ci'][1]:.4f}). For the 224 non-AA concepts, the corresponding values are {pn['real_mean_f1']:.4f}, {pn['random_mean_f1']:.4f}, and {pn['mean_difference']:.4f} (95% CI {pn['bootstrap_95ci'][0]:.4f}–{pn['bootstrap_95ci'][1]:.4f}).</p>
<h2>Coverage sensitivity</h2><p>The random decoder emitted at least one non-PAD token for 1,474/21,045 validation proteins (7.00%) and 1,395/20,897 test proteins (6.68%). On the same 1,395 random-active test proteins, {ca['n_concepts_with_positive_support']} concepts had positive support: real mean F1={ca['real_mean_f1']:.4f}, random-self={ca['random_mean_f1']:.4f}, difference={ca['mean_difference']:.4f} (95% CI {ca['bootstrap_95ci'][0]:.4f}–{ca['bootstrap_95ci'][1]:.4f}). Among supported non-AA concepts (n={cn['n_concepts_with_positive_support']}), real={cn['real_mean_f1']:.4f}, random-self={cn['random_mean_f1']:.4f}.</p>
<p>This subset is selected by random-decoder behavior and is therefore a sensitivity analysis, not the primary estimate. It separates part of the coverage penalty but does not create a matched biological sample by design.</p>
<img src='primary_and_sensitivity.png' style='max-width:100%'>
<h2>Interpretation boundary</h2><ul><li>The result supports stronger biological alignment in the trained decoder representation than in the shuffled-weight control.</li><li>It does not show that every real SAE feature is mechanistically causal.</li><li>Concepts are heterogeneous endpoints, not exchangeable biological replicates; p values summarize the fixed concept inventory and should not replace effect sizes.</li><li>No per-concept significance tests were run, so no multiple-testing correction is required for the reported aggregate paired tests.</li></ul>
</body></html>"""
    (OUTPUT / "report.html").write_text(html, encoding="utf-8")
    audit = {
        "status": "passed", **validation_audit,
        "test_counts_match": count_match, "test_max_metric_error": metric_error,
        "random_test_effective_proteins": int(random_active.sum()),
        "random_test_implicit_zero_proteins": int((~random_active).sum()),
        "summaries": summaries,
        "random_lock_sha256": sha256(RANDOM_VALID / "lock_manifest.json"),
        "random_test_results_sha256": sha256(RANDOM_TEST / "locked_test_results_335.tsv"),
        "real_test_results_sha256": sha256(REAL_TEST / "locked_test_results_335.tsv"),
        "conditional_table_sha256": sha256(OUTPUT / "random_active_subset_locked_metrics.tsv"),
        "figure_sha256": sha256(OUTPUT / "primary_and_sensitivity.png"),
        "report_sha256": sha256(OUTPUT / "report.html"),
        "analysis_unit": "locked official concept",
        "bootstrap": {"draws": 10_000, "seed": 1701},
        "test_feature_selection_performed": False,
    }
    (OUTPUT / "AUDIT.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
