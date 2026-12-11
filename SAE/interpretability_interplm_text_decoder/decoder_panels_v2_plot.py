"""Text-decoder-SAE figure panels, one file per panel, in SVG + PNG + PDF.

Same contract as the projection package: every panel is standalone, writes its
own source-data TSV, states its own test on the face of the plot, and carries no
baked-in panel letter.  All tests are collected in `panels/panel_statistics.tsv`.

Why these differ from text_alignment_v1/report_v1
-------------------------------------------------
* Level-4 panel titles in the delivered package assert the opposite of their own
  data ("Activation separates mentions from omissions" over 4 finite points, one
  of them negative; "Phrase activation exceeds background" over 9 points of which
  5 are significantly negative).  Titles here are descriptive and the direction
  is encoded in the marks.
* The random-decoder arm emitted a non-PAD token for only 6.7% of test proteins,
  so the headline DeltaF1 mixes representation quality with generation collapse.
  That is given its own panel and repeated in the caption of every panel that
  uses the random arm.
* Real/Random colours are the CVD-safe pair used in the projection package.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import (binomtest, pearsonr, rankdata, spearmanr, wilcoxon)

ROOT = Path(__file__).resolve().parent
REAL_TSV = ROOT / "runs/layer24_full_real_v1/test_locked_real_v1/locked_test_results_335.tsv"
RAND_DIR = ROOT / "runs/random_self_nonpad_layer24_full_v1"
RAND_TSV = RAND_DIR / "test_locked_random_self_v1/locked_test_results_335.tsv"
STAT_TSV = RAND_DIR / "random_vs_real_report_v1/statistical_summary.tsv"
SENS_JSON = RAND_DIR / "random_vs_real_report_v2/sensitivity_summary.json"
ACTIVE_TSV = RAND_DIR / "random_vs_real_report_v2/random_active_subset_locked_metrics.tsv"
TA = ROOT / "text_alignment_v1"
L3_TEST = TA / "test_text_evaluation_v1/evaluation_manifest.json"
L3_VAL = TA / "validation_eval80_v1_1/evaluation_manifest.json"
L3_CONCEPT = TA / "report_v1/source_data_level3_concept_f1.tsv"
L4_TEST = TA / "level4_test_locked_v1/feature_text_alignment_summary.tsv"
L4_VAL = TA / "level4_validation_eval80_v1/feature_text_alignment_summary.tsv"
L4_SENS = TA / "level1_to4_detailed_report_v1/protein_collapsed_phrase_sensitivity.tsv"
L2_PEAK = TA / "level2_token_localization_v1/feature_peak_token_summary.tsv"

OUT = ROOT / "results/panels_v2/panels"
SI = OUT / "supplementary"

MM = 1 / 25.4
RNG = np.random.default_rng(20261006)
STATS: list[dict] = []

REAL = "#D55E00"
RANDOM = "#0072B2"
NEUTRAL = "#9AA3AD"
INK = "#333333"
POS = "#1B9E77"     # effect in the asserted direction
NEG = "#B0441F"     # effect in the opposite direction
SHOWCASE = {
    "Domain_Carrier": ("Carrier · f2750", "#1B9E77"),
    "Domain_S1-like": ("S1-like · f1192", "#377EB8"),
    "Domain_RNase H type-1": ("RNase H1 · f6022", "#E64B35"),
    "Domain_Obg": ("Obg · f743", "#7E57C2"),
}

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
    "font.size": 6.5, "axes.labelsize": 7, "axes.titlesize": 7,
    "xtick.labelsize": 6, "ytick.labelsize": 6, "legend.fontsize": 6,
    "legend.frameon": False, "axes.spines.right": False, "axes.spines.top": False,
    "axes.linewidth": 0.7, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "lines.linewidth": 1.0, "svg.fonttype": "none", "pdf.fonttype": 42,
    "figure.facecolor": "white", "axes.facecolor": "white",
    "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
    "mathtext.default": "regular",
})


def fmt_p(p: float) -> str:
    if p is None or not np.isfinite(p):
        return "P n.d."
    if p >= 0.1:
        return f"P = {p:.2f}"
    if p >= 0.001:
        return f"P = {p:.3f}"
    e = int(np.floor(np.log10(p)))
    return f"P = {p / 10 ** e:.1f}$\\times$10$^{{{e}}}$"


def stars(p: float) -> str:
    if p is None or not np.isfinite(p):
        return "n.d."
    for cut, mark in ((1e-4, "****"), (1e-3, "***"), (1e-2, "**"), (0.05, "*")):
        if p < cut:
            return mark
    return "n.s."


def record(panel, test, comparison, n, statistic, p, effect=None, effect_name="") -> None:
    STATS.append({"panel": panel, "test": test, "comparison": comparison, "n": n,
                  "statistic": statistic, "p_value": p, "effect_size": effect,
                  "effect_size_name": effect_name, "stars": stars(p)})


def rank_biserial(delta: np.ndarray) -> float:
    delta = np.asarray(delta, dtype=float)
    delta = delta[delta != 0]
    if len(delta) == 0:
        return np.nan
    r = rankdata(np.abs(delta))
    return float((r[delta > 0].sum() - r[delta < 0].sum()) / r.sum())


def new_panel(w_mm=58, h_mm=50):
    return plt.subplots(figsize=(w_mm * MM, h_mm * MM))


def save(fig, name, source=None, supplementary=False) -> None:
    target = SI if supplementary else OUT
    target.mkdir(parents=True, exist_ok=True)
    for ext, kw in (("svg", {}), ("pdf", {}), ("png", {"dpi": 600})):
        fig.savefig(target / f"{name}.{ext}", **kw)
    plt.close(fig)
    if source is not None:
        source.to_csv(target / f"{name}__source_data.tsv", sep="\t", index=False)
    print(f"  wrote {'supplementary/' if supplementary else ''}{name}")


def jitter(n, scale=0.075):
    return RNG.normal(0, scale, n)


def bracket(ax, x0, x1, y, text, drop=0.02):
    ax.plot([x0, x0, x1, x1], [y - drop, y, y, y - drop], color=INK, lw=0.7,
            solid_capstyle="butt", clip_on=False)
    ax.text((x0 + x1) / 2, y + drop * 0.4, text, ha="center", va="bottom",
            fontsize=6, color=INK, clip_on=False)


def strip_pair(ax, rand, real, ylabel):
    for i, (vals, color) in enumerate(((rand, RANDOM), (real, REAL))):
        ax.scatter(i + jitter(len(vals)), vals, s=3.2, color=color, alpha=0.55,
                   linewidths=0, zorder=2)
        med = float(np.median(vals))
        ax.plot([i - 0.28, i + 0.28], [med, med], color=INK, lw=1.4, zorder=3,
                solid_capstyle="butt")
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Random\ndecoder", "Real\ndecoder"])
    ax.set_xlim(-0.6, 1.4)
    ax.set_ylabel(ylabel)


# =============================================================================
def level1_panels(real: pd.DataFrame, rand: pd.DataFrame) -> None:
    merged = real.merge(rand, on="concept", suffixes=("_real", "_rand"))
    nonaa = merged[~merged.aa_level_real.astype(bool)]

    def dist(frame, name, title):
        r = frame.test_f1_real.to_numpy()
        q = frame.test_f1_rand.to_numpy()
        res = wilcoxon(r, q, alternative="two-sided")
        rb = rank_biserial(r - q)
        record(name, "Wilcoxon signed-rank (paired, two-sided)",
               "real vs randomized-decoder SAE, locked test F1", len(frame),
               float(res.statistic), float(res.pvalue), rb, "paired rank-biserial")
        fig, ax = new_panel(58, 54)
        strip_pair(ax, q, r, "Locked test $F_1$")
        ax.set_ylim(-0.04, 1.34)
        bracket(ax, 0, 1, 1.06, f"{stars(res.pvalue)}  {fmt_p(res.pvalue)}")
        ax.text(0.02, 0.99, f"Wilcoxon signed-rank, $r_{{rb}}$ = {rb:.2f}",
                transform=ax.transAxes, ha="left", va="top", fontsize=5.5, color=INK)
        ax.set_title(title)
        save(fig, name, frame[["concept", "test_f1_rand", "test_f1_real"]])

    dist(merged, "D1_distribution_all_concepts",
         f"All locked concepts (n={len(merged)})")
    dist(nonaa, "D2_distribution_non_aa",
         f"Non-amino-acid concepts (n={len(nonaa)})")

    # D3 -- paired scatter ----------------------------------------------------
    r = nonaa.test_f1_real.to_numpy()
    q = nonaa.test_f1_rand.to_numpy()
    res = wilcoxon(r, q, alternative="two-sided")
    rb = rank_biserial(r - q)
    record("D3", "Wilcoxon signed-rank (paired, two-sided)",
           "real vs randomized decoder, non-AA", len(nonaa), float(res.statistic),
           float(res.pvalue), rb, "paired rank-biserial")
    fig, ax = new_panel(60, 58)
    ax.plot([0, 1], [0, 1], color=NEUTRAL, lw=0.7, ls=(0, (3, 2)), zorder=1)
    ax.scatter(q, r, s=4.5, color=NEUTRAL, alpha=0.55, linewidths=0, zorder=2)
    for concept, (label, color) in SHOWCASE.items():
        row = nonaa[nonaa.concept == concept]
        if row.empty:
            continue
        ax.scatter(row.test_f1_rand, row.test_f1_real, s=18, color=color,
                   edgecolor="white", linewidth=0.6, zorder=4)
        ax.annotate(label.split(" · ")[0],
                    (float(row.test_f1_rand.iloc[0]), float(row.test_f1_real.iloc[0])),
                    textcoords="offset points", xytext=(5, -7), fontsize=6, color=color)
    ax.text(0.97, 0.06, f"{int((r > q).sum())}/{len(nonaa)} above the diagonal\n"
                        f"Wilcoxon {fmt_p(res.pvalue)}, $r_{{rb}}$ = {rb:.2f}",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=5.8, color=INK)
    ax.set_xlabel("Randomized-decoder SAE test $F_1$")
    ax.set_ylabel("Real-decoder SAE test $F_1$")
    ax.set_xlim(-0.03, 1.03)
    ax.set_ylim(-0.03, 1.03)
    ax.set_title(f"Paired non-AA concepts (n={len(nonaa)})")
    save(fig, "D3_paired_scatter_non_aa",
         nonaa[["concept", "test_f1_rand", "test_f1_real"]])

    # D4 -- the confound: random-decoder output coverage ----------------------
    val_cov, test_cov = 1474 / 21045, 1395 / 20897
    fig, ax = new_panel(62, 40)
    for i, (label, frac, n, tot) in enumerate((("Locked test", test_cov, 1395, 20897),
                                              ("Validation", val_cov, 1474, 21045))):
        ax.barh(i, frac * 100, height=0.42, color=RANDOM, zorder=3)
        ax.barh(i, 100, height=0.42, color="#E6E9EC", zorder=1)
        ax.text(frac * 100 + 2, i, f"{n:,} / {tot:,}  ({frac * 100:.1f}%)",
                va="center", ha="left", fontsize=6, color=INK)
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["Locked test", "Validation"])
    ax.set_xlim(0, 100)
    ax.set_xlabel("Randomized-decoder proteins emitting any non-PAD token (%)")
    ax.set_title("The randomized arm is mostly silent")
    record("D4", "descriptive", "non-PAD output coverage of the randomized decoder",
           20897, 1395, None, test_cov, "fraction of test proteins")
    save(fig, "D4_random_output_coverage",
         pd.DataFrame([{"split": "validation", "proteins_with_non_pad": 1474, "total": 21045},
                       {"split": "locked_test", "proteins_with_non_pad": 1395, "total": 20897}]))

    # D5 -- sensitivity on the proteins the random arm actually speaks about ---
    if SENS_JSON.exists():
        sens = json.loads(SENS_JSON.read_text(encoding="utf-8"))
        rows = []
        for key, label in (("random_active_all", "all locked"),
                           ("random_active_non_aa", "non-AA")):
            if key not in sens:
                continue
            s = sens[key]
            ci = s["bootstrap_95ci"]
            n = s["n_concepts_with_positive_support"]
            rows.append({"subset": label, "n": n, "real": s["real_mean_f1"],
                         "random": s["random_mean_f1"], "delta": s["mean_difference"],
                         "ci_low": ci[0], "ci_high": ci[1],
                         "p": s.get("wilcoxon_greater_p")})
            record("D5", "Wilcoxon signed-rank (paired, one-sided greater)",
                   f"restricted to the 1,395 random-active proteins, {label}",
                   n, None, s.get("wilcoxon_greater_p"), s["mean_difference"],
                   "mean paired delta F1")
        if rows:
            frame = pd.DataFrame(rows)
            fig, ax = new_panel(74, 40)
            for i, rec in enumerate(frame.itertuples(index=False)):
                y = len(frame) - 1 - i
                ax.plot([rec.ci_low, rec.ci_high], [y, y], color=REAL, lw=1.6,
                        solid_capstyle="round")
                ax.scatter([rec.delta], [y], s=22, color=REAL, zorder=3,
                           edgecolor="white", linewidth=0.6)
                ax.text(rec.ci_high + 0.01, y, f"{stars(rec.p)}  {fmt_p(rec.p)}",
                        va="center", ha="left", fontsize=5.8, color=INK)
            ax.axvline(0, color=INK, lw=0.7, ls=(0, (3, 2)))
            ax.set_yticks(range(len(frame)))
            ax.set_yticklabels([f"{r.subset}\nn={r.n}" for r in frame.itertuples()][::-1])
            ax.set_ylim(-0.6, len(frame) - 0.4)
            ax.set_xlim(-0.05, 0.78)
            ax.set_xlabel("Mean paired $F_1$ difference (real − random)\n"
                          "restricted to the 1,395 proteins the random arm speaks about")
            ax.set_title("Sensitivity to the coverage confound")
            save(fig, "D5_sensitivity_random_active", frame)

    # D6 -- validation to test ------------------------------------------------
    pr = pearsonr(real.validation_f1, real.test_f1)
    sp = spearmanr(real.validation_f1, real.test_f1)
    shift = real.test_f1 - real.validation_f1
    sh = wilcoxon(shift, alternative="two-sided")
    record("D6", "Pearson correlation", "validation vs locked test F1, real arm",
           len(real), float(pr.statistic), float(pr.pvalue), float(pr.statistic), "r")
    record("D6", "Wilcoxon signed-rank (one-sample, two-sided)",
           "test minus validation F1, real arm", len(real), float(sh.statistic),
           float(sh.pvalue), float(shift.mean()), "mean shift")
    fig, ax = new_panel(60, 58)
    ax.plot([0, 1], [0, 1], color=NEUTRAL, lw=0.7, ls=(0, (3, 2)), zorder=1)
    aa = real.aa_level.astype(bool)
    ax.scatter(real.validation_f1[aa], real.test_f1[aa], s=4.5, color=NEUTRAL,
               alpha=0.6, linewidths=0, zorder=2, label=f"AA/residue (n={int(aa.sum())})")
    ax.scatter(real.validation_f1[~aa], real.test_f1[~aa], s=4.5, color=REAL,
               alpha=0.7, linewidths=0, zorder=3, label=f"non-AA (n={int((~aa).sum())})")
    ax.text(0.03, 0.97, f"Pearson r = {pr.statistic:.3f}, {fmt_p(pr.pvalue)}\n"
                        f"Spearman ρ = {sp.statistic:.3f}\n"
                        f"mean shift = {shift.mean():+.3f}, {fmt_p(sh.pvalue)}",
            transform=ax.transAxes, ha="left", va="top", fontsize=5.8, color=INK)
    ax.legend(loc="lower right", fontsize=5.8, handletextpad=0.3)
    ax.set_xlabel("Validation $F_1$ (selection split)")
    ax.set_ylabel("Locked test $F_1$")
    ax.set_xlim(-0.03, 1.03)
    ax.set_ylim(-0.03, 1.03)
    ax.set_title("Validation-to-test consistency")
    save(fig, "D6_validation_to_test",
         real[["concept", "aa_level", "validation_f1", "test_f1", "test_minus_validation_f1"]])

    # D7 -- how many distinct features carry the 335 concepts ------------------
    counts = real.groupby("locked_feature").concept.count().sort_values(ascending=False)
    hist = counts.value_counts().sort_index()
    fig, ax = new_panel(62, 46)
    ax.bar(hist.index, hist.values, color=REAL, width=0.72, zorder=3)
    for x, y in zip(hist.index, hist.values):
        ax.text(x, y + max(hist.values) * 0.02, str(y), ha="center", va="bottom",
                fontsize=5.6, color=INK)
    worst = counts.index[0]
    ax.annotate(f"f{worst}: all 20 amino-acid\nconcepts, threshold 0",
                xy=(counts.iloc[0], 1), xytext=(counts.iloc[0] - 1.5, max(hist.values) * 0.45),
                fontsize=5.6, color=INK, ha="right",
                arrowprops=dict(arrowstyle="-", lw=0.6, color=INK))
    ax.set_yscale("log")
    ax.set_xlabel("Concepts served by one SAE feature")
    ax.set_ylabel("Number of features")
    ax.set_title(f"{len(real)} concepts rest on {counts.size} distinct features")
    record("D7", "descriptive", "concepts per locked feature", len(real),
           int(counts.size), None, float(len(real) / counts.size), "concepts per feature")
    save(fig, "D7_feature_redundancy",
         counts.rename("n_concepts").reset_index())


def level3_panels() -> None:
    test = json.loads(L3_TEST.read_text(encoding="utf-8"))
    val = json.loads(L3_VAL.read_text(encoding="utf-8"))

    fig, ax = new_panel(62, 48)
    metrics = ["precision", "recall", "f1"]
    width = 0.36
    for k, (src, label, color) in enumerate(((val["micro"], "Validation", NEUTRAL),
                                             (test["micro"], "Locked test", REAL))):
        vals = [src[m] for m in metrics]
        ax.bar(np.arange(3) + (k - 0.5) * width, vals, width=width, color=color,
               label=label, zorder=3)
        for i, v in enumerate(vals):
            ax.text(i + (k - 0.5) * width, v + 0.02, f"{v:.3f}", ha="center",
                    va="bottom", fontsize=5.6, color=INK)
    tmic, vmic = test["micro"], val["micro"]
    bt = binomtest(tmic["tp"], tmic["tp"] + tmic["fp"], 0.5, alternative="greater")
    record("D8", "exact binomial (one-sided)",
           "locked-test micro precision above 0.5", tmic["tp"] + tmic["fp"],
           tmic["tp"], float(bt.pvalue), tmic["precision"], "micro precision")
    record("D8", "descriptive", "locked-test micro recall",
           tmic["tp"] + tmic["fn"], tmic["tp"], None, tmic["recall"], "micro recall")
    ax.set_xticks(range(3))
    ax.set_xticklabels(["Precision", "Recall", "$F_1$"])
    ax.set_ylim(0, 1.0)
    ax.legend(loc="upper right", fontsize=5.8)
    ax.text(0.02, 0.99,
            f"locked test: {tmic['tp']} true / {tmic['fp']} false mentions, "
            f"{tmic['fn']:,} missed\nprecision > 0.5: {fmt_p(bt.pvalue)}",
            transform=ax.transAxes, ha="left", va="top", fontsize=5.4, color=INK)
    ax.set_ylabel("Micro score over proteins × concepts")
    ax.set_title("Explicit mentions are precise but rare")
    save(fig, "D8_level3_micro_scores",
         pd.DataFrame([{"split": "validation_eval80", **{m: vmic[m] for m in metrics},
                        "tp": vmic["tp"], "fp": vmic["fp"], "fn": vmic["fn"]},
                       {"split": "locked_test", **{m: tmic[m] for m in metrics},
                        "tp": tmic["tp"], "fp": tmic["fp"], "fn": tmic["fn"]}]))

    # D8b -- where the Level-3 signal actually comes from ----------------------
    tiers = [("curated_alias", "curated alias\n(hand-written)"),
             ("strict_lexical", "strict lexical\n(protocol's primary endpoint)"),
             ("context_required", "context required")]
    cs = test["class_summary"]
    rows = [{"tier": key, "concepts": cs[key]["concepts"],
             "supported": cs[key]["supported_concepts"],
             "mean_f1_supported": cs[key]["mean_f1_supported"],
             "concepts_with_mentions": cs[key]["concepts_with_mentions"]}
            for key, _ in tiers]
    frame = pd.DataFrame(rows)
    fig, ax = new_panel(70, 44)
    ypos = np.arange(len(tiers))[::-1]
    for y, (key, label) in zip(ypos, tiers):
        value = cs[key]["mean_f1_supported"]
        ax.barh(y, value, height=0.5, color=REAL if key == "curated_alias" else NEUTRAL,
                zorder=3)
        ax.text(value + 0.004, y,
                f"{value:.4f}  ({cs[key]['concepts_with_mentions']}/"
                f"{cs[key]['supported_concepts']} ever mentioned)",
                va="center", ha="left", fontsize=5.8, color=INK)
    ratio = cs["curated_alias"]["mean_f1_supported"] / cs["strict_lexical"]["mean_f1_supported"]
    record("D8b", "descriptive", "mean locked-test text F1 by rule tier",
           sum(r["supported"] for r in rows), None, None, ratio,
           "curated alias / strict lexical")
    ax.set_yticks(ypos)
    ax.set_yticklabels([label for _, label in tiers])
    ax.set_xlim(0, 0.21)
    ax.set_xlabel("Mean locked-test text $F_1$ over supported concepts")
    ax.set_title(f"Level-3 signal is concentrated in the hand-curated tier "
                 f"({ratio:.1f}$\\times$)")
    save(fig, "D8b_level3_rule_tiers", frame)

    # D9 -- concept-level text F1 transfer ------------------------------------
    cf = pd.read_csv(L3_CONCEPT, sep="\t").dropna(subset=["validation_f1", "test_f1"])
    sp = spearmanr(cf.validation_f1, cf.test_f1)
    nonzero = int((cf.test_f1 > 0).sum())
    record("D9", "Spearman rank correlation",
           "concept-level text F1, validation vs locked test", len(cf),
           float(sp.statistic), float(sp.pvalue), float(sp.statistic), "rho")
    fig, ax = new_panel(60, 56)
    hv = cf.high_value_activation_concept.astype(bool)
    ax.plot([0, 1], [0, 1], color=NEUTRAL, lw=0.7, ls=(0, (3, 2)), zorder=1)
    ax.scatter(cf.validation_f1[~hv], cf.test_f1[~hv], s=4, color=NEUTRAL, alpha=0.5,
               linewidths=0, zorder=2, label=f"other evaluable ({int((~hv).sum())})")
    ax.scatter(cf.validation_f1[hv], cf.test_f1[hv], s=9, color=REAL, alpha=0.85,
               linewidths=0, zorder=3, label=f"high-value activation ({int(hv.sum())})")
    ax.text(0.03, 0.97, f"Spearman ρ = {sp.statistic:.2f}, {fmt_p(sp.pvalue)}\n"
                        f"{nonzero}/{len(cf)} concepts have any\nnon-zero test text $F_1$",
            transform=ax.transAxes, ha="left", va="top", fontsize=5.8, color=INK)
    ax.legend(loc="lower right", fontsize=5.6, handletextpad=0.3)
    ax.set_xlabel("Validation-eval80 text $F_1$")
    ax.set_ylabel("Locked-test text $F_1$")
    ax.set_xlim(-0.03, 1.03)
    ax.set_ylim(-0.03, 1.03)
    ax.set_title("Concept-level text $F_1$ transfers")
    save(fig, "D9_level3_concept_transfer", cf)


def level4_panels() -> None:
    test = pd.read_csv(L4_TEST, sep="\t")
    val = pd.read_csv(L4_VAL, sep="\t")
    merged = val.merge(test, on=["concept", "feature"], suffixes=("_val", "_test"))

    def paired_panel(col, qcol, name, xlabel, ylabel, title, note):
        sub = merged.dropna(subset=[f"{col}_val", f"{col}_test"]).copy()
        fig, ax = new_panel(60, 56)
        ax.axhline(0, color=NEUTRAL, lw=0.7)
        ax.axvline(0, color=NEUTRAL, lw=0.7)
        lim = max(0.05, float(np.nanmax(np.abs(
            np.r_[sub[f"{col}_val"], sub[f"{col}_test"]]))) * 1.2)
        ax.plot([-lim, lim], [-lim, lim], color=NEUTRAL, lw=0.7, ls=(0, (3, 2)))
        sig = (sub[f"{qcol}_val"] < 0.05) & (sub[f"{qcol}_test"] < 0.05)
        both_pos = sig & (sub[f"{col}_test"] > 0)
        both_neg = sig & (sub[f"{col}_test"] < 0)
        ax.scatter(sub.loc[~sig, f"{col}_val"], sub.loc[~sig, f"{col}_test"], s=14,
                   color=NEUTRAL, alpha=0.7, linewidths=0, zorder=2,
                   label=f"not reproduced ({int((~sig).sum())})")
        ax.scatter(sub.loc[both_pos, f"{col}_val"], sub.loc[both_pos, f"{col}_test"],
                   s=22, color=POS, linewidths=0, zorder=3,
                   label=f"reproduced, asserted direction ({int(both_pos.sum())})")
        ax.scatter(sub.loc[both_neg, f"{col}_val"], sub.loc[both_neg, f"{col}_test"],
                   s=22, color=NEG, marker="v", linewidths=0, zorder=3,
                   label=f"reproduced, opposite direction ({int(both_neg.sum())})")
        ax.text(0.03, 0.97, f"{len(sub)}/81 rows testable\n{note}",
                transform=ax.transAxes, ha="left", va="top", fontsize=5.8, color=INK)
        ax.legend(loc="lower right", fontsize=5.2, handletextpad=0.3)
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        record(name, "BH-corrected Wilcoxon on each split, agreement across splits",
               f"{col}: rows significant on both splits", f"{len(sub)}/81",
               int(sig.sum()), None, int(both_pos.sum()), "rows in the asserted direction")
        save(fig, name, sub)

    paired_panel("mention_vs_omission_rank_biserial", "mention_vs_omission_q_bh",
                 "D10_level4_mention_vs_omission",
                 "Validation-eval80 rank-biserial", "Locked-test rank-biserial",
                 "Mention vs omission, per feature",
                 "positive = higher activation when the concept is written")
    paired_panel("phrase_minus_background_median", "phrase_vs_background_q_bh",
                 "D11_level4_phrase_vs_background",
                 "Validation-eval80 phrase − background", "Locked-test phrase − background",
                 "Phrase vs within-protein background",
                 "positive = higher activation on the concept phrase")

    # D12 -- the forest plot that settles the direction ------------------------
    sens = pd.read_csv(L4_SENS, sep="\t")
    lt = sens[(sens.split == "locked_test")].dropna(
        subset=["median_protein_phrase_minus_background"]).copy()
    lt = lt.sort_values("median_protein_phrase_minus_background")
    fig, ax = new_panel(78, 52)
    for i, rec in enumerate(lt.itertuples(index=False)):
        value = rec.median_protein_phrase_minus_background
        q = rec.bh_q_finite_81_row_family
        color = POS if value > 0 else NEG
        alpha = 1.0 if q < 0.05 else 0.35
        ax.plot([0, value], [i, i], color=color, lw=1.4, alpha=alpha,
                solid_capstyle="butt", zorder=2)
        ax.scatter([value], [i], s=20, color=color, alpha=alpha, zorder=3,
                   edgecolor="white", linewidth=0.5)
        ax.text(0.01 if value < 0 else -0.01, i,
                f"{stars(q)} n={int(rec.n_independent_proteins_with_finite_pair)}",
                ha="left" if value < 0 else "right", va="center", fontsize=5.4, color=INK)
        record("D12", "Wilcoxon signed-rank over proteins, BH-corrected",
               f"{rec.concept} (f{int(rec.feature)}): phrase minus background",
               int(rec.n_independent_proteins_with_finite_pair), None, float(q),
               float(value), "median phrase − background")
    ax.axvline(0, color=INK, lw=0.7)
    ax.set_yticks(range(len(lt)))
    ax.set_yticklabels([f"{c.replace('Domain_', '')} · f{int(f)}"
                        for c, f in zip(lt.concept, lt.feature)])
    ax.set_ylim(-0.7, len(lt) - 0.3)
    n_neg = int(((lt.median_protein_phrase_minus_background < 0)
                 & (lt.bh_q_finite_81_row_family < 0.05)).sum())
    n_pos = int(((lt.median_protein_phrase_minus_background > 0)
                 & (lt.bh_q_finite_81_row_family < 0.05)).sum())
    ax.set_xlabel("Median per-protein activation, concept phrase − rest of the text")
    ax.set_title(f"Locked test: {n_neg} features activate BELOW background on the "
                 f"phrase,\n{n_pos} above (BH q < 0.05)")
    save(fig, "D12_level4_phrase_sensitivity_forest", lt)


def level2_panel() -> None:
    peak = pd.read_csv(L2_PEAK, sep="\t")
    hist = peak.distinct_peak_token_pieces.value_counts().sort_index()
    single = int((peak.distinct_peak_token_pieces == 1).sum())
    bt = binomtest(single, len(peak), 1 / 12, alternative="greater")
    record("D13", "exact binomial (one-sided)",
           "features peaking on one subword piece across all 12 fixed top cases",
           len(peak), single, float(bt.pvalue), single / len(peak), "fraction")
    fig, ax = new_panel(62, 46)
    colors = [NEG if i == 1 else NEUTRAL for i in hist.index]
    ax.bar(hist.index, hist.values, color=colors, width=0.72, zorder=3)
    for x, y in zip(hist.index, hist.values):
        ax.text(x, y + 0.6, str(y), ha="center", va="bottom", fontsize=5.8, color=INK)
    ax.text(0.98, 0.97,
            f"{single}/{len(peak)} features peak on the SAME\nsubword piece in all 12 "
            f"top cases\n{stars(bt.pvalue)}  {fmt_p(bt.pvalue)}",
            transform=ax.transAxes, ha="right", va="top", fontsize=5.8, color=INK)
    ax.set_xlabel("Distinct peak subword pieces across 12 fixed top cases")
    ax.set_ylabel("Number of high-value features")
    ax.set_ylim(0, max(hist.values) * 1.28)
    ax.set_title("Generated text is templated")
    save(fig, "D13_level2_peak_token_diversity", peak)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    SI.mkdir(parents=True, exist_ok=True)
    real = pd.read_csv(REAL_TSV, sep="\t")
    rand = pd.read_csv(RAND_TSV, sep="\t")
    print("level 1 panels")
    level1_panels(real, rand)
    print("level 3 panels")
    level3_panels()
    print("level 4 panels")
    level4_panels()
    print("level 2 panel")
    level2_panel()
    table = pd.DataFrame(STATS)
    table.to_csv(OUT / "panel_statistics.tsv", sep="\t", index=False)
    print(f"\n{len(table)} tests written to {OUT / 'panel_statistics.tsv'}")


if __name__ == "__main__":
    main()
