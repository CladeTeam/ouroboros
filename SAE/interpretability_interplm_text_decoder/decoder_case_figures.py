"""Case-study panels for the decoder-SAE text alignment, one figure per panel.

Three panels per case, each written as its own figure so they can be placed
independently:

  a  trace       the feature's activation along the tokens of one generated
                 description, with the span naming the concept shaded and the
                 peak marked. The protein shown is the one whose peak
                 activation is the median of the case, not the maximum.
  b  alignment   one row per protein, the row's width being that protein's own
                 description length. The phrase is marked on each row and so is
                 the peak. Sorted by description length, so the fact that the
                 descriptions differ by more than an order of magnitude while
                 the peak stays on the same word is visible rather than
                 collapsed.
  c  selectivity the feature's per-protein maximum for the concept's proteins
                 against every other protein in the split. A feature that
                 points at the right word in every description but is also on
                 everywhere else looks identical in a and b, and separates
                 only here.

The earlier version of b plotted the peak's offset from the phrase start. For
these cases every protein returns the same offset, so all the points stacked
on one x value and the panel carried almost nothing. Rows of real length carry
the same claim and the length variation as well.

Reads only the frozen curve, text and truth caches. Writes nothing into a
locked directory.
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle
from scipy import sparse
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parent
TA = ROOT / "text_alignment_v1"
OUT = ROOT / "results/decoder_case_sweep/panels"

MM = 1 / 25.4
INK, GRID, NEUTRAL = "#333333", "#E4E7EA", "#9AA3AD"
TRACE, PHRASE, PEAK = "#1F78B4", "#F4C7D4", "#C2185B"
POSITIVE, OTHER = "#D55E00", "#8C9AA6"
VAL, TEST = "#9AA3AD", "#1F78B4"
DESCRIPTION = "#DCE1E6"

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
    "font.size": 6.5, "axes.labelsize": 6.8, "axes.titlesize": 7,
    "xtick.labelsize": 6, "ytick.labelsize": 6, "legend.fontsize": 6,
    "legend.frameon": False, "axes.spines.right": False, "axes.spines.top": False,
    "axes.linewidth": 0.7, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "lines.linewidth": 1.0, "svg.fonttype": "none", "pdf.fonttype": 42,
    "figure.facecolor": "white", "axes.facecolor": "white",
    "savefig.bbox": "tight", "savefig.pad_inches": 0.08,
    "mathtext.default": "regular",
})

SPLITS = {
    "validation": {"events": TA / "validation_eval80_v1_1/positive_text_matches.jsonl.gz",
                   "curves": TA / "token_curves_validation_v1",
                   "truth": ROOT / "cache/validation_protein_concepts_v2",
                   "decoded": TA / "decoded/validation_generated_text.jsonl.gz",
                   "maxima": TA / "level4_validation_eval80_v1/protein_feature_maxima.npz"},
    "test": {"events": TA / "test_text_evaluation_v1/positive_text_matches.jsonl.gz",
             "curves": TA / "token_curves_test_v1",
             "truth": ROOT / "cache/test_protein_concepts_locked449_v1",
             "decoded": TA / "decoded_test_v1/test_generated_text.jsonl.gz",
             "maxima": TA / "level4_test_locked_v1/protein_feature_maxima.npz"},
}

CASES = [
    {"concept": "Domain_Glutaredoxin", "feature": 6232, "grade": "A",
     "stem": "S1_glutaredoxin_f6232", "short": "Glutaredoxin"},
    {"concept": "Domain_Protein kinase", "feature": 6919, "grade": "B",
     "stem": "S2_protein_kinase_f6919", "short": "Protein kinase"},
    {"concept": "Domain_Carrier", "feature": 131, "grade": "B",
     "stem": "S3_acyl_carrier_f131", "short": "Carrier"},
]


# ------------------------------------------------------------------ loading
def load_split(paths):
    proteins = pd.read_csv(paths["truth"] / "proteins.tsv", sep="\t")
    accessions = proteins["accession"].astype(str).to_numpy()
    concepts = (paths["truth"] / "concept_names.txt").read_text(encoding="utf-8").splitlines()
    truth = sparse.load_npz(paths["truth"] / "protein_concepts.npz").tocsr()
    manifest = json.loads((paths["curves"] / "manifest.json").read_text())
    index, chunks = {}, []
    for entry in manifest["files"]:
        npz = np.load(paths["curves"] / entry["npz"])
        offsets = npz["token_offsets"].astype(np.int64)
        chunk_id = len(chunks)
        for row, accession in enumerate(npz["accessions"]):
            index[str(accession)] = (chunk_id, int(offsets[row]), int(offsets[row + 1]))
        chunks.append(npz["normalized_activations"].astype(np.float32))
        features = npz["feature_ids"].astype(np.int64)
    events = {}
    with gzip.open(paths["events"], "rt", encoding="utf-8") as handle:
        for line in handle:
            r = json.loads(line)
            events.setdefault(r["concept"], []).append(r)
    maxima_npz = np.load(paths["maxima"])
    order = {a: i for i, a in enumerate(accessions)}
    return {"row": order, "column": {c: i for i, c in enumerate(concepts)},
            "truth": truth, "index": index, "chunks": chunks,
            "fcol": {int(f): i for i, f in enumerate(features)}, "events": events,
            "maxima": maxima_npz["normalized_maxima"],
            "maxima_rows": np.array([order[str(a)] for a in maxima_npz["accessions"]])}


def token_pieces(path, wanted):
    out = {}
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            r = json.loads(line)
            if r["accession"] in wanted:
                out[r["accession"]] = r["token_pieces"]
    return out


def collect(data, concept, feature):
    fi = data["fcol"][feature]
    labels = np.asarray(data["truth"][:, data["column"][concept]].todense()).ravel().astype(bool)
    out = []
    for event in data["events"].get(concept, []):
        accession = event["accession"]
        if accession not in data["index"] or accession not in data["row"]:
            continue
        if not labels[data["row"][accession]]:
            continue
        chunk, lo, hi = data["index"][accession]
        curve = data["chunks"][chunk][lo:hi, fi]
        spans = [(max(0, int(m["start"])), min(len(curve), int(m["end"])))
                 for m in event["matches"]]
        spans = [(s, e) for s, e in spans if e > s]
        if not spans:
            continue
        peak = int(curve.argmax())
        out.append({"accession": accession, "curve": curve, "spans": spans,
                    "tokens": len(curve), "peak": peak,
                    "peak_value": float(curve[peak]),
                    "inside": any(s <= peak < e for s, e in spans),
                    "start": min(s for s, _ in spans)})
    return out, labels


def sentence(pieces, spans, width=18):
    lo = max(0, min(s for s, _ in spans) - width)
    hi = min(len(pieces), max(e for _, e in spans) + width)
    text = "".join(p.replace("▁", " ") for p in pieces[lo:hi]).strip()
    return ("..." if lo > 0 else "") + text + ("..." if hi < len(pieces) else "")


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    for ext, kw in (("svg", {}), ("pdf", {}), ("png", {"dpi": 600})):
        fig.savefig(OUT / f"{name}.{ext}", **kw)
    plt.close(fig)
    print(f"    {name}")


# ------------------------------------------------------------------- panels
def panel_a(case, records, pieces_by_split):
    pool = records["test"] or records["validation"]
    values = np.array([r["peak_value"] for r in pool])
    chosen = pool[int(np.argsort(values)[len(values) // 2])]
    split = "test" if chosen in records["test"] else "validation"
    pieces = pieces_by_split[split][chosen["accession"]]

    fig, ax = plt.subplots(figsize=(92 * MM, 52 * MM))
    fig.subplots_adjust(left=0.135, right=0.98, top=0.87, bottom=0.40)
    curve = chosen["curve"]
    for s, e in chosen["spans"]:
        ax.add_patch(Rectangle((s - 0.5, -0.04), e - s, 1.12, facecolor=PHRASE,
                               edgecolor="none", zorder=1))
    ax.plot(np.arange(len(curve)), curve, color=TRACE, lw=0.9, zorder=3)
    ax.plot([chosen["peak"]], [curve[chosen["peak"]]], marker="o", ms=3.6,
            markerfacecolor=PEAK, markeredgecolor="white", markeredgewidth=0.6,
            zorder=5)
    piece = pieces[chosen["peak"]].replace("▁", "")
    ax.annotate(f"peak on '{piece}'", xy=(chosen["peak"], curve[chosen["peak"]]),
                xytext=(chosen["peak"] + len(curve) * 0.08,
                        min(1.02, curve[chosen["peak"]] + 0.08)),
                fontsize=6.0, color=PEAK, va="bottom",
                arrowprops=dict(arrowstyle="-", lw=0.5, color=PEAK))
    ax.set_xlim(-len(curve) * 0.01, len(curve) * 1.01)
    ax.set_ylim(-0.04, 1.16)
    ax.set_xlabel("Generated token index")
    ax.set_ylabel("Normalized activation")
    ax.set_title(f"{case['short']} · f{case['feature']} · {chosen['accession']}",
                 loc="left", fontsize=7.0, fontweight="bold", pad=4)
    fig.text(0.13, 0.145, sentence(pieces, chosen["spans"]), fontsize=5.6,
             color=INK, ha="left", va="top")
    fig.text(0.13, 0.045, "shaded: the span naming the concept   ·   "
             "dot: the peak over the whole description",
             fontsize=5.2, color=NEUTRAL, ha="left", va="top")
    save(fig, f"{case['stem']}_a_trace")


def panel_b(case, records):
    """One row per protein, each row as long as that protein's description."""
    rows = ([dict(r, split="validation") for r in records["validation"]]
            + [dict(r, split="test") for r in records["test"]])
    rows.sort(key=lambda r: r["tokens"])
    longest = max(r["tokens"] for r in rows)
    height = max(46, 16 + 0.5 * len(rows))

    fig, ax = plt.subplots(figsize=(92 * MM, height * MM))
    fig.subplots_adjust(left=0.115, right=0.98, top=1 - 11 / height,
                        bottom=13 / height)
    for y, r in enumerate(rows):
        ax.plot([0, r["tokens"]], [y, y], color=DESCRIPTION, lw=1.5,
                solid_capstyle="butt", zorder=1)
        for s, e in r["spans"]:
            ax.plot([s, e], [y, y], color=PHRASE, lw=1.5,
                    solid_capstyle="butt", zorder=2)
        ax.plot([r["peak"]], [y], marker="o", ms=1.7,
                markerfacecolor=TEST if r["split"] == "test" else VAL,
                markeredgecolor="white", markeredgewidth=0.25, zorder=3)

    ax.set_xlim(-longest * 0.015, longest * 1.015)
    ax.set_ylim(-1.5, len(rows) + 0.5)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Generated token index")
    ax.set_ylabel(f"{len(rows)} proteins, sorted by description length")
    rate_v = np.mean([r["inside"] for r in records["validation"]])
    rate_t = np.mean([r["inside"] for r in records["test"]])
    ax.set_title(f"{case['short']} · f{case['feature']}\n"
                 f"peak inside the phrase: {rate_v:.0%} of "
                 f"{len(records['validation'])} validation proteins, "
                 f"{rate_t:.0%} of {len(records['test'])} on test",
                 loc="left", fontsize=7.0, fontweight="bold", pad=4)

    handles = [plt.Line2D([], [], color=DESCRIPTION, lw=1.5),
               plt.Line2D([], [], color=PHRASE, lw=1.5),
               plt.Line2D([], [], color=TEST, marker="o", ms=2.4, lw=0),
               plt.Line2D([], [], color=VAL, marker="o", ms=2.4, lw=0)]
    legend = ax.legend(handles, ["the whole description",
                                 "the span naming the concept",
                                 "peak, test", "peak, validation"],
                       loc="lower right", fontsize=5.4, handlelength=1.4,
                       borderaxespad=0.4, labelspacing=0.35, frameon=True,
                       framealpha=0.92, edgecolor="none")
    legend.get_frame().set_facecolor("white")
    save(fig, f"{case['stem']}_b_alignment")


def panel_c(case, splits, labels_test):
    data = splits["test"]
    fi = data["fcol"][case["feature"]]
    values = data["maxima"][:, fi]
    positive = labels_test[data["maxima_rows"]]
    rng = np.random.default_rng(11)

    fig, ax = plt.subplots(figsize=(58 * MM, 48 * MM))
    fig.subplots_adjust(left=0.30, right=0.97, top=0.85, bottom=0.26)
    for i, (mask, colour) in enumerate(((~positive, OTHER), (positive, POSITIVE))):
        v = values[mask]
        # the 20k-point cloud is rasterised; axes, text and medians stay vector
        ax.scatter(i + rng.normal(0, 0.1, len(v)), v, s=2.2, color=colour,
                   alpha=0.3 if i == 0 else 0.8, linewidths=0, zorder=2,
                   rasterized=len(v) > 1000)
        ax.plot([i - 0.3, i + 0.3], [np.median(v)] * 2, color=INK, lw=1.4, zorder=4)
    ranks = rankdata(values)
    p, n = int(positive.sum()), int((~positive).sum())
    auc = (ranks[positive].sum() - p * (p + 1) / 2) / (p * n)
    ax.set_xticks([0, 1])
    ax.set_xticklabels([f"every other\nprotein\nn = {n:,}", f"{case['short']}\nn = {p}"])
    ax.set_xlim(-0.65, 1.65)
    ax.set_ylim(-0.04, 1.16)
    ax.set_ylabel("Per-protein maximum activation")
    ax.set_title(f"{case['short']} · f{case['feature']} · test split",
                 loc="left", fontsize=7.0, fontweight="bold", pad=4)
    ax.text(0.03, 0.97, f"AUC = {auc:.4f}", transform=ax.transAxes, ha="left",
            va="top", fontsize=6.0, color=INK)
    save(fig, f"{case['stem']}_c_selectivity")
    return auc


def main() -> None:
    print("loading splits ...")
    splits = {name: load_split(paths) for name, paths in SPLITS.items()}
    wanted = {name: set() for name in SPLITS}
    for case in CASES:
        for name, data in splits.items():
            for event in data["events"].get(case["concept"], []):
                wanted[name].add(event["accession"])
    pieces_by_split = {name: token_pieces(SPLITS[name]["decoded"], wanted[name])
                       for name in SPLITS}

    print("panels:")
    source = []
    for case in CASES:
        records = {name: collect(data, case["concept"], case["feature"])[0]
                   for name, data in splits.items()}
        labels_test = collect(splits["test"], case["concept"], case["feature"])[1]
        panel_a(case, records, pieces_by_split)
        panel_b(case, records)
        auc = panel_c(case, splits, labels_test)
        for name, rows in records.items():
            for r in rows:
                source.append({
                    "case": case["stem"], "concept": case["concept"],
                    "feature": case["feature"], "split": name,
                    "accession": r["accession"], "description_tokens": r["tokens"],
                    "phrase_spans": ";".join(f"{s}-{e}" for s, e in r["spans"]),
                    "phrase_token_count": sum(e - s for s, e in r["spans"]),
                    "peak_token_index": r["peak"],
                    "peak_offset_from_phrase_start": r["peak"] - r["start"],
                    "peak_activation": r["peak_value"],
                    "peak_inside_phrase": r["inside"],
                    "test_split_auc": round(auc, 6)})
    frame = pd.DataFrame(source)
    frame.to_csv(OUT / "panels__source_data.tsv", sep="\t", index=False)
    print()
    print(frame.groupby(["case", "split"]).agg(
        proteins=("accession", "size"),
        shortest=("description_tokens", "min"),
        longest=("description_tokens", "max"),
        peak_in_phrase=("peak_inside_phrase", "mean")).round(3).to_string())


if __name__ == "__main__":
    main()
