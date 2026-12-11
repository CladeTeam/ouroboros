"""Read the Grade-A cases back out protein by protein.

A summary row saying "the peak lands in the phrase for 26 of 26 proteins" is
worth nothing until the sentence is printed with the phrase marked and the
peak marked, so that it is visible whether the feature is doing what the row
claims. This prints that, plus the two checks the summary cannot make:

  * what else the feature peaks on in proteins that do NOT mention the concept
    (a feature that peaks on "carrier" everywhere is not a carrier feature);
  * how the feature ranks every other concept, so a feature that merely
    tracks a word shared by several concepts is visible as such.
"""

from __future__ import annotations

import gzip
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

ROOT = Path(__file__).resolve().parent
TA = ROOT / "text_alignment_v1"
OUT = ROOT / "results/decoder_case_sweep"

CASES = [("Domain_Carrier", 131), ("Domain_Glutaredoxin", 6232),
         ("Domain_Protein kinase", 6919)]
SHOW = 4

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
    return {"accessions": accessions, "row": {a: i for i, a in enumerate(accessions)},
            "concepts": concepts, "column": {c: i for i, c in enumerate(concepts)},
            "truth": truth, "index": index, "chunks": chunks, "features": features,
            "events": events, "maxima": maxima_npz["normalized_maxima"],
            "maxima_accessions": [str(a) for a in maxima_npz["accessions"]]}


def token_pieces(path, wanted):
    out = {}
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            r = json.loads(line)
            if r["accession"] in wanted:
                out[r["accession"]] = r["token_pieces"]
    return out


def render(pieces, spans, peak, width=14):
    """The sentence around the phrase, with [[ ]] for the phrase and >> << for
    the peak token."""
    lo = max(0, min(s for s, _ in spans) - width)
    hi = min(len(pieces), max(e for _, e in spans) + width)
    marked = []
    for i in range(lo, hi):
        piece = pieces[i].replace("▁", " ")
        if i == peak:
            piece = f">>{piece.strip()}<<"
        in_span = any(s <= i < e for s, e in spans)
        if in_span and (i == lo or not any(s <= i - 1 < e for s, e in spans)):
            piece = "[[" + piece
        if in_span and (i == hi - 1 or not any(s <= i + 1 < e for s, e in spans)):
            piece = piece + "]]"
        marked.append(piece)
    prefix = "..." if lo > 0 else ""
    suffix = "..." if hi < len(pieces) else ""
    return prefix + "".join(marked) + suffix


def main() -> None:
    lines = []
    for split_name, paths in SPLITS.items():
        data = load_split(paths)
        fcol = {int(f): i for i, f in enumerate(data["features"])}
        maxima_rows = np.array([data["row"][a] for a in data["maxima_accessions"]])

        for concept, feature in CASES:
            fi = fcol[feature]
            column = data["column"][concept]
            labels = np.asarray(data["truth"][:, column].todense()).ravel().astype(bool)
            events = [e for e in data["events"].get(concept, [])
                      if labels[data["row"].get(e["accession"], 0)]
                      and e["accession"] in data["index"]]
            pieces = token_pieces(paths["decoded"], {e["accession"] for e in events})

            head = f"{split_name} | {concept} | feature {feature}"
            lines += ["", "=" * 100, head, "=" * 100]

            peaks, hits = [], 0
            for event in events:
                chunk, lo, hi = data["index"][event["accession"]]
                curve = data["chunks"][chunk][lo:hi, fi]
                peak = int(curve.argmax())
                spans = [(int(m["start"]), int(m["end"])) for m in event["matches"]]
                inside = any(s <= peak < e for s, e in spans)
                hits += inside
                tp = pieces[event["accession"]]
                peaks.append(tp[peak] if peak < len(tp) else "")
                if len([x for x in peaks if x]) <= SHOW and inside:
                    lines.append(f"  {event['accession']}  peak token {peak} "
                                 f"= {tp[peak]!r}  activation {curve[peak]:.3f}")
                    lines.append("    " + render(tp, spans, peak))
            lines.append(f"  -> peak inside the phrase for {hits}/{len(events)} proteins")
            lines.append(f"  -> peak token pieces: {Counter(peaks).most_common(5)}")

            # what the feature does on proteins that never mention the concept
            mentioned = {e["accession"] for e in data["events"].get(concept, [])}
            other = np.array([a not in mentioned for a in data["maxima_accessions"]])
            vals = data["maxima"][:, fi]
            pos = labels[maxima_rows]
            lines.append(f"  -> per-protein max: concept-positive median "
                         f"{np.median(vals[pos]):.3f} (n={int(pos.sum())}), "
                         f"everyone else {np.median(vals[~pos]):.3f} "
                         f"(n={int((~pos).sum())})")
            lines.append(f"  -> fraction of all proteins above 0.5: "
                         f"{float((vals > 0.5).mean()):.4f}")

            # which concept this feature ranks best, out of all 449
            aucs = []
            from scipy.stats import rankdata
            ranks = rankdata(vals)
            for name, col in data["column"].items():
                lab = np.asarray(data["truth"][:, col].todense()).ravel().astype(bool)[maxima_rows]
                p, n = int(lab.sum()), int((~lab).sum())
                if p < 5 or n == 0:
                    continue
                u = ranks[lab].sum() - p * (p + 1) / 2
                aucs.append((u / (p * n), name, p))
            aucs.sort(reverse=True)
            lines.append("  -> this feature's best-separated concepts (AUC, n positive):")
            for auc, name, p in aucs[:5]:
                mark = "  <-- this case" if name == concept else ""
                lines.append(f"       {auc:.4f}  {name}  (n={p}){mark}")

    text = "\n".join(lines)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "grade_a_verification.txt").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
