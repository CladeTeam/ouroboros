"""Chemical audit of the showcase cases: what the positive residues actually are,
and whether the feature respects the annotation's internal structure.

Three checks, each of which a spurious "localized" case would fail:

  1. Residue-identity enrichment. For every case, the amino-acid composition of
     the threshold-positive residues against the composition of the same chain,
     with a one-sided binomial test on the most frequent positive residue. A
     proline-bias feature whose positives are not prolines, or a disulfide
     feature whose positives are not cysteines, is not the thing it is claimed
     to be.

  2. Partner coverage for paired annotations. UniProt disulfide bonds are
     two-residue features, and InterPLM's instance ids keep the two partners
     together. For every bond in the chain this asks whether neither, one, or
     both partners are positive, and compares the number of fully covered bonds
     with 10,000 permutations that keep the number of positive annotated
     cysteines fixed. A feature that fires on scattered cysteines covers few
     complete bonds; a feature that has learned the bond covers both ends.

  3. Partner geometry. For the fully covered bonds, the C-alpha separation of
     the two partners in sequence and in space, against all other cysteine
     pairs in the same chain. A disulfide pair is far apart in sequence and
     about 5-7 A apart in space, which is the contrast InterPLM's Figure 1
     turns on.

Instance-level coverage is also reported for every other paired or multi-residue
concept (zinc fingers, domains, modified residues), so the catalogue carries the
same evidence for all of them.
"""

from __future__ import annotations

import json
import pickle
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist
from scipy.stats import binomtest, mannwhitneyu

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results/showcase_search"
STRUCT = OUT / "structures"
RNG = np.random.default_rng(20261007)
PERMUTATIONS = 10_000

THREE_TO_ONE = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q",
    "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K",
    "MET": "M", "PHE": "F", "PRO": "P", "SER": "S", "THR": "T", "TRP": "W",
    "TYR": "Y", "VAL": "V", "SEC": "U", "PYL": "O",
}


def parse_ca(path: Path):
    coords = {}
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if not line.startswith("ATOM") or line[12:16].strip() != "CA":
            continue
        try:
            coords[int(line[22:26])] = np.asarray(
                [float(line[30:38]), float(line[38:46]), float(line[46:54])])
        except ValueError:
            continue
    return coords


def benjamini_hochberg(values: np.ndarray) -> np.ndarray:
    m = len(values)
    order = np.argsort(values)
    adjusted = np.empty(m)
    running = 1.0
    for rank in range(m - 1, -1, -1):
        idx = order[rank]
        running = min(running, values[idx] * m / (rank + 1))
        adjusted[idx] = running
    return adjusted


def main() -> None:
    selection = pd.read_csv(OUT / "showcase_selection.tsv", sep="\t")
    store = pickle.loads((OUT / "profiles_store.pkl").read_bytes())["store"]
    lookup = {(concept, rec["entry"]): rec
              for concept, bucket in store.items() for rec in bucket}

    rows, bond_rows = [], []
    for rec in selection.itertuples(index=False):
        profile = lookup.get((rec.concept, rec.entry))
        if profile is None:
            continue
        activation = np.asarray(profile["activation"], dtype=np.float32)
        annotation = np.asarray(profile["annotation"], dtype=bool)
        instance = np.asarray(profile["instance"])
        sequence = str(profile["sequence"])[:len(activation)]
        if len(sequence) != len(activation):
            continue
        flags = activation >= float(rec.locked_threshold)
        positives = np.flatnonzero(flags)
        if not len(positives):
            continue

        letters = np.frombuffer(sequence.encode("ascii"), dtype="S1").astype("U1")
        counts = Counter(letters[positives])
        top_letter, top_count = counts.most_common(1)[0]
        background = float((letters == top_letter).mean())
        identity_p = binomtest(top_count, len(positives), background,
                               alternative="greater").pvalue

        # instance-level coverage of the annotation
        ids = instance[annotation]
        unique_ids = np.unique(ids[ids > 0])
        full = partial = 0
        sizes = []
        for iid in unique_ids:
            member = np.flatnonzero((instance == iid) & annotation)
            sizes.append(len(member))
            hit = int(flags[member].sum())
            if hit == len(member):
                full += 1
            elif hit:
                partial += 1

        row = {
            "concept": rec.concept, "type": rec.type, "entry": rec.entry,
            "length": len(activation),
            "n_positive": int(flags.sum()),
            "top_positive_residue": str(top_letter),
            "top_residue_fraction": top_count / len(positives),
            "top_residue_background": background,
            "residue_identity_enrichment": (top_count / len(positives)) / background
            if background > 0 else np.nan,
            "residue_identity_p": float(identity_p),
            "instances_total": int(len(unique_ids)),
            "instances_fully_covered": full,
            "instances_partially_covered": partial,
            "median_instance_size": float(np.median(sizes)) if sizes else np.nan,
            "composition_top3": ", ".join(
                f"{a}:{b}" for a, b in counts.most_common(3)),
        }

        # paired annotations: permutation test on fully covered instances, and
        # the sequence/space geometry of the covered pairs
        pairs = [np.flatnonzero((instance == iid) & annotation)
                 for iid in unique_ids]
        pairs = [p for p in pairs if len(p) == 2]
        if len(pairs) >= 2:
            annotated = np.flatnonzero(annotation)
            k = int(flags[annotated].sum())
            observed_full = sum(1 for p in pairs if flags[p].all())
            null = np.empty(PERMUTATIONS, dtype=np.int32)
            index_of = {int(p): i for i, p in enumerate(annotated)}
            pair_index = np.asarray([[index_of[int(a)], index_of[int(b)]]
                                     for a, b in pairs])
            for i in range(PERMUTATIONS):
                shuffled = np.zeros(len(annotated), dtype=bool)
                shuffled[RNG.choice(len(annotated), size=k, replace=False)] = True
                null[i] = int(shuffled[pair_index].all(axis=1).sum())
            row["paired_instances"] = len(pairs)
            row["paired_fully_covered"] = observed_full
            row["paired_expected_by_chance"] = float(null.mean())
            row["paired_p"] = float((null >= observed_full).mean())

            path = STRUCT / f"{rec.entry}.pdb"
            coords = parse_ca(path) if path.exists() else {}
            covered = [p for p in pairs if flags[p].all()]
            if covered:
                gaps = [abs(int(b) - int(a)) for a, b in covered]
                row["covered_pair_median_sequence_gap"] = float(np.median(gaps))
                if coords:
                    distances = []
                    for a, b in covered:
                        ca, cb = coords.get(int(a) + 1), coords.get(int(b) + 1)
                        if ca is not None and cb is not None:
                            distances.append(float(np.linalg.norm(ca - cb)))
                    if distances:
                        row["covered_pair_median_ca_distance_A"] = float(np.median(distances))
                    # all other cysteine pairs in the chain, for contrast
                    cys = [p for p in range(len(sequence))
                           if sequence[p] == "C" and (p + 1) in coords]
                    if len(cys) >= 3 and distances:
                        bonded = {tuple(sorted((int(a), int(b)))) for a, b in covered}
                        other = []
                        for i in range(len(cys)):
                            for j in range(i + 1, len(cys)):
                                if tuple(sorted((cys[i], cys[j]))) in bonded:
                                    continue
                                other.append(float(np.linalg.norm(
                                    coords[cys[i] + 1] - coords[cys[j] + 1])))
                        if len(other) >= 3:
                            stat, pv = mannwhitneyu(distances, other, alternative="less")
                            row["other_cys_pair_median_ca_distance_A"] = float(np.median(other))
                            row["covered_vs_other_pair_p"] = float(pv)
                for a, b in covered:
                    ca, cb = coords.get(int(a) + 1), coords.get(int(b) + 1)
                    bond_rows.append({
                        "concept": rec.concept, "entry": rec.entry,
                        "residue_1": int(a) + 1, "residue_2": int(b) + 1,
                        "letter_1": sequence[int(a)], "letter_2": sequence[int(b)],
                        "sequence_gap": abs(int(b) - int(a)),
                        "ca_distance_A": float(np.linalg.norm(ca - cb))
                        if ca is not None and cb is not None else np.nan,
                        "activation_1": float(activation[int(a)]),
                        "activation_2": float(activation[int(b)]),
                    })
        rows.append(row)

    frame = pd.DataFrame(rows)
    frame["residue_identity_q_bh"] = benjamini_hochberg(
        frame.residue_identity_p.to_numpy())
    if "paired_p" in frame:
        ok = frame.paired_p.notna()
        if ok.any():
            frame.loc[ok, "paired_q_bh"] = benjamini_hochberg(
                frame.loc[ok, "paired_p"].to_numpy())
    frame.to_csv(OUT / "chemistry_statistics.tsv", sep="\t", index=False)
    pd.DataFrame(bond_rows).to_csv(OUT / "covered_pairs.tsv", sep="\t", index=False)

    summary = {
        "cases": int(len(frame)),
        "cases_with_residue_identity_q05": int((frame.residue_identity_q_bh < 0.05).sum()),
        "cases_with_paired_annotations": int(frame.get("paired_p", pd.Series(dtype=float)).notna().sum()),
        "covered_pairs": int(len(bond_rows)),
        "permutations": PERMUTATIONS,
        "rng_seed": 20261007,
    }
    (OUT / "chemistry_summary.json").write_text(json.dumps(summary, indent=2),
                                                encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print()
    cols = ["concept", "entry", "n_positive", "top_positive_residue",
            "top_residue_fraction", "top_residue_background",
            "residue_identity_enrichment", "residue_identity_q_bh",
            "instances_total", "instances_fully_covered"]
    print(frame[cols].round(4).to_string(index=False))
    print()
    paired = frame[frame.get("paired_p", pd.Series(dtype=float)).notna()] \
        if "paired_p" in frame else frame.iloc[:0]
    if len(paired):
        pcols = ["concept", "entry", "paired_instances", "paired_fully_covered",
                 "paired_expected_by_chance", "paired_p", "paired_q_bh",
                 "covered_pair_median_sequence_gap",
                 "covered_pair_median_ca_distance_A",
                 "other_cys_pair_median_ca_distance_A", "covered_vs_other_pair_p"]
        pcols = [c for c in pcols if c in paired]
        print(paired[pcols].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
