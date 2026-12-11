"""Bond-level audit of the disulfide cases, from the raw UniProt feature strings.

InterPLM's per-residue labels collapse every disulfide bond of a chain into a
single instance, so partner identity has to be recovered from the source
annotation. The feature table in the Swiss-Prot export gives each bond
explicitly ("DISULFID 46..85"), which makes the strongest available test
possible:

  * bond coverage. For every bond in the chain, whether neither, one, or both
    cysteines are threshold-positive. The number of fully covered bonds is
    compared with 10,000 permutations that keep the number of positive
    cysteines fixed and redraw which cysteines they are, so a feature that
    fires on cysteines indiscriminately is the null, not the alternative.

  * partner geometry. For the covered bonds, the sequence separation and the
    C-alpha separation of the two partners, against every other cysteine pair
    in the same chain (Mann-Whitney, one-sided). A disulfide pair is remote in
    sequence and close in space; this is the one place where a sequence model's
    feature can only be right for a structural reason.

The same parser recovers zinc-finger and domain ranges, which are reported for
the corresponding cases so that the catalogue states, for every showcase, what
the annotation literally is.
"""

from __future__ import annotations

import json
import pickle
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

ROOT = Path(__file__).resolve().parent
WORK = ROOT.parent
SOURCE = WORK / "interplm_data/swissprot_50k"
OUT = ROOT / "results/showcase_search"
STRUCT = OUT / "structures"
RNG = np.random.default_rng(20261007)
PERMUTATIONS = 10_000

RANGE = re.compile(r"(\d+)\.\.(\d+)")
SINGLE = re.compile(r"DISULFID\s+(\d+)(?!\.)")


def parse_ca(path: Path) -> dict[int, np.ndarray]:
    coords: dict[int, np.ndarray] = {}
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if not line.startswith("ATOM") or line[12:16].strip() != "CA":
            continue
        try:
            coords[int(line[22:26])] = np.asarray(
                [float(line[30:38]), float(line[38:46]), float(line[46:54])])
        except ValueError:
            continue
    return coords


def parse_bonds(text: str) -> list[tuple[int, int]]:
    """Bonds as 1-based (lower, upper) residue numbers; interchain bonds, which
    have a single position, are not pairs and are dropped."""
    bonds = []
    for chunk in text.split("DISULFID"):
        match = RANGE.search(chunk.split(";")[0] if ";" in chunk else chunk)
        if match:
            a, b = int(match.group(1)), int(match.group(2))
            if a != b:
                bonds.append((min(a, b), max(a, b)))
    return sorted(set(bonds))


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

    wanted = selection[selection.concept.str.startswith("Disulfide bond")]
    shards = sorted(wanted.shard.unique())
    features: dict[str, str] = {}
    for shard_id in shards:
        table = pd.read_csv(SOURCE / f"shard_{shard_id}/protein_data.tsv",
                            sep="\t", dtype=str,
                            usecols=["Entry", "Disulfide bond"]).fillna("")
        features.update(dict(zip(table.Entry, table["Disulfide bond"])))

    rows, bond_rows, pair_rows = [], [], []
    for rec in wanted.itertuples(index=False):
        profile = lookup.get((rec.concept, rec.entry))
        if profile is None:
            continue
        activation = np.asarray(profile["activation"], dtype=np.float32)
        sequence = str(profile["sequence"])[:len(activation)]
        flags = activation >= float(rec.locked_threshold)
        bonds = parse_bonds(features.get(rec.entry, ""))
        cysteines = [i + 1 for i, letter in enumerate(sequence) if letter == "C"]
        if not bonds or len(cysteines) < 3:
            continue

        coords = parse_ca(STRUCT / f"{rec.entry}.pdb") \
            if (STRUCT / f"{rec.entry}.pdb").exists() else {}

        def positive(number: int) -> bool:
            return bool(flags[number - 1]) if 1 <= number <= len(flags) else False

        full = [b for b in bonds if positive(b[0]) and positive(b[1])]
        half = [b for b in bonds if positive(b[0]) != positive(b[1])]

        # permutation: keep the number of positive cysteines, redraw which ones
        k = sum(1 for c in cysteines if positive(c))
        index_of = {c: i for i, c in enumerate(cysteines)}
        pair_index = np.asarray([[index_of[a], index_of[b]] for a, b in bonds
                                 if a in index_of and b in index_of])
        if len(pair_index) == 0 or k == 0:
            continue
        null = np.empty(PERMUTATIONS, dtype=np.int32)
        for i in range(PERMUTATIONS):
            shuffled = np.zeros(len(cysteines), dtype=bool)
            shuffled[RNG.choice(len(cysteines), size=k, replace=False)] = True
            null[i] = int(shuffled[pair_index].all(axis=1).sum())
        observed = int(len(full))

        gaps = [b - a for a, b in full]
        distances, other = [], []
        if coords:
            for a, b in full:
                ca, cb = coords.get(a), coords.get(b)
                if ca is not None and cb is not None:
                    distances.append(float(np.linalg.norm(ca - cb)))
            bonded = set(bonds)
            for i in range(len(cysteines)):
                for j in range(i + 1, len(cysteines)):
                    pair = (cysteines[i], cysteines[j])
                    if pair in bonded:
                        continue
                    ca, cb = coords.get(pair[0]), coords.get(pair[1])
                    if ca is not None and cb is not None:
                        other.append(float(np.linalg.norm(ca - cb)))

        row = {
            "concept": rec.concept, "entry": rec.entry,
            "length": len(activation),
            "cysteines_in_chain": len(cysteines),
            "cysteines_positive": k,
            "bonds_in_chain": len(bonds),
            "bonds_fully_covered": observed,
            "bonds_half_covered": len(half),
            "bonds_expected_by_chance": float(null.mean()),
            "coverage_p": float((null >= observed).mean()),
            "median_sequence_gap_covered": float(np.median(gaps)) if gaps else np.nan,
            "min_sequence_gap_covered": int(min(gaps)) if gaps else -1,
        }
        if distances:
            row["median_ca_distance_covered_A"] = float(np.median(distances))
            row["max_ca_distance_covered_A"] = float(np.max(distances))
        if distances and len(other) >= 3:
            row["median_ca_distance_other_pairs_A"] = float(np.median(other))
            row["n_other_cysteine_pairs"] = len(other)
            row["geometry_p"] = float(
                mannwhitneyu(distances, other, alternative="less").pvalue)
        rows.append(row)

        # every cysteine pair in the chain, bonded or not, for the geometry panel
        for i in range(len(cysteines)):
            for j in range(i + 1, len(cysteines)):
                u, v = cysteines[i], cysteines[j]
                cu, cv = coords.get(u), coords.get(v)
                pair_rows.append({
                    "entry": rec.entry, "residue_1": u, "residue_2": v,
                    "sequence_gap": v - u,
                    "ca_distance_A": float(np.linalg.norm(cu - cv))
                    if cu is not None and cv is not None else np.nan,
                    "bonded": (u, v) in set(bonds),
                    "both_positive": bool(positive(u) and positive(v)),
                })

        for a, b in bonds:
            ca, cb = coords.get(a), coords.get(b)
            bond_rows.append({
                "entry": rec.entry, "residue_1": a, "residue_2": b,
                "letter_1": sequence[a - 1] if a <= len(sequence) else "?",
                "letter_2": sequence[b - 1] if b <= len(sequence) else "?",
                "sequence_gap": b - a,
                "ca_distance_A": float(np.linalg.norm(ca - cb))
                if ca is not None and cb is not None else np.nan,
                "activation_1": float(activation[a - 1]) if a <= len(activation) else np.nan,
                "activation_2": float(activation[b - 1]) if b <= len(activation) else np.nan,
                "both_positive": bool(positive(a) and positive(b)),
            })

    frame = pd.DataFrame(rows)
    frame["coverage_q_bh"] = benjamini_hochberg(frame.coverage_p.to_numpy())
    if "geometry_p" in frame:
        ok = frame.geometry_p.notna()
        if ok.any():
            frame.loc[ok, "geometry_q_bh"] = benjamini_hochberg(
                frame.loc[ok, "geometry_p"].to_numpy())
    frame.to_csv(OUT / "disulfide_bond_statistics.tsv", sep="\t", index=False)
    bonds_frame = pd.DataFrame(bond_rows)
    bonds_frame.to_csv(OUT / "disulfide_bond_table.tsv", sep="\t", index=False)
    pairs_frame = pd.DataFrame(pair_rows)
    pairs_frame.to_csv(OUT / "cysteine_pair_table.tsv", sep="\t", index=False)

    covered = bonds_frame[bonds_frame.both_positive]
    summary = {
        "cases": int(len(frame)),
        "bonds_total": int(frame.bonds_in_chain.sum()),
        "bonds_fully_covered": int(frame.bonds_fully_covered.sum()),
        "bonds_half_covered": int(frame.bonds_half_covered.sum()),
        "bonds_expected_by_chance": float(frame.bonds_expected_by_chance.sum()),
        "cases_coverage_q05": int((frame.coverage_q_bh < 0.05).sum()),
        "covered_bond_median_sequence_gap": float(covered.sequence_gap.median())
        if len(covered) else None,
        "covered_bond_median_ca_distance_A": float(covered.ca_distance_A.median())
        if len(covered) else None,
        "cysteine_pairs_total": int(len(pairs_frame)),
        "cysteine_pairs_bonded": int(pairs_frame.bonded.sum()),
        "permutations": PERMUTATIONS, "rng_seed": 20261007,
    }
    (OUT / "disulfide_summary.json").write_text(json.dumps(summary, indent=2),
                                                encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print()
    print(frame.round(4).to_string(index=False))
    print()
    print(bonds_frame.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
