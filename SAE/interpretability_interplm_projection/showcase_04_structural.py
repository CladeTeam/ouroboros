"""Structural statistics for the showcase cases, and the structural-versus-
sequential contrast.

For every selected case with an AlphaFold model this computes, over ALL
threshold-positive residues:

  * a sequence-identity audit of the model against the sequence the activations
    were computed from — a case whose structure does not match its sequence is
    dropped, not silently plotted;
  * a structural clustering effect size: observed mean pairwise C-alpha distance
    among positive residues against 2,000 size-matched random residue sets drawn
    from the whole chain, signed so that positive means tighter than chance;
  * the same quantity in sequence space, giving every case a (sequential,
    structural) pair for the contrast plot;
  * the largest 10-A connected component over all positives, and the median
    pLDDT of the positive residues.

A case can be clustered in sequence, in space, in both, or in neither.
Disulfide-bonded cysteines are the informative corner: far apart in sequence,
adjacent in space.
"""

from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results/showcase_search"
STRUCT = OUT / "structures"
RNG = np.random.default_rng(20261007)
DRAWS = 2000
CONTACT_A = 10.0

THREE_TO_ONE = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q",
    "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K",
    "MET": "M", "PHE": "F", "PRO": "P", "SER": "S", "THR": "T", "TRP": "W",
    "TYR": "Y", "VAL": "V", "SEC": "U", "PYL": "O",
}


def parse_ca(path: Path):
    coords, plddt, residue = {}, {}, {}
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if not line.startswith("ATOM") or line[12:16].strip() != "CA":
            continue
        try:
            number = int(line[22:26])
            coords[number] = np.asarray([float(line[30:38]), float(line[38:46]),
                                         float(line[46:54])])
            plddt[number] = float(line[60:66])
            residue[number] = THREE_TO_ONE.get(line[17:20].strip().upper(), "X")
        except ValueError:
            continue
    return coords, plddt, residue


def largest_component(points: np.ndarray, cutoff: float = CONTACT_A):
    n = len(points)
    if n == 0:
        return np.nan, 0
    if n == 1:
        return 1.0, 1
    graph = squareform(pdist(points)) <= cutoff
    seen, sizes = set(), []
    for start in range(n):
        if start in seen:
            continue
        stack, size = [start], 0
        seen.add(start)
        while stack:
            node = stack.pop()
            size += 1
            for nxt in np.flatnonzero(graph[node]):
                nxt = int(nxt)
                if nxt not in seen:
                    seen.add(nxt)
                    stack.append(nxt)
        sizes.append(size)
    return max(sizes) / n, max(sizes)


def effect(observed: float, null: np.ndarray):
    """Signed so that positive means tighter than chance."""
    sd = null.std(ddof=1)
    if not np.isfinite(observed) or sd <= 0:
        return np.nan, np.nan
    return float((null.mean() - observed) / sd), float((null <= observed).mean())


def mean_pairwise_gap(sorted_positions: np.ndarray) -> float:
    n = len(sorted_positions)
    if n < 2:
        return np.nan
    k = np.arange(1, n + 1, dtype=np.float64)
    return float(np.sum(sorted_positions * (2 * k - n - 1))) / (n * (n - 1) / 2)


def main() -> None:
    selection = pd.read_csv(OUT / "showcase_selection.tsv", sep="\t")
    store = pickle.loads((OUT / "profiles_store.pkl").read_bytes())["store"]
    lookup = {(concept, rec["entry"]): rec
              for concept, bucket in store.items() for rec in bucket}

    rows = []
    for rec in selection.itertuples(index=False):
        base = {"concept": rec.concept, "type": rec.type, "entry": rec.entry,
                "locked_feature": int(rec.locked_feature),
                "locked_threshold": float(rec.locked_threshold),
                "n_positive": int(rec.n_positive),
                "annotation_coverage": float(rec.annotation_coverage),
                "localization_enrichment": float(rec.localization_enrichment),
                "localization_q_bh": float(rec.localization_q_bh),
                "pattern_class": rec.pattern_class}

        profile = lookup.get((rec.concept, rec.entry))
        path = STRUCT / f"{rec.entry}.pdb"
        if profile is None:
            rows.append({**base, "structure_status": "profile missing"})
            continue
        if not path.exists():
            rows.append({**base, "structure_status": "no AlphaFold model"})
            continue

        activation = np.asarray(profile["activation"], dtype=np.float32)
        sequence = str(profile["sequence"])[:len(activation)]
        coords, plddt, residue = parse_ca(path)
        resolved = sorted(p for p in coords if p <= len(activation))
        if not resolved:
            rows.append({**base, "structure_status": "no C-alpha"})
            continue
        matched = sum(1 for p in resolved if residue[p] == sequence[p - 1])
        identity = matched / len(resolved)
        if identity < 0.99 or len(coords) != len(activation):
            rows.append({**base, "structure_status": "sequence mismatch",
                         "model_residues": len(coords),
                         "sequence_length": len(activation),
                         "sequence_identity_to_model": identity})
            continue

        positives = np.asarray([p for p in resolved
                                if activation[p - 1] >= rec.locked_threshold], dtype=int)
        if len(positives) < 3:
            rows.append({**base, "structure_status": "too few positives",
                         "model_residues": len(coords),
                         "sequence_identity_to_model": identity})
            continue

        xyz = np.vstack([coords[p] for p in positives])
        observed_3d = float(pdist(xyz).mean())
        pool = np.vstack([coords[p] for p in resolved])
        null_3d = np.empty(DRAWS)
        for i in range(DRAWS):
            idx = RNG.choice(len(pool), size=len(positives), replace=False)
            null_3d[i] = pdist(pool[idx]).mean()
        structural_z, structural_p = effect(observed_3d, null_3d)

        observed_seq = mean_pairwise_gap(positives.astype(np.float64))
        null_seq = np.empty(DRAWS)
        for i in range(DRAWS):
            pick = np.sort(RNG.choice(len(resolved), size=len(positives), replace=False))
            null_seq[i] = mean_pairwise_gap(pick.astype(np.float64))
        sequential_z, sequential_p = effect(observed_seq, null_seq)

        lcc_fraction, lcc_n = largest_component(xyz)
        rows.append({
            **base, "structure_status": "ok",
            "model_residues": len(coords), "sequence_length": len(activation),
            "sequence_identity_to_model": identity,
            "positives_resolved": int(len(positives)),
            "median_plddt_positives": float(np.median([plddt[p] for p in positives])),
            "mean_pairwise_distance_A": observed_3d,
            "null_mean_distance_A": float(null_3d.mean()),
            "structural_z": structural_z, "structural_p": structural_p,
            "mean_pairwise_sequence_gap": observed_seq,
            "sequential_z": sequential_z, "sequential_p": sequential_p,
            "lcc10A_fraction": lcc_fraction, "lcc10A_n": int(lcc_n),
        })

    frame = pd.DataFrame(rows)

    for column in ("structural_p", "sequential_p"):
        ok = frame[column].notna() if column in frame else pd.Series(dtype=bool)
        if not ok.any():
            continue
        pv = frame.loc[ok, column].to_numpy()
        order = np.argsort(pv)
        m = len(pv)
        adjusted = np.empty(m)
        running = 1.0
        for rank in range(m - 1, -1, -1):
            idx = order[rank]
            running = min(running, pv[idx] * m / (rank + 1))
            adjusted[idx] = running
        frame.loc[ok, column.replace("_p", "_q_bh")] = adjusted

    def mode(row):
        s = row.get("sequential_q_bh", np.nan) < 0.05
        t = row.get("structural_q_bh", np.nan) < 0.05
        if s and t:
            return "sequential + structural"
        if t:
            return "structural only"
        if s:
            return "sequential only"
        return "neither"

    frame["clustering_mode"] = frame.apply(mode, axis=1)
    frame.to_csv(OUT / "structural_statistics.tsv", sep="\t", index=False)

    usable = frame[frame.structure_status == "ok"]
    summary = {
        "selected_cases": int(len(frame)),
        "with_usable_structure": int(len(usable)),
        "status_counts": frame.structure_status.value_counts().to_dict(),
        "clustering_mode_counts": usable.clustering_mode.value_counts().to_dict(),
        "contact_cutoff_A": CONTACT_A, "draws": DRAWS, "rng_seed": 20261007,
    }
    (OUT / "structural_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print()
    cols = ["concept", "entry", "n_positive", "localization_enrichment",
            "sequential_z", "structural_z", "lcc10A_fraction", "clustering_mode"]
    print(usable.sort_values(["concept", "structural_z"], ascending=[True, False])[cols]
          .round(3).to_string(index=False))


if __name__ == "__main__":
    main()
