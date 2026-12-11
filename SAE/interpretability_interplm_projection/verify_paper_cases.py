"""Recompute archived projection scores and paper geometry with the standard library.

Run with Python 3.10 or newer. This checks saved counts and coordinates. It does
not regenerate model activations or establish experimental bond connectivity.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import math
import statistics
from pathlib import Path


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def verify_scores(root: Path, arm: str) -> dict:
    path = root / "results/locked_test" / arm / "locked_test_concepts.tsv"
    rows = read_tsv(path)
    manifest = json.loads((path.parent / "manifest.json").read_text(encoding="utf-8"))
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != manifest["result_sha256"]:
        raise ValueError(f"Result hash differs for {arm}")
    errors = []
    for row in rows:
        true_residues = int(row["test_true_positive_residues"])
        predicted_residues = true_residues + int(row["test_false_positive_residues"])
        true_domains = int(row["test_true_positive_domains"])
        positive_domains = int(row["test_positive_domains"])
        precision = true_residues / predicted_residues if predicted_residues else 0.0
        recall = true_domains / positive_domains if positive_domains else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        errors.append(abs(f1 - float(row["test_f1"])))
    if max(errors) > 1e-12:
        raise ValueError(f"Saved F1 differs from counts for {arm}")
    eligible = [row for row in rows if row["eligible_validation"] == "True"]
    non_residue = [row for row in eligible if row["aa_level"] == "False"]
    return {
        "result_sha256": digest,
        "concepts": len(rows),
        "eligible_concepts": len(eligible),
        "non_residue_concepts": len(non_residue),
        "mean_f1": statistics.mean(float(row["test_f1"]) for row in eligible),
        "mean_non_residue_f1": statistics.mean(float(row["test_f1"]) for row in non_residue),
        "maximum_count_reconstruction_error": max(errors),
    }


def read_atoms(path: Path) -> dict[tuple[int, str], tuple[float, float, float]]:
    atoms = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("ATOM"):
            key = (int(line[22:26]), line[12:16].strip())
            atoms[key] = tuple(float(line[start:start + 8]) for start in (30, 38, 46))
    return atoms


def verify_structures(root: Path) -> dict:
    directory = root / "results/showcase_search"
    lipid_atoms = read_atoms(directory / "structures/Q9SUV6.pdb")
    bond_rows = [row for row in read_tsv(directory / "disulfide_bond_table.tsv")
                 if row["entry"] == "Q9SUV6"]
    annotated_pairs = {(int(row["residue_1"]), int(row["residue_2"])) for row in bond_rows}
    residues = sorted({residue for pair in annotated_pairs for residue in pair})
    contacts = []
    for first, second in itertools.combinations(residues, 2):
        distance = math.dist(lipid_atoms[(first, "SG")], lipid_atoms[(second, "SG")])
        if distance <= 2.5:
            contacts.append({"residues": [first, second], "sulfur_distance_angstrom": distance,
                             "matches_annotated_pair": (first, second) in annotated_pairs})
    annotated_distances = [
        {"residues": [first, second], "sulfur_distance_angstrom":
         math.dist(lipid_atoms[(first, "SG")], lipid_atoms[(second, "SG")])}
        for first, second in sorted(annotated_pairs)
    ]
    dnaj_atoms = read_atoms(directory / "structures/Q0JB88.pdb")
    sites = []
    for label, ligand_residues in (("A", [146, 149, 205, 208]), ("B", [162, 165, 189, 192])):
        points = [dnaj_atoms[(residue, "SG")] for residue in ligand_residues]
        centroid = tuple(statistics.mean(point[axis] for point in points) for axis in range(3))
        sites.append({"label": label, "ligand_residues": ligand_residues,
                      "sulfur_centroid_distances_angstrom": [math.dist(point, centroid) for point in points]})
    return {
        "Q9SUV6": {"annotated_cysteines": residues, "short_predicted_contacts": contacts,
                    "annotated_pair_distances": annotated_distances,
                    "short_contacts_matching_annotated_pairs": sum(row["matches_annotated_pair"] for row in contacts)},
        "Q0JB88": {"putative_sites": sites, "centre_definition": "arithmetic centroid of four sulfur atoms"},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = {
        "scope": "saved-count F1 reconstruction and archived PDB coordinate analysis",
        "projection_scores": {arm: verify_scores(args.artifact_root, arm) for arm in ("real", "random_seed1701")},
        "paper_cases": verify_structures(args.artifact_root),
    }
    text = json.dumps(result, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
