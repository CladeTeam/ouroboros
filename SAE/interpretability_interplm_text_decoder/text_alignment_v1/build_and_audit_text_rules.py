"""Build finite 449-concept text rules and audit them on validation dev20 only."""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import os
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from transformers import T5Tokenizer


NON_EVALUABLE_TYPES = {"amino_acid", "Helix", "Beta strand", "Turn"}
NEGATIONS = ["no", "not", "without", "lacks", "lacking", "absent"]
UNCERTAINTY = ["possible", "possibly", "potential", "potentially", "putative", "probable", "predicted"]
AMBIGUOUS_DOMAIN_NAMES = {
    "J", "HD", "RRM", "UVR", "PH", "C2", "B5", "ACT", "SAM", "SET", "OCT", "USP", "PX",
    "SIS", "SH2", "SH3", "PDZ", "PCI", "MPN", "PUA", "BTB", "TGS", "TRAM", "THUMP", "Sm",
}

MANUAL_ALIASES = {
    "Domain_Carrier": ["carrier protein domain", "acyl carrier protein (ACP) family", "acyl carrier protein family", "ACP domain"],
    "Domain_S1-like": ["S1-like domain", "S1 domain", "S1 RNA-binding domain", "ribosomal protein S1-like domain"],
    "Domain_RNase H type-1": ["RNase H type-1 domain", "RNase H type 1 domain", "ribonuclease H type-1 domain"],
    "Domain_RNase H type-2": ["RNase H type-2 domain", "RNase H type 2 domain", "ribonuclease H type-2 domain"],
    "Domain_Obg": ["Obg domain", "Obg N-terminal domain", "Obg family", "OBG GTPase family", "OBG family"],
    "Domain_OBG-type G": ["OBG-type G domain", "Obg-type GTPase domain", "Obg GTPase domain", "OBG GTPase domain"],
    "Domain_Protein kinase": ["protein kinase domain", "protein kinase superfamily", "Ser/Thr protein kinase", "serine/threonine-protein kinase", "tyrosine-protein kinase"],
    "Domain_Globin": ["globin domain", "globin family", "globin"],
    "Domain_ABC transporter": ["ABC transporter domain", "ABC transporter superfamily", "ABC-type ATPase domain", "ATP-binding cassette transporter"],
    "Domain_ABC transmembrane type-1": ["ABC transmembrane type-1 domain"],
    "Domain_ABC transmembrane type-2": ["ABC transmembrane type-2 domain"],
    "Domain_Radical SAM core": ["radical SAM core", "radical SAM domain", "radical S-adenosylmethionine domain"],
    "Domain_Peptidase S1": ["peptidase S1 domain", "trypsin-like serine protease domain", "S1 peptidase domain"],
    "Domain_RNase III": ["RNase III domain", "ribonuclease III domain", "RNase III family"],
    "Domain_DRBM": ["double-stranded RNA-binding domain", "dsRNA-binding domain", "DRBM domain"],
    "Domain_S5 DRBM": ["S5 double-stranded RNA-binding domain", "S5 DRBM domain"],
    "Domain_UBC core": ["UBC core domain", "ubiquitin-conjugating domain", "E2 ubiquitin-conjugating enzyme domain"],
    "Domain_Thioredoxin": ["thioredoxin domain", "thioredoxin-like domain", "thioredoxin family"],
    "Domain_Glutaredoxin": ["glutaredoxin domain", "glutaredoxin-like domain", "glutaredoxin family"],
    "Domain_Nudix hydrolase": ["Nudix hydrolase domain", "Nudix family", "Nudix domain"],
    "Domain_PRC barrel": ["PRC barrel", "PRC-barrel", "PRC barrel domain", "PRC barrel family"],
    "Motif_Nudix box": ["Nudix box", "Nudix motif"],
    "Motif_NPA 1": ["NPA 1 motif", "first NPA motif"],
    "Motif_NPA 2": ["NPA 2 motif", "second NPA motif"],
    "Motif_DEAD box": ["DEAD box", "DEAD-box motif"],
    "Motif_DEAH box": ["DEAH box", "DEAH-box motif"],
    "Motif_Nuclear localization signal": ["nuclear localization signal", "nuclear localisation signal", "NLS motif"],
    "Motif_Bipartite nuclear localization signal": ["bipartite nuclear localization signal", "bipartite NLS"],
    "Motif_Nuclear export signal": ["nuclear export signal", "NES motif"],
    "Signal peptide_Tat-type signal": ["Tat signal peptide", "twin-arginine signal peptide", "twin arginine translocation signal"],
    "Transit peptide_Mitochondrion": ["mitochondrial transit peptide", "mitochondrial targeting sequence", "mitochondrial targeting signal"],
    "Transit peptide_Chloroplast": ["chloroplast transit peptide", "chloroplast targeting peptide", "plastid transit peptide"],
    "Coiled coil": ["coiled coil", "coiled-coil", "coiled-coil region"],
    "Disulfide bond": ["disulfide bond", "disulphide bond", "disulfide bridge", "disulphide bridge"],
    "Lipidation": ["lipidation", "lipidated", "palmitoylated", "myristoylated", "prenylated"],
    "Compositional bias_Low complexity": ["low-complexity region", "low complexity region"],
    "Region_Disordered": ["disordered region", "intrinsically disordered region", "intrinsically disordered"],
    "Region_RNA binding": ["RNA-binding region", "RNA binding region", "RNA-binding domain"],
    "Region_ACP-binding": ["ACP-binding region", "acyl carrier protein-binding region", "ACP binding region"],
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def split_concept(concept: str) -> tuple[str, str]:
    if concept.startswith("amino_acid_"):
        return "amino_acid", concept.removeprefix("amino_acid_")
    if "_" in concept:
        return tuple(concept.split("_", 1))
    return concept, concept


def clean(text: str) -> str:
    return re.sub(r"\s+", " ", text.replace("_", " ").replace("’", "'")).strip()


def unique(values: list[str]) -> list[str]:
    result, seen = [], set()
    for value in values:
        value = clean(value).strip(" '")
        key = value.casefold()
        if value and key not in seen:
            seen.add(key)
            result.append(value)
    return result


def surface_variants(phrase: str) -> list[str]:
    values = [phrase]
    if "-" in phrase:
        values.append(phrase.replace("-", " "))
    if " type-" in phrase:
        values.append(phrase.replace(" type-", " type "))
    if phrase != phrase.lower():
        values.append(phrase.lower())
    return unique(values)


def rule_for(concept: str) -> dict:
    kind, subtype = split_concept(concept)
    canonical = clean(subtype)
    lower = canonical.casefold()
    if kind == "amino_acid" or lower == "any" or concept in NON_EVALUABLE_TYPES:
        return {
            "concept": concept, "concept_type": kind, "evaluation_class": "not_text_evaluable",
            "canonical_phrase": canonical, "positive_patterns": [], "forbidden_aliases": [],
            "decision_reason": "Residue identity, catch-all, or residue-level secondary structure cannot be established reliably from a protein-level generated description.",
        }

    aliases = list(MANUAL_ALIASES.get(concept, []))
    patterns: list[dict] = []
    evaluation = "context_required"
    reason = "A literal term is accepted only in a finite context-qualified pattern."

    if kind == "Domain":
        mechanical = [f"{canonical} domain"]
        if "domain" in lower:
            mechanical.append(canonical)
        aliases.extend(mechanical)
        evaluation = "curated_alias" if concept in MANUAL_ALIASES or canonical in AMBIGUOUS_DOMAIN_NAMES or len(canonical) < 6 else "strict_lexical"
        reason = "Accepted phrases explicitly name the domain; short or ambiguous domain names require the word domain or a reviewed expansion."
    elif kind == "Zinc finger":
        aliases.extend([f"{canonical} zinc finger", f"zinc finger {canonical}"])
        if "zinc" in lower:
            aliases.append(canonical)
        evaluation = "curated_alias"
        reason = "Accepted phrases explicitly name a zinc-finger class; bare numbered subtype labels are excluded."
    elif kind == "Motif":
        unquoted = canonical.replace("'", "")
        aliases.extend([unquoted, f"{unquoted} motif"] if "motif" not in unquoted.casefold() and "box" not in unquoted.casefold() and "signal" not in unquoted.casefold() else [unquoted])
        evaluation = "curated_alias" if concept in MANUAL_ALIASES else "strict_lexical"
        reason = "Accepted phrases explicitly name the motif or targeting signal."
    elif kind in {"Signal peptide", "Transit peptide"}:
        aliases.extend([canonical, f"{canonical} {kind.casefold()}"])
        evaluation = "curated_alias"
        reason = "Accepted phrases are reviewed targeting/signal-peptide formulations."
    elif kind == "Region":
        aliases.extend(MANUAL_ALIASES.get(concept, []))
        if any(word in lower for word in ("region", "domain", "motif")) or (len(canonical.split()) > 1 and any(word in lower for word in ("linker", "tail", "loop"))):
            aliases.append(canonical)
        else:
            aliases.append(f"{canonical} region")
        evaluation = "context_required"
        reason = "Region labels are often generic, so accepted phrases must themselves identify a region/domain/linker/motif."
    elif kind == "Active site":
        context = ["active site", "catalytic residue", "catalytic site", "catalysis", "intermediate"]
        for variant in surface_variants(canonical):
            patterns.append({"phrase": variant, "required_context_any": context})
        aliases = []
        evaluation = "context_required"
        reason = "The biochemical role is counted only near an active-site, catalytic, or intermediate assertion."
    elif kind == "Modified residue":
        aliases.extend(surface_variants(canonical))
        substitutions = {
            "Phosphoserine": ["phosphorylated serine", "serine phosphorylation"],
            "Phosphothreonine": ["phosphorylated threonine", "threonine phosphorylation"],
            "Phosphotyrosine": ["phosphorylated tyrosine", "tyrosine phosphorylation"],
            "N6-acetyllysine": ["N(6)-acetyllysine", "acetylated lysine", "lysine acetylation"],
            "N6-methyllysine": ["N(6)-methyllysine", "methylated lysine", "lysine methylation"],
            "N6-lipoyllysine": ["N(6)-lipoyllysine", "lipoyllysine", "lipoylated lysine"],
            "Hydroxyproline": ["hydroxyproline", "hydroxylated proline"],
            "4-hydroxyproline": ["4-hydroxyproline", "proline 4-hydroxylation"],
            "Methionine sulfoxide": ["methionine sulfoxide", "oxidized methionine"],
        }
        aliases.extend(substitutions.get(canonical, []))
        evaluation = "context_required"
        reason = "Every accepted phrase intrinsically combines a residue with a covalent modification; bare residue names are excluded."
    elif kind == "Glycosylation":
        aliases.extend(surface_variants(canonical))
        if canonical.startswith("N-linked"):
            if "complex" in lower:
                aliases.extend(["complex N-linked glycosylation", "complex N-glycosylated asparagine"])
            else:
                aliases.extend(["N-linked GlcNAc asparagine", "GlcNAc-linked asparagine"])
        if canonical.startswith("O-linked"):
            residue = "serine" if "serine" in lower else "threonine"
            sugar = "GalNAc" if "galnac" in lower else "GlcNAc" if "glcnac" in lower else "xylose" if "xyl" in lower else "mannose" if "man" in lower else ""
            if sugar:
                if "man..." in lower:
                    aliases.extend([f"O-linked mannose-chain {residue}", f"oligomannosylated {residue}"])
                else:
                    aliases.extend([f"O-linked {sugar} {residue}", f"{sugar}-glycosylated {residue}"])
        evaluation = "context_required"
        reason = "Accepted phrases explicitly assert linkage-specific glycosylation; a bare residue or sugar name is excluded."
    elif kind == "Compositional bias":
        if concept in MANUAL_ALIASES:
            aliases.extend(MANUAL_ALIASES[concept])
        else:
            residue = canonical.replace("residues", "").strip()
            aliases.extend([f"{residue}-rich region", f"{residue} rich region"])
        evaluation = "context_required"
        reason = "The phrase must assert a compositionally enriched or low-complexity region."
    else:
        aliases.extend(MANUAL_ALIASES.get(concept, [canonical]))
        evaluation = "curated_alias" if concept in MANUAL_ALIASES else "strict_lexical"
        reason = "Accepted finite phrases directly assert the official concept."

    for alias in unique(aliases):
        for variant in surface_variants(alias):
            patterns.append({"phrase": variant, "required_context_any": []})
    dedup, seen = [], set()
    for pattern in patterns:
        key = (pattern["phrase"].casefold(), tuple(x.casefold() for x in pattern["required_context_any"]))
        if key not in seen:
            seen.add(key)
            dedup.append(pattern)
    return {
        "concept": concept, "concept_type": kind, "evaluation_class": evaluation,
        "canonical_phrase": canonical, "positive_patterns": dedup,
        "forbidden_aliases": [canonical] if kind == "Domain" and (canonical in AMBIGUOUS_DOMAIN_NAMES or len(canonical) < 4) else [],
        "decision_reason": reason,
    }


def encode_rule(rule: dict, tokenizer) -> dict:
    for pattern in rule["positive_patterns"]:
        pattern["token_ids"] = tokenizer.encode(pattern["phrase"], add_special_tokens=False)
        pattern["context_token_ids"] = [tokenizer.encode(value, add_special_tokens=False) for value in pattern["required_context_any"]]
    return rule


def occurrences(ids: list[int], needle: list[int]) -> list[tuple[int, int]]:
    if not needle:
        return []
    width = len(needle)
    return [(i, i + width) for i in range(len(ids) - width + 1) if ids[i:i + width] == needle]


def near_any(ids: list[int], start: int, end: int, needles: list[list[int]], window: int = 12) -> bool:
    left, right = max(0, start - window), min(len(ids), end + window)
    region = ids[left:right]
    return any(occurrences(region, needle) for needle in needles)


def preceding_any(ids: list[int], start: int, needles: list[list[int]], window: int = 6) -> bool:
    region = ids[max(0, start - window):start]
    return any(occurrences(region, needle) for needle in needles)


def match_rule(rule: dict, ids: list[int], tokenizer, negation_ids: list[list[int]], uncertainty_ids: list[list[int]]) -> list[dict]:
    matches = []
    for pattern in rule["positive_patterns"]:
        for start, end in occurrences(ids, pattern["token_ids"]):
            contexts = pattern["context_token_ids"]
            if contexts and not near_any(ids, start, end, contexts, 12):
                continue
            negated = preceding_any(ids, start, negation_ids, 6)
            if negated:
                continue
            uncertain = preceding_any(ids, start, uncertainty_ids, 6)
            matches.append({
                "start": start, "end": end, "phrase": pattern["phrase"], "uncertain": uncertain,
                "matched_text": tokenizer.decode(ids[start:end], skip_special_tokens=True, clean_up_tokenization_spaces=False),
            })
    unique_matches, seen = [], set()
    for match in sorted(matches, key=lambda x: (x["start"], x["end"], x["phrase"].casefold())):
        key = (match["start"], match["end"])
        if key not in seen:
            seen.add(key)
            unique_matches.append(match)
    return unique_matches


def pattern_registry(rules: list[dict]) -> dict[int, list[tuple[int, dict]]]:
    registry: dict[int, list[tuple[int, dict]]] = defaultdict(list)
    for rule_index, rule in enumerate(rules):
        for pattern in rule["positive_patterns"]:
            if pattern["token_ids"]:
                registry[pattern["token_ids"][0]].append((rule_index, pattern))
    return registry


def match_all_rules(registry: dict[int, list[tuple[int, dict]]], ids: list[int], tokenizer, negation_ids: list[list[int]], uncertainty_ids: list[list[int]]) -> dict[int, list[dict]]:
    raw: dict[int, list[dict]] = defaultdict(list)
    for start, token_id in enumerate(ids):
        for rule_index, pattern in registry.get(token_id, []):
            needle = pattern["token_ids"]
            end = start + len(needle)
            if ids[start:end] != needle:
                continue
            contexts = pattern["context_token_ids"]
            if contexts and not near_any(ids, start, end, contexts, 12):
                continue
            if preceding_any(ids, start, negation_ids, 6):
                continue
            raw[rule_index].append({
                "start": start, "end": end, "phrase": pattern["phrase"],
                "uncertain": preceding_any(ids, start, uncertainty_ids, 6),
                "matched_text": tokenizer.decode(ids[start:end], skip_special_tokens=True, clean_up_tokenization_spaces=False),
            })
    result: dict[int, list[dict]] = {}
    for rule_index, matches in raw.items():
        unique_matches, seen = [], set()
        for match in sorted(matches, key=lambda x: (x["start"], x["end"], x["phrase"].casefold())):
            key = (match["start"], match["end"])
            if key not in seen:
                seen.add(key)
                unique_matches.append(match)
        result[rule_index] = unique_matches
    return result


def load_truth(cache: Path) -> tuple[list[str], list[str], csr_matrix]:
    accessions = []
    with (cache / "proteins.tsv").open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            accessions.append(row["accession"])
    concepts = [line.strip() for line in (cache / "concept_names.txt").read_text(encoding="utf-8").splitlines() if line.strip()]
    with np.load(cache / "protein_concepts.npz", allow_pickle=False) as data:
        matrix = csr_matrix((data["data"], data["indices"], data["indptr"]), shape=tuple(data["shape"]))
    return accessions, concepts, matrix


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--concepts", type=Path, required=True)
    parser.add_argument("--decoded-validation", type=Path, required=True)
    parser.add_argument("--truth-cache", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if any(args.output.iterdir()):
        raise RuntimeError("rule-development output directory must be empty")
    concepts = [line.strip() for line in args.concepts.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(concepts) != 449 or len(set(concepts)) != 449:
        raise RuntimeError("expected exactly 449 unique concepts")
    tokenizer = T5Tokenizer.from_pretrained(str(args.tokenizer), legacy=True)
    rules = [encode_rule(rule_for(concept), tokenizer) for concept in concepts]
    truth_accessions, truth_concepts, truth = load_truth(args.truth_cache)
    if truth_concepts != concepts:
        raise RuntimeError("truth-cache concept order differs from official 449 order")
    truth_row = {accession: index for index, accession in enumerate(truth_accessions)}
    concept_col = {concept: index for index, concept in enumerate(concepts)}
    negation_ids = [tokenizer.encode(value, add_special_tokens=False) for value in NEGATIONS]
    uncertainty_ids = [tokenizer.encode(value, add_special_tokens=False) for value in UNCERTAINTY]
    registry = pattern_registry(rules)

    counts = {concept: Counter() for concept in concepts}
    examples = {concept: {"tp": [], "fp": [], "fn": []} for concept in concepts}
    dev_proteins = 0
    decoded_sha = hashlib.sha256()
    with gzip.open(args.decoded_validation, "rt", encoding="utf-8") as stream:
        for line in stream:
            decoded_sha.update(line.encode("utf-8"))
            record = json.loads(line)
            if record["partition"] != "mapping_dev20":
                continue
            dev_proteins += 1
            row_index = truth_row[record["accession"]]
            ids = record["content_token_ids"]
            all_matches = match_all_rules(registry, ids, tokenizer, negation_ids, uncertainty_ids)
            for rule_index, rule in enumerate(rules):
                concept = rule["concept"]
                if rule["evaluation_class"] == "not_text_evaluable":
                    continue
                matches = all_matches.get(rule_index, [])
                predicted = bool(matches)
                actual = bool(truth[row_index, concept_col[concept]])
                category = "tp" if predicted and actual else "fp" if predicted else "fn" if actual else "tn"
                counts[concept][category] += 1
                counts[concept]["uncertain_matches"] += int(any(match["uncertain"] for match in matches))
                if category in examples[concept] and len(examples[concept][category]) < 8:
                    examples[concept][category].append({
                        "accession": record["accession"], "matches": matches,
                        "generated_text": record["generated_text"],
                    })

    if dev_proteins != 4_169:
        raise RuntimeError(f"unexpected mapping-dev size: {dev_proteins}")
    rules_path = args.output / "concept_text_rules_v1_draft.json"
    atomic_json(rules_path, {"status": "draft_dev20_audited", "rules": rules})
    metrics_path = args.output / "dev20_rule_metrics.tsv"
    with metrics_path.open("w", encoding="utf-8", newline="") as stream:
        fields = ["concept", "concept_type", "evaluation_class", "patterns", "tp", "fp", "fn", "tn", "precision", "recall", "f1", "uncertain_matches"]
        writer = csv.DictWriter(stream, fieldnames=fields, delimiter="\t")
        writer.writeheader()
        for rule in rules:
            c = counts[rule["concept"]]
            tp, fp, fn = c["tp"], c["fp"], c["fn"]
            precision = tp / (tp + fp) if tp + fp else 0.0
            recall = tp / (tp + fn) if tp + fn else 0.0
            f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
            writer.writerow({
                "concept": rule["concept"], "concept_type": rule["concept_type"], "evaluation_class": rule["evaluation_class"],
                "patterns": len(rule["positive_patterns"]), "tp": tp, "fp": fp, "fn": fn, "tn": c["tn"],
                "precision": f"{precision:.8g}", "recall": f"{recall:.8g}", "f1": f"{f1:.8g}",
                "uncertain_matches": c["uncertain_matches"],
            })
    examples_path = args.output / "dev20_match_examples.json.gz"
    with gzip.open(examples_path, "wt", encoding="utf-8") as stream:
        json.dump(examples, stream, ensure_ascii=False, separators=(",", ":"))
    class_counts = Counter(rule["evaluation_class"] for rule in rules)
    evaluable = [rule for rule in rules if rule["evaluation_class"] != "not_text_evaluable"]
    mentioned = sum((counts[rule["concept"]]["tp"] + counts[rule["concept"]]["fp"]) > 0 for rule in evaluable)
    atomic_json(args.output / "dev20_audit_manifest.json", {
        "status": "draft_requires_semantic_review",
        "test_text_accessed": False,
        "concepts": len(rules),
        "evaluation_class_counts": dict(class_counts),
        "dev20_proteins": dev_proteins,
        "evaluable_concepts_with_at_least_one_match": mentioned,
        "rules_sha256": sha256(rules_path),
        "metrics_sha256": sha256(metrics_path),
        "examples_sha256": sha256(examples_path),
        "decoded_validation_file_sha256": sha256(args.decoded_validation),
        "decoded_validation_content_sha256": decoded_sha.hexdigest(),
        "protocol_sha256": sha256(args.protocol),
        "builder_sha256": sha256(Path(__file__).resolve()),
        "uses_only_mapping_dev20": True,
    })
    print(json.dumps(json.loads((args.output / "dev20_audit_manifest.json").read_text(encoding="utf-8")), indent=2))


if __name__ == "__main__":
    main()
