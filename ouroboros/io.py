"""JSON input validation independent of the model runtime."""

import json
import re
from dataclasses import dataclass
from pathlib import Path

_RESIDUES = re.compile(r"[ACDEFGHIKLMNPQRSTVWYBXZJUO]+")


@dataclass(frozen=True)
class Sample:
    id: str
    seq: str = ""
    text: str = ""


def read_samples(path: Path, task: str = "prot2text") -> list[Sample]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list) or not data:
        raise ValueError("Input must be a non-empty JSON array of {id, seq, text} objects.")
    seen = set()
    samples = []
    for i, item in enumerate(data, 1):
        if not isinstance(item, dict) or not isinstance(item.get("id"), str) or not item["id"].strip():
            raise ValueError(f"Input row {i} requires a non-empty string id.")
        key = item["id"].strip()
        if key in seen:
            raise ValueError(f"Input row {i} duplicates id {key!r}.")
        raw = item.get("seq")
        seq = "".join(raw.split()).upper() if isinstance(raw, str) and raw.isascii() else ""
        if task in ("prot2text", "both") and not _RESIDUES.fullmatch(seq):
            raise ValueError(f"Input row {i} requires an amino-acid sequence in seq.")
        raw_text = item.get("text", "")
        text = raw_text.strip() if isinstance(raw_text, str) else ""
        if task in ("text2prot", "both") and not text:
            raise ValueError(f"Input row {i} requires a non-empty functional description in text.")
        seen.add(key)
        samples.append(Sample(key, seq, text))
    return samples
