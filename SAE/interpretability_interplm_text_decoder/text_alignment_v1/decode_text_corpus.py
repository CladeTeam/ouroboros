"""Decode frozen generated-token corpora without weakening the text-test seal."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from transformers import T5Tokenizer


EXPECTED = {
    "validation": {
        "manifest_sha256": "6103a1b0a2f174d64b1d7e747be2baf5520543a22b7c5c957807a501663420c7",
        "proteins": 21_045,
    },
    "test": {
        "manifest_sha256": "09453e1d70c6a625052c3e4c5896c5596c724c2e2e4d141f1eb1ef8cc6de681f",
        "proteins": 20_897,
    },
}
PROTOCOL_STATUS = "frozen_before_validation_text_decode"
LOCK_STATUS = "text_rules_locked_before_test_decode"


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


def bucket(accession: str) -> int:
    material = f"text-alignment-v1|{accession}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(material).digest(), "big") % 5


def token_rows(path: Path, records: list[dict]) -> list[np.ndarray]:
    with np.load(path, allow_pickle=False) as data:
        ids = data["token_ids"]
        offsets = data["token_offsets"]
        if len(offsets) != len(records) + 1 or int(offsets[-1]) != len(ids):
            raise RuntimeError(f"invalid ragged token archive: {path}")
        return [ids[int(offsets[i]):int(offsets[i + 1])].astype(np.int64) for i in range(len(records))]


def verify_test_lock(path: Path, protocol_path: Path) -> dict:
    lock = json.loads(path.read_text(encoding="utf-8"))
    if lock.get("status") != LOCK_STATUS or lock.get("test_text_accessed") is not False:
        raise RuntimeError("test text decoding requires a complete pre-test text-rule lock")
    if lock.get("protocol_sha256") != sha256(protocol_path):
        raise RuntimeError("text-rule lock is bound to a different protocol")
    required = ("rules_sha256", "matcher_sha256", "validation_evaluation_sha256")
    if any(not lock.get(key) for key in required):
        raise RuntimeError("text-rule lock is missing required frozen artifacts")
    return lock


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=("validation", "test"), required=True)
    parser.add_argument("--tokens", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rule-lock", type=Path)
    args = parser.parse_args()

    protocol = json.loads(args.protocol.read_text(encoding="utf-8"))
    if protocol.get("status") != PROTOCOL_STATUS:
        raise RuntimeError("unexpected text-alignment protocol status")
    if args.split == "test":
        if args.rule_lock is None:
            raise RuntimeError("test semantic decoding is sealed until --rule-lock is supplied")
        verify_test_lock(args.rule_lock, args.protocol)

    manifest_path = args.tokens / "token_corpus_manifest.json"
    expected = EXPECTED[args.split]
    if sha256(manifest_path) != expected["manifest_sha256"]:
        raise RuntimeError("token corpus manifest hash mismatch")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("status") != "complete" or manifest.get("split") != args.split:
        raise RuntimeError("wrong or incomplete token corpus")
    if int(manifest.get("proteins", -1)) != expected["proteins"]:
        raise RuntimeError("unexpected protein count")

    args.output.mkdir(parents=True, exist_ok=True)
    output = args.output / f"{args.split}_generated_text.jsonl.gz"
    output_manifest = args.output / f"{args.split}_generated_text_manifest.json"
    if output.exists() or output_manifest.exists():
        raise RuntimeError("refusing to overwrite decoded text artifacts")

    tokenizer = T5Tokenizer.from_pretrained(str(args.tokenizer), legacy=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    proteins = 0
    content_tokens = 0
    eos_count = 0
    cap_count = 0
    bucket_counts = [0] * 5
    text_digest = hashlib.sha256()
    with gzip.open(temporary, "wt", encoding="utf-8", newline="\n") as stream:
        for entry in manifest["files"]:
            npz_path = args.tokens / entry["npz"]
            metadata_path = args.tokens / entry["metadata"]
            if sha256(npz_path) != entry["npz_sha256"] or sha256(metadata_path) != entry["metadata_sha256"]:
                raise RuntimeError(f"chunk hash mismatch: {npz_path}")
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            records = metadata["records"]
            rows = token_rows(npz_path, records)
            for record, ids in zip(records, rows):
                length = int(record["generated_tokens_including_eos"])
                content_length = int(record["content_tokens"])
                if len(ids) != length or content_length != length - int(bool(record["ended_with_eos"])):
                    raise RuntimeError(f"record length mismatch: {record['accession']}")
                content_ids = ids[:content_length].tolist()
                pieces = tokenizer.convert_ids_to_tokens(content_ids)
                text = tokenizer.decode(content_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
                part = bucket(record["accession"])
                if args.split == "validation":
                    partition = "mapping_dev20" if part == 0 else "validation_eval80"
                else:
                    partition = "test"
                payload = {
                    "accession": record["accession"],
                    "partition": partition,
                    "partition_bucket": part,
                    "content_token_ids": content_ids,
                    "token_pieces": pieces,
                    "generated_text": text,
                    "ended_with_eos": bool(record["ended_with_eos"]),
                    "hit_length_cap": bool(record["hit_length_cap"]),
                }
                line = json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n"
                stream.write(line)
                text_digest.update(line.encode("utf-8"))
                proteins += 1
                content_tokens += content_length
                eos_count += int(bool(record["ended_with_eos"]))
                cap_count += int(bool(record["hit_length_cap"]))
                bucket_counts[part] += 1
    os.replace(temporary, output)
    if proteins != expected["proteins"] or content_tokens != int(manifest["content_tokens"]):
        raise RuntimeError("decoded corpus totals differ from source manifest")
    atomic_json(output_manifest, {
        "status": "complete",
        "split": args.split,
        "test_text_accessed": args.split == "test",
        "proteins": proteins,
        "content_tokens": content_tokens,
        "ended_with_eos": eos_count,
        "hit_length_cap": cap_count,
        "partition_bucket_counts": bucket_counts,
        "mapping_dev20_proteins": bucket_counts[0] if args.split == "validation" else None,
        "validation_eval80_proteins": sum(bucket_counts[1:]) if args.split == "validation" else None,
        "jsonl_content_sha256": text_digest.hexdigest(),
        "output_sha256": sha256(output),
        "source_manifest_sha256": sha256(manifest_path),
        "protocol_sha256": sha256(args.protocol),
        "tokenizer_spiece_sha256": sha256(args.tokenizer / "spiece.model"),
        "decoder_script_sha256": sha256(Path(__file__).resolve()),
        "rule_lock_sha256": sha256(args.rule_lock) if args.rule_lock else None,
    })
    print(json.dumps(json.loads(output_manifest.read_text(encoding="utf-8")), indent=2))


if __name__ == "__main__":
    main()
