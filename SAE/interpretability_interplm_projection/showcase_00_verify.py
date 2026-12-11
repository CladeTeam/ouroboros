"""Reproduce the sealed locked-test metrics from the cached states and the SAE
checkpoint, without torch.

Everything downstream of this file (the showcase search) recomputes per-residue
feature activations. If that recomputation is not bit-for-bit faithful to the
evaluator that produced `results/locked_test/real/locked_test_concepts.tsv`,
nothing built on it can be trusted. So this script recomputes all 449 concepts
over the 25 sealed test shards with the frozen (feature, threshold) pairs and
diffs its own precision / instance-recall / F1 against the frozen table.

The checkpoint is read with a small numpy unpickler for the torch zip format, so
no torch install is needed on this machine.

Usage:
    python showcase_00_verify.py --inspect      # dump checkpoint structure only
    python showcase_00_verify.py                # full reproduction (slow)
"""

from __future__ import annotations

import argparse
import csv
import json
import pickle
import zipfile
from pathlib import Path

import numpy as np
from scipy import sparse

ROOT = Path(__file__).resolve().parent
RUN = ROOT / "runs/final_coverage_w10240_lr2e-4_l10.04"
LOCK = ROOT / "selection_locks/real"
TEST_CACHE = ROOT / "cache/test_full_real"
FROZEN = ROOT / "results/locked_test/real/locked_test_concepts.tsv"
OUT = ROOT / "results/showcase_search"

_DTYPES = {
    "FloatStorage": np.float32, "DoubleStorage": np.float64,
    "HalfStorage": np.float16, "LongStorage": np.int64,
    "IntStorage": np.int32, "ShortStorage": np.int16,
    "CharStorage": np.int8, "ByteStorage": np.uint8,
    "BoolStorage": np.bool_,
}


class _StorageType:
    def __init__(self, dtype):
        self.dtype = dtype


def _rebuild_tensor(storage, storage_offset, size, stride, *_rest):
    size = tuple(int(s) for s in size)
    if not size:
        return np.array(storage[storage_offset])
    if stride:
        strides = tuple(int(s) * storage.itemsize for s in stride)
        view = np.lib.stride_tricks.as_strided(storage[storage_offset:], size, strides)
    else:
        count = int(np.prod(size))
        view = storage[storage_offset:storage_offset + count].reshape(size)
    return np.array(view, copy=True)


def load_torch_state(path: Path) -> dict:
    """Read a torch .pt zip archive into plain numpy arrays."""
    archive = zipfile.ZipFile(path)
    prefix = archive.namelist()[0].split("/")[0]

    class Unpickler(pickle.Unpickler):
        def find_class(self, module, name):
            if module == "torch" and name in _DTYPES:
                return _StorageType(_DTYPES[name])
            if module == "torch._utils" and name == "_rebuild_tensor_v2":
                return _rebuild_tensor
            if module == "torch._utils" and name == "_rebuild_parameter":
                return lambda data, *_: data
            if module == "torch" and name == "Tensor":
                return object
            return super().find_class(module, name)

        def persistent_load(self, saved_id):
            assert saved_id[0] == "storage", saved_id[0]
            storage_type, key = saved_id[1], saved_id[2]
            raw = archive.read(f"{prefix}/data/{key}")
            return np.frombuffer(raw, dtype=storage_type.dtype)

    with archive.open(f"{prefix}/data.pkl") as stream:
        return Unpickler(stream).load()


def describe(obj, indent=0, key="<root>"):
    pad = "  " * indent
    if isinstance(obj, dict):
        print(f"{pad}{key}: dict({len(obj)})")
        for k, v in list(obj.items())[:40]:
            describe(v, indent + 1, str(k))
    elif isinstance(obj, np.ndarray):
        print(f"{pad}{key}: array{obj.shape} {obj.dtype}")
    elif isinstance(obj, (list, tuple)):
        print(f"{pad}{key}: {type(obj).__name__}({len(obj)})")
    else:
        text = repr(obj)
        print(f"{pad}{key}: {type(obj).__name__} {text[:90]}")


def find_weights(state: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (decoder_centre b_dec, encoder weight, encoder bias)."""
    flat = state
    for candidate in ("model", "state_dict", "module"):
        if isinstance(flat, dict) and candidate in flat and isinstance(flat[candidate], dict):
            flat = flat[candidate]
    def grab(*names):
        for name in names:
            for key, value in flat.items():
                if key.split(".")[-2:] == name.split(".")[-2:] or key == name:
                    return np.asarray(value, dtype=np.float32)
        raise KeyError(f"none of {names} in {list(flat)[:12]}")
    return grab("bias"), grab("encoder.weight"), grab("encoder.bias")


def read_tsv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--inspect", action="store_true")
    parser.add_argument("--batch", type=int, default=200_000)
    parser.add_argument("--shards", type=str, default="",
                        help="inclusive range a-b; background jobs do not survive here, "
                             "so the 25 sealed shards are accumulated across calls")
    parser.add_argument("--finalize", action="store_true")
    args = parser.parse_args()

    state = load_torch_state(RUN / "candidate.pt")
    if args.inspect:
        describe(state)
        centre, weight, bias = find_weights(state)
        print(f"\nb_dec {centre.shape}  W_enc {weight.shape}  b_enc {bias.shape}")
        return

    OUT.mkdir(parents=True, exist_ok=True)
    centre, weight, bias = find_weights(state)
    rows = read_tsv(LOCK / "locked_feature_concept_threshold.tsv")
    concept_names = (TEST_CACHE / "concept_names.txt").read_text(encoding="utf-8").splitlines()
    assert [r["concept"] for r in rows] == concept_names, "concept order mismatch"

    features = np.asarray([int(r["feature"]) for r in rows], dtype=np.int64)
    thresholds = np.asarray([float(r["threshold"]) for r in rows], dtype=np.float32)
    aa_level = np.asarray([r["aa_level"] == "True" for r in rows])
    maxima = np.load(LOCK / "validation_feature_maxima.npy", allow_pickle=False)
    unique, inverse = np.unique(features, return_inverse=True)

    W = weight[unique]                                  # (U, 1024)
    B = bias[unique].astype(np.float32)                 # (U,)
    S = np.maximum(maxima[unique].astype(np.float32), 1e-12)

    n = len(rows)
    positive_residues = np.zeros(n, dtype=np.int64)
    positive_instances = np.zeros(n, dtype=np.int64)
    tp_total = np.zeros(n, dtype=np.int64)
    fp_total = np.zeros(n, dtype=np.int64)
    instance_tp = np.zeros(n, dtype=np.int64)

    accum_path = OUT / "verification_accumulator.npz"
    done: list[int] = []
    if accum_path.exists():
        saved = np.load(accum_path)
        positive_residues = saved["positive_residues"].copy()
        positive_instances = saved["positive_instances"].copy()
        tp_total = saved["tp_total"].copy()
        fp_total = saved["fp_total"].copy()
        instance_tp = saved["instance_tp"].copy()
        done = [int(x) for x in saved["done"]]

    all_shards = json.loads((TEST_CACHE / "manifest.json").read_text(encoding="utf-8"))["source_shards"]
    if args.shards:
        lo, hi = (int(v) for v in args.shards.split("-"))
        shards = [s for s in all_shards if lo <= s <= hi and s not in done]
    elif args.finalize:
        shards = []
        missing = sorted(set(all_shards) - set(done))
        if missing:
            raise SystemExit(f"cannot finalize, shards still missing: {missing}")
    else:
        shards = [s for s in all_shards if s not in done]

    for shard_id in shards:
        shard = TEST_CACHE / f"shard_{shard_id}"
        labels = sparse.load_npz(shard / "labels_instances.npz").tocsr()
        states = np.load(shard / "projected_fp16.npy", mmap_mode="r")
        predictions = np.empty((states.shape[0], n), dtype=bool)
        for start in range(0, states.shape[0], args.batch):
            x = np.asarray(states[start:start + args.batch], dtype=np.float32) - centre
            f = np.maximum(x @ W.T + B, 0.0) / S
            predictions[start:start + len(x)] = f[:, inverse] > thresholds
        binary = labels.copy().astype(np.int8)
        binary.data[:] = 1
        positives = np.asarray(binary.sum(axis=0)).ravel().astype(np.int64)
        tps = np.asarray(binary.multiply(predictions).sum(axis=0)).ravel().astype(np.int64)
        positive_residues += positives
        tp_total += tps
        fp_total += predictions.sum(axis=0, dtype=np.int64) - tps
        instance_tp[aa_level] += tps[aa_level]
        positive_instances[aa_level] += positives[aa_level]
        for concept in np.flatnonzero(~aa_level):
            column = labels.getcol(int(concept)).tocoo()
            if not len(column.data):
                continue
            positive_instances[concept] += len(np.unique(column.data))
            instance_tp[concept] += len(np.unique(column.data[predictions[column.row, concept]]))
        done.append(int(shard_id))
        np.savez(accum_path, positive_residues=positive_residues,
                 positive_instances=positive_instances, tp_total=tp_total,
                 fp_total=fp_total, instance_tp=instance_tp,
                 done=np.asarray(sorted(done), dtype=np.int64))
        print(json.dumps({"shard": int(shard_id), "residues": int(labels.shape[0]),
                          "done": len(done)}), flush=True)

    if not args.finalize:
        print(json.dumps({"accumulated_shards": sorted(done),
                          "remaining": sorted(set(all_shards) - set(done))}))
        return

    precision = np.divide(tp_total, tp_total + fp_total,
                          out=np.zeros(n), where=(tp_total + fp_total) > 0)
    recall = np.divide(instance_tp, positive_instances,
                       out=np.zeros(n), where=positive_instances > 0)
    f1 = np.divide(2 * precision * recall, precision + recall,
                   out=np.zeros(n), where=(precision + recall) > 0)

    frozen = {r["concept"]: r for r in read_tsv(FROZEN)}
    diffs = []
    for i, row in enumerate(rows):
        ref = frozen[row["concept"]]
        diffs.append({
            "concept": row["concept"],
            "recomputed_precision": precision[i], "frozen_precision": float(ref["test_precision"]),
            "recomputed_recall": recall[i], "frozen_recall": float(ref["test_domain_recall"]),
            "recomputed_f1": f1[i], "frozen_f1": float(ref["test_f1"]),
        })
    frame = __import__("pandas").DataFrame(diffs)
    for metric in ("precision", "recall", "f1"):
        frame[f"abs_diff_{metric}"] = (frame[f"recomputed_{metric}"]
                                       - frame[f"frozen_{metric}"]).abs()
    frame.to_csv(OUT / "verification_locked_test.tsv", sep="\t", index=False)

    summary = {
        "concepts": int(n),
        "max_abs_diff_precision": float(frame.abs_diff_precision.max()),
        "max_abs_diff_recall": float(frame.abs_diff_recall.max()),
        "max_abs_diff_f1": float(frame.abs_diff_f1.max()),
        "concepts_with_f1_diff_above_1e-9": int((frame.abs_diff_f1 > 1e-9).sum()),
        "verdict": "reproduced" if frame.abs_diff_f1.max() < 1e-6 else "MISMATCH",
    }
    (OUT / "verification_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
