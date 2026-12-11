"""Exhaustive extraction of per-residue activation profiles for every candidate
showcase concept, from the sealed test split.

The activation recomputation used here is the one verified bit-for-bit against
the frozen locked-test table by showcase_00_verify.py (446/449 concepts exact;
the three that differ are amino-acid concepts excluded from this search).

For each candidate concept the script keeps the profiles of the top-K proteins
by maximum activation of that concept's locked feature, together with the
annotation mask and the amino-acid sequence, so that sequence-level and
structure-level pattern statistics can be computed afterwards without touching
the 11 GB cache again.

Background jobs do not survive in this environment, so shards are processed in
batches and the state is accumulated on disk.

    python showcase_01_extract.py --shards 25-33
    ... until no shards remain
"""

from __future__ import annotations

import argparse
import csv
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

from showcase_00_verify import LOCK, RUN, TEST_CACHE, find_weights, load_torch_state, read_tsv

ROOT = Path(__file__).resolve().parent
WORK = ROOT.parent
SOURCE_LABELS = WORK / "interplm_data/swissprot_50k"
FROZEN = ROOT / "results/locked_test/real/locked_test_concepts.tsv"
OUT = ROOT / "results/showcase_search"

TOP_K = 25                 # proteins kept per concept
MIN_TEST_F1 = 0.10         # candidate pool
TOP_PER_TYPE = 2           # plus this many per concept type regardless of F1


def concept_type(name: str) -> str:
    return name.split("_")[0]


def build_candidates() -> pd.DataFrame:
    frozen = pd.DataFrame(read_tsv(FROZEN))
    frozen["test_f1"] = frozen.test_f1.astype(float)
    frozen["aa_level"] = frozen.aa_level == "True"
    frozen["eligible"] = frozen.eligible_validation == "True"
    # Exclude only the 20 degenerate amino-acid-identity concepts, not the whole
    # aa_level class: the residue-level annotations (disulfide bonds, modified
    # residues, active sites) live there and are exactly the point-like cases
    # this search is looking for.
    frozen["is_amino_identity"] = frozen.concept.str.startswith("amino_acid_")
    frame = frozen[frozen.eligible & ~frozen.is_amino_identity].copy()
    frame["type"] = frame.concept.map(concept_type)
    frame["locked_feature"] = frame.locked_feature.astype(int)
    frame["locked_threshold"] = frame.locked_threshold.astype(float)
    frame["residue_level"] = frame.aa_level

    keep = frame.test_f1 >= MIN_TEST_F1
    for _, group in frame.groupby("type"):
        keep.loc[group.sort_values("test_f1", ascending=False).index[:TOP_PER_TYPE]] = True
    chosen = frame[keep].sort_values(["type", "test_f1"], ascending=[True, False])
    return chosen.reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--shards", type=str, default="")
    parser.add_argument("--batch", type=int, default=200_000)
    args = parser.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    candidates = build_candidates()
    candidates.to_csv(OUT / "candidate_concepts.tsv", sep="\t", index=False)

    concept_names = (TEST_CACHE / "concept_names.txt").read_text(encoding="utf-8").splitlines()
    index_of = {name: i for i, name in enumerate(concept_names)}
    col = np.asarray([index_of[c] for c in candidates.concept], dtype=np.int64)
    feat = candidates.locked_feature.to_numpy()
    thr = candidates.locked_threshold.to_numpy(dtype=np.float32)

    state = load_torch_state(RUN / "candidate.pt")
    centre, weight, bias = find_weights(state)
    maxima = np.load(LOCK / "validation_feature_maxima.npy", allow_pickle=False)
    unique, inverse = np.unique(feat, return_inverse=True)
    W = weight[unique]
    B = bias[unique].astype(np.float32)
    S = np.maximum(maxima[unique].astype(np.float32), 1e-12)

    store_path = OUT / "profiles_store.pkl"
    store: dict[str, list] = {}
    done: list[int] = []
    if store_path.exists():
        blob = pickle.loads(store_path.read_bytes())
        store, done = blob["store"], blob["done"]

    all_shards = json.loads((TEST_CACHE / "manifest.json").read_text(encoding="utf-8"))["source_shards"]
    if args.shards:
        lo, hi = (int(v) for v in args.shards.split("-"))
        todo = [s for s in all_shards if lo <= s <= hi and s not in done]
    else:
        todo = [s for s in all_shards if s not in done]

    for shard_id in todo:
        shard = TEST_CACHE / f"shard_{shard_id}"
        labels = sparse.load_npz(shard / "labels_instances.npz").tocsc()
        states = np.load(shard / "projected_fp16.npy", mmap_mode="r")
        proteins = pd.read_csv(shard / "proteins.tsv", sep="\t")
        source = pd.read_csv(SOURCE_LABELS / f"shard_{shard_id}/protein_data.tsv",
                             sep="\t", dtype=str).fillna("")

        activations = np.empty((states.shape[0], len(unique)), dtype=np.float32)
        for start in range(0, states.shape[0], args.batch):
            x = np.asarray(states[start:start + args.batch], dtype=np.float32) - centre
            activations[start:start + len(x)] = np.maximum(x @ W.T + B, 0.0) / S

        for ci, concept in enumerate(candidates.concept):
            column = labels[:, col[ci]].tocoo()
            if not len(column.data):
                continue
            rows = column.row
            act = activations[:, inverse[ci]]
            bucket = store.setdefault(concept, [])
            # restrict to proteins that carry this annotation
            starts = proteins.activation_start.to_numpy()
            ends = proteins.activation_end_exclusive.to_numpy()
            hit = np.unique(np.searchsorted(starts, rows, side="right") - 1)
            for pi in hit:
                a, b = int(starts[pi]), int(ends[pi])
                profile = act[a:b]
                peak = float(profile.max()) if len(profile) else 0.0
                if len(bucket) >= TOP_K and peak <= bucket[-1]["peak"]:
                    continue
                mask = np.zeros(b - a, dtype=bool)
                inst = np.zeros(b - a, dtype=np.int32)
                sel = (rows >= a) & (rows < b)
                mask[rows[sel] - a] = True
                inst[rows[sel] - a] = column.data[sel]
                entry = str(proteins.Entry.iloc[pi])
                sequence = str(source.iloc[int(proteins.source_protein_index.iloc[pi])]["Sequence"])
                bucket.append({
                    "entry": entry, "shard": int(shard_id), "peak": peak,
                    "activation": profile.astype(np.float16),
                    "annotation": mask, "instance": inst,
                    "sequence": sequence, "length": int(b - a),
                })
                bucket.sort(key=lambda r: -r["peak"])
                del bucket[TOP_K:]

        done.append(int(shard_id))
        store_path.write_bytes(pickle.dumps({"store": store, "done": sorted(done)}))
        print(json.dumps({"shard": int(shard_id), "concepts_with_profiles": len(store),
                          "done": len(done)}), flush=True)

    print(json.dumps({"accumulated": sorted(done),
                      "remaining": sorted(set(all_shards) - set(done)),
                      "candidates": int(len(candidates))}))


if __name__ == "__main__":
    main()
