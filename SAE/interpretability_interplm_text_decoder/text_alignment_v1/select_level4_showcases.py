#!/usr/bin/env python3
"""Apply the frozen validation-only rule for main-report showcase rows."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=path.name, suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(payload, handle, indent=2, ensure_ascii=False)
            handle.write("\n")
        os.replace(tmp_name, path)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--validation-level4", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    protocol = json.loads(args.protocol.read_text(encoding="utf-8"))
    if protocol.get("status") != "frozen_before_validation_level4_results":
        raise RuntimeError("showcase selection protocol is not frozen")
    validation_manifest_path = args.validation_level4 / "manifest.json"
    validation_manifest = json.loads(validation_manifest_path.read_text(encoding="utf-8"))
    if (
        validation_manifest.get("status") != "complete"
        or validation_manifest.get("split") != "validation"
        or validation_manifest.get("validation_partition") != "mapping_eval80"
        or validation_manifest.get("selection_or_tuning_on_this_split") is not False
    ):
        raise RuntimeError("validation Level-4 analysis is incomplete")
    summary_path = args.validation_level4 / "feature_text_alignment_summary.tsv"
    if sha256(summary_path) != validation_manifest["outputs"][summary_path.name]:
        raise RuntimeError("validation Level-4 summary hash mismatch")
    frame = pd.read_csv(summary_path, sep="\t", na_values=["NA"])
    if len(frame) != 81:
        raise RuntimeError("expected all 81 frozen feature--concept rows")

    mandatory = protocol["mandatory_showcase"]
    mandatory_row = frame[
        frame["concept"].eq(mandatory["concept"])
        & frame["feature"].eq(int(mandatory["feature"]))
    ]
    if len(mandatory_row) != 1:
        raise RuntimeError("mandatory f2750/Domain_Carrier row is absent")
    mandatory_row = mandatory_row.assign(showcase_role="prespecified_f2750")

    candidates = frame[
        frame["truth_positive_phrase_occurrences"].ge(3)
        & frame["phrase_minus_background_median"].gt(0)
        & frame["mention_vs_omission_rank_biserial"].gt(0)
        & ~frame["feature"].eq(int(mandatory["feature"]))
    ].copy()
    candidates["_phrase_q"] = candidates["phrase_vs_background_q_bh"].fillna(np.inf)
    candidates["_mention_q"] = candidates["mention_vs_omission_q_bh"].fillna(np.inf)
    candidates.sort_values(
        ["_phrase_q", "_mention_q", "truth_positive_phrase_occurrences", "feature", "concept"],
        ascending=[True, True, False, True, True],
        inplace=True,
        kind="mergesort",
    )
    requested_positive = int(protocol["additional_positive_showcases"]["count"])
    candidates = candidates.drop_duplicates("feature", keep="first").head(requested_positive)
    # Do not relax the frozen scientific eligibility criteria when fewer rows
    # exist than the requested display count.  Preserve the shortfall in the
    # manifest instead of substituting a post-hoc, weaker example.
    positive_shortfall = max(0, requested_positive - len(candidates))
    candidates = candidates.drop(columns=["_phrase_q", "_mention_q"]).assign(showcase_role="validation_positive")

    boundary = frame[frame["correct_text_mention_proteins"].eq(0)].copy()
    boundary.sort_values(
        ["validation_locked_activation_f1", "feature", "concept"],
        ascending=[False, True, True],
        inplace=True,
        kind="mergesort",
    )
    if boundary.empty:
        raise RuntimeError("no boundary row satisfies the frozen zero-mention definition")
    boundary = boundary.head(1).assign(showcase_role="boundary_no_literal_mention")
    selected = pd.concat([mandatory_row, candidates, boundary], ignore_index=True)
    selected.insert(0, "showcase_order", np.arange(1, len(selected) + 1))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    selected.to_csv(args.output, sep="\t", index=False, lineterminator="\n", na_rep="NA")
    manifest = {
        "status": "locked_on_validation_eval80_before_level4_test_inspection",
        "test_level4_accessed": False,
        "showcase_rows": len(selected),
        "requested_additional_positive_showcases": requested_positive,
        "selected_additional_positive_showcases": len(candidates),
        "additional_positive_showcase_shortfall": positive_shortfall,
        "eligibility_relaxed_to_fill_shortfall": False,
        "protocol_sha256": sha256(args.protocol),
        "validation_level4_manifest_sha256": sha256(validation_manifest_path),
        "selector_sha256": sha256(Path(__file__).resolve()),
        "output": args.output.name,
        "output_sha256": sha256(args.output),
        "selected": selected[["showcase_order", "showcase_role", "concept", "feature"]].to_dict(orient="records"),
    }
    atomic_json(args.output.with_suffix(".manifest.json"), manifest)
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
