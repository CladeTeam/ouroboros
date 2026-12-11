"""Summarize reconstruction/sparsity screening results without touching test data."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = []
    for metrics_path in sorted(args.run_dir.glob("*/metrics.json")):
        metrics = json.loads(metrics_path.read_text())
        if not metrics:
            continue
        final = metrics[-1]
        candidate = metrics_path.parent.name
        rows.append(
            {
                "candidate": candidate,
                "step": int(final["step"]),
                "fve": final["fve"],
                "l0": final["l0"],
                "loss": final["loss"],
                "reconstruction": final["reconstruction"],
                "l1": final["l1"],
                "learning_rate": final["lr"],
                "l1_scale": final["l1_scale"],
            }
        )
    rows.sort(key=lambda row: (-row["fve"], row["l0"]))
    output = args.run_dir / "technical_screen.tsv"
    with output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(rows, indent=2))
    print(output)


if __name__ == "__main__":
    main()
