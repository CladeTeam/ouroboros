#!/usr/bin/env python3
"""Nature-style overview of the frozen generated-text concept endpoint."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.transforms import ScaledTranslation

from audit_panel_alignment import require_matplotlib_panel_alignment


plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans', 'Liberation Sans']
plt.rcParams['svg.fonttype'] = 'none'
mpl.rcParams.update({
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
    "font.size": 6.5,
    "axes.titlesize": 7,
    "axes.labelsize": 6.5,
    "xtick.labelsize": 6,
    "ytick.labelsize": 6,
    "legend.fontsize": 6,
    "axes.linewidth": 0.7,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": False,
})

BLUE = "#3775BA"
VIOLET = "#9A4D8E"
TEAL = "#42949E"
NEUTRAL = "#B8B8B8"
DARK = "#333333"
LIGHT = "#E6E6E6"

HERE = Path(__file__).resolve().parent
ALIGN = HERE.parent
VAL = ALIGN / "validation_eval80_v1_1"
TEST = ALIGN / "test_text_evaluation_v1"
BRIDGE = ALIGN / "high_value_selection_v1" / "level3_feature_concept_text_bridge.tsv"
RULES = ALIGN / "frozen_rules_v1" / "concept_text_rules_v1_frozen.json"
OUT = HERE / "figures" / "level3_text_mapping_overview"


def panel_label(ax: plt.Axes, label: str) -> None:
    offset = ScaledTranslation(-8 / 72, 4 / 72, ax.figure.dpi_scale_trans)
    ax.text(0, 1, label, transform=ax.transAxes + offset, ha="left", va="bottom",
            fontsize=8, fontweight="bold")


def load_metrics(directory: Path, split: str) -> tuple[pd.DataFrame, dict]:
    manifest = json.loads((directory / "evaluation_manifest.json").read_text(encoding="utf-8"))
    frame = pd.read_csv(directory / "concept_text_metrics.tsv", sep="\t")
    frame["split"] = split
    return frame, manifest


def main() -> None:
    val, val_manifest = load_metrics(VAL, "Validation eval80")
    test, test_manifest = load_metrics(TEST, "Locked test")
    rules = json.loads(RULES.read_text(encoding="utf-8"))
    bridge = pd.read_csv(BRIDGE, sep="\t")
    high_concepts = set(bridge["concept"].astype(str))

    joined = val[["concept", "evaluation_class", "f1"]].rename(columns={"f1": "validation_f1"}).merge(
        test[["concept", "f1"]].rename(columns={"f1": "test_f1"}), on="concept", validate="one_to_one"
    )
    joined["high_value_activation_concept"] = joined["concept"].isin(high_concepts)
    joined.to_csv(HERE / "source_data_level3_concept_f1.tsv", sep="\t", index=False, lineterminator="\n")

    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.45), constrained_layout=False)
    fig.subplots_adjust(left=0.07, right=0.985, bottom=0.20, top=0.78, wspace=0.42)
    ax = axes[0]
    metrics = ["Precision", "Recall", "F1"]
    validation_values = [val_manifest["micro"][key] for key in ("precision", "recall", "f1")]
    test_values = [test_manifest["micro"][key] for key in ("precision", "recall", "f1")]
    x = np.arange(3)
    width = 0.34
    ax.bar(x - width / 2, validation_values, width, color=BLUE, label="Validation eval80")
    ax.bar(x + width / 2, test_values, width, color=VIOLET, label="Locked test")
    for offset, values in ((-width / 2, validation_values), (width / 2, test_values)):
        for xi, value in zip(x, values):
            ax.text(xi + offset, value + 0.025, f"{value:.2f}", ha="center", va="bottom", fontsize=5.5)
    ax.set_xticks(x, metrics)
    ax.set_ylim(0, 0.88)
    ax.set_ylabel("Micro score")
    ax.set_title("Explicit mentions are precise but rare", loc="left", fontweight="bold")
    ax.legend(loc="upper right", handlelength=1.2)
    panel_label(ax, "a")

    ax = axes[1]
    evaluable = joined[joined["evaluation_class"].ne("not_text_evaluable")]
    ordinary = evaluable[~evaluable["high_value_activation_concept"]]
    high = evaluable[evaluable["high_value_activation_concept"]]
    ax.scatter(ordinary["validation_f1"], ordinary["test_f1"], s=8, color=NEUTRAL,
               alpha=0.55, linewidths=0, rasterized=True, label=f"Other evaluable ({len(ordinary)})")
    ax.scatter(high["validation_f1"], high["test_f1"], s=13, color=TEAL,
               alpha=0.8, linewidths=0, label=f"High-value activation ({len(high)})")
    ax.plot([0, 1], [0, 1], color="#777777", lw=0.7, ls="--", zorder=0)
    ax.set_xlim(-0.03, 1.03)
    ax.set_ylim(-0.03, 1.03)
    ax.set_xlabel("Validation-eval80 text F1")
    ax.set_ylabel("Locked-test text F1")
    ax.set_title("Concept-level text F1 transfers", loc="left", fontweight="bold")
    ax.legend(loc="upper left", handletextpad=0.4)
    panel_label(ax, "b")

    ax = axes[2]
    both = int(bridge["has_literal_mention_both_splits"].sum())
    val_only = int((bridge["validation_has_literal_mention"] & ~bridge["test_has_literal_mention"]).sum())
    test_only = int((~bridge["validation_has_literal_mention"] & bridge["test_has_literal_mention"]).sum())
    neither = len(bridge) - both - val_only - test_only
    rule_counts = rules["class_counts"]
    top_segments = [421, 28]
    bottom_segments = [both, val_only, test_only, neither]
    top_colors = [BLUE, LIGHT]
    bottom_colors = [TEAL, VIOLET, "#E9A6A1", LIGHT]
    left = 0
    for value, color, label in zip(top_segments, top_colors, ["Text-evaluable\n421", "Not\n28"]):
        ax.barh(1, value / 449, left=left / 449, height=0.42, color=color, edgecolor="white", linewidth=0.5)
        if value >= 50:
            ax.text((left + value / 2) / 449, 1, label, ha="center", va="center", fontsize=5.5,
                    color="white" if color != LIGHT else DARK)
        left += value
    left = 0
    for value, color, label in zip(bottom_segments, bottom_colors, ["Both\n13", "Val.\n2", "Test\n0", "Neither\n66"]):
        ax.barh(0, value / 81, left=left / 81, height=0.42, color=color, edgecolor="white", linewidth=0.5)
        if value >= 5:
            ax.text((left + value / 2) / 81, 0, label, ha="center", va="center", fontsize=5.5,
                    color="white" if color != LIGHT else DARK)
        left += value
    ax.text(0.48, 0.50, "Validation only: 2; test only: 0", ha="center", va="center", fontsize=5.5, color=VIOLET)
    ax.set_xlim(0, 1.02)
    ax.set_yticks([0, 1], ["High-value\nrows (n=81)", "All rules\n(n=449)"])
    ax.set_xlabel("Fraction of concepts")
    ax.set_title("Protein-level links rarely become text links", loc="left", fontweight="bold")
    panel_label(ax, "c")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    require_matplotlib_panel_alignment(
        fig,
        axes=list(axes),
        panel_ids=["a", "b", "c"],
        row_groups=[["a", "b", "c"]],
        json_out=str(OUT) + ".alignment.json",
        overlay_svg=str(OUT) + ".alignment.svg",
        tolerance_pt=1.5,
        gutter_tolerance_pt=1.5,
        require_panel_labels=True,
        strict=True,
    )
    fig.savefig(str(OUT) + ".svg", bbox_inches="tight")
    fig.savefig(str(OUT) + ".pdf", bbox_inches="tight")
    fig.savefig(str(OUT) + ".png", dpi=300, bbox_inches="tight")
    fig.savefig(str(OUT) + ".tiff", dpi=600, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
