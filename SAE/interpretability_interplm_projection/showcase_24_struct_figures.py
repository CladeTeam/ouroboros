"""Context + zoom structure figures: two panels and nothing else.

The panels carry only what has to sit on top of the structure — the residue
labels, the bonds, the zinc ions and the leader lines. Title, legend and
caption are deliberately absent: they belong to the figure caption written in
the layout program, and putting them here would mean maintaining the same
sentence in two places.

ChimeraX rendered the two views and exported its orthographic camera, so a
residue's pixel position in each image is an exact affine function of its
scene coordinates. Everything drawn here is therefore vector geometry placed
from the coordinates rather than by eye, and can be moved or reworded in
Illustrator without re-rendering.

Every distance printed is a chemically meaningful one, computed by measure():

  * for a disulfide, the sulfur-sulfur bond length, not the C-alpha separation;
  * for a zinc site, the distance from each ligand atom to the ion.

An AlphaFold model contains no metal, so the ion is placed at the centroid of
the four ligand atoms that bind it. The spread of the ligand-to-centroid
distances is what shows the site is a real tetrahedral site rather than four
residues that happen to be nearby: a genuine site returns 2.0-2.6 A for all
four ligands, the Zn-S and Zn-N coordination distance.

Companion files, written next to each figure:
  <name>__source_data.tsv   every number the panel prints
  structure_geometry.json   the full measurement
"""

from __future__ import annotations

import json
from itertools import combinations
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Circle, Rectangle
from scipy.stats import mannwhitneyu

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results/showcase_search"
PANELS = OUT / "struct_panels"
FIGS = OUT / "figures_tier_a"
MM = 1 / 25.4

INK, GRID = "#2B2B2B", "#E4E7EA"
PURPLE, BLUE, MAGENTA, TEAL = "#6A4C9C", "#1F78B4", "#C2185B", "#00796B"
GREY, RUST = "#7A8290", "#B0441F"
SULFUR, SULFUR_EDGE, ZINC = "#E8C547", "#8A6D12", "#6E7B8B"

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
    "svg.fonttype": "none", "pdf.fonttype": 42,
    "figure.facecolor": "white", "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02, "mathtext.default": "regular",
    "agg.path.chunksize": 10000,
    # keep the two panels as two separate images: matplotlib otherwise
    # flattens every image in the figure into one raster, and that composite
    # is resampled to the vector backend's nominal dpi, which throws the
    # structure renders away (496 px for the whole figure).
    "image.composite_image": False,
})

# The vector backends rasterise an embedded image at the figure dpi, so this
# is what decides how much of the 3200 px ChimeraX render survives into the
# SVG and the PDF. At 1000 dpi the 80 mm zoom panel embeds at ~3150 px, i.e.
# essentially the native render.
VECTOR_DPI = 1000

RECORDS = {(r["case"], r["view"]): r
           for r in json.loads((PANELS / "camera_records.json").read_text())["records"]}

SS_MAX = 2.5        # a sulfur-sulfur covalent bond


# =============================================================================
# measurement
# =============================================================================
def _atoms(entry):
    rows = []
    for line in (OUT / "structures" / f"{entry}.pdb").read_text().splitlines():
        if line.startswith("ATOM"):
            rows.append((int(line[22:26]), line[17:20].strip(),
                         line[12:16].strip(), float(line[30:38]),
                         float(line[38:46]), float(line[46:54]),
                         float(line[60:66])))
    return pd.DataFrame(rows, columns=["resnum", "resname", "atom",
                                       "x", "y", "z", "bfac"])


def atom_xyz(entry, resnum, name):
    a = _atoms(entry)
    hit = a[(a.resnum == resnum) & (a.atom == name)]
    if hit.empty:
        raise KeyError(f"{entry} {resnum} {name}")
    return hit[["x", "y", "z"]].to_numpy(dtype=float)[0]


def _site(entry, ligands, label):
    pts = np.vstack([atom_xyz(entry, n, a) for n, a in ligands])
    centre = pts.mean(axis=0)
    d = np.linalg.norm(pts - centre, axis=1)
    pw = [float(np.linalg.norm(pts[i] - pts[j]))
          for i, j in combinations(range(len(pts)), 2)]
    return {"label": label,
            "ligands": [{"resnum": int(n), "atom": a, "to_centre": float(t)}
                        for (n, a), t in zip(ligands, d)],
            "centre": [float(v) for v in centre],
            "to_centre_min": float(d.min()), "to_centre_max": float(d.max()),
            "pairwise_min": float(min(pw)), "pairwise_max": float(max(pw))}


def measure():
    out = {}

    ss = pd.read_csv(OUT / "disulfide_SS_distances.tsv", sep="\t")
    ss["annotated"] = ss.bonded
    ss["formed"] = ss.ss <= SS_MAX
    formed, other = ss[ss.formed], ss[~ss.formed]
    u, p = mannwhitneyu(formed.ss, other.ss, alternative="less")
    out["disulfide"] = {
        "entry": "Q9SUV6", "chains": int(ss.entry.nunique()),
        "annotated_pairs": int(ss.annotated.sum()),
        "formed_pairs": int(ss.formed.sum()),
        "annotated_and_formed": int((ss.annotated & ss.formed).sum()),
        "median_ss_formed": float(formed.ss.median()),
        "median_ss_other": float(other.ss.median()),
        "n_other_pairs": int(len(other)),
        "mannwhitney_u": float(u), "mannwhitney_p": float(p),
        "median_gap_formed": float(formed.seq_gap.median()),
        "pairs_Q9SUV6": [
            {"a": int(r.a), "b": int(r.b), "ss": float(r.ss),
             "gap": int(r.seq_gap), "annotated": bool(r.annotated),
             "formed": bool(r.formed)}
            for r in ss[(ss.entry == "Q9SUV6")
                        & (ss.formed | ss.annotated)].itertuples()]}

    s1 = _site("Q923T7", [(29, "SG"), (32, "SG"), (49, "SG"), (52, "SG")], "I")
    s2 = _site("Q923T7", [(44, "SG"), (46, "ND1"), (77, "SG"), (80, "SG")], "II")
    out["ring"] = {
        "entry": "Q923T7", "sites": [s1, s2],
        "free_cysteines": [
            {"resnum": n,
             "to_site_I": float(np.linalg.norm(atom_xyz("Q923T7", n, "SG")
                                               - np.array(s1["centre"]))),
             "to_site_II": float(np.linalg.norm(atom_xyz("Q923T7", n, "SG")
                                                - np.array(s2["centre"])))}
            for n in (56, 73)],
        "site_centre_separation": float(np.linalg.norm(
            np.array(s1["centre"]) - np.array(s2["centre"])))}

    a = _site("Q0JB88", [(146, "SG"), (149, "SG"), (205, "SG"), (208, "SG")], "A")
    b = _site("Q0JB88", [(162, "SG"), (165, "SG"), (189, "SG"), (192, "SG")], "B")
    motifs = {"M1": (146, 149), "M2": (162, 165), "M3": (189, 192), "M4": (205, 208)}
    out["crtype"] = {
        "entry": "Q0JB88", "sites": [a, b],
        "motifs": {k: {"first": f, "second": t,
                       "sg_sg": float(np.linalg.norm(atom_xyz("Q0JB88", f, "SG")
                                                     - atom_xyz("Q0JB88", t, "SG")))}
                   for k, (f, t) in motifs.items()},
        "site_centre_separation": float(np.linalg.norm(
            np.array(a["centre"]) - np.array(b["centre"]))),
        "pairing": {"A": ["M1", "M4"], "B": ["M2", "M3"]}}

    (OUT / "structure_geometry.json").write_text(json.dumps(out, indent=2))
    return out


GEOM = measure()


# =============================================================================
# drawing
# =============================================================================
def project(record, xyz):
    M = np.asarray(record["camera_inverse"], dtype=float)
    cam = np.asarray(xyz, dtype=float).reshape(-1, 3) @ M[:, :3].T + M[:, 3]
    S, w = record["image_size"], record["field_width"]
    return np.column_stack([(cam[:, 0] / w + 0.5) * S,
                            (0.5 - cam[:, 1] / w) * S])


class Panel:
    """Places a render in millimetre space and converts scene coords to mm."""

    def __init__(self, ax, record, x0, y0, size, crop_pad=70):
        self.ax, self.record = ax, record
        img = plt.imread(PANELS / record["image"])
        alpha = img[:, :, 3]
        rows = np.flatnonzero(alpha.max(axis=1) > 0.02)
        cols = np.flatnonzero(alpha.max(axis=0) > 0.02)
        c0, r0, c1, r1 = int(cols[0]), int(rows[0]), int(cols[-1]), int(rows[-1])
        side = max(c1 - c0, r1 - r0) + 2 * crop_pad
        self.c0 = max((c0 + c1) / 2 - side / 2, 0)
        self.r0 = max((r0 + r1) / 2 - side / 2, 0)
        self.side = side
        crop = img[int(self.r0):int(self.r0 + side),
                   int(self.c0):int(self.c0 + side)]
        ax.imshow(crop, extent=(x0, x0 + size, y0, y0 + size), zorder=2,
                  interpolation="antialiased", resample=False)
        self.x0, self.y0, self.size = x0, y0, size

    def mm(self, xyz):
        px = project(self.record, xyz)
        u = (px[:, 0] - self.c0) / self.side
        v = (px[:, 1] - self.r0) / self.side
        return np.column_stack([self.x0 + u * self.size,
                                self.y0 + (1 - v) * self.size])

    def one(self, xyz):
        return self.mm(xyz)[0]

    def frame(self, colour=GRID):
        self.ax.add_patch(Rectangle((self.x0, self.y0), self.size, self.size,
                                    facecolor="none", edgecolor=colour,
                                    linewidth=0.5, zorder=4))


def leader(ax, targets_mm, label_xy, label, colour, fontsize=5.2, bold=False):
    targets_mm = np.atleast_2d(targets_mm)
    anchor = targets_mm.mean(axis=0)
    ax.plot([anchor[0], label_xy[0]], [anchor[1], label_xy[1]], color=colour,
            lw=0.5, zorder=6, solid_capstyle="round", alpha=0.9)
    for x, y in targets_mm:
        ax.plot([x], [y], marker="o", ms=1.9, markerfacecolor="white",
                markeredgecolor=colour, markeredgewidth=0.7, zorder=7)
    ax.text(label_xy[0] + 0.9, label_xy[1], label, fontsize=fontsize,
            ha="left", va="center", color=colour, linespacing=1.45, zorder=8,
            fontweight="bold" if bold else "normal")


def place_labels(ax, specs, x, top, bottom, fontsize=5.2):
    """Lay labels down the right margin in the order their anchors appear, so
    the leaders fan out instead of crossing."""
    ordered = sorted(specs,
                     key=lambda s: -np.atleast_2d(s["targets"])[:, 1].mean())
    slots = ([top] if len(ordered) == 1
             else list(np.linspace(top, bottom, len(ordered))))
    for spec, y in zip(ordered, slots):
        leader(ax, spec["targets"], (x, y), spec["label"], spec["colour"],
               fontsize=fontsize, bold=spec.get("bold", False))


def disulfide_link(ax, a_mm, b_mm):
    """A sulfur-sulfur bond, drawn the way a bond is drawn: a short solid rod
    in sulfur yellow with a dark casing."""
    for lw, colour in ((2.5, SULFUR_EDGE), (1.6, SULFUR)):
        ax.plot([a_mm[0], b_mm[0]], [a_mm[1], b_mm[1]], color=colour, lw=lw,
                zorder=5, solid_capstyle="round")


def zinc_site(ax, panel, centre_xyz, ligand_xyz, colour):
    """The ion and its four coordination bonds."""
    c = panel.one(centre_xyz)
    for xyz in ligand_xyz:
        p = panel.one(xyz)
        ax.plot([c[0], p[0]], [c[1], p[1]], color="white", lw=1.6, zorder=5,
                alpha=0.75, solid_capstyle="round")
        ax.plot([c[0], p[0]], [c[1], p[1]], color=colour, lw=0.8,
                ls=(0, (1.5, 1.1)), zorder=6)
    ax.plot([c[0]], [c[1]], marker="o", ms=7.6, markerfacecolor=ZINC,
            markeredgecolor="white", markeredgewidth=1.0, zorder=8)
    ax.text(c[0], c[1], "Zn", fontsize=4.1, ha="center", va="center",
            color="white", fontweight="bold", zorder=9)
    return c


def zoom_circle(ax, panel, xyz_list, colour=INK, scale=1.5):
    pts = panel.mm(np.vstack(xyz_list))
    centre = pts.mean(axis=0)
    radius = max(np.linalg.norm(pts - centre, axis=1).max() * scale, 2.5)
    ax.add_patch(Circle(centre, radius, facecolor="none", edgecolor=colour,
                        linewidth=0.7, linestyle=(0, (2.5, 1.8)), zorder=6))


def new_figure():
    fig = plt.figure(figsize=(W * MM, H * MM))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")
    return fig, ax


def source_data(name, rows):
    FIGS.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(FIGS / f"{name}__source_data.tsv",
                              sep="\t", index=False)


def save(fig, name):
    FIGS.mkdir(parents=True, exist_ok=True)
    for ext, dpi in (("svg", VECTOR_DPI), ("pdf", VECTOR_DPI), ("png", 900)):
        fig.savefig(FIGS / f"{name}.{ext}", dpi=dpi)
    plt.close(fig)
    print(f"  wrote {name}")


W, H = 170, 88
# the context inset sits top-left, its upper edge flush with the zoom panel
ZOOM_X, ZOOM_Y, ZOOM_S = 48, 4, 80
CTX_S = 42
CTX_X, CTX_Y = 2, ZOOM_Y + ZOOM_S - CTX_S
LABEL_X = 130.5


# =============================================================================
# S1 -- disulfide bonds
# =============================================================================
def fig_disulfide():
    d = GEOM["disulfide"]
    sg = {r: atom_xyz("Q9SUV6", r, "SG")
          for r in (46, 57, 69, 70, 83, 85, 106, 114)}
    fig, ax = new_figure()

    left = Panel(ax, RECORDS[("disulfide_Q9SUV6", "context")],
                 CTX_X, CTX_Y, CTX_S)
    left.frame()
    zoom_circle(ax, left, list(sg.values()))

    right = Panel(ax, RECORDS[("disulfide_Q9SUV6", "zoom")],
                  ZOOM_X, ZOOM_Y, ZOOM_S)
    right.frame()

    by_pair = {(p["a"], p["b"]): p for p in d["pairs_Q9SUV6"]}
    specs = []
    for a, b, colour in ((57, 69, BLUE), (70, 106, MAGENTA),
                         (46, 83, PURPLE), (85, 114, TEAL)):
        pa, pb = right.one(sg[a]), right.one(sg[b])
        disulfide_link(ax, pa, pb)
        rec = by_pair[(a, b)]
        specs.append({"targets": np.vstack([pa, pb]), "colour": colour,
                      "bold": True,
                      "label": (f"C{a}–C{b}\nS–S {rec['ss']:.2f} Å"
                                f" · {rec['gap']} aa apart")})
    place_labels(ax, specs, LABEL_X, 74, 14)

    source_data("S1_disulfide_structure_Q9SUV6", [
        {"entry": "Q9SUV6", "cys_a": p["a"], "cys_b": p["b"],
         "sulfur_sulfur_A": round(p["ss"], 3), "sequence_gap": p["gap"],
         "annotated_in_uniprot": p["annotated"], "bonded_in_model": p["formed"],
         "drawn_in_figure": (p["a"], p["b"]) in
                            {(57, 69), (70, 106), (46, 83), (85, 114)}}
        for p in sorted(d["pairs_Q9SUV6"], key=lambda r: (r["a"], r["b"]))])
    save(fig, "S1_disulfide_structure_Q9SUV6")


# =============================================================================
# S2 -- RING-type zinc finger, the cross-brace
# =============================================================================
def fig_ring():
    g = GEOM["ring"]
    s1, s2 = g["sites"]
    lig1 = [atom_xyz("Q923T7", l["resnum"], l["atom"]) for l in s1["ligands"]]
    lig2 = [atom_xyz("Q923T7", l["resnum"], l["atom"]) for l in s2["ligands"]]
    free = {f["resnum"]: f for f in g["free_cysteines"]}
    fig, ax = new_figure()

    left = Panel(ax, RECORDS[("ring_Q923T7", "context")], CTX_X, CTX_Y, CTX_S)
    left.frame()
    zoom_circle(ax, left, lig1 + lig2)

    right = Panel(ax, RECORDS[("ring_Q923T7", "zoom")], ZOOM_X, ZOOM_Y, ZOOM_S)
    right.frame()
    zinc_site(ax, right, s1["centre"], lig1, PURPLE)
    zinc_site(ax, right, s2["centre"], lig2, BLUE)

    def names(site):
        return ", ".join(("C" if l["atom"] == "SG" else "H") + str(l["resnum"])
                         for l in site["ligands"])

    specs = [
        {"targets": np.vstack([right.one(p) for p in lig1]), "colour": PURPLE,
         "bold": True,
         "label": (f"site I — {names(s1)}\nligand to ion "
                   f"{s1['to_centre_min']:.2f}–{s1['to_centre_max']:.2f} Å")},
        {"targets": np.vstack([right.one(p) for p in lig2]), "colour": BLUE,
         "bold": True,
         "label": (f"site II — {names(s2)}\nligand to ion "
                   f"{s2['to_centre_min']:.2f}–{s2['to_centre_max']:.2f} Å")},
        {"targets": np.vstack([right.one(atom_xyz("Q923T7", r, "SG"))
                               for r in (56, 73)]), "colour": MAGENTA,
         "label": (f"C56, C73 — free cysteines\n"
                   f"{free[56]['to_site_I']:.1f} Å and "
                   f"{free[73]['to_site_II']:.1f} Å from the nearest ion")},
        {"targets": right.mm(atom_xyz("Q923T7", 46, "ND1")), "colour": GREY,
         "label": "H46 — the one non-cysteine ligand,\nbelow threshold"},
    ]
    place_labels(ax, specs, LABEL_X, 77, 12)

    source_data("S2_ring_structure_Q923T7",
                [{"entry": "Q923T7", "site": s["label"], "residue": l["resnum"],
                  "atom": l["atom"],
                  "ligand_to_ion_A": round(l["to_centre"], 3),
                  "role": "zinc ligand"}
                 for s in (s1, s2) for l in s["ligands"]]
                + [{"entry": "Q923T7", "site": "none", "residue": f["resnum"],
                    "atom": "SG",
                    "ligand_to_ion_A": round(min(f["to_site_I"],
                                                 f["to_site_II"]), 3),
                    "role": "free cysteine, distance to nearest ion"}
                   for f in g["free_cysteines"]])
    save(fig, "S2_ring_structure_Q923T7")


# =============================================================================
# S3 -- CR-type zinc finger, four CxxC motifs into two sites
# =============================================================================
def fig_crtype():
    g = GEOM["crtype"]
    sa, sb = g["sites"]
    motifs = g["motifs"]
    liga = [atom_xyz("Q0JB88", l["resnum"], l["atom"]) for l in sa["ligands"]]
    ligb = [atom_xyz("Q0JB88", l["resnum"], l["atom"]) for l in sb["ligands"]]
    fig, ax = new_figure()

    left = Panel(ax, RECORDS[("crtype_Q0JB88", "context")], CTX_X, CTX_Y, CTX_S)
    left.frame()
    zoom_circle(ax, left, liga + ligb)
    leader(ax, left.one(atom_xyz("Q0JB88", 413, "SG")), (CTX_X + 13, 38.5),
           "C413", RUST, fontsize=5.0, bold=True)

    right = Panel(ax, RECORDS[("crtype_Q0JB88", "zoom")], ZOOM_X, ZOOM_Y, ZOOM_S)
    right.frame()
    zinc_site(ax, right, sa["centre"], liga, PURPLE)
    zinc_site(ax, right, sb["centre"], ligb, TEAL)

    specs = [
        {"targets": np.vstack([right.one(p) for p in liga]), "colour": PURPLE,
         "bold": True,
         "label": ("site A — motif 1 + motif 4\nC146, C149, C205, C208\n"
                   f"ligand to ion {sa['to_centre_min']:.2f}–"
                   f"{sa['to_centre_max']:.2f} Å")},
        {"targets": np.vstack([right.one(p) for p in ligb]), "colour": TEAL,
         "bold": True,
         "label": ("site B — motif 2 + motif 3\nC162, C165, C189, C192\n"
                   f"ligand to ion {sb['to_centre_min']:.2f}–"
                   f"{sb['to_centre_max']:.2f} Å")},
    ]
    place_labels(ax, specs, LABEL_X, 64, 22)

    motif_of = {r: m for m, v in motifs.items()
                for r in (v["first"], v["second"])}
    source_data("S3_crtype_structure_Q0JB88",
                [{"entry": "Q0JB88", "site": s["label"],
                  "motif": motif_of[l["resnum"]], "residue": l["resnum"],
                  "atom": l["atom"],
                  "ligand_to_ion_A": round(l["to_centre"], 3),
                  "motif_sg_sg_A": round(motifs[motif_of[l["resnum"]]]["sg_sg"], 3)}
                 for s in (sa, sb) for l in s["ligands"]])
    save(fig, "S3_crtype_structure_Q0JB88")


def main() -> None:
    print("structure figures:")
    fig_disulfide()
    fig_ring()
    fig_crtype()


if __name__ == "__main__":
    main()
