"""Vector annotation on the veil renders, as two separate sets of panels.

Takes the render set as its one argument (default `final_veilBlue`); the panels
are written beside the renders it was pointed at, so the grey-bodied set and
the pale-blue set can both exist without either being overwritten.

Set 1  `01_context_and_zoom/`
       Per case, two panels written as two independent figures: the complete
       model with a dashed box marking exactly what the zoom shows, and the
       zoom itself carrying the annotation -- the zinc sites, the disulfide
       bonds, the residues that are positive but bind nothing.

Set 2  `02_annotated_on_context/`
       One panel per case: the same annotation placed directly on the complete
       model, no zoom at all. Worth having side by side with set 1, because
       which one works depends on how much room the layout leaves, and that is
       not decidable in the abstract.

The complete model means complete: nothing is hidden in either set, disordered
regions included. Every leader is placed by projecting the atom's own scene
coordinate through the orthographic camera ChimeraX exported, so a label points
at the atom it names; the projection was checked to 0.000 px before any of this
was drawn. Every distance printed comes from structure_geometry.json, read at
run time, so no number in a panel can drift away from the measurement.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, Rectangle

ROOT = Path(__file__).resolve().parent
# which set of renders to annotate; the folder name is the only thing that
# changes between the grey-bodied first version and the pale-blue one
SETNAME = sys.argv[1] if len(sys.argv) > 1 else "final_veilBlue"
OUT = ROOT / "results/showcase_search" / SETNAME
RENDERS = OUT / "renders"
SET1 = OUT / "01_context_and_zoom"
SET2 = OUT / "02_annotated_on_context"
MM = 1 / 25.4

INK, GRID, NEUTRAL = "#2A2F34", "#E2E5E8", "#8A9199"
ACCENT = "#8E2F3C"          # the palette's one saturated colour
DEEP = "#3F4348"
BOND = "#8E2F3C"
BOND_EDGE = "#4A1820"
ION = "#6B7279"

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
    "svg.fonttype": "none", "pdf.fonttype": 42,
    "figure.facecolor": "white", "savefig.bbox": "tight",
    "savefig.pad_inches": 0.03, "mathtext.default": "regular",
    "image.composite_image": False,
})
VECTOR_DPI = 1000      # keeps the 3200 px render intact inside the SVG and PDF

RECORDS = {(r["case"], r["view"]): r
           for r in json.loads((RENDERS / "camera_records.json").read_text())["records"]}
GEOM = json.loads((ROOT / "results/showcase_search/structure_geometry.json").read_text())

IMG = 80.0              # side of the rendered square, in millimetres
PAD = 2.0
LEFT_W, RIGHT_W = 42.0, 48.0
ANGSTROM = "Å"
DASH = "–"

_PDB_CACHE: dict[str, list[str]] = {}
_IMG_CACHE: dict[str, tuple] = {}


def atom_xyz(entry, resnum, name):
    if entry not in _PDB_CACHE:
        _PDB_CACHE[entry] = (ROOT / f"results/showcase_search/structures/{entry}.pdb"
                             ).read_text().splitlines()
    for line in _PDB_CACHE[entry]:
        if (line.startswith("ATOM") and int(line[22:26]) == resnum
                and line[12:16].strip() == name):
            return np.array([float(line[30:38]), float(line[38:46]),
                             float(line[46:54])])
    raise KeyError(f"{entry} {resnum} {name}")


def crop_box(image_name, crop_pad=60):
    """Where the square crop sits inside the 3200 px render, and the image."""
    if image_name not in _IMG_CACHE:
        img = plt.imread(RENDERS / image_name)
        alpha = img[:, :, 3]
        rows = np.flatnonzero(alpha.max(axis=1) > 0.02)
        cols = np.flatnonzero(alpha.max(axis=0) > 0.02)
        c0, r0, c1, r1 = int(cols[0]), int(rows[0]), int(cols[-1]), int(rows[-1])
        side = max(c1 - c0, r1 - r0) + 2 * crop_pad
        _IMG_CACHE[image_name] = (max((c0 + c1) / 2 - side / 2, 0),
                                  max((r0 + r1) / 2 - side / 2, 0), side, img)
    return _IMG_CACHE[image_name]


class Panel:
    """A render placed in millimetre space, with scene coords -> mm."""

    def __init__(self, ax, record, x0, y0, size):
        self.ax, self.record = ax, record
        self.c0, self.r0, self.side, img = crop_box(record["image"])
        ax.imshow(img[int(self.r0):int(self.r0 + self.side),
                      int(self.c0):int(self.c0 + self.side)],
                  extent=(x0, x0 + size, y0, y0 + size), zorder=2,
                  interpolation="antialiased", resample=False)
        self.x0, self.y0, self.size = x0, y0, size

    def mm(self, xyz):
        M = np.asarray(self.record["camera_inverse"], dtype=float)
        cam = np.asarray(xyz, dtype=float).reshape(-1, 3) @ M[:, :3].T + M[:, 3]
        S, w = self.record["image_size"], self.record["field_width"]
        px = np.column_stack([(cam[:, 0] / w + 0.5) * S, (0.5 - cam[:, 1] / w) * S])
        u = (px[:, 0] - self.c0) / self.side
        v = (px[:, 1] - self.r0) / self.side
        return np.column_stack([self.x0 + u * self.size,
                                self.y0 + (1 - v) * self.size])

    def one(self, xyz):
        return self.mm(xyz)[0]

    def holds(self, pts, margin=0.0):
        pts = np.atleast_2d(np.asarray(pts, dtype=float))
        return bool(((pts[:, 0] >= self.x0 - margin)
                     & (pts[:, 0] <= self.x0 + self.size + margin)
                     & (pts[:, 1] >= self.y0 - margin)
                     & (pts[:, 1] <= self.y0 + self.size + margin)).all())

    def rect(self):
        return Rectangle((self.x0, self.y0), self.size, self.size,
                         transform=self.ax.transData)


def clipped(panel, draw):
    """Run `draw`, then confine everything it added to the render's square."""
    ax = panel.ax
    n_lines, n_texts, n_patches = len(ax.lines), len(ax.texts), len(ax.patches)
    result = draw()
    box = panel.rect()
    for artist in (list(ax.lines[n_lines:]) + list(ax.texts[n_texts:])
                   + list(ax.patches[n_patches:])):
        artist.set_clip_path(box)
    return result


def leader(ax, targets, xy, text, colour, fontsize=5.4, bold=True, ha="left"):
    targets = np.atleast_2d(np.asarray(targets, dtype=float))
    anchor = targets.mean(axis=0)
    ax.plot([anchor[0], xy[0]], [anchor[1], xy[1]], color=colour, lw=0.5,
            zorder=6, solid_capstyle="round", alpha=0.9)
    for x, y in targets:
        ax.plot([x], [y], marker="o", ms=1.8, markerfacecolor="white",
                markeredgecolor=colour, markeredgewidth=0.7, zorder=7)
    ax.text(xy[0] + (0.9 if ha == "left" else -0.9), xy[1], text,
            fontsize=fontsize, ha=ha, va="center", color=colour,
            linespacing=1.45, zorder=8,
            fontweight="bold" if bold else "normal")


def place(ax, specs, x, top, bottom, fontsize=5.4, ha="left", gap=7.0):
    """Put each label beside its own atoms, then push the stack apart.

    Spreading labels evenly over the full height, as an earlier version did,
    makes long diagonal leaders whenever the sites are clustered -- which they
    always are in the context view. Starting from each label's own anchor and
    only moving it as far as the next label forces keeps the leaders short.
    """
    ordered = sorted(specs, key=lambda s: -np.atleast_2d(s["targets"])[:, 1].mean())
    count = len(ordered)
    if gap * (count - 1) > top - bottom:          # no room; fall back to even
        slots = list(np.linspace(top, bottom, count))
    else:
        slots = [float(np.atleast_2d(s["targets"])[:, 1].mean()) for s in ordered]
        slots[0] = min(slots[0], top)
        for i in range(1, count):                 # keep the gap, pushing down
            slots[i] = min(slots[i], slots[i - 1] - gap)
        if slots[-1] < bottom:                    # ran off the bottom; lift it
            shift = bottom - slots[-1]
            slots = [min(y + shift, top - gap * i) for i, y in enumerate(slots)]
        slots = [float(np.clip(y, bottom, top)) for y in slots]
    for spec, y in zip(ordered, slots):
        leader(ax, spec["targets"], (x, y), spec["label"], spec["colour"],
               fontsize=fontsize, bold=spec.get("bold", True), ha=ha)


def place_sides(ax, panel, specs, fontsize=5.4):
    """Send each label to whichever margin its own atoms are nearer."""
    mid = panel.x0 + panel.size / 2
    left, right = [], []
    for spec in specs:
        anchor = np.atleast_2d(spec["targets"])[:, 0].mean()
        (left if anchor < mid else right).append(spec)
    top, bottom = panel.y0 + panel.size - 5, panel.y0 + 7
    if left:
        place(ax, left, panel.x0 - 2.0, top, bottom, fontsize=fontsize, ha="right")
    if right:
        place(ax, right, panel.x0 + panel.size + 2.0, top, bottom,
              fontsize=fontsize, ha="left")


def ss_bond(ax, a, b):
    """A sulfur-sulfur bond drawn the way a bond is drawn.

    The rod is sized from how long the bond actually is on the page, so the
    same call gives a proper rod in the zoom and a fine stroke in the context
    view instead of a blob swallowing the residue.
    """
    scale = float(np.clip(np.linalg.norm(np.asarray(b) - np.asarray(a)) / 5.6,
                          0.30, 1.0))
    for lw, colour in ((2.4 * scale, BOND_EDGE), (1.5 * scale, BOND)):
        ax.plot([a[0], b[0]], [a[1], b[1]], color=colour, lw=lw, zorder=5,
                solid_capstyle="round")


def zinc(ax, panel, centre, ligands, colour):
    """The ion, with a dashed line to each of its ligands.

    The sphere is drawn at a fixed fraction of the coordination distance as it
    lands on the page, so it reads as an ion in both views rather than as a
    disc larger than the domain.
    """
    c = panel.one(centre)
    reach = float(np.linalg.norm(panel.mm(np.vstack(ligands)) - c, axis=1).mean())
    size = float(np.clip(1.13 * reach, 2.2, 8.0))
    for xyz in ligands:
        p = panel.one(xyz)
        ax.plot([c[0], p[0]], [c[1], p[1]], color="white",
                lw=max(1.5 * size / 7.2, 0.8), zorder=5, alpha=0.8,
                solid_capstyle="round")
        ax.plot([c[0], p[0]], [c[1], p[1]], color=colour,
                lw=max(0.75 * size / 7.2, 0.45), ls=(0, (1.5, 1.1)), zorder=6)
    ax.plot([c[0]], [c[1]], marker="o", ms=size, markerfacecolor=ION,
            markeredgecolor="white", markeredgewidth=max(1.0 * size / 7.2, 0.5),
            zorder=8)
    ax.text(c[0], c[1], "Zn", fontsize=size * 0.55, ha="center", va="center",
            color="white", fontweight="bold", zorder=9)
    return c


def span(ax, a, b, text, colour=NEUTRAL, fontsize=4.8, floor=13.0):
    """A plain measure between two points, printed along it.

    Skipped outright when the two points land closer together than the text is
    long: in the context view the whole domain can be a few millimetres wide,
    and a distance printed across it is illegible rather than informative.
    """
    a, b = np.asarray(a, float), np.asarray(b, float)
    if np.linalg.norm(b - a) < floor:
        return False
    ax.annotate("", xy=tuple(b), xytext=tuple(a),
                arrowprops=dict(arrowstyle="<|-|>,head_length=0.3,head_width=0.12",
                                color=colour, lw=0.45, shrinkA=3.2, shrinkB=3.2),
                zorder=7)
    angle = float(np.degrees(np.arctan2(b[1] - a[1], b[0] - a[0])))
    angle = angle - 180 if angle > 90 else (angle + 180 if angle < -90 else angle)
    mid = (a + b) / 2
    ax.text(mid[0], mid[1], text, fontsize=fontsize, ha="center", va="center",
            rotation=angle, rotation_mode="anchor", color=colour, zorder=8,
            bbox=dict(boxstyle="round,pad=0.14", facecolor="white",
                      edgecolor="none", alpha=0.88))
    return True


def zoom_box(ax, context_panel, zoom_record):
    """Outline, on the context panel, exactly the square the zoom panel shows.

    Both views were framed after the same `view orient`, so the two cameras
    share an orientation and the zoom's visible square projects onto the
    context image as an axis-aligned rectangle. The orientation is checked
    rather than assumed; if it ever stops holding, nothing is drawn and the
    caller is told.
    """
    Mz = np.asarray(zoom_record["camera_inverse"], dtype=float)
    Rc = np.asarray(context_panel.record["camera_inverse"], dtype=float)[:, :3]
    if np.abs(Rc - Mz[:, :3]).max() > 1e-6:
        return None
    cz0, rz0, side_z, _ = crop_box(zoom_record["image"])
    S, w = zoom_record["image_size"], zoom_record["field_width"]
    xs = (np.array([cz0, cz0 + side_z]) / S - 0.5) * w
    ys = (0.5 - np.array([rz0, rz0 + side_z]) / S) * w
    corners = np.array([[xs[i], ys[j], 0.0] for i in (0, 1) for j in (0, 1)])
    scene = (corners - Mz[:, 3]) @ Mz[:, :3]          # R^T (cam - t)
    pts = context_panel.mm(scene)
    x0, x1 = pts[:, 0].min(), pts[:, 0].max()
    y0, y1 = pts[:, 1].min(), pts[:, 1].max()
    patch = Rectangle((x0, y0), x1 - x0, y1 - y0, facecolor="none",
                      edgecolor=INK, linewidth=0.7, linestyle=(0, (2.6, 1.9)),
                      zorder=6)
    ax.add_patch(patch)
    patch.set_clip_path(context_panel.rect())
    return (x0, y0, x1 - x0, y1 - y0)


def figure(width, height):
    fig = plt.figure(figsize=(width * MM, height * MM))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, width)
    ax.set_ylim(0, height)
    ax.axis("off")
    return fig, ax


def save(fig, folder, name):
    folder.mkdir(parents=True, exist_ok=True)
    for ext, dpi in (("svg", VECTOR_DPI), ("pdf", VECTOR_DPI), ("png", 600)):
        fig.savefig(folder / f"{name}.{ext}", dpi=dpi)
    plt.close(fig)
    print(f"    {folder.name}/{name}")


# --------------------------------------------------------------- the annotation

def annotate_disulfide(ax, panel):
    """Q9SUV6: the four bonds the model actually forms, each measured."""
    entry = GEOM["disulfide"]["entry"]
    specs = []
    for pair in GEOM["disulfide"]["pairs_Q9SUV6"]:
        if not pair["formed"]:
            continue
        a = panel.one(atom_xyz(entry, pair["a"], "SG"))
        b = panel.one(atom_xyz(entry, pair["b"], "SG"))
        ss_bond(ax, a, b)
        specs.append(dict(targets=np.vstack([a, b]), colour=ACCENT,
                          label="C%d%sC%d\nS%sS %.2f %s"
                                % (pair["a"], DASH, pair["b"], DASH,
                                   pair["ss"], ANGSTROM)))
    return specs


def annotate_ring(ax, panel):
    """Q923T7: two zinc sites, and the two cysteines that join neither."""
    ring = GEOM["ring"]
    entry = ring["entry"]
    specs, centres = [], []
    for site in ring["sites"]:
        ligands = [atom_xyz(entry, l["resnum"], l["atom"]) for l in site["ligands"]]
        centres.append(zinc(ax, panel, np.asarray(site["centre"], float),
                            ligands, ACCENT))
        names = ", ".join(("H" if l["atom"] == "ND1" else "C") + str(l["resnum"])
                          for l in site["ligands"])
        specs.append(dict(targets=panel.mm(np.vstack(ligands)), colour=ACCENT,
                          label="Site %s   %s\nligand%sZn %.2f%s%.2f %s"
                                % (site["label"], names, DASH, site["to_centre_min"],
                                   DASH, site["to_centre_max"], ANGSTROM)))
    span(ax, centres[0], centres[1],
         "%.1f %s" % (ring["site_centre_separation"], ANGSTROM))
    for free in ring["free_cysteines"]:
        nearer = "I" if free["to_site_I"] <= free["to_site_II"] else "II"
        specs.append(dict(
            targets=panel.one(atom_xyz(entry, free["resnum"], "SG"))[None, :],
            colour=NEUTRAL, bold=False,
            label="C%d   not a ligand\n%.1f %s to site %s"
                  % (free["resnum"], min(free["to_site_I"], free["to_site_II"]),
                     ANGSTROM, nearer)))
    return specs


def annotate_crtype(ax, panel):
    """Q0JB88: two zinc sites, each built from two CxxC motifs far apart in
    sequence."""
    cr = GEOM["crtype"]
    entry = cr["entry"]
    specs, centres = [], []
    for site in cr["sites"]:
        ligands = [atom_xyz(entry, l["resnum"], l["atom"]) for l in site["ligands"]]
        centres.append(zinc(ax, panel, np.asarray(site["centre"], float),
                            ligands, ACCENT))
        motifs = cr["pairing"][site["label"]]
        pairs = " + ".join("C%d/C%d" % (cr["motifs"][m]["first"],
                                        cr["motifs"][m]["second"]) for m in motifs)
        specs.append(dict(targets=panel.mm(np.vstack(ligands)), colour=ACCENT,
                          label="Site %s   %s\nS%sZn %.2f%s%.2f %s"
                                % (site["label"], pairs, DASH, site["to_centre_min"],
                                   DASH, site["to_centre_max"], ANGSTROM)))
    span(ax, centres[0], centres[1],
         "%.1f %s" % (cr["site_centre_separation"], ANGSTROM))
    return specs


def outlier_crtype(panel):
    """The ninth cysteine, in the disordered tail outside the domain."""
    return dict(targets=panel.one(atom_xyz(GEOM["crtype"]["entry"], 413, "SG"))[None, :],
                colour=NEUTRAL, bold=False,
                label="C413   outside the domain")


CASES = [
    {"key": "S1_disulfide", "entry": "Q9SUV6", "annotate": annotate_disulfide,
     "outliers": None, "inset": None},
    {"key": "S2_ring", "entry": "Q923T7", "annotate": annotate_ring,
     "outliers": None, "inset": None},
    {"key": "S3_crtype", "entry": "Q0JB88", "annotate": annotate_crtype,
     "outliers": outlier_crtype, "inset": (36.0, 7.0, "left")},
]


# ------------------------------------------------------------------- the panels

def panel_context_plain(case, report):
    """Set 1a: the complete model, with the zoom square marked and nothing else.

    The one exception is a residue that the zoom cannot reach -- Q0JB88's C413
    sits in the disordered tail -- which is labelled in place, inside the frame.
    """
    fig, ax = figure(IMG + 2 * PAD, IMG + 2 * PAD)
    panel = Panel(ax, RECORDS[(case["key"], "context")], PAD, PAD, IMG)
    box = zoom_box(ax, panel, RECORDS[(case["key"], "zoom")])
    if box is None:
        report.append("%s: zoom square not drawn, cameras differ in orientation"
                      % case["key"])
    if case["outliers"] is not None:
        spec = case["outliers"](panel)
        x, y, ha = case["inset"]
        if panel.holds(spec["targets"]):
            leader(ax, spec["targets"], (x, y), spec["label"], spec["colour"],
                   fontsize=5.4, bold=spec["bold"], ha=ha)
        else:
            report.append("%s: %s falls outside the context frame"
                          % (case["key"], spec["label"].split()[0]))
    save(fig, SET1, "%s_%s_a_context" % (case["key"], case["entry"]))


def panel_zoom_annotated(case, report):
    """Set 1b: the zoom, carrying the annotation."""
    fig, ax = figure(LEFT_W + IMG + RIGHT_W, IMG + 2 * PAD)
    panel = Panel(ax, RECORDS[(case["key"], "zoom")], LEFT_W, PAD, IMG)
    specs = clipped(panel, lambda: case["annotate"](ax, panel))
    keep = []
    for spec in specs:
        if panel.holds(spec["targets"], margin=1.0):
            keep.append(spec)
        else:
            report.append("%s zoom: dropped '%s' (outside the framed region)"
                          % (case["key"], spec["label"].splitlines()[0]))
    place_sides(ax, panel, keep)
    save(fig, SET1, "%s_%s_b_zoom" % (case["key"], case["entry"]))


def panel_context_annotated(case, report):
    """Set 2: the same annotation, straight onto the complete model."""
    fig, ax = figure(LEFT_W + IMG + RIGHT_W, IMG + 2 * PAD)
    panel = Panel(ax, RECORDS[(case["key"], "context")], LEFT_W, PAD, IMG)
    specs = clipped(panel, lambda: case["annotate"](ax, panel))
    if case["outliers"] is not None:
        specs = specs + [case["outliers"](panel)]
    keep = []
    for spec in specs:
        if panel.holds(spec["targets"], margin=1.0):
            keep.append(spec)
        else:
            report.append("%s context: dropped '%s' (outside the frame)"
                          % (case["key"], spec["label"].splitlines()[0]))
    place_sides(ax, panel, keep)
    save(fig, SET2, "%s_%s_annotated" % (case["key"], case["entry"]))


def main():
    report = []
    for case in CASES:
        print("  %s (%s)" % (case["key"], case["entry"]))
        panel_context_plain(case, report)
        panel_zoom_annotated(case, report)
        panel_context_annotated(case, report)
    (OUT / "panel_report.txt").write_text(
        "\n".join(report) if report else "nothing dropped, nothing fell outside\n",
        encoding="utf-8")
    print("\nset: %s" % SETNAME)
    print("report: %s" % ("; ".join(report) if report else "clean"))


if __name__ == "__main__":
    main()
