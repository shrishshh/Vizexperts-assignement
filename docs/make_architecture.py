"""Draws docs/architecture.png (PS2 high-level architecture)."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

BUILT, DESIGN, IO, FUT = "#DDF3E4", "#FFF1D6", "#E3ECFA", "#F1EDF8"
EDGE = {BUILT: "#2E8B57", DESIGN: "#C98A1B", IO: "#3B6FB6", FUT: "#7A5FA8"}
fig, ax = plt.subplots(figsize=(15, 8.6))
ax.set(xlim=(0, 150), ylim=(0, 86))
ax.axis("off")


def box(x, y, w, h, title, body, c):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2", fc=c, ec=EDGE[c], lw=1.8))
    ax.text(x + w / 2, y + h - 1.6, title, ha="center", va="top", fontsize=11.5, fontweight="bold", color="#1c2128")
    ax.text(x + w / 2, y + (h - 4) / 2, body, ha="center", va="center", fontsize=9.3, color="#333", linespacing=1.4)


def arrow(a, b, text=None, dy=1.0, style="-"):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=17, lw=1.8, color="#444", ls=style,
                                 shrinkA=0, shrinkB=0))
    if text:
        ax.text((a[0] + b[0]) / 2, (a[1] + b[1]) / 2 + dy, text, ha="center", fontsize=8.6, color="#444", style="italic")


ax.text(1, 83.5, "PS2: are the present parts in the right place, with the right size?", fontsize=16, fontweight="bold", va="center")
for i, (c, t) in enumerate(((IO, "Input / output"), (BUILT, "Built in this repo"), (DESIGN, "Design only (production)"), (FUT, "Future work"))):
    ax.add_patch(FancyBboxPatch((1 + i * 29, 77.3), 2.4, 2.2, boxstyle="round,pad=0,rounding_size=.4", fc=c, ec=EDGE[c], lw=1.5))
    ax.text(4.6 + i * 29, 78.4, t, fontsize=10, va="center")

W = 33
X = [1, 39, 77, 115]
# row 1
box(X[0], 52, W, 21, "1  Inputs", "Real photo(s)\nCAD model / render\nStencil mask (pixel = part ID)\nJSON: part name to ID\nTolerance config", IO)
box(X[1], 63, W, 10, "2a  Fine registration", "Translation ECC on edges\n(mask already aligned in this data)", BUILT)
box(X[1], 50, W, 11.5, "2b  Full pose estimation", "Planar face: homography (LightGlue)\n3D: PnP 6-DoF on CAD keypoints,\nrefined by render-and-compare", DESIGN)
box(X[2], 52, W, 21, "3  Presence check (PS1)", "Relief: solid part vs flat plate / hole\nBackground: looking past the part?\nDINOv2: photo step = CAD step?\nDINOv2: like its identical peers?\nWeakest cue decides", BUILT)
box(X[3], 52, W, 21, "4  Locate + segment", "Slide / scale CAD outline over\nphoto edges to find the part\nSAM 2 prompted at that spot\nGrabCut as second opinion", BUILT)
# row 2
box(X[3], 24, W, 20, "5  Geometric comparison", "Centroid offset\nMajor / minor axis and area ratio\nOrientation (if it has an axis)\nIoU with the CAD outline", BUILT)
box(X[2], 35, W, 9, "6a  Pixel to mm", "One scale from a known width", BUILT)
box(X[2], 23, W, 10.5, "6b  Metric calibration", "Camera intrinsics + pose, or\nArUco / ChArUco on the fixture", DESIGN)
box(X[1], 24, W, 20, "7  Tolerance check", "PASS: within tolerance\nFAIL: position / size / angle\nREVIEW: segmenters disagree or\npart cut off by the silhouette", BUILT)
box(X[0], 24, W, 20, "8  Report", "Annotated overlays\nCSV + tables\nStreamlit app\n(production: MES / dashboard)", IO)
# future
box(1, 2, 147, 14, "Future work",
    "Multi-view or depth camera: true 3D position, parts hidden in one view      Active learning: operator verdicts on REVIEW parts re-calibrate thresholds\n"
    "Synthetic defects rendered from CAD: fine-tune segmentation and presence models      Unexpected-part detection: parts in the photo but not in the CAD", FUT)

arrow((34, 68), (39, 68))
arrow((34, 56), (39, 56), style="--")
arrow((72, 68), (77, 68))
arrow((72, 56), (77, 56), style="--")
arrow((110, 62.5), (115, 62.5))
arrow((131.5, 52), (131.5, 44))
arrow((115, 39.5), (110, 39.5))
arrow((115, 28), (110, 28), style="--")
arrow((77, 39.5), (72, 39.5))
arrow((77, 28), (72, 28), style="--")
arrow((39, 34), (34, 34))
# absent parts skip geometry
ax.plot([93.5, 93.5, 17.5], [52, 47.2, 47.2], color="#B3261E", lw=1.8)
arrow((17.5, 47.2), (17.5, 44))
ax.text(50, 48, "absent / not visible: straight to the report", fontsize=8.8, color="#B3261E", style="italic", ha="center", va="bottom")
arrow((17.5, 16), (17.5, 24), style="--")
fig.savefig(Path(__file__).with_name("architecture.png"), dpi=130, bbox_inches="tight", facecolor="white")
