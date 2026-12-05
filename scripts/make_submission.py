"""Builds submission/VizExperts_AI_Assignment_23BCE0106.pdf from outputs/ (must stay under 1 MB)."""
import io
import sys
from pathlib import Path

import pandas as pd
from PIL import Image
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (Image as RLImage, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer,
                                Table, TableStyle)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cadcheck.viz import short_name  # noqa: E402

OUT, SUB = ROOT / "outputs", ROOT / "submission"
PDF = SUB / "VizExperts_AI_Assignment_23BCE0106.pdf"
GITHUB = "https://github.com/&lt;your-username&gt;/&lt;repo&gt;"  # placeholder: replace before submitting
IMAGES = ["TC1_BG_00", "TC1_TestImage1", "TC1_TestImage2", "TC1_TestImage3", "TC2_BG_00"]
LIMIT = 1024 * 1024

ss = getSampleStyleSheet()
H1 = ParagraphStyle("h1", ss["Title"], fontSize=19, leading=23, alignment=TA_LEFT, spaceAfter=2)
H2 = ParagraphStyle("h2", ss["Heading2"], fontSize=12.5, leading=15, spaceBefore=4, spaceAfter=3)
B = ParagraphStyle("b", ss["BodyText"], fontSize=8.8, leading=11.6, spaceAfter=3)
S = ParagraphStyle("s", B, fontSize=7.6, leading=9.6, textColor=colors.HexColor("#444"))
W = A4[0] - 24 * mm
GREEN, RED, AMBER, GREY = (colors.HexColor(c) for c in ("#1E8449", "#B3261E", "#B7791F", "#777"))


def picture(path: Path, width: float, px: int, q: int):
    im = Image.open(path).convert("RGB")
    im = im.resize((px, round(im.height * px / im.width)), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=q, optimize=True, progressive=True)
    buf.seek(0)
    return RLImage(buf, width=width, height=width * im.height / im.width)


def grid(rows, widths, size=7.6, head=True, extra=()):
    t = Table(rows, colWidths=widths, repeatRows=1 if head else 0)
    t.setStyle(TableStyle([("FONT", (0, 0), (-1, -1), "Helvetica", size), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                           ("TOPPADDING", (0, 0), (-1, -1), 1.6), ("BOTTOMPADDING", (0, 0), (-1, -1), 1.6),
                           ("LINEBELOW", (0, 0), (-1, -1), 0.25, colors.HexColor("#DDD"))]
                          + ([("FONT", (0, 0), (-1, 0), "Helvetica-Bold", size),
                              ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E8ECF1"))] if head else []) + list(extra)))
    return t


def build(px: int, q: int) -> bytes:
    summ = pd.read_csv(OUT / "summary.csv").set_index("image")
    ps1 = {n: pd.read_csv(OUT / f"{n}_ps1.csv") for n in IMAGES}
    ps2 = {n: pd.read_csv(OUT / f"{n}_ps2.csv") for n in IMAGES}
    st = pd.read_csv(OUT / "stress_test.csv")
    stc = pd.read_csv(OUT / "no_deep" / "stress_test.csv") if (OUT / "no_deep" / "stress_test.csv").exists() else None
    story = []

    # ---------------- page 1
    story += [Paragraph("Is every CAD part in the photo, and in the right place?", H1),
              Paragraph("VizExperts AI Developer Intern assignment: PS1 (presence) and PS2 (position / size)", B),
              Paragraph(f"<b>Shrish Singh Sourya</b> &nbsp;·&nbsp; 23BCE0106 &nbsp;·&nbsp; Code: <font color='#1F5FAD'>{GITHUB}</font>", B),
              Spacer(1, 3), Paragraph("Approach", H2)]
    for line in (
        "The stencil mask is already aligned with the photo (refined by a small translation-only ECC fit), so this is <b>verification, not detection</b>: for each part we know where to look and only decide if it is there.",
        "Parts whose mask is only anti-aliasing slivers are reported <b>NOT VISIBLE</b> from this view, never ABSENT.",
        "Each part gets up to four explainable cues: <b>relief</b> (a solid part has facets and glints, bare plate or an empty hole does not), <b>background</b> (for parts sticking out of the silhouette), <b>DINOv2</b> agreement of the part-vs-surface step in photo and CAD render, and <b>similarity to identical peers</b>. The weakest cue decides.",
        "All models are pretrained and used <b>zero-shot</b>: two scenes are far too few to train on. Everything also runs classical-only (<i>--no-deep</i>).",
        "PS2 prototype: slide and scale the CAD outline over the photo's edges to find each present part, segment it with <b>SAM 2</b> (GrabCut as a second opinion), then compare centroid, axes, area, angle and IoU with the CAD and apply tolerances (PASS / REVIEW / FAIL)."):
        story.append(Paragraph("• " + line, B))

    story.append(Paragraph("Results on the 5 supplied photos", H2))
    rows = [["Photo", "Present", "Absent", "Not visible", "Absent parts (stencil #)", "PS2 pass / review / fail"]]
    for n in IMAGES:
        r = summ.loc[n]
        ab = ", ".join(f"#{s}" for s in ps1[n].query("status == 'ABSENT'").stencil)
        rows.append([n, r.present, r.absent, r.not_visible, ab, f"{r.ps2_pass} / {r.ps2_review} / {r.ps2_fail}"])
    story.append(grid(rows, [30 * mm, 15 * mm, 14 * mm, 18 * mm, 58 * mm, 36 * mm], 8.2))
    story.append(Spacer(1, 4))
    story.append(Paragraph("What the photos actually show (checked by eye, at full resolution)", H2))
    for line in (
        "<b>TestImage1</b>: top-right washer and bolt painted out, so #10 and #24 are ABSENT.",
        "<b>TestImage2</b>: the top-right fastener is <b>not</b> missing; it was cut out, rotated about 80° and pasted back. PS1 correctly says PRESENT, and PS2 flags the washer's orientation (+84°, REVIEW).",
        "<b>TestImage3</b>: the top-left bolt head is scribbled over (no coin), so bolt #25 is ABSENT while its washer #7 is still PRESENT.",
        "<b>#27 (all four test case 1 photos)</b>: the CAD has a bolt head sticking out of the left side near the top; the photo shows only carpet there. A side bolt does stick out about 700 px lower on the same edge, so the side bolts seem to be fitted in different holes than the CAD.",
        "<b>Test case 2</b>: the top two M8 bolts (#30, #31) are empty holes, ABSENT; the bottom two are PRESENT. 24 of the 32 parts in the list are not visible from this view.",
    ):
        story.append(Paragraph("• " + line, B))

    stress = st[st.test.isin(["missing", "bystander", "nuisance"])].groupby("test").ok.agg(["sum", "count"])
    m = stress.loc["missing"]
    story.append(Paragraph(
        f"<b>Robustness on defects the thresholds never saw</b> (synthetic, from the untouched photos; details on the last page): "
        f"{m['sum']}/{m['count']} removed or replaced fasteners caught, "
        f"{stress.loc['bystander', 'sum']}/{stress.loc['bystander', 'count']} untouched neighbours kept PRESENT, "
        f"{stress.loc['nuisance', 'sum']}/{stress.loc['nuisance', 'count']} verdicts unchanged under lighting, blur, JPEG, noise and mask misalignment.", B))
    story.append(PageBreak())

    # ---------------- PS1 panels
    for i, n in enumerate(IMAGES):
        if i == 0:
            story.append(Paragraph("PS1: presence. Green = present, red = absent (named), grey = not visible from this view", H2))
        block = [picture(OUT / f"{n}_ps1_panel.jpg", W, px, q)]
        d = ps1[n].query("status != 'NOT VISIBLE' and not carrier")
        cells = [["#", "part", "relief", "bg", "cad", "peer", "ref SSIM", "status", "conf.", "why"]]
        style = []
        for j, r in enumerate(d.itertuples(), 1):
            f = lambda v: "–" if pd.isna(v) else f"{v:.2f}"  # noqa: E731
            cells.append([r.stencil, short_name(r.part), f(r.relief), f(r.background), f(r.cad), f(r.peer), f(r.ref_ssim),
                          r.status, f"{r.confidence:.2f}", r.reason if r.status == "ABSENT" else ""])
            style.append(("TEXTCOLOR", (7, j), (7, j), GREEN if r.status == "PRESENT" else RED))
        block.append(grid(cells, [6 * mm, 50 * mm, 11 * mm, 9 * mm, 9 * mm, 9 * mm, 13 * mm, 17 * mm, 9 * mm, 53 * mm], 6.3,
                          extra=style + [("FONT", (7, 1), (7, -1), "Helvetica-Bold", 6.3)]))
        block.append(Spacer(1, 5))
        story.append(KeepTogether(block))
        story.append(PageBreak())
    story.pop()
    story.append(Paragraph("Carriers (box, side cover) are PRESENT in all photos: 94-100% of their CAD outline is found as photo edges. "
                           "The full 32-row tables, with every cue value, are in outputs/*_ps1.csv and *_ps1_table.png.", S))
    story.append(PageBreak())

    # ---------------- PS2
    story.append(Paragraph("PS2 prototype: location and dimensions of the present parts", H2))
    story.append(Paragraph("Blue = CAD outline, green / amber / red = segmented real part (pass / review / fail). The yellow arrow is the "
                           "CAD-to-real centroid offset drawn 4x longer. mm assume the box face is 160 mm (test case 1) / 200 mm (test case 2) wide, "
                           "estimated from the standard M10 / M8 head sizes; the real dimension should come from the CAD.", S))
    story.append(picture(OUT / "TC1_TestImage2_ps2_panel.jpg", W, px, q))
    story.append(Paragraph("TestImage2: the rotated top-right fastener is flagged (#10, orientation +84°). It is REVIEW rather than FAIL because "
                           "SAM 2 and GrabCut disagree on the outline (IoU 0.74 < 0.80). #16 (nut seen through the box) is a <b>false alarm</b>: "
                           "the outline includes its shadow (height ratio 1.26 vs 1.25 limit), and the same FAIL shows on the untouched photo.", S))
    story.append(Spacer(1, 3))
    story.append(picture(OUT / "TC2_BG_00_ps2_panel.jpg", W, px, q))
    story.append(Paragraph("Test case 2: both present M8 bolts pass (0.5-1.0 mm offset). The two side bolts are seen edge-on and cut off by the box "
                           "silhouette, so one view cannot size them: REVIEW.", S))
    story.append(PageBreak())
    story.append(Paragraph("PS2: architecture (green = built here, amber = production design)", H2))
    story.append(picture(ROOT / "docs" / "architecture.png", W, px, q))
    story.append(Spacer(1, 4))
    for line in (
        "<b>Registration.</b> Here the mask already matches the photo. In production the camera pose is unknown: a planar face is registered with a homography from LightGlue matches between render and photo; a 3D assembly needs a 6-DoF pose (PnP on CAD keypoints, refined by render-and-compare). Then the CAD is re-rendered with that pose to produce the mask used here.",
        "<b>Metric scale.</b> One px-to-mm factor is only valid on one plane. With camera intrinsics plus the 6-DoF pose (or an ArUco / ChArUco board on the fixture) each part's offset can be measured on its own plane, in mm, and compared with the drawing tolerances.",
        "<b>Decision.</b> Out-of-tolerance parts FAIL only when the measurement is trustworthy (two segmenters agree, part fully visible); otherwise they go to an operator as REVIEW, whose verdicts are logged to re-calibrate thresholds.",
    ):
        story.append(Paragraph(line, B))
    story.append(PageBreak())

    # ---------------- validation + limitations
    story.append(Paragraph("How far can this be trusted?", H2))
    story.append(Paragraph("The cue thresholds were set on the 5 supplied photos, so those results alone prove little. The stress test "
                           "(scripts/stress_test.py) starts from the two untouched photos and creates defects the thresholds never saw, "
                           "one at a time, at every visible fastener.", B))
    rows = [["Test", "Variants", "Full (DINOv2 + SAM 2)", "Classical only"]]

    def rate(df, test):
        x = df[df.test == test]
        return f"{x.ok.sum()} / {len(x)}" if len(x) else "–"

    for test, what in (("missing", "erased; replaced by empty hole; by a coin-like disc; bolt gone, washer left"),
                       ("bystander", "untouched neighbours of the edited part stay PRESENT"),
                       ("nuisance", "gamma 0.65 / 1.6, warm light, blur, JPEG 25, noise, mask off by 12-16 px"),
                       ("ps2 outer fastener", "moved 5 mm in 4 directions, 35% larger / smaller, untouched"),
                       ("ps2 bolt head on washer", "same edits; head measured with its washer")):
        rows.append([test, Paragraph(what, S), rate(st, test), rate(stc, test) if stc is not None else "–"])
    story.append(grid(rows, [36 * mm, 86 * mm, 32 * mm, 32 * mm], 8))
    miss = st[(st.test == "missing") & ~st.ok]
    if len(miss):
        story.append(Paragraph("Misses (full mode): " + "; ".join(f"#{r.stencil} {r.variant}" for r in miss.itertuples()), S))
    if stc is not None:
        missc = stc[(stc.test == "missing") & ~stc.ok]
        story.append(Paragraph("Classical-only misses: " + ("; ".join(sorted({f'{r.variant}' for r in missc.itertuples()})) or "none")
                               + f" ({len(missc)} cases). DINOv2 is what catches a flat foreign object.", S))
    story.append(Spacer(1, 3))
    story.append(Paragraph("Limitations", H2))
    for line in (
        "Two scenes only, and the 'not in the training set' check is synthetic; real defects (wrong bolt grade, missing thread, loose nut) look different. A few dozen labelled photos per product would be needed before trusting the numbers.",
        "A single view: parts hidden from this camera are NOT VISIBLE, not checked. Partly hidden side parts cannot be sized (REVIEW).",
        "mm values rest on an assumed box width and one scale for the whole image, so offsets on other planes (the inner wall) are approximate. PS2 tolerances (2.5 mm, ±25% size) only reflect what one uncalibrated phone photo can resolve.",
        "Shadows and specular washers make segmentation noisy (the #16 false alarm, REVIEW on bolt heads). The test case 1 photos also look AI-upscaled, which smooths fine detail.",
        "Parts that are in the photo but not in the CAD (the extra nut on the inner left wall) are not reported yet.",
    ):
        story.append(Paragraph("• " + line, B))
    story.append(Paragraph("Next steps", H2))
    for line in (
        "Estimate the camera pose and re-render the mask, so any photo can be inspected (not only pre-aligned ones), and measure in mm per plane.",
        "Render thousands of synthetic defects from the CAD (missing, swapped, rotated, displaced parts) to calibrate the thresholds properly and, later, fine-tune a small head on DINOv2 features.",
        "A second camera angle or a depth camera for parts hidden in one view and for true 3D position; operator feedback on REVIEW cases for active learning.",
    ):
        story.append(Paragraph("• " + line, B))

    buf = io.BytesIO()
    SimpleDocTemplate(buf, pagesize=A4, leftMargin=12 * mm, rightMargin=12 * mm, topMargin=10 * mm, bottomMargin=10 * mm,
                      title="VizExperts AI assignment: Shrish Singh Sourya (23BCE0106)", author="Shrish Singh Sourya").build(story)
    return buf.getvalue()


def main():
    SUB.mkdir(exist_ok=True)
    for px, q in ((1500, 62), (1350, 55), (1200, 50), (1050, 45), (900, 42)):
        data = build(px, q)
        print(f"images {px}px q{q}: {len(data) / 1024:.0f} KB")
        if len(data) < 0.95 * LIMIT:
            PDF.write_bytes(data)
            print("wrote", PDF)
            return
    sys.exit("could not get under 1 MB")


if __name__ == "__main__":
    main()
