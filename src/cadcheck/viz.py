"""Drawing: PS1 side-by-side panel, result tables, PS2 overlay."""
from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

from .data import Case
from .geometry import FAIL, PASS, REVIEW, GeomResult
from .presence import ABSENT, NOT_VISIBLE, PRESENT, Verdict, square_crop

RGB = {PRESENT: (46, 204, 92), ABSENT: (235, 45, 45), NOT_VISIBLE: (150, 150, 150),
       PASS: (46, 204, 92), FAIL: (235, 45, 45), REVIEW: (255, 176, 32), "CAD": (0, 210, 255)}
INK, PAPER, MUTED = (28, 33, 40), (255, 255, 255), (96, 104, 114)
_FONTS = Path(matplotlib.get_data_path()) / "fonts" / "ttf"


@lru_cache(maxsize=32)
def font(size: int, bold: bool = False):
    return ImageFont.truetype(str(_FONTS / ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf")), size)


def short_name(name: str) -> str:
    """'hex nut style 1 gradeab_iso-7_BRep_1.019' -> 'hex nut 1.019'"""
    m = re.match(r"(.{3,12}?) style.*?([\d.]+)$", name)
    return f"{m[1]} {m[2]}" if m else (name if len(name) <= 22 else name[:21] + "…")


def _view(case: Case, margin: float = 0.06) -> tuple[int, int, int, int]:
    """Crop window around the model so fasteners are large enough to see."""
    x, y, w, h = cv2.boundingRect((case.stencil > 0).astype(np.uint8))
    m = int(margin * max(w, h))
    ih, iw = case.real.shape[:2]
    return max(x - m, 0), max(y - m, 0), min(x + w + m, iw), min(y + h + m, ih)


def _label(d: ImageDraw.ImageDraw, xy, text: str, color, size: int, bounds, anchor_pt=None) -> None:
    f = font(size, True)
    l, t, r, b = d.textbbox((0, 0), text, font=f)
    w, h, p = r - l, b - t, size // 3
    x = min(max(xy[0], p + 2), bounds[0] - w - p - 2)
    y = min(max(xy[1], p + 2), bounds[1] - h - p - 2)
    if anchor_pt is not None:
        d.line([anchor_pt, (x + w / 2, y + h / 2)], fill=color, width=max(2, size // 9))
    d.rounded_rectangle([x - p, y - p, x + w + p, y + h + p], size // 4, fill=color)
    d.text((x - l, y - t), text, font=f, fill=(255, 255, 255))


def _draw_status(img: np.ndarray, case: Case, verdicts: list[Verdict], view, width: int) -> Image.Image:
    x0, y0, x1, y1 = view
    s = width / (x1 - x0)
    size = (width, int(round((y1 - y0) * s)))
    base = cv2.resize(img[y0:y1, x0:x1], size, interpolation=cv2.INTER_AREA)[..., ::-1].copy()
    # Carriers first (faint), then fasteners, so small parts are never hidden underneath.
    for v in sorted(verdicts, key=lambda v: (not v.part.is_structure, v.status == ABSENT)):
        p = v.part
        src = p.mask if p.visible else (case.stencil == p.stencil).astype(np.uint8)
        if src is None or not src.any():
            continue
        m = cv2.resize(src[y0:y1, x0:x1], size, interpolation=cv2.INTER_NEAREST)
        col, a = np.array(RGB[v.status], np.float32), 0.10 if p.is_structure else 0.38
        base[m > 0] = (base[m > 0] * (1 - a) + col * a).astype(np.uint8)
        cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if p.visible:
            th = max(2, width // (300 if v.status == ABSENT else 450))
            cv2.drawContours(base, cs, -1, RGB[v.status], th, cv2.LINE_AA)
    im = Image.fromarray(base)
    d, fs = ImageDraw.Draw(im), max(13, width // 48)
    # Place each label where it hides the fewest fasteners and other labels.
    busy = []
    for v in verdicts:
        if v.part.visible and not v.part.is_structure:
            x, y, w, h = v.part.bbox
            busy.append(((x - x0) * s, (y - y0) * s, (x + w - x0) * s, (y + h - y0) * s))
    for v in verdicts:
        if v.status != ABSENT:
            continue
        x, y, w, h = v.part.bbox
        cx, cy = (x + w / 2 - x0) * s, (y + h / 2 - y0) * s
        text = f"ABSENT: {short_name(v.part.name)} (#{v.part.stencil})"
        tw, lh = d.textlength(text, font=font(fs, True)) + fs, fs * 1.9
        best = None
        for k in range(1, 7):
            for sign in (1, -1):
                px = min(max(cx - tw / 2, fs / 2), size[0] - tw)
                py = cy + sign * (h * s / 2 + k * fs * 1.1) - (lh if sign < 0 else 0)
                if not 0 < py < size[1] - lh:
                    continue
                hidden = sum(max(0, min(px + tw, r) - max(px, l)) * max(0, min(py + lh, b) - max(py, t))
                             for l, t, r, b in busy)
                cost = hidden + abs(py - cy) * fs * 0.3
                if best is None or cost < best[0]:
                    best = (cost, px, py)
        _, px, py = best or (0, cx, cy)
        busy.append((px, py, px + tw, py + lh))
        _label(d, (px, py), text, RGB[ABSENT], fs, size, (cx, cy))
    return im


def counts(verdicts: list[Verdict]) -> dict[str, int]:
    return {k: sum(v.status == k for v in verdicts) for k in (PRESENT, ABSENT, NOT_VISIBLE)}


def _legend(d: ImageDraw.ImageDraw, x: float, y: float, items, fs: int) -> None:
    for key, text in items:
        d.rectangle([x, y, x + fs, y + fs], fill=RGB[key])
        d.text((x + fs * 1.4, y - fs * 0.12), text, font=font(fs), fill=INK)
        x += fs * 2.6 + d.textlength(text, font=font(fs))


def presence_panel(case: Case, verdicts: list[Verdict], title: str, width: int = 1000) -> Image.Image:
    view = _view(case)
    cad = np.clip(case.cad.astype(np.float32) * 1.6, 0, 255).astype(np.uint8)  # the render is very dark
    a, b = (_draw_status(i, case, verdicts, view, width) for i in (cad, case.real))
    gap, head, cap = 16, width // 11, width // 26
    out = Image.new("RGB", (2 * width + 3 * gap, head + cap + a.height + gap), PAPER)
    d, fs = ImageDraw.Draw(out), width // 34
    d.text((gap, gap * 0.7), title, font=font(int(fs * 1.35), True), fill=INK)
    c = counts(verdicts)
    _legend(d, gap, head - fs * 1.1,
            [(PRESENT, f"Present {c[PRESENT]}"), (ABSENT, f"Absent {c[ABSENT]}"),
             (NOT_VISIBLE, f"Not visible from this view {c[NOT_VISIBLE]}")], fs)
    for i, (im, t) in enumerate(((a, "CAD render"), (b, "Real photo"))):
        x = gap + i * (width + gap)
        d.text((x, head + cap * 0.15), t, font=font(int(fs * 0.9), True), fill=MUTED)
        out.paste(im, (x, head + cap))
    return out


def presence_table(verdicts: list[Verdict]) -> pd.DataFrame:
    rows = []
    for v in verdicts:
        row = {"part": v.part.name, "stencil": v.part.stencil, "mask_px": v.part.raw_px,
               "visible_px": v.part.visible_px, "carrier": v.part.is_structure}
        for c in ("relief", "background", "cad", "peer", "contour"):
            row[c] = v.raw.get(c, np.nan)
            row[f"{c}_score"] = v.scores.get(c, np.nan)
        row |= {"ref_ssim": v.ref_ssim, "changed_vs_ref": v.changed_vs_ref,
                "status": v.status, "confidence": v.confidence, "reason": v.reason}
        rows.append(row)
    return pd.DataFrame(rows).round(3)


def geometry_table(results: list[GeomResult]) -> pd.DataFrame:
    cols = ["offset_px", "offset_mm", "area_ratio", "major_ratio", "minor_ratio", "bbox_w_ratio",
            "bbox_h_ratio", "angle_deg", "iou", "seg_agreement"]
    return pd.DataFrame([{"part": r.part.name, "stencil": r.part.stencil,
                          "dx_px": r.real_c[0] - r.cad_c[0], "dy_px": r.real_c[1] - r.cad_c[1],
                          **{c: getattr(r, c) for c in cols}, "status": r.status, "reason": r.reason}
                         for r in results]).round(3)


def table_image(df: pd.DataFrame, title: str, fs: int = 17) -> Image.Image:
    """Plain rendered table; a status column is colour-coded."""
    def fmt(x):
        if isinstance(x, (bool, np.bool_)):
            return "yes" if x else ""
        if isinstance(x, (float, np.floating)):
            return "–" if np.isnan(x) else f"{x:.2f}"
        return str(x)

    cells = [[fmt(x) for x in r] for r in df.itertuples(index=False)]
    f, fb, pad, rh = font(fs), font(fs, True), fs, int(fs * 1.75)
    probe = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    ws = [int(max([probe.textlength(str(c), font=fb)] + [probe.textlength(r[i], font=fb) for r in cells])) + pad
          for i, c in enumerate(df.columns)]
    top = int(fs * 2.4)
    im = Image.new("RGB", (sum(ws) + pad, top + rh * (len(cells) + 1) + pad // 2), PAPER)
    d = ImageDraw.Draw(im)
    d.text((pad / 2, fs * 0.4), title, font=font(int(fs * 1.2), True), fill=INK)
    for j, row in enumerate([list(df.columns)] + cells):
        y, x = top + j * rh, pad // 2
        if j == 0:
            d.rectangle([0, y, im.width, y + rh], fill=(232, 236, 241))
        elif j % 2 == 0:
            d.rectangle([0, y, im.width, y + rh], fill=(247, 248, 250))
        for i, t in enumerate(row):
            hit = j > 0 and df.columns[i] == "status"
            col = tuple(int(c * 0.72) for c in RGB[t]) if hit else INK
            d.text((x, y + fs * 0.25), t, font=fb if (j == 0 or hit) else f, fill=col)
            x += ws[i]
    return im


def geometry_panel(case: Case, results: list[GeomResult], scale: float, title: str,
                   arrow_gain: float = 4.0, width: int = 1000) -> Image.Image:
    """Photo with offset arrows on the left, one zoomed tile with the numbers per part on the right."""
    x0, y0, x1, y1 = _view(case)
    s = width / (x1 - x0)
    base = cv2.resize(case.real[y0:y1, x0:x1], None, fx=s, fy=s, interpolation=cv2.INTER_AREA)[..., ::-1].copy()
    org = np.array([x0, y0])
    for r in results:
        cv2.polylines(base, [((r.cad_outline - org) * s).round().astype(np.int32)], True, RGB["CAD"], 2, cv2.LINE_AA)
        if r.real_outline is not None:
            cv2.polylines(base, [((r.real_outline - org) * s).round().astype(np.int32)], True, RGB[r.status], 2, cv2.LINE_AA)
            a, b = (np.array(r.cad_c) - org) * s, (np.array(r.real_c) - org) * s
            cv2.arrowedLine(base, tuple(a.round().astype(int).tolist()),
                            tuple((a + (b - a) * arrow_gain).round().astype(int).tolist()),
                            (255, 255, 0), 3, cv2.LINE_AA, tipLength=0.3)
    left = Image.fromarray(base)
    d = ImageDraw.Draw(left)
    for r in results:
        if r.status != PASS:
            bx, by, bw, _ = cv2.boundingRect(r.cad_outline)
            _label(d, ((bx + bw - x0) * s + 6, (by - y0) * s - 12), f"#{r.part.stencil} {r.status}",
                   tuple(int(c * 0.85) for c in RGB[r.status]), width // 56, left.size)

    cols = 4
    rows = max(1, -(-len(results) // cols))
    tw, fs = 250, 15
    th = tw + int(fs * 6.6)
    gap, head = 16, width // 11
    h = max(left.height, rows * (th + 10))
    out = Image.new("RGB", (width + cols * (tw + 10) + 3 * gap, head + h + gap), PAPER)
    out.paste(left, (gap, head))
    d, F = ImageDraw.Draw(out), width // 34
    d.text((gap, gap * 0.7), title, font=font(int(F * 1.35), True), fill=INK)
    n = {k: sum(r.status == k for r in results) for k in (PASS, REVIEW, FAIL)}
    _legend(d, gap, head - F * 1.1,
            [("CAD", "CAD outline"), (PASS, f"Pass {n[PASS]}"), (REVIEW, f"Review {n[REVIEW]}"), (FAIL, f"Fail {n[FAIL]}")], F)
    d.text((gap + width * 0.93, head - F * 1.15),
           f"yellow arrow = CAD to real offset, drawn x{arrow_gain:g}   |   {scale:.3f} mm/px (assumed reference width)",
           font=font(int(F * 0.7)), fill=MUTED)
    for i, r in enumerate(results):
        tx, ty = 2 * gap + width + (i % cols) * (tw + 10), head + (i // cols) * (th + 10)
        bb = cv2.boundingRect(r.cad_outline)
        side = int(max(bb[2:]) * 1.9)
        o = np.array([bb[0] + bb[2] // 2 - side // 2, bb[1] + bb[3] // 2 - side // 2])
        t = cv2.resize(square_crop(case.real, bb, 0.45, cv2.INTER_LINEAR), (tw, tw), interpolation=cv2.INTER_LINEAR)[..., ::-1].copy()
        k = tw / side
        cv2.polylines(t, [((r.cad_outline - o) * k).round().astype(np.int32)], True, RGB["CAD"], 2, cv2.LINE_AA)
        if r.real_outline is not None:
            cv2.polylines(t, [((r.real_outline - o) * k).round().astype(np.int32)], True, RGB[r.status], 2, cv2.LINE_AA)
        out.paste(Image.fromarray(t), (tx, ty))
        d.rectangle([tx, ty, tx + tw - 1, ty + tw - 1], outline=RGB[r.status], width=3)
        ang = "n/a (no axis)" if np.isnan(r.angle_deg) else f"{r.angle_deg:+.0f}°"
        lines = [(f"#{r.part.stencil} {short_name(r.part.name)}", True, INK),
                 (f"{r.status}", True, tuple(int(c * 0.72) for c in RGB[r.status])),
                 (f"offset {r.offset_px:.0f} px / {r.offset_mm:.1f} mm", False, INK),
                 (f"size {r.major_ratio:.2f} x {r.minor_ratio:.2f}  area {r.area_ratio:.2f}", False, INK),
                 (f"angle {ang}  IoU {r.iou:.2f}", False, INK)]
        for j, (text, bold, col) in enumerate(lines):
            d.text((tx + 3, ty + tw + 4 + j * fs * 1.28), text, font=font(fs, bold), fill=col)
    return out
