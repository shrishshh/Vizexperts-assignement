"""Synthetic check on defects the thresholds were NOT tuned on.

Starts from the two untouched photos and (a) creates missing / wrong fasteners one location at a time,
(b) degrades the photo or misaligns the mask without touching any part, (c) moves / rotates a fastener
for PS2. Writes outputs/stress_test.csv and prints the rates.

    python scripts/stress_test.py [--no-deep]
"""
import argparse
import sys
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cadcheck.data import Case, load_case  # noqa: E402
from cadcheck.geometry import PASS, cad_silhouette, compare_part, get_segmenter, mm_per_px  # noqa: E402
from cadcheck.pipeline import load_config  # noqa: E402
from cadcheck.presence import ABSENT, PRESENT, check_presence  # noqa: E402
from cadcheck.register import register, shift_image  # noqa: E402

rng = np.random.default_rng(0)


def grow(mask, frac):
    r = max(5, int(frac * np.sqrt(mask.sum())))
    return cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1,) * 2))


def window(mask, pad):
    x, y, w, h = cv2.boundingRect(mask)
    p = int(pad * max(w, h))
    return slice(max(y - p, 0), min(y + h + p, mask.shape[0])), slice(max(x - p, 0), min(x + w + p, mask.shape[1]))


def erase(img, mask, case):
    """Remove whatever is in the region.

    On a carrier: a plane fitted to the surrounding plate colour. At the silhouette: background copied
    from further out. Both get sensor-like noise. (Inpainting was tried first; it smears the bright rim
    of the part into streaks that look like a shiny object.)
    """
    out, sl = img.copy(), window(mask, 0.6)
    m, st = mask[sl] > 0, case.stencil[sl]
    if (st[m] == 0).mean() > 0.3:
        x, y, w, h = cv2.boundingRect(mask)
        mx, _, mw, _ = cv2.boundingRect((case.stencil > 0).astype(np.uint8))
        step = int(1.3 * w) * (1 if x + w / 2 < mx + mw / 2 else -1)
        fill = np.roll(img, step, 1)[sl].astype(np.float32)
    else:
        ids = [p.stencil for p in case.parts if p.is_structure]
        ring = (grow(mask, 0.25)[sl] > 0) & ~m & np.isin(st, ids)
        yy, xx = np.mgrid[:m.shape[0], :m.shape[1]]
        A = lambda q: np.stack([xx[q], yy[q], np.ones(q.sum())], 1)  # noqa: E731
        px = img[sl][ring].astype(np.float32)
        good = np.abs(px.sum(1) - np.median(px.sum(1))) < 60   # ignore shadow and rim remnants
        coef, *_ = np.linalg.lstsq(A(ring)[good], px[good], rcond=None)
        fill = (A(np.ones_like(m)) @ coef).reshape(*m.shape, 3).astype(np.float32)
        fill += cv2.GaussianBlur(rng.normal(0, 4, fill.shape).astype(np.float32), (0, 0), 1)
    soft = cv2.GaussianBlur(m.astype(np.float32), (0, 0), 2)[..., None]
    out[sl] = (img[sl] * (1 - soft) + fill * soft).clip(0, 255).astype(np.uint8)
    return out


def paste_hole(img, hull, hole, case):
    out = erase(img, grow(hull, 0.30), case)
    x, y, w, h = cv2.boundingRect(hull)
    patch = cv2.resize(hole, (w, h))
    return cv2.seamlessClone(patch, out, np.full((h, w), 255, np.uint8), (x + w // 2, y + h // 2), cv2.NORMAL_CLONE)


def paste_disc(img, hull, case):
    """Plain round metal-coloured disc with a soft shading ramp and a rim: a coin-like foreign object."""
    out = erase(img, grow(hull, 0.30), case)
    x, y, w, h = cv2.boundingRect(hull)
    c, r = (x + w // 2, y + h // 2), int(0.48 * min(w, h))
    yy, xx = np.mgrid[:img.shape[0], :img.shape[1]][:, y:y + h, x:x + w]
    d = np.hypot(xx - c[0], yy - c[1])
    shade = 150 + 25 * (xx - c[0]) / r - 35 * ((d > 0.88 * r) & (d < 0.95 * r))
    m = d < r
    out[y:y + h, x:x + w][m] = np.stack([shade * 0.75, shade * 0.95, shade * 1.05], -1)[m].clip(0, 255).astype(np.uint8)
    return out


def transplant(img, hull, case, dx=0, dy=0, angle=0.0, scale=1.0):
    """Cut the fastener out, heal the plate, paste it back moved / rotated / resized."""
    m = grow(hull, 0.16)
    mo = cv2.moments(hull, True)
    cx, cy = mo["m10"] / mo["m00"], mo["m01"] / mo["m00"]
    a = cv2.getRotationMatrix2D((cx, cy), angle, scale)
    a[:, 2] += dx, dy
    size = img.shape[1::-1]
    soft = cv2.GaussianBlur(m.astype(np.float32), (0, 0), 3)
    alpha = cv2.warpAffine(soft, a, size)[..., None]
    moved = cv2.warpAffine(img, a, size, borderMode=cv2.BORDER_REPLICATE)
    return (erase(img, grow(hull, 0.30), case) * (1 - alpha) + moved * alpha).clip(0, 255).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-deep", action="store_true")
    a = ap.parse_args()
    cfg, rows = load_config(), []
    deep = not a.no_deep

    cases = {}
    for cn, c in cfg["cases"].items():
        d = ROOT / c["dir"]
        case, _ = register(load_case(d / "BG_00.png", d / c["cad"], d / c["mask"], d / c["json"], cfg), cfg)
        base = {v.part.stencil: v.status for v in check_presence(case, cfg, deep)}
        cases[cn] = (case, base, c)

    # The hole texture for the transplant comes from the TC2 photo (a genuinely empty M8 hole).
    tc2, base2, _ = cases["tc2"]
    hole_part = next(p for p in tc2.parts if base2[p.stencil] == ABSENT)
    hole = tc2.real[window(hole_part.mask, 0.0)]

    def log(kind, cn, what, part, want, got):
        rows.append(dict(test=kind, case=cn, variant=what, stencil=part.stencil, part=part.name,
                         expected=want, got=got, ok=want == got))

    for cn, (case, base, c) in cases.items():
        small = [p for p in case.parts if p.visible and not p.is_structure and base[p.stencil] == PRESENT]
        # A "stack" is an outer part (washer) with whatever sits on it; bolts without washer stand alone.
        sil = {p.stencil: cad_silhouette(case, p) for p in small}
        inside = {p.stencil: [q for q in small if q is not p and (q.mask & sil[p.stencil]).sum() > 0.9 * q.visible_px] for p in small}
        nested = {q.stencil for qs in inside.values() for q in qs}

        for p in small:
            stack = [p] + inside[p.stencil]
            hull = sil[p.stencil]
            if p.stencil in nested:      # bolt on a washer: handled together with its washer
                continue
            variants = {"erased": (erase(case.real, grow(hull, 0.30), case), stack)}
            if max(q.inradius for q in stack) > 40:   # front-facing fasteners
                variants["replaced by empty hole"] = (paste_hole(case.real, hull, hole, case), stack)
                variants["replaced by coin-like disc"] = (paste_disc(case.real, hull, case), stack)
                for q in inside[p.stencil]:           # head gone, washer left behind
                    variants["bolt gone, washer left"] = (paste_hole(case.real, sil[q.stencil], hole, case), [q])
            for name, (img, gone) in variants.items():
                vs = check_presence(Case(img, case.cad, case.stencil, case.parts), cfg, deep)
                for v in vs:
                    if v.part in gone:
                        log("missing", cn, name, v.part, ABSENT, v.status)
                    elif base[v.part.stencil] == PRESENT and not v.part.is_structure and v.part not in stack \
                            and not any(v.part in inside[g.stencil] or g in inside[v.part.stencil] for g in gone):
                        log("bystander", cn, name, v.part, PRESENT, v.status)

        def jpeg(i, q):
            return cv2.imdecode(cv2.imencode(".jpg", i, [cv2.IMWRITE_JPEG_QUALITY, q])[1], 1)

        def gamma(i, g):
            return cv2.LUT(i, (255 * (np.arange(256) / 255) ** g).astype(np.uint8))

        noise = rng.normal(0, 8, case.real.shape).astype(np.float32)
        nuis = {"darker (gamma 1.6)": gamma(case.real, 1.6), "brighter (gamma 0.65)": gamma(case.real, 0.65),
                "JPEG quality 25": jpeg(case.real, 25), "blur sigma 3": cv2.GaussianBlur(case.real, (0, 0), 3),
                "noise sigma 8": (case.real + noise).clip(0, 255).astype(np.uint8),
                "warm light": (case.real * np.array([0.8, 1.0, 1.15])).clip(0, 255).astype(np.uint8)}
        s = int(round(0.004 * case.real.shape[1]))
        for dx, dy in ((s, 0), (-s, 0), (0, s), (0, -s)):
            nuis[f"mask off by {s}px ({dx:+d},{dy:+d})"] = shift_image(case.real, dx, dy)
        for name, img in nuis.items():
            for v in check_presence(Case(img, case.cad, case.stencil, case.parts), cfg, deep):
                if v.part.visible:
                    want = base[v.part.stencil]
                    log("nuisance", cn, name.split(" (")[0] if "mask" in name else name, v.part, want, v.status)

        # PS2: move / resize / rotate one fastener stack, then measure every part of it.
        # A changed part counts as caught if it is not PASS and the right property is named (REVIEW is
        # a catch: a person looks at it). An untouched part is wrong only if it is a FAIL.
        seg = get_segmenter("sam2" if deep else "grabcut", cfg["ps2"]["sam_model"])
        scale = mm_per_px(case, c["reference_width_mm"])
        step = int(round(5.0 / scale))
        edits = {"untouched": ({}, None), "moved 5 mm up": (dict(dy=-step), "position"),
                 "moved 5 mm right": (dict(dx=step), "position"), "moved 5 mm down": (dict(dy=step), "position"),
                 "moved 5 mm left": (dict(dx=-step), "position"), "35% larger": (dict(scale=1.35), "size"),
                 "35% smaller": (dict(scale=0.65), "size")}
        for p in small:
            if p.stencil in nested or p.inradius < 18 or p.visible_px < 8000:
                continue
            for name, (kw, why) in edits.items():
                img = transplant(case.real, sil[p.stencil], case, **kw) if kw else case.real
                for q in [p] + inside[p.stencil]:
                    r = compare_part(replace(case, real=img), q, seg, scale, cfg)
                    group = "ps2 bolt head on washer" if q is not p else "ps2 outer fastener"
                    rows.append(dict(test=group, case=cn, variant=name, stencil=q.stencil, part=q.name,
                                     expected=why or "not FAIL", got=f"{r.status}: {r.reason}",
                                     ok=r.status != "FAIL" if why is None else r.status != PASS and why in r.reason))
        print(cn, "done", flush=True)

    df = pd.DataFrame(rows)
    out = ROOT / "outputs" / ("no_deep/" if a.no_deep else "") / "stress_test.csv"
    df.to_csv(out, index=False)
    g = df.groupby(["test", "variant"]).ok.agg(["sum", "count"])
    print(g.to_string())
    print(df.groupby("test").ok.agg(["sum", "count", "mean"]).round(3).to_string())
    print(df[~df.ok & (df.test != "nuisance")].to_string())
    print(df[~df.ok & (df.test == "nuisance")].groupby(["case", "variant", "stencil", "expected", "got"]).size().to_string())


if __name__ == "__main__":
    main()
