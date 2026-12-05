"""PS1: is each CAD part present in the photo?

Every part gets up to four independent cues. Each is mapped to 0..1 and the weakest one decides, so
the reason for an ABSENT verdict is always a single, nameable piece of evidence.

relief      a solid metal part has facets, shadows and glints; bare plate, an empty hole or flat
            paint does not
background  only for parts that stick out of the silhouette: if the pixels match the background
            next to them, we are looking past a missing part
cad         DINOv2: the step from "surface around the part" to "part" must point in the same feature
            direction in the photo as in the CAD render. Using the step instead of the raw feature
            cancels most of the render-vs-photo domain gap
peer        DINOv2: the part must resemble at least one confirmed part of the same kind in this photo
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np
from skimage.metrics import structural_similarity

from .data import Case, Part

PRESENT, ABSENT, NOT_VISIBLE = "PRESENT", "ABSENT", "NOT VISIBLE"


@dataclass
class Verdict:
    part: Part
    status: str = NOT_VISIBLE
    confidence: float = float("nan")
    reason: str = ""
    raw: dict[str, float] = field(default_factory=dict)     # cue values
    scores: dict[str, float] = field(default_factory=dict)  # cue values mapped to 0..1
    ref_ssim: float = float("nan")
    changed_vs_ref: bool = False


def square_crop(img: np.ndarray, bbox, pad: float, interp=cv2.INTER_NEAREST) -> np.ndarray:
    x, y, w, h = bbox
    s = int(max(w, h) * (1 + 2 * pad))
    m = np.float32([[1, 0, s // 2 - (x + w // 2)], [0, 1, s // 2 - (y + h // 2)]])
    return cv2.warpAffine(img, m, (s, s), flags=interp, borderMode=cv2.BORDER_REPLICATE)


def _hellinger(a: np.ndarray, b: np.ndarray) -> float:
    ha, hb = (np.histogram(v, 24, (0, 256))[0] / max(v.size, 1) for v in (a, b))
    return float(np.sqrt(max(0.0, 1 - np.sqrt(ha * hb).sum())))


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))


def relief_cue(real: np.ndarray, part: Part) -> float:
    """Luminance spread x share of pixels with a visible gradient, at a scale-normalised size."""
    r, m = square_crop(real, part.bbox, 0.5), square_crop(part.mask, part.bbox, 0.5)
    s = 320 / r.shape[0]
    r = cv2.resize(r, (320, 320), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    m = cv2.resize(m, (320, 320), interpolation=cv2.INTER_NEAREST)
    lum = cv2.cvtColor(r, cv2.COLOR_BGR2LAB)[..., 0].astype(np.float32)
    g = cv2.GaussianBlur(lum, (0, 0), 1.2)
    grad = np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)) / 8
    core = cv2.erode(m, np.ones((5, 5), np.uint8)) > 0   # stay clear of the part's own outline
    if core.sum() < 200:
        core = m > 0
    return float(lum[core].std() * (grad[core] >= 0.8).mean())


def background_cue(case: Case, part: Part, all_small: np.ndarray) -> float | None:
    """Distance between part and adjacent background, or None if the part does not touch it."""
    x, y, w, h = part.bbox
    r = max(5, int(max(w, h) * 0.5))
    sl = (slice(max(y - r, 0), y + h + r), slice(max(x - r, 0), x + w + r))
    pm = part.mask[sl] > 0
    ring = cv2.dilate(part.mask[sl], cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1,) * 2)) > 0
    clear = cv2.dilate(all_small[sl], np.ones((9, 9), np.uint8)) == 0
    outside = ring & clear & (case.stencil[sl] == 0)
    # Must border the background directly, not merely have some within reach.
    touching = cv2.dilate(part.mask[sl], np.ones((9, 9), np.uint8)) > 0
    border = touching & ~pm
    if border.sum() == 0 or (case.stencil[sl][border] == 0).mean() < 0.25 or outside.sum() < 100:
        return None
    lum = cv2.cvtColor(case.real[sl], cv2.COLOR_BGR2LAB)[..., 0]
    return _hellinger(lum[pm], lum[outside])


def contour_cue(case: Case, part: Part, cfg: dict) -> float:
    """Share of a carrier's CAD outline that has a photo edge of matching orientation nearby."""
    tol = max(3, int(cfg["structure"]["contour_tol_frac"] * case.real.shape[1]))
    g = cv2.GaussianBlur(cv2.cvtColor(case.real, cv2.COLOR_BGR2GRAY).astype(np.float32), (0, 0), 2)
    gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)
    cs, _ = cv2.findContours(part.mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    c = max(cs, key=cv2.contourArea)[:, 0].astype(np.float32)
    step = 8
    d = np.roll(c, -12, 0) - np.roll(c, 12, 0)
    n = np.stack([-d[:, 1], d[:, 0]], 1) / (np.linalg.norm(d, axis=1, keepdims=True) + 1e-6)
    c, n = c[::step], n[::step]
    t = np.arange(-tol, tol + 1)
    px = (c[:, None] + n[:, None] * t[None, :, None]).round().astype(int)
    h, w = g.shape
    xs, ys = px[..., 0].clip(0, w - 1), px[..., 1].clip(0, h - 1)
    # Gradient along the outline normal: edges of other orientations contribute little.
    resp = np.abs(gx[ys, xs] * n[:, None, 0] + gy[ys, xs] * n[:, None, 1]).max(1) / 8
    return float((resp > 1.5).mean())


def _deep_features(case: Case, parts: list[Part], all_small: np.ndarray, cfg: dict) -> dict[int, dict]:
    from .deep import get_embedder

    d = cfg["deep"]
    emb, n = get_embedder(d["model"], d["grid"]), d["grid"]
    out = {}
    for p in parts:
        fr, fc = emb([square_crop(i, p.bbox, d["pad"]) for i in (case.real, case.cad)])

        def cover(m):
            c = square_crop(m, p.bbox, d["pad"]).astype(np.float32)
            return cv2.resize(c, (n, n), interpolation=cv2.INTER_AREA).ravel()

        pc = cover(p.mask)
        inside = pc > 0.6 if (pc > 0.6).sum() >= 4 else pc > 0.5 * pc.max()
        around = cover(all_small) < 0.02
        if not around.any():
            around = ~inside
        out[p.stencil] = dict(real=fr[inside].mean(0), real_bg=fr[around].mean(0),
                              cad=fc[inside].mean(0), cad_bg=fc[around].mean(0))
    return out


def _score(value: float, cue: dict) -> float:
    return float(1 / (1 + np.exp(-np.clip((value - cue["mid"]) / cue["scale"], -30, 30))))


_WHY = {
    "relief": "flat surface / empty hole where a solid part should be",
    "background": "background visible where the part should stick out",
    "cad": "does not look like the CAD part",
    "peer": "unlike the other parts of the same type in this photo",
    "contour": "CAD outline not found in the photo",
}


def _decide(v: Verdict) -> None:
    worst = min(v.scores, key=v.scores.get)
    s = v.scores[worst]
    v.status = PRESENT if s >= 0.5 else ABSENT
    v.confidence = s if s >= 0.5 else 1 - s
    v.reason = "all cues agree" if s >= 0.5 else _WHY[worst]


def check_presence(case: Case, cfg: dict, deep: bool = True,
                   reference: np.ndarray | None = None) -> list[Verdict]:
    """`case` must already be registered. `reference` is an optional golden photo, same camera pose."""
    cues = cfg["cues"]
    verdicts = [Verdict(p) for p in case.parts]
    all_small = np.zeros_like(case.stencil)
    for p in case.parts:
        if p.visible and not p.is_structure:
            all_small |= p.mask

    small = [v for v in verdicts if v.part.visible and not v.part.is_structure]
    feats = _deep_features(case, [v.part for v in small], all_small, cfg) if deep and small else {}

    for v in verdicts:
        p = v.part
        if not p.visible:
            v.reason = "not in this view" if p.raw_px == 0 else "only edge slivers visible"
            continue
        if p.is_structure:
            v.raw["contour"] = contour_cue(case, p, cfg)
        else:
            v.raw["relief"] = relief_cue(case.real, p)
            b = background_cue(case, p, all_small)
            if b is not None:
                v.raw["background"] = b
            if feats:
                f = feats[p.stencil]
                v.raw["cad"] = _cos(f["real"] - f["real_bg"], f["cad"] - f["cad_bg"])
        v.scores = {k: _score(x, cues[k]) for k, x in v.raw.items()}
        _decide(v)

    if feats:  # second pass: compare each part with confirmed parts of the same kind
        d = cfg["deep"]
        first_pass = {v.part.stencil: v.status for v in small}
        for v in small:
            f, area = feats[v.part.stencil], v.part.visible_px
            sims = [_cos(f["real"], feats[o.part.stencil]["real"]) for o in small
                    if o is not v and first_pass[o.part.stencil] == PRESENT
                    and 0.4 < o.part.visible_px / area < 2.5
                    and _cos(f["cad"], feats[o.part.stencil]["cad"]) > d["peer_cad_sim"]]
            if len(sims) >= d["peer_min_anchors"]:
                v.raw["peer"] = max(sims)
                v.scores["peer"] = _score(v.raw["peer"], cues["peer"])
                _decide(v)

    if reference is not None:
        if reference.shape != case.real.shape:
            raise ValueError("reference photo must have the same size as the inspected photo")
        a, b = (cv2.cvtColor(i, cv2.COLOR_BGR2GRAY) for i in (reference, case.real))
        for v in verdicts:
            if not v.part.visible:
                continue
            x, y, w, h = v.part.bbox
            ga, gb = a[y:y + h, x:x + w], b[y:y + h, x:x + w]
            if min(ga.shape) < 7:
                continue
            _, smap = structural_similarity(ga, gb, full=True, data_range=255)
            v.ref_ssim = float(smap[v.part.mask[y:y + h, x:x + w] > 0].mean())
            v.changed_vs_ref = v.ref_ssim < cfg["reference"]["changed_below_ssim"]
    return verdicts
