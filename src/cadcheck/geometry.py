"""PS2 prototype: are the present parts where the CAD says, with the right size and orientation?

Each part is segmented in the photo (SAM 2 prompted with the CAD outline, or GrabCut), then its filled
outline is compared with the filled CAD outline. Outlines are filled because washers are rings in the
mask (the bolt head covers the middle) while the segmenter returns the whole disc.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import cv2
import numpy as np

from .data import Case, Part
from .presence import PRESENT, Verdict, square_crop

PASS, FAIL, REVIEW = "PASS", "FAIL", "REVIEW"


@dataclass
class GeomResult:
    part: Part
    status: str
    reason: str = ""
    cad_outline: np.ndarray | None = None    # full-image contour
    real_outline: np.ndarray | None = None
    cad_c: tuple[float, float] = (np.nan, np.nan)
    real_c: tuple[float, float] = (np.nan, np.nan)
    offset_px: float = np.nan
    offset_mm: float = np.nan
    area_ratio: float = np.nan
    major_ratio: float = np.nan
    minor_ratio: float = np.nan
    bbox_w_ratio: float = np.nan
    bbox_h_ratio: float = np.nan
    angle_deg: float = np.nan                # nan = outline has no usable axis
    iou: float = np.nan
    seg_agreement: float = np.nan            # IoU between the two segmenters


SIZE_PRIOR = 0.7   # how strongly locate() prefers the CAD size (a bolt head is also a circle in a washer)


class Sam2Segmenter:
    name = "sam2"

    def __init__(self, model_name: str):
        import torch
        from transformers import Sam2Model, Sam2Processor

        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = Sam2Model.from_pretrained(model_name).eval().to(self.device)
        self.proc = Sam2Processor.from_pretrained(model_name)

    def __call__(self, crop: np.ndarray, hull: np.ndarray) -> np.ndarray | None:
        x, y, w, h = cv2.boundingRect(hull)
        m = 0.06 * max(w, h)  # a little slack so the box does not force the CAD size on the result
        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        # Centroid plus four points half-way out: keeps dark facets of the same part in the mask.
        st = shape_stats(hull)
        cx, cy = st["c"]
        pts = [[cx, cy]] + [[cx + sx * st["w"] / 4, cy + sy * st["h"] / 4]
                            for sx, sy in ((1, 0), (-1, 0), (0, 1), (0, -1))]
        pts = [[float(a), float(b)] for a, b in pts]
        box = [[[float(x - m), float(y - m), float(x + w + m), float(y + h + m)]]]
        area, cands = float(hull.sum()), []
        emb = None
        for extra in ({}, dict(input_points=[[pts]], input_labels=[[[1] * len(pts)]])):
            inp = self.proc(images=rgb, input_boxes=box, return_tensors="pt", **extra).to(self.device)
            with self.torch.inference_mode():
                if emb is None:
                    emb = self.model.get_image_embeddings(inp["pixel_values"])
                sizes = inp["original_sizes"].cpu()
                prompt = {k: v for k, v in inp.items() if k.startswith("input_")}
                out = self.model(image_embeddings=emb, multimask_output=True, **prompt)
            masks = self.proc.post_process_masks(out.pred_masks.cpu(), sizes)[0][0].numpy()
            cands += list(zip(out.iou_scores[0, 0].cpu().numpy(), masks))
        # SAM returns whole / part / sub-part hypotheses. Keep those of plausible size, then trust SAM's
        # own score. CAD IoU is deliberately not used here: that would hide real deviations.
        cands = [(s, k) for s, k in cands if 0.5 < k.sum() / area < 2.0]
        return max(cands, key=lambda c: c[0])[1].astype(np.uint8) if cands else None


class GrabCutSegmenter:
    """Only the middle of the part is fixed as foreground and the search band is wide, so the result is
    driven by the photo and not by the CAD outline."""
    name = "grabcut"

    def __call__(self, crop: np.ndarray, hull: np.ndarray) -> np.ndarray | None:
        size = np.sqrt(hull.sum())
        ell = lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * max(2, int(r)) + 1,) * 2)  # noqa: E731
        gc = np.full(hull.shape, cv2.GC_BGD, np.uint8)
        gc[cv2.dilate(hull, ell(0.30 * size)) > 0] = cv2.GC_PR_BGD
        gc[hull > 0] = cv2.GC_PR_FGD
        dist = cv2.distanceTransform(hull, cv2.DIST_L2, 5)
        gc[dist > 0.6 * dist.max()] = cv2.GC_FGD
        cv2.setRNGSeed(0)
        cv2.grabCut(crop, gc, None, np.zeros((1, 65)), np.zeros((1, 65)), 5, cv2.GC_INIT_WITH_MASK)
        return np.isin(gc, (cv2.GC_FGD, cv2.GC_PR_FGD)).astype(np.uint8)


def locate(crop: np.ndarray, cad: np.ndarray, search: float = 0.40) -> np.ndarray:
    """Slide and scale the CAD outline over the photo's edges; return the 2x3 transform of the best fit.

    This is what lets PS2 see a displaced part: the segmenter is prompted where the part IS, not where
    the CAD says it should be. Score = mean edge strength along the outline normal.
    """
    work = 220
    k = work / crop.shape[0]
    g = cv2.resize(cv2.cvtColor(crop, cv2.COLOR_BGR2LAB), (work, work), interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_LINEAR)
    g = cv2.GaussianBlur(g.astype(np.float32), (0, 0), 1.5)
    gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)
    cs, _ = cv2.findContours(cad, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    c = max(cs, key=cv2.contourArea)[:, 0].astype(np.float32) * k
    idx = np.linspace(0, len(c), 72, endpoint=False).astype(int)
    d = np.roll(c, -5, 0) - np.roll(c, 5, 0)
    n = np.stack([d[:, 1], -d[:, 0]], 1) / (np.linalg.norm(d, axis=1, keepdims=True) + 1e-6)
    c, n = c[idx], n[idx]
    mid = shape_stats(cad)["c"] * k
    r = int(search * np.sqrt(cad.sum()) * k)
    sh = np.arange(-r, r + 1, 2)
    dx, dy = (q.ravel() for q in np.meshgrid(sh, sh))
    mag = np.abs(gx) + np.abs(gy)
    cap = max(np.percentile(mag, 97), 0.1 * mag.max(), 1e-6)   # one glint must not outvote the outline
    best = (-1.0, 1.0, 0, 0)
    for sc in (0.65, 0.75, 0.85, 0.93, 1.0, 1.08, 1.18, 1.3, 1.4):
        p = (c - mid) * sc + mid
        xs = (p[:, 0] + dx[:, None]).round().astype(int).clip(0, work - 1)
        ys = (p[:, 1] + dy[:, None]).round().astype(int).clip(0, work - 1)
        e = np.abs(gx[ys, xs] * n[:, 0, None] + gy[ys, xs] * n[:, 1, None]).max(-1)
        e = np.minimum(e, cap).mean(1) / cap
        # Mild prior: without evidence to the contrary the part is where the CAD says.
        e = e * (1 - 0.25 * np.hypot(dx, dy) / max(r, 1)) * (1 - SIZE_PRIOR * abs(np.log(sc)))
        i = int(e.argmax())
        if e[i] > best[0]:
            best = (float(e[i]), sc, dx[i], dy[i])
    _, sc, tx, ty = best
    m0 = mid / k
    return np.float32([[sc, 0, m0[0] * (1 - sc) + tx / k], [0, sc, m0[1] * (1 - sc) + ty / k]])


def find_base(case: Case, part: Part) -> Part | None:
    """The fastener this part sits on (washer under a bolt head), if any."""
    for o in case.parts:
        if o is not part and o.visible and not o.is_structure and o.visible_px > 0.2 * part.visible_px                 and (part.mask & filled(o.mask)).sum() > 0.6 * part.visible_px                 and cad_silhouette(case, o).sum() > 1.3 * filled(part.mask).sum():
            return o
    return None


@lru_cache(maxsize=2)
def get_segmenter(kind: str, sam_model: str):
    return Sam2Segmenter(sam_model) if kind == "sam2" else GrabCutSegmenter()


def filled(mask: np.ndarray) -> np.ndarray:
    """Convex hull of the largest blob, filled."""
    m = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    if n < 2:
        return np.zeros_like(mask)
    big = (lab == 1 + st[1:, cv2.CC_STAT_AREA].argmax()).astype(np.uint8)
    cs, _ = cv2.findContours(big, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    out = np.zeros_like(mask)
    cv2.fillConvexPoly(out, cv2.convexHull(max(cs, key=cv2.contourArea)), 1)
    return out


def shape_stats(m: np.ndarray) -> dict:
    mo = cv2.moments(m, binaryImage=True)
    a = mo["m00"]
    cov = np.array([[mo["mu20"], mo["mu11"]], [mo["mu11"], mo["mu02"]]]) / a
    ev, vec = np.linalg.eigh(cov)
    x, y, w, h = cv2.boundingRect(m)
    return dict(area=a, c=np.array([mo["m10"] / a, mo["m01"] / a]),
                minor=4 * np.sqrt(ev[0]), major=4 * np.sqrt(ev[1]),
                angle=float(np.degrees(np.arctan2(vec[1, 1], vec[0, 1]))), w=w, h=h)


def mm_per_px(case: Case, reference_width_mm: float) -> float:
    """Single scale from the overall width of the model in the image (valid near the front face)."""
    carriers = [p for p in case.parts if p.is_structure] or [p for p in case.parts if p.visible]
    return reference_width_mm / max(p.bbox[2] for p in carriers)


def cad_silhouette(case: Case, part: Part) -> np.ndarray:
    """Part plus whatever sits on top of it (bolt head on a washer), as one filled outline."""
    hull = filled(part.mask)
    out = part.mask.copy()
    for o in case.parts:
        if o is not part and o.visible and not o.is_structure and o.visible_px < hull.sum()                 and (o.mask & hull).sum() > 0.6 * o.visible_px:
            out |= o.mask
    return filled(cv2.morphologyEx(out, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8)))


def compare_part(case: Case, part: Part, seg, scale: float, cfg: dict,
                 partly_hidden: bool = False) -> GeomResult:
    g, tol = cfg["ps2"], cfg["ps2"]["tolerance"]
    sil = cad_silhouette(case, part)
    x, y, w, h = bbox = cv2.boundingRect(sil)
    crop = square_crop(case.real, bbox, g["pad"], cv2.INTER_LINEAR)
    cad = square_crop(sil, bbox, g["pad"])
    side = crop.shape[0]
    origin = np.array([x + w // 2 - side // 2, y + h // 2 - side // 2])

    def outline(m):
        cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        return max(cs, key=cv2.contourArea) + origin.astype(np.int32)

    res = GeomResult(part, REVIEW, cad_outline=outline(cad))
    # A bolt head is fixed to its washer, so it is searched for as one stack. Searching for the head alone
    # tends to lock on to its round front face.
    base = find_base(case, part)
    if base is None:
        pose = locate(crop, cad)
    else:
        bs = cad_silhouette(case, base)
        bb = cv2.boundingRect(bs)
        bc = square_crop(case.real, bb, g["pad"], cv2.INTER_LINEAR)
        bx, by, bw, bh = bb
        shift = np.array([bx + bw // 2 - bc.shape[0] // 2, by + bh // 2 - bc.shape[0] // 2]) - origin
        pose = locate(bc, square_crop(bs, bb, g["pad"]))
        # same transform, expressed in this part's crop coordinates
        pose[:, 2] += shift - pose[:, :2] @ shift
    found = cv2.warpAffine(cad, pose.astype(np.float32), cad.shape[::-1], flags=cv2.INTER_NEAREST)
    m = seg(crop, found)
    real = filled(m) if m is not None else None
    if real is None or real.sum() < 0.2 * cad.sum():
        res.reason = "could not segment the part in the photo"
        return res

    if seg.name != "grabcut":  # independent second opinion = a cheap measure of segmentation quality
        second = GrabCutSegmenter()(crop, found)
        if second is not None:
            second = filled(second)
            res.seg_agreement = float((second & real).sum() / max((second | real).sum(), 1))

    a, b = shape_stats(cad), shape_stats(real)
    d = b["c"] - a["c"]
    res.real_outline = outline(real)
    res.cad_c, res.real_c = tuple(a["c"] + origin), tuple(b["c"] + origin)
    res.offset_px = float(np.hypot(*d))
    res.offset_mm = res.offset_px * scale
    res.area_ratio = b["area"] / a["area"]
    res.major_ratio, res.minor_ratio = b["major"] / a["major"], b["minor"] / a["minor"]
    res.bbox_w_ratio, res.bbox_h_ratio = b["w"] / a["w"], b["h"] / a["h"]
    res.iou = float((cad & real).sum() / (cad | real).sum())
    if min(a["major"] / a["minor"], b["major"] / b["minor"]) >= g["min_elongation"]:
        res.angle_deg = float((b["angle"] - a["angle"] + 90) % 180 - 90)

    bad = []
    if res.offset_mm > tol["position_mm"]:
        bad.append("position")
    if max(abs(r - 1) for r in (res.major_ratio, res.minor_ratio, res.bbox_w_ratio, res.bbox_h_ratio)) > tol["size_ratio"] \
            or abs(res.area_ratio - 1) > tol["area_ratio"]:
        bad.append("size")
    if not np.isnan(res.angle_deg) and abs(res.angle_deg) > tol["angle_deg"]:
        bad.append("orientation")
    if res.iou < tol["min_iou"]:
        bad.append("overlap")
    res.status = FAIL if bad else PASS
    res.reason = ", ".join(bad) if bad else "within tolerance"
    if bad and res.seg_agreement < g["min_seg_agreement"]:
        res.status = REVIEW
        res.reason += " (segmenters disagree)"
    elif bad and partly_hidden:
        res.status = REVIEW
        res.reason += " (part is cut off by the silhouette)"
    return res


def check_geometry(case: Case, verdicts: list[Verdict], cfg: dict, reference_width_mm: float,
                   segmenter: str | None = None) -> tuple[list[GeomResult], float]:
    seg = get_segmenter(segmenter or cfg["ps2"]["segmenter"], cfg["ps2"]["sam_model"])
    scale = mm_per_px(case, reference_width_mm)
    todo = [v for v in verdicts if v.status == PRESENT and not v.part.is_structure]
    # The background cue only exists for parts that stick out of the silhouette.
    return [compare_part(case, v.part, seg, scale, cfg, "background" in v.raw) for v in todo], scale
