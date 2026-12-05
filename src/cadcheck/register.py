"""Small global translation between the CAD render and the photo."""
from __future__ import annotations

import cv2
import numpy as np

from .data import Case, Part


def _edges(img: np.ndarray, sigma: float = 2.0) -> np.ndarray:
    g = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32), (0, 0), sigma)
    return np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))


def estimate_shift(case: Case, cfg: dict) -> tuple[int, int]:
    """(dx, dy) to add to mask coordinates so they land on the photo; (0, 0) if not trustworthy."""
    r = cfg["registration"]
    w = case.real.shape[1]
    s = min(1.0, r["work_width"] / w)
    real, cad = (_edges(cv2.resize(i, None, fx=s, fy=s, interpolation=cv2.INTER_AREA))
                 for i in (case.real, case.cad))
    model = (cv2.resize(case.stencil, real.shape[1::-1], interpolation=cv2.INTER_NEAREST) > 0)
    model = cv2.dilate(model.astype(np.uint8), np.ones((15, 15), np.uint8))
    if not model.any():
        return 0, 0
    # Clip so that a few glints do not dominate the correlation.
    real, cad = (np.minimum(e, np.percentile(e[model > 0], 97) + 1e-6) for e in (real, cad))
    warp = np.eye(2, 3, dtype=np.float32)
    try:
        _, warp = cv2.findTransformECC(cad / cad.max(), real / real.max(), warp, cv2.MOTION_TRANSLATION,
                                       (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 200, 1e-5),
                                       model, 5)
    except cv2.error:
        return 0, 0
    dx, dy = warp[0, 2] / s, warp[1, 2] / s
    if np.hypot(dx, dy) > r["max_shift_frac"] * w:
        return 0, 0
    return int(round(dx)), int(round(dy))


def shift_image(img: np.ndarray, dx: int, dy: int) -> np.ndarray:
    if dx == 0 and dy == 0:
        return img
    m = np.float32([[1, 0, dx], [0, 1, dy]])
    return cv2.warpAffine(img, m, img.shape[1::-1], flags=cv2.INTER_NEAREST)


def register(case: Case, cfg: dict) -> tuple[Case, tuple[int, int]]:
    """Move mask and CAD render onto the photo (the photo itself is never resampled)."""
    dx, dy = estimate_shift(case, cfg)
    if (dx, dy) == (0, 0):
        return case, (0, 0)
    parts = []
    for p in case.parts:
        q = Part(**{k: getattr(p, k) for k in p.__dataclass_fields__})
        if p.mask is not None:
            q.mask = shift_image(p.mask, dx, dy)
            q.bbox = cv2.boundingRect(q.mask)
        parts.append(q)
    return Case(case.real, shift_image(case.cad, dx, dy), shift_image(case.stencil, dx, dy), parts), (dx, dy)
