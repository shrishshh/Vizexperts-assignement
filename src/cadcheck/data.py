"""Loading of one inspection case (real photo + CAD render + stencil mask + part list)."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np


@dataclass
class Part:
    """One JSON entry plus everything the mask tells us about it."""

    name: str
    stencil: int
    raw_px: int = 0            # every mask pixel carrying this stencil value
    visible_px: int = 0        # pixels left after removing 1-2 px edge slivers
    inradius: float = 0.0      # radius of the largest circle that fits inside
    mask: np.ndarray | None = field(default=None, repr=False)  # cleaned, uint8 0/1
    bbox: tuple[int, int, int, int] | None = None              # x, y, w, h
    visible: bool = False
    is_structure: bool = False  # large carrier part (box / plate / cover)


@dataclass
class Case:
    real: np.ndarray   # BGR
    cad: np.ndarray    # BGR
    stencil: np.ndarray  # uint8 single channel
    parts: list[Part]


def decode_image(data: bytes) -> np.ndarray:
    """Decode to 8-bit BGR; drops alpha."""
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("could not decode image")
    return img


def decode_mask(data: bytes) -> np.ndarray:
    """The part ID lives in the red channel (green/blue are 0), or in a grey image."""
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError("could not decode mask")
    return img if img.ndim == 2 else img[..., 2]  # OpenCV is BGR -> index 2 = red


def parse_part_list(text: str) -> list[dict]:
    """The JSON key is meant to be the mask file name but is not reliable; use the only list."""
    doc = json.loads(text)
    if isinstance(doc, list):
        return doc
    lists = [v for v in doc.values() if isinstance(v, list)]
    if len(lists) != 1:
        raise ValueError(f"expected exactly one part list in the JSON, found {len(lists)}")
    return lists[0]


def build_parts(stencil: np.ndarray, entries: list[dict], cfg: dict) -> list[Part]:
    """Turn the stencil mask into clean per-part masks and decide which parts can be checked.

    The mask was rendered with anti-aliasing, so blended boundary pixels take the IDs of unrelated
    parts and form 1-px slivers. A 3x3 opening removes them.
    """
    v = cfg["visibility"]
    total = int((stencil > 0).sum())
    parts = []
    k = np.ones((3, 3), np.uint8)
    for e in entries:
        p = Part(name=str(e["Name"]), stencil=int(e["StencilValue"]))
        raw = (stencil == p.stencil).astype(np.uint8)
        p.raw_px = int(raw.sum())
        if p.raw_px:
            opened = cv2.morphologyEx(raw, cv2.MORPH_OPEN, k)
            n, lab, st, _ = cv2.connectedComponentsWithStats(opened, connectivity=8)
            if n > 1:
                # One part can be split in two by an occluder: keep every sizeable piece.
                areas = st[1:, cv2.CC_STAT_AREA]
                keep = 1 + np.flatnonzero(areas >= max(v["min_component_frac"] * areas.max(), 30))
                m = np.isin(lab, keep).astype(np.uint8)
                p.visible_px = int(m.sum())
                p.inradius = float(cv2.distanceTransform(
                    cv2.copyMakeBorder(m, 1, 1, 1, 1, cv2.BORDER_CONSTANT), cv2.DIST_L2, 5).max())
                p.mask, p.bbox = m, cv2.boundingRect(m)
        p.visible = p.visible_px >= v["min_px"] and p.inradius >= v["min_inradius"]
        p.is_structure = p.visible and p.visible_px > cfg["structure"]["min_frac_of_model"] * total
        parts.append(p)
    return parts


def load_case(real: str | Path | bytes, cad: str | Path | bytes, mask: str | Path | bytes,
              parts_json: str | Path | bytes, cfg: dict) -> Case:
    def raw(x) -> bytes:
        return x if isinstance(x, bytes) else Path(x).read_bytes()

    r, c, s = decode_image(raw(real)), decode_image(raw(cad)), decode_mask(raw(mask))
    if not (r.shape[:2] == c.shape[:2] == s.shape[:2]):
        raise ValueError(f"image sizes differ: real {r.shape[:2]}, CAD {c.shape[:2]}, mask {s.shape[:2]}")
    return Case(r, c, s, build_parts(s, parse_part_list(raw(parts_json).decode("utf-8-sig")), cfg))
