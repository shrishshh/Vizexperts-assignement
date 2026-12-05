"""One call that runs PS1 and PS2 on a case."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

from .data import Case
from .geometry import GeomResult, check_geometry
from .presence import Verdict, check_presence
from .register import register

ROOT = Path(__file__).resolve().parents[2]


@dataclass
class Report:
    case: Case                  # registered
    shift: tuple[int, int]
    verdicts: list[Verdict]
    geometry: list[GeomResult]
    mm_per_px: float


def load_config(path: str | Path | None = None) -> dict:
    return yaml.safe_load(Path(path or ROOT / "configs" / "default.yaml").read_text(encoding="utf-8"))


def inspect(case: Case, cfg: dict, deep: bool = True, reference: np.ndarray | None = None,
            reference_width_mm: float | None = None, ps2: bool = True) -> Report:
    case, shift = register(case, cfg)
    verdicts = check_presence(case, cfg, deep, reference)
    geometry, scale = [], float("nan")
    if ps2:
        geometry, scale = check_geometry(case, verdicts, cfg,
                                         reference_width_mm or cfg["default_reference_width_mm"],
                                         None if deep else "grabcut")
    return Report(case, shift, verdicts, geometry, scale)
