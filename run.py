"""Inspect every photo listed in the config and write overlays + tables to outputs/.

    python run.py                  # DINOv2 + SAM 2 (downloads ~210 MB of weights once)
    python run.py --no-deep        # classical CV only, no torch needed
    python run.py --only TC2_BG_00 # a single photo
"""
import argparse
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from cadcheck import viz  # noqa: E402
from cadcheck.data import decode_image, load_case  # noqa: E402
from cadcheck.pipeline import inspect, load_config  # noqa: E402
from cadcheck.presence import NOT_VISIBLE  # noqa: E402


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config")
    ap.add_argument("--out", default=None, help="default: outputs/ (outputs/no_deep/ with --no-deep)")
    ap.add_argument("--only", help="run just this image id")
    ap.add_argument("--no-deep", action="store_true", help="classical cues and GrabCut only")
    ap.add_argument("--no-ps2", action="store_true", help="presence check only")
    a = ap.parse_args()

    cfg = load_config(a.config)
    out = Path(a.out) if a.out else ROOT / "outputs" / ("no_deep" if a.no_deep else "")
    out.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 220, "display.max_columns", 30)
    known = [i for c in cfg["cases"].values() for i in c["images"]]
    if a.only and a.only not in known:
        ap.error(f"unknown image id {a.only!r}; choose from {', '.join(known)}")

    summary = []
    for c in cfg["cases"].values():
        d = ROOT / c["dir"]
        for name, spec in c["images"].items():
            if a.only and name != a.only:
                continue
            t = time.time()
            case = load_case(d / spec["file"], d / c["cad"], d / c["mask"], d / c["json"], cfg)
            ref = decode_image((d / spec["reference"]).read_bytes()) if "reference" in spec else None
            rep = inspect(case, cfg, not a.no_deep, ref, c.get("reference_width_mm"), not a.no_ps2)

            df = viz.presence_table(rep.verdicts)
            df.to_csv(out / f"{name}_ps1.csv", index=False)
            viz.presence_panel(rep.case, rep.verdicts, f"PS1  {name}").save(out / f"{name}_ps1_panel.jpg", quality=90)
            show = df[["part", "stencil", "visible_px", "relief", "background", "cad", "peer", "contour",
                       "ref_ssim", "changed_vs_ref", "status", "confidence", "reason"]]
            viz.table_image(show, f"{name}: presence results").save(out / f"{name}_ps1_table.png", optimize=True)

            n = viz.counts(rep.verdicts)
            row = {"image": name, "present": n["PRESENT"], "absent": n["ABSENT"], "not_visible": n["NOT VISIBLE"],
                   "absent_parts": "; ".join(f"{v.part.name} (#{v.part.stencil})" for v in rep.verdicts if v.status == "ABSENT")}
            if not a.no_ps2:
                gf = viz.geometry_table(rep.geometry)
                gf.to_csv(out / f"{name}_ps2.csv", index=False)
                viz.geometry_panel(rep.case, rep.geometry, rep.mm_per_px, f"PS2  {name}").save(
                    out / f"{name}_ps2_panel.jpg", quality=90)
                for s in ("PASS", "REVIEW", "FAIL"):
                    row[f"ps2_{s.lower()}"] = sum(g.status == s for g in rep.geometry)
                row["ps2_fail_parts"] = "; ".join(f"{g.part.name} (#{g.part.stencil}: {g.reason})"
                                                  for g in rep.geometry if g.status == "FAIL")
            summary.append(row)

            print(f"\n=== {name}  shift={rep.shift}  {time.time() - t:.0f}s  {n}")
            print(show[show.status != NOT_VISIBLE].to_string(index=False))
            if not a.no_ps2 and len(rep.geometry):
                print(gf.drop(columns=["dx_px", "dy_px", "bbox_w_ratio", "bbox_h_ratio"]).to_string(index=False))
    if not a.only:
        pd.DataFrame(summary).to_csv(out / "summary.csv", index=False)
    print("\nWritten to", out)


if __name__ == "__main__":
    main()
