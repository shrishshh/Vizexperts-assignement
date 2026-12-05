"""Streamlit front end:  streamlit run app.py"""
import hashlib
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from cadcheck import viz  # noqa: E402
from cadcheck.data import decode_image, load_case  # noqa: E402
from cadcheck.pipeline import inspect, load_config  # noqa: E402

st.set_page_config("CAD vs real inspection", layout="wide")
cfg = load_config()
samples = {n: (c, s) for c in cfg["cases"].values() for n, s in c["images"].items()
           if (ROOT / c["dir"] / s["file"]).exists()}


@st.cache_data(show_spinner=False, max_entries=8)
def analyse(key: str, _files: dict, deep: bool, width_mm: float):
    """`key` identifies the inputs; the raw bytes themselves are not hashed by Streamlit."""
    case = load_case(_files["real"], _files["cad"], _files["mask"], _files["json"], cfg)
    ref = decode_image(_files["ref"]) if _files.get("ref") else None
    rep = inspect(case, cfg, deep, ref, width_mm)
    return (viz.counts(rep.verdicts), viz.presence_panel(rep.case, rep.verdicts, "PS1  Presence"),
            viz.presence_table(rep.verdicts),
            viz.geometry_panel(rep.case, rep.geometry, rep.mm_per_px, "PS2  Position and size") if rep.geometry else None,
            viz.geometry_table(rep.geometry))


st.title("CAD vs real inspection")
with st.sidebar:
    source = st.radio("Input", (["Bundled sample"] if samples else []) + ["Upload files"])
    files, default_mm = {}, float(cfg["default_reference_width_mm"])
    if source == "Bundled sample":
        name = st.selectbox("Sample", list(samples))
        c, s = samples[name]
        d = ROOT / c["dir"]
        files = {"real": d / s["file"], "cad": d / c["cad"], "mask": d / c["mask"], "json": d / c["json"]}
        if "reference" in s:
            files["ref"] = d / s["reference"]
        files = {k: p.read_bytes() for k, p in files.items()}
        default_mm = float(c["reference_width_mm"])
    else:
        for k, label, types in (("real", "Real photo", ["png", "jpg", "jpeg", "bmp"]), ("cad", "CAD render", ["png", "jpg", "jpeg", "bmp"]),
                                ("mask", "Part mask", ["bmp", "png"]), ("json", "Part list (JSON)", ["json"]),
                                ("ref", "Known-good photo, same pose (optional)", ["png", "jpg", "jpeg", "bmp"])):
            f = st.file_uploader(label, types)
            if f:
                files[k] = f.getvalue()
    deep = st.toggle("Use DINOv2 + SAM 2", True, help="Off = classical CV only; faster, no model download")
    width_mm = st.number_input("Real width of the model (mm)", 1.0, 10000.0, default_mm, help="Sets the px to mm scale")
    go = st.button("Inspect", type="primary", disabled=not {"real", "cad", "mask", "json"} <= files.keys())

if go:
    st.session_state.job = (files, deep, width_mm)
if "job" not in st.session_state:
    st.info("Choose a sample or upload the four files, then press Inspect.")
    st.stop()

files, deep, width_mm = st.session_state.job
key = hashlib.sha256(b"|".join(k.encode() + hashlib.sha256(v).digest() for k, v in sorted(files.items()))).hexdigest()
try:
    with st.spinner("Inspecting. About a minute on a CPU with the deep models, a few seconds without."):
        n, p1, t1, p2, t2 = analyse(key, files, deep, width_mm)
except ValueError as e:
    st.error(f"Cannot inspect these files: {e}")
    st.stop()

for col, (k, v) in zip(st.columns(4), [*n.items(), ("PS2 FAIL / REVIEW", f"{(t2.status == 'FAIL').sum()} / {(t2.status == 'REVIEW').sum()}" if len(t2) else "–")]):
    col.metric(k, v)
a, b = st.tabs(["Presence (PS1)", "Position and size (PS2)"])
with a:
    st.image(p1, width="stretch")
    hide = st.checkbox("Hide parts not visible from this view", True)
    cols = ["part", "stencil", "status", "confidence", "reason", "relief", "background", "cad", "peer", "contour", "visible_px", "ref_ssim", "changed_vs_ref"]
    st.dataframe(t1[t1.status != "NOT VISIBLE"][cols] if hide else t1[cols], hide_index=True, width="stretch")
    st.download_button("Download CSV", t1.to_csv(index=False), "ps1.csv")
with b:
    if p2 is None:
        st.info("No present fasteners to measure.")
    else:
        st.image(p2, width="stretch")
        st.dataframe(t2, hide_index=True, width="stretch")
        st.download_button("Download CSV", t2.to_csv(index=False), "ps2.csv")
