# CAD vs real: is every part there, and in the right place?

Checks a real photo of an assembly against its CAD render, part by part: **PS1** says whether each part is PRESENT, ABSENT or NOT VISIBLE, and **PS2** measures position, size and orientation of the present parts. Pretrained models only (DINOv2, SAM 2), no training; `--no-deep` runs without them.

![PS1 on test case 2: CAD render (left) and photo (right); green = present, red = absent, grey = not visible](assets/tc2_ps1_panel.jpg)

| Photo | Present / Absent / Not visible | Absent parts |
|---|---|---|
| TC1_BG_00 (untouched) | 13 / 1 / 18 | #27 side bolt head |
| TC1_TestImage1 | 11 / 3 / 18 | #10 washer, #24 bolt, #27 |
| TC1_TestImage2 | 13 / 1 / 18 | #27 |
| TC1_TestImage3 | 12 / 2 / 18 | #25 bolt, #27 |
| TC2_BG_00 | 6 / 2 / 24 | #30, #31 (top M8 bolts, empty holes) |

Submission PDF: [`submission/VizExperts_AI_Assignment_23BCE0106.pdf`](submission/VizExperts_AI_Assignment_23BCE0106.pdf) · Quick start: [How to run](#how-to-run)

## Key findings

Every verdict was checked by eye against the full-resolution photo.

* **TestImage2 is a rotated, re-pasted fastener, not a missing one.** The top-right washer and bolt were cut out, rotated by about 80° and pasted back. PS1 correctly says PRESENT (the part is there), and PS2 flags its orientation (+84°). This is the case PS2 exists for. It is marked REVIEW rather than FAIL because the two segmenters agree only at IoU 0.74.
* **TestImage3 is a scribble over bolt #25.** The bolt head is ABSENT, while the washer under it is still PRESENT.
* **#27: the real assembly differs from the CAD.** The CAD has a bolt head sticking out of the left side near the top; in the photo there is only carpet there, and a side bolt sticks out about 700 px lower on the same edge. The side bolt is fitted in a different hole than the CAD says, so #27 is flagged ABSENT even on the untouched photo. This is a genuine CAD-vs-assembly difference that the system detected, not a tuning artefact.
* **TestImage1**: the top-right washer #10 and bolt #24 are painted out; both ABSENT.
* **Test case 2**: the top two M8 bolts are empty holes. They are dark circles of the same size as bolt heads, but have no relief and do not look like the CAD bolt, so they are not mistaken for parts.
* **#16 is a known PS2 false alarm.** The nut seen through the box FAILs PS2 on every test case 1 photo, including the untouched one, because its outline picks up its shadow: height ratio 1.26 against a 1.25 limit. It is disclosed here rather than hidden by loosening the tolerance again.

PS2 results (pass / review / fail): TC1_BG_00 7 / 4 / 1 · TestImage1 6 / 3 / 1 · TestImage2 7 / 4 / 1 · TestImage3 5 / 5 / 1 · TC2 2 / 2 / 0. The one TC1 FAIL in each photo is #16.

![PS2 on TestImage2: the rotated fastener (#10) is flagged for orientation](assets/tc1_testimage2_ps2_panel.jpg)

## Approach

The mask is already aligned with the photo (checked by drawing its outlines on the photo). So this is **verification, not detection**: for every part we know where to look and only decide whether it is there. A translation-only ECC fit on edge maps absorbs the 3–7 px drift. A homography over-fits the 3D box, moving its corners 40–70 px.

**Visibility.** The mask was rendered with anti-aliasing, so blended edge pixels carry unrelated part IDs (1-px slivers). A 3×3 opening removes them. A part needs ≥500 px and an inscribed radius ≥5 px to be checkable; otherwise it is **NOT VISIBLE from this view**, never ABSENT.

**Presence cues.** Each cue is mapped to 0..1 with a sigmoid, and the weakest cue decides. The reason for an ABSENT verdict is therefore always one nameable piece of evidence.

| cue | question | type |
|---|---|---|
| relief | Is there a solid part, with facets, shadows and glints? Bare plate, an empty hole or flat paint has none. Measured as std(luminance) × share of non-flat pixels. | classical |
| background | Only for parts that stick out of the silhouette: do the pixels look like the background next to them? | classical |
| cad | Is the step from "surface around the part" to "part" the same in the photo as in the CAD render? Comparing the *step*, not the raw features, cancels most of the render-to-photo domain gap. | DINOv2 |
| peer | Does the part look like at least one confirmed part of the same kind in the same photo? This catches tampered surfaces such as the scribble. | DINOv2 |
| contour | Carriers only (box, cover): what share of the CAD outline is found as photo edges? | classical |
| reference | Optional, when a known-good photo with the same pose exists: SSIM per part. It is a **flag only**, because "changed" is not the same as "absent" (see TestImage2). | classical |

**Why zero-shot.** There are two scenes and five photos: not enough to train or even validate a learned classifier. DINOv2-small (patch features) and SAM 2.1-tiny are used as-is, without fine-tuning. `--no-deep` runs without torch.

**PS2 prototype.**
1. Slide and scale the CAD outline over the photo's edges to find where the part really is. A bolt head is searched for together with its washer.
2. Segment the part there with SAM 2, prompted with a box and points. GrabCut gives an independent second outline.
3. Compare the filled outlines: centroid offset (px and mm), major/minor axis and area ratios, bounding-box ratios, orientation (only when the outline has an axis; a hexagon does not), and IoU.
4. Out of tolerance gives FAIL. If the two segmenters disagree (IoU < 0.8), or the part is cut off by the silhouette, it becomes REVIEW instead.

The mm values assume the box face is 160 mm wide (test case 1) and 200 mm wide (test case 2). These are estimates from the standard M10 (17 mm) and M8 (13 mm) hex heads. Set the real dimension in `configs/default.yaml`.

**PS2 architecture** (built parts and the production design):

![PS2 architecture](docs/architecture.png)

## How far can it be trusted?

The thresholds were set on these 5 photos, so the table above proves little on its own. `scripts/stress_test.py` starts from the untouched photos and creates defects the thresholds never saw, one at a time, at every visible fastener. Results (also in `outputs/stress_test.csv`):

| test | full (DINOv2 + SAM 2) | classical only |
|---|---|---|
| fastener erased / replaced by an empty hole / by a coin-like disc / bolt gone but washer left → ABSENT | 42 / 45 | 40 / 45 |
| untouched neighbours stay PRESENT | 246 / 246 | 246 / 246 |
| lighting, blur, JPEG 25, noise, mask misaligned by 12–16 px → verdict unchanged | 220 / 220 | 218 / 220 |
| PS2: fastener moved 5 mm, 35 % larger or smaller → flagged with the right reason; untouched → not FAIL | 80 / 84 | 73 / 84 (no second segmenter, so no REVIEW) |

The 3 deep-mode misses are flat coin-like discs covering a whole washer: their bright rim passes the relief and DINOv2 cues.

## How to run

```bash
git clone https://github.com/shrishshh/Vizexperts-assignement.git
cd Vizexperts-assignement
python -m venv .venv
.venv\Scriptsctivate            # Windows;  source .venv/bin/activate on Linux/macOS
pip install -r requirements.txt    # Python 3.10+; CPU torch is fine
```

The sample data is not in the repo (~150 MB). Unzip the assignment's `AI_sample_CAD` folder into `data/`, so that it looks like this:

```
data/AI_sample_CAD/
    0000.json  BG_00.png  BG_00_TestImage.png  BG_00_TestImage2.png  BG_00_TestImage3.png
    FG_00.png  Mask_00_00.bmp
    TestCase2/  0000.json  BG_00.png  FG_00.png  Mask_00_00.bmp
```

Then:

```bash
python run.py                    # all 5 photos -> outputs/  (~10 min on CPU; first run downloads ~210 MB of model weights)
python run.py --no-deep          # classical only, ~10 s per photo -> outputs/no_deep/
python run.py --only TC2_BG_00   # one photo
streamlit run app.py             # interactive: bundled samples or upload your own 4 files
pytest -q                        # 10 tests (need the data for the end-to-end ones)
python scripts/stress_test.py    # robustness check (~30 min with the deep models)
python scripts/make_submission.py
```

To add a new product, list its files under `cases:` in `configs/default.yaml`. The JSON key does not need to match the mask file name; the single list inside is used.

## Outputs per photo (`outputs/`)

* `*_ps1_panel.jpg`: CAD render and photo side by side. Green = present, red = absent (named), grey = not visible, with a legend and counts.
* `*_ps1.csv`, `*_ps1_table.png`: all 32 parts with every cue value, score, status, confidence and reason.
* `*_ps2_panel.jpg`, `*_ps2.csv`: offset arrows, outlines, ratios and PASS / REVIEW / FAIL per part.
* `summary.csv`, `stress_test.csv`.

## Limitations

* Two scenes only, and the out-of-sample check is synthetic. Real defects (wrong grade, loose nut) look different.
* A single view: hidden parts are not checked, and partly hidden side parts cannot be sized.
* mm use one assumed scale per image, so values on other planes (the inner walls) are approximate. The PS2 tolerances (2.5 mm, ±25 % size) reflect what one uncalibrated phone photo can resolve, not drawing tolerances.
* Shadows and shiny washers make segmentation noisy.
* Parts that are in the photo but not in the CAD (the extra nut on the inner left wall in test case 1) are not reported.

## Layout

```
src/cadcheck/   data.py (loading, visibility) · register.py · presence.py (PS1) · deep.py (DINOv2)
                geometry.py (PS2) · viz.py · pipeline.py
run.py · app.py · configs/default.yaml · scripts/ (stress test, PDF) · docs/ (architecture) · assets/ (README images) · tests/
```
