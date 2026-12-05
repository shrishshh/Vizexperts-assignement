# CAD vs real: is every part there, and in the right place?

Solution to the VizExperts AI Developer Intern assignment.

* **PS1 (working code):** for every part in the JSON, decide PRESENT / ABSENT / NOT VISIBLE in the real photo, and highlight it on both the CAD render and the photo.
* **PS2 (architecture + working prototype):** for the present parts, measure position, size and orientation against the CAD and apply tolerances.

![PS1 result on TestImage1](outputs/TC1_TestImage1_ps1_panel.jpg)

## Results

| Photo | Present | Absent | Not visible | Absent parts | PS2 pass / review / fail |
|---|---|---|---|---|---|
| TC1_BG_00 | 13 | 1 | 18 | #27 | 7 / 4 / 1 |
| TC1_TestImage1 | 11 | 3 | 18 | #10 washer, #24 bolt, #27 | 6 / 3 / 1 |
| TC1_TestImage2 | 13 | 1 | 18 | #27 | 7 / 4 / 1 |
| TC1_TestImage3 | 12 | 2 | 18 | #25 bolt, #27 | 5 / 5 / 1 |
| TC2_BG_00 | 6 | 2 | 24 | #30, #31 (top M8 bolts) | 2 / 2 / 0 |

Each verdict was checked by eye against the full-resolution photo:

* **TestImage1**: the top-right washer and bolt are painted out.
* **TestImage2**: the top-right fastener is *not* missing. It was cut out, rotated by about 80° and pasted back. PS1 correctly reports it PRESENT, and PS2 flags the washer's orientation (+84°, REVIEW).
* **TestImage3**: the top-left bolt head is scribbled over. The bolt is ABSENT while its washer is PRESENT.
* **#27 (every test case 1 photo)**: the CAD shows a bolt head sticking out of the left side near the top, but the photo only shows carpet there. A side bolt does stick out about 700 px lower on the same edge, so the side bolts seem to be fitted in different holes than in the CAD.
* **Test case 2**: the top two M8 bolts are empty holes. The empty holes are dark circles of the same size as the bolt heads, but they have no relief and don't look like the CAD bolt, so they are not mistaken for parts.
* **PS2 known false alarm**: #16 (the nut seen through the box) FAILs on every test case 1 photo, including the untouched one. Its outline includes its shadow: the height ratio is 1.26 against a 1.25 limit.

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

**PS2 production architecture.** ![architecture](docs/architecture.png)

## How far can it be trusted?

The thresholds were set on these 5 photos, so the table above proves little on its own. `scripts/stress_test.py` starts from the untouched photos and creates defects the thresholds never saw, one at a time, at every visible fastener. Results (also in `outputs/stress_test.csv`):

| test | full (DINOv2 + SAM 2) | classical only |
|---|---|---|
| fastener erased / replaced by an empty hole / by a coin-like disc / bolt gone but washer left → ABSENT | 42 / 45 | 40 / 45 |
| untouched neighbours stay PRESENT | 246 / 246 | 246 / 246 |
| lighting, blur, JPEG 25, noise, mask misaligned by 12–16 px → verdict unchanged | 220 / 220 | 218 / 220 |
| PS2: fastener moved 5 mm, 35 % larger or smaller → flagged with the right reason; untouched → not FAIL | 80 / 84 | 73 / 84 (no second segmenter, so no REVIEW) |

The 3 deep-mode misses are flat coin-like discs covering a whole washer: their bright rim passes the relief and DINOv2 cues.

## Run it

```bash
python -m venv .venv && .venv/Scripts/activate      # Windows; source .venv/bin/activate elsewhere
pip install -r requirements.txt                     # CPU torch is fine
# put the unzipped sample folder at data/AI_sample_CAD/ (with TestCase2/ inside)
python run.py                 # all 5 photos -> outputs/  (~10 min on CPU; first run downloads ~210 MB of weights)
python run.py --no-deep       # classical only, ~10 s per photo -> outputs/no_deep/
python run.py --only TC2_BG_00
streamlit run app.py          # pick a bundled sample or upload your own 4 files
python scripts/stress_test.py # robustness check (~30 min with the deep models)
python scripts/make_submission.py
pytest -q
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
run.py · app.py · configs/default.yaml · scripts/ (stress test, PDF) · docs/ (architecture) · tests/
```
