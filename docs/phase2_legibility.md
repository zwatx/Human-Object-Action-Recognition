# Phase 2 — RGB legibility go/no-go (results)

*2026-07-02. Follows the sequencing in `docs/next_steps_research_plan.html`. Question
pre-registered there: can a human distinguish subsystem / component / measuring rod in
the hand region at native resolution? If not, the object-identity claim moves to
IKEA ASM immediately.*

## Verdict: GO — with the overhead view, for the pooled 3-way distinction

The object classes behind Gap 1 are visually separable at native resolution in the
**overhead** view:

- **Subsystem** — large wooden frame with an aluminum rail, carried with both hands.
  Unmistakable in every sampled segment, including a motion-blurred fast put-down.
- **Measuring rod** — long thin wooden strip; the elongated shape is distinctive in
  hand and on the table.
- **Component** — clearly reads as "small object in one hand". The *specific* component
  (which small part) is marginal-to-illegible: parts span only ~10-30 px and the
  IMU/mocap gloves partially occlude the grasp.

Since the Phase 0/1 pooled take/put-X object-identity metric only requires the coarse
subsystem-vs-component-vs-measuring-rod (vs screwdriver, which is bright orange) call,
this is sufficient signal for the Phase 3 RGB object cue. A fine-grained
component-instance claim (e.g. LARD vs bottom part) would NOT survive this resolution —
that claim stays on IKEA ASM (Phase 4), as planned.

Evidence: `outputs/phase2/legibility_contact_sheet.png` (4 samples × 6 classes,
fixed work-zone crop of the overhead view), `outputs/phase2/hand_zooms/` (native-res
hand-region crops, 3× nearest-neighbor upscale), `outputs/phase2/action_frames/`
(61 segments × 3 views × 3 time points from P06_R01).

## Facts that shape Phase 3

1. **Per-view resolution is only 640×360.** The mosaic is 1280×720 @ 29.97 fps
   (H.264), 2×2 grid: top-left overhead, top-right left-45°, bottom-right right-45°,
   bottom-left unused (layout confirmed against the InHARD GitHub README and visually).
2. **Use the overhead view for hand crops.** Both 45° views are heavily occluded (the
   worker's back in left-45°, the UR10 arm in right-45°); the overhead camera looks
   straight down at the work zone where every take/put happens.
3. **The mocap gloves are a mixed blessing:** they occlude grasped small parts, but the
   black gloves + watches make the hands trivially localizable in the overhead view —
   useful for the calibration-free hand-crop extraction (no 2D pose estimator may be
   needed).
4. **Motion blur is not a blocker.** Sampled mid-action frames of the fastest segments
   (0.32 s put-downs) remain legible.

## Logistics: no external drive needed — partial fetch works

The 100 GB+ transient (50 GB 12-part 7z + extraction) is avoided entirely.
`scripts/fetch_inhard_rgb.py` extracts a single file from the Zenodo archive by
exploiting 7z structure: the file table lives at the *end* of the archive (tail of
volume .012), so the script creates sparse placeholder volumes, injects the real
header bytes via HTTP range requests, parses the header with `py7zr` to locate the
solid LZMA2 block holding the target, and range-downloads only the block prefix
needed to decompress through the target file (mp4 ≈ incompressible, pack ≈ unpack).

Measured cost for `Online/RGB/P06_R01.mp4` (653 MB, CRC-verified by 7zz):
**1.79 GB downloaded** instead of 50 GB. The archive has 25 solid blocks ≈ 2 GB
each, so any recording costs ~1-3 GB depending on its position in its block; the
sparse skeleton under `data/_archives/` is reusable across fetches. All 16 subjects'
RGB on disk at once would still exceed free space — Phase 3 should fetch, extract
hand crops, and delete recording-by-recording.

## Target recording

`P06_R01` — chosen because it covers all six confusable classes (26 Take component,
24 Put down component, 4+4 measuring rod, 1+2 subsystem) and P06 is a held-out
cross-subject val subject. Three P05 recordings (also a val subject) came free in the
same solid block and are on disk for extra samples.

## Reproduction

```bash
# fetch one recording's RGB (~1-3 GB, not 50 GB)
PYTHONPATH=src .venv/bin/python scripts/fetch_inhard_rgb.py \
    --target Online/RGB/P06_R01.mp4 --out data/InHARD/Online/RGB

# verify mosaic geometry, split views, extract per-action frames
PYTHONPATH=src .venv/bin/python -m har.rgb probe --video data/InHARD/Online/RGB/P06_R01.mp4
PYTHONPATH=src .venv/bin/python -m har.rgb action-frames \
    --video data/InHARD/Online/RGB/P06_R01.mp4 \
    --csv data/InHARD/Online/InHARD.csv --recording P06_R01 \
    --meta-filter subsystem component measuring \
    --out outputs/phase2/action_frames
```

New dependencies: `py7zr` + `multivolumefile` (archive header parsing only);
`7zz` and `ffmpeg` via Homebrew.

## Decision

Phase 3 proceeds on InHARD as planned: frozen CLIP/DINOv2 embedding of an
overhead-view hand crop, fused into the ST-GCN, evaluated on the pooled take/put-X
metric under both splits (≥3 seeds, McNemar vs the Phase 1 balanced control).
