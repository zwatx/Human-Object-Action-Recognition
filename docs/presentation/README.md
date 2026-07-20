# Three-minute HAR presentation figures

This set is a progressive walkthrough for an audience that has never seen the project. The figures use an open, sketch-like flowchart style rather than dashboard cards or web-layout components.

## Suggested sequence

1. **The same motion can mean different actions** — Introduce the project question: pose can show “pick up,” but the object changes the useful action label.
2. **The starting point: skeletons and ST-GCN** — Explain the original and continuing backbone in one sentence: ST-GCN learns how connected joints move together over time.
3. **S3 gives one ST-GCN three views of motion** — Joint, bone, and velocity channels are concatenated before a single ST-GCN. S3 is the experiment/configuration name, not three separate models.
4. **DINOv2 looks near the hands** — Eight hand-region crops are encoded by frozen DINOv2 and averaged into one appearance feature.
5. **The paper model combines motion and appearance** — The plain ST-GCN motion feature and DINOv2 appearance feature are concatenated, then both branches of the verb-protected classifier receive that same fused feature.
6. **How the project grew** — Close with the research sequence: the DINOv2 paper model fixes wrong-part errors, S3 improves the IKEA pose representation, and a later IKEA-only DINOv3 recipe reaches 80.8%.

For a diagram-only version, use figures 1, 2, 5, and 6. Figures 3 and 4 are progressive-disclosure slides if the audience needs to understand S3 or DINOv2 separately. For the talk itself, prefer the real-data sequence below.

## Real-data replacements

Figures 7–10 use one synchronized IKEA ASM recording rather than illustrative stick figures. For the presentation, use figure 7 instead of figure 1, figure 8 instead of figure 2 when introducing temporal motion, and figure 10 instead of the drawn DINOv2 crop diagram. Keep figure 5 as the theoretical architecture overview.

A concise real-data sequence is:

1. **Figure 7 — same verb, different parts:** real “pick up leg” and “pick up shelf” frames from the same recording, with detected joints overlaid.
2. **Figure 8 — temporal motion:** three separated real moments from “pick up shelf,” each with one pose overlay, so the change from start to contact to lift stays readable.
3. **Figure 5 — model architecture:** the theoretical ST-GCN and DINOv2 feature-fusion diagram.
4. **Figure 10 — appearance input:** three readable milestones from the exact eight-crop sequences for “pick up leg” and “pick up shelf.” The model still encodes all eight samples.
5. **Figure 6 — project history and results:** the research progression and headline metrics.

Figure 9 is a useful backup when someone asks what the numerical base pose input looks like. It shows the actual held-out `3 × 64 × 17` pose tensor for the shelf example before S3 derives and appends the bone and velocity channels.

## Terminology to keep consistent while speaking

- The model merges **features**, not final predictions: a pooled ST-GCN motion feature is concatenated with a projected DINOv2 appearance feature before classification.
- S3 uses **joint + bone + velocity channels feeding one ST-GCN**. It is not an ensemble of three ST-GCN models.
- “The skeleton supplies the verb; appearance supplies the noun” is a useful explanation. In the implemented verb-protected head, both classifier heads receive the combined feature.
- DINOv2 is the paper’s confirmatory visual encoder. Later validation-selected IKEA engineering used DINOv3; InHARD retained the factorized DINOv2 system. Do not call the DINOv2-only diagram the latest universal model across both datasets.

## Evidence map

- Project framing and problem: `README.md:1-6`, `docs/paper/draft.md:12-24`, and `docs/paper/draft.md:43-63`.
- ST-GCN backbone and pooled motion feature: `src/har/model.py:114-177`, `src/har/model.py:220-260`, and `README.md:89-96`.
- S3 stream definitions and input concatenation: `src/har/streams.py:1-19`, `src/har/streams.py:43-70`, `src/har/train.py:306-311`, and `src/har/train.py:381-385`.
- S3 result and dataset limitation: `docs/phase13_results.md:13-18`, `docs/phase13_results.md:43-58`, and `docs/phase13_results.md:76-83`.
- DINOv2 crop path: `docs/paper/draft.md:132-145` and `src/har/embed.py:1-20`, `src/har/embed.py:61-69`, `src/har/embed.py:155-179`.
- Feature fusion and verb-protected head: `docs/paper/draft.md:143-156` and `src/har/model.py:176-198`, `src/har/model.py:230-254`.
- Main confirmatory IKEA results: `docs/paper/tables.md:14-18`.

## Real-data provenance

- Recording: `data/ikea_asm/rgb_dev3/Lack_TV_Bench/0025_black_table_04_02_2019_08_20_13_48/scan_video.avi` (IKEA testing subset).
- Pose overlay: the aligned COCO-17 ViTPose cache in `data/ikea_asm/pose_dev3_vitpose/`.
- Figure 7: source frames 198 (`pick up leg`, row 7551) and 2857 (`pick up shelf`, row 7577).
- Figure 8: source frames 2803, 2836, and 2857 from the annotated `pick up shelf` segment. The slide-ready figure uses the same three frames and crops around the actor for legibility.
- Figure 9: row 7577 from `data/ikea_asm/processed_vitpose_smooth/val.npz`, with shape `3 × 64 × 17` for x position, y position, and confidence.
- Figure 10: the exact eight cached wrist-region crops for rows 7551 and 7577 under `data/ikea_asm/rgb_crops/`; these crops were localized with the older aligned Keypoint-RCNN pose cache used by the crop pipeline.
- Figure 11: clean, unannotated source frame 2847 from the same recording for title-slide use.

## Regeneration

```sh
PYTHONPATH=src .venv/bin/python scripts/make_presentation_figures.py
```

The script writes editable SVGs and approximately 2400×1350 PNGs to `docs/presentation/figures/`.

Generate the real-data PNG figures with:

```sh
PYTHONPATH=src .venv/bin/python scripts/make_real_data_figures.py
```
