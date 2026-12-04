# First-Principles Research & Architectural Rethink — HAR Online Multimodal Recognition

**Date:** 2026-12-04  
**Scope:** Full audit of repository code, data timelines, visual artifacts, experiment reports (Phases 0–38, true-S3, window-30, learned merger, Aug 4 IEEE manuscript), and 2024–2026 literature on online temporal action segmentation (Online TAS) and human–object interaction (HOI).  
**Status:** Research & design analysis (no training runs executed yet; Mac SSH host-key verification pending).

---

## 1. Problem Essence

Strip away 38 phases of accumulated machinery and ask: **what is the actual physical and scientific problem?**

In human–robot collaboration (HRC) during industrial assembly, a streaming recognizer observes a continuous 3D pose stream (30–120 Hz) and synchronized RGB video (overhead + side views) and must output, **strictly online (present + past only)**:
1. **What action is happening right now** (verb + object + background, with crisp onset/offset boundaries and low latency), and
2. **Which object/tool state is active** (e.g., holding orange power screwdriver vs. component vs. empty hands), so a cobot knows whether to hand over a part, wait, or yield the workspace.

Across July–August 2026, the project hit a wall of consecutive negative results on online InHARD:
- Phase 16 causal TCN plateaued at ~54–62% frame accuracy / 0.36–0.49 F1@50 on streaming InHARD (vs. ~74–75% MoF and ~71–74% F1@50 for modern offline skeleton TAS like GSK-C2F on InHARD-13).
- Phase 21 localized RGB, Phase 23 full-scene R3D-18, Phase 25 causal progress, Phase 27 object memory, Phase 31 residual life, Phase 38 ordered grid probe, the dense-joint + localized-CLS fusion screen (`+0.0067` target macro-F1, beaten by shuffle/wrong-object), the true-S3 3-seed HPC retrain, and the window-30 stride-5 seed-0 run all returned negative gates.
- Based on those negatives, the July 29 plan (`docs/model_recovery/evidence_ledger.json`, `.plans/2026-07-29_har_learned_merger_final_accuracy_closeout.html`) concluded: *close existing-data modeling permanently, treat visibility as a dataset limit, and collect a brand-new 6-to-18 subject dataset (G2–G5).*

**First-principles verdict:** That conclusion rests on **seven testable assumptions that are contradicted by your own code, data, images, and reports.** You have not hit the ceiling of InHARD—and several of the "clean negative results" were mathematically guaranteed to fail by construction before a single model was trained.

---

## 2. Challenged Assumptions Table

| # | Current Assumption | Primary Evidence in Repo / Data | Status | Consequence |
|---|---|---|---|---|
| **A1** | Same-verb object confusion (`Take`/`Put down` screwdriver vs. component) is the main bottleneck on online InHARD, so a verb-preserving fusion gate (`Eq. 2`) can earn `+0.05` target macro-F1 and `≥20%` confusion reduction per family. | In [appearance_skeleton_screen_report.json](../docs/paper/appearance_skeleton_screen_report.json#L355-L366), `skeleton_only` has only **3** `2↔8` errors and **0** `3↔9` errors across all 297 calibration target updates. In [stream_report.json](../docs/model_recovery/dellbox/window30_seed0/stream_report.json#L114-L123), interior same-family errors are **192 / 14,354 wrong frames (1.3%)**, while missed actions + bg FP + boundary smear are **87.5%**. Even in trimmed InHARD ([tables.md](../docs/paper/tables.md#L25)), `Put down` already has **98.0%** object-acc-given-verb from skeleton alone. | **Rejected** | Even a **100% oracle object detector** inside Eq. (2) can fix at most **3 of 297 updates** and can **never** pass the `3_9` 20%-reduction check (`0/0 = null`). You engineered a fusion gate with a near-zero mathematical ceiling on InHARD. |
| **A2** | Causal localized DINOv2 CLS lacks aligned object signal online ("observability is the bottleneck"). | In [phase38_results.md](../docs/phase38_results.md#L18-L23) and [root.tex](../docs/paper/latex/root.tex#L443-L461) (Table 2), **full 1536-d** causal localized CLS scores **0.5149** target macro-F1 vs. **0.2201** temporal shuffle (**+0.295**) and **0.1158** wrong-object (**+0.399**). In [run_appearance_skeleton_screen.mjs](../scripts/run_appearance_skeleton_screen.mjs) + [local_rgb_expert.py](../src/har/local_rgb_expert.py#L61-L78), that same CLS was crushed by an **untrained random Gaussian projection (`768→32`)** and fit with a 14-class linear model including background, collapsing `appearance_only` from **0.5149 → 0.1150**. | **Rejected** | The aligned causal object signal **already exists** in `frame_cls` (+0.30 to +0.40 over controls). The fusion screen destroyed it before fusion—creating a direct internal contradiction between Table 2 and Table 3 of [root.tex](../docs/paper/latex/root.tex). |
| **A3** | The 19/100 non-visible crops prove InHARD RGB fundamentally cannot see the manipulated object. | Direct visual inspection of [visibility_contact_sheet.jpg](../docs/phase38_visibility_audit/visibility_contact_sheet.jpg) + [rgb.py](../src/har/rgb.py#L154-L185): `glove_center` detects dark moving blobs (`f.max(-1) < 85 & motion > 25`), so it repeatedly crops **black hair/heads, dark sleeves, and plaid shirts** instead of hands/tools. Wider context alone immediately repaired **18/37** failures ([visibility_context_failure_analysis.json](../docs/phase38_visibility_audit/visibility_context_failure_analysis.json#L19-L26)). Meanwhile, `left45` and `right45` camera views were discarded completely, and the bright orange power screwdriver sits in a fixed wooden cradle on the right while green parts bins sit on the left. | **Rejected** | 81% single-frame visibility *despite* a broken dark-blob cropper on 1 of 3 cameras is actually **high observability** for a real hand/object detector + temporal tracker (and workstation state: empty cradle = screwdriver in hand!). |
| **A4** | Sliding 45-frame (or 30-frame) ST-GCN windows + `adaptive_avg_pool2d` + frozen 256-d embeddings + 3-layer 6 s TCN is the right causal skeleton architecture. | Direct audit of all 25 dev streams (`docs/model_recovery/true_s3/source_artifacts/prepared/source_data/streams/*.npz`): `Put down component` (class 9) has **median duration 0.40 s (12 frames)**, P25 = 0.27 s, **90% < 1.0 s**, **98% < 1.5 s**. At `stride=15` (0.50 s), **31.8% (69/217) of class-9 segments get zero updates**. Inside [model.py](../src/har/model.py#L257-L260), ST-GCN uses symmetric temporal convs + global average pooling across the whole 1.5 s window—so 73% of a class-9 window is the previous action (`Picking`). And [stream_report.json](../docs/model_recovery/dellbox/window30_seed0/stream_report.json#L11-L19) scaled `sustain=6` at stride 5 (= **still 1.00 s**), yielding **0 / 37 (0.0%)** recall on `<1 s` actions. | **Rejected** | The two-stage windowed-average-pooling pipeline is physically incapable of resolving 0.3–1.0 s assembly actions cleanly. SOTA skeleton TAS (GSK-C2F, OnlineTAS, ProTAS) runs **frame-level / dense end-to-end causal temporal models** with **30–120 s memory**, not frozen 1.5 s window blobs with 6 s TCN memory. |
| **A5** | InHARD lacks procedural / grammar structure (`task_step` unsupported), so short 6 s context suffices. | Direct transition-matrix audit of all 25 dev streams: `Put down screwdriver` (c3) is preceded by `Assemble system` **95.3%** of the time (266/279). `Put down component` (c9) is preceded by `Picking in front` (48.4%) or `Picking left` (44.2%) = **92.6%** of the time (201/217), and by `Assemble system` only **1.4%** (3/217)! `Take screwdriver` (c2) is followed by `Assemble system` **95%**. | **Rejected** | `Put down screwdriver` and `Put down component` live in **completely disjoint procedural contexts** (post-assembly vs. post-picking), and an `Assemble system` segment averages **3.63 s** (P90 = 6.67 s)—exceeding the current TCN's 6 s receptive field. Long-horizon causal memory (30–90 s, e.g., OnlineTAS/ProTAS/Mamba/dilated causal TCN) directly unlocks this grammar. |
| **A6** | `true-S3` (joint+bone+velocity) failed because richer skeleton kinematics don't help online. | Look at [train.py](../src/har/train.py#L422-L424): `--skeleton-streams` and `--augment` are **mutually exclusive** (`raise SystemExit`), so true-S3 trained a 3x-wider input model with **zero augmentation**, fit-internal (same-subject!) checkpointing, and per-window `clip -= clip[0:1, 0:1, :]` normalization without torso-yaw alignment. Also, InHARD's 38 Perception Neuron finger joints were dropped in [prepare_data.py](../src/har/prepare_data.py#L44) without verifying whether they contain real grasp-shape signal. | **Uncertain / Confounded** | True-S3 tested *unaugmented, same-subject-selected windowed ST-GCN*, not multi-stream frame-level causal skeleton modeling. Note: literature (GSK-C2F) reports major gains from joint + bone + velocity on InHARD-13. |
| **A7** | Requiring a 6-way AND-conjunction gate to pass on **both** P13 and P14 individually is a low-error scientific filter. | Per-subject segment audit: **P13 has only 4 `Put down component` segments and 6 `Take component` segments**; P14 has 18 class-9 segments (median 0.33 s = 18 updates at stride 15); fit subjects P01 and P11 have 0 and 1 class-9 segments respectively. Flipping 1–2 updates swings P13/P14 target macro-F1 by ±0.03–0.05. In `true_s3`, seed 1 gained +0.025 on P13 and lost **-0.00088** on P14; seed 2 gained +0.107 on P13, +0.019 global macro-F1, +0.015 F1@50 and lost **-0.0085** on P14—both rejected. | **Rejected** | A 6-way hard conjunction on `N=2` subjects (with `n=4` segments in the gating class) has a massive false-negative rate. Grouped K-fold / LOSO CV across the 10–12 dev subjects (keeping P02/P05/P06/P07 sealed) gives 5–6× statistical power and honest subject-clustered CIs. |

---

## 3. Quantitative Foundations (Measured Directly from Repo Data)

### 3.1 InHARD Continuous Timeline Anatomy (25 Dev Recordings, 183,511 frames = 102.0 min at 30 Hz)

| ID | Class | Segments | Median (s) | P25 (s) | P75 (s) | Mean (s) | Frame % | `<1.0 s` | `<1.5 s` | 0-hit @ stride 15 | 0-hit @ stride 5 |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| -1 | background | 1,091 | 0.70 | 0.20 | 2.10 | 1.82 | 32.4% | 59% | 67% | — | — |
| 2 | **Take screwdriver** | 287 | 1.60 | 1.40 | 1.93 | 1.72 | 4.7% | 1% | 37% | 0.0% | 0.0% |
| 3 | **Put down screwdriver** | 279 | 1.63 | 1.30 | 2.03 | 1.77 | 4.7% | 9% | 38% | 0.0% | 0.0% |
| 8 | **Take component** | 281 | 1.17 | 0.90 | 1.63 | 1.30 | 3.5% | 34% | 70% | 0.7% | 0.0% |
| 9 | **Put down component** | 217 | **0.40** | **0.27** | **0.60** | **0.50** | **1.1%** | **90%** | **98%** | **31.8%** | **0.0%** |
| 10 | Assemble system | 903 | 3.00 | 2.13 | 4.57 | 3.63 | 30.4% | 3% | 11% | 0.0% | 0.0% |
| 4 | Picking in front | 167* | 1.93 | 1.53 | 2.43 | 2.09 | 5.7% | 2% | 23% | — | — |
| 5 | Picking left | 220* | 2.03 | 1.63 | 2.60 | 2.23 | 8.0% | 0% | 17% | — | — |

*\*Duration columns computed over the 14 fit-train recordings in `sequence_index.json`; 0-hit counts and total target segments computed over all 25 dev `streams/*.npz`.*

### 3.2 Where the Real Online Errors Actually Live

From [phase16_results.md](../docs/phase16_results.md#L15-L20) (224,945 wrong frames) and [window30_seed0/stream_report.json](../docs/model_recovery/dellbox/window30_seed0/stream_report.json#L114-L123) (14,354 wrong frames):
- **Missed action frames + Background FP:** **63.6% – 67.4%** of all wrong frames
- **Boundary smear:** **18.4% – 20.1%**
- **Interior ungrouped / cross-family:** **11.1% – 18.0%**
- **Interior same-family object confusion:** **≤ 1.3%** (`192 / 14,354` frames; only `3` updates on `2↔8` and `0` updates on `3↔9` in the Phase 38 calibration screen)

Meanwhile, look at the **dataset contrast** in [tables.md](../docs/paper/tables.md#L24-L31):
- **InHARD** has a **fixed industrial workstation** (left = green component bins, right = orange screwdriver in wooden cradle, center = aluminum fixture, front-right = tablet). Consequently, **body/hand trajectory + procedural order already tells you the object ~92–98% of the time** once you segment the action cleanly!
- **IKEA ASM** has **movable furniture parts** on a floor mat where `pick up` genuinely suffers **32.4% same-verb object confusion** from skeleton alone (cut to **12.3%** by DINOv2, a **20.1 pp** drop!).

**Fundamental implication:**  
- On **InHARD**, the primary online problem is **high-rate end-to-end causal temporal action segmentation + long-range procedural/object-state tracking** (closing the ~20-point gap between your ~55% / 0.36 F1@50 two-stage window pipeline and SOTA skeleton TAS at ~74% / 0.74 F1@50, and then adding *workstation/object-state* RGB cues that help **action/background/boundary** as well as object identity).
- On **IKEA ASM** (or a randomized-tabletop HRC setup), **same-verb object disambiguation** IS genuinely large (~32% confusion) and is the true stress test for factorized object fusion!

---

## 4. Literature Synthesis (2024–2026) — What Actually Works

1. **End-to-End Frame-Level Skeleton TAS instead of Frozen Sliding Windows:**
   - **GSK-C2F** (*Graph Skeleton Modelization for Action Segmentation and Recognition Using a Coarse-to-Fine Strategy*, evaluated directly on **InHARD-13** and **IKEA ASM**) achieves **~73.9–74.6% MoF** and **~71.4–74.0% F1@50** (offline) by feeding **multi-stream per-frame skeletons** (positions + bone vectors/angles + velocities) into a **continuous coarse-to-fine spatio-temporal encoder-decoder** rather than independent averaged sliding windows.
   - To make this **strictly online/causal**: replace symmetric temporal convolutions with **causal dilated convolutions** (Causal MS-TCN++ / Causal C2F-TCN) or **Causal State-Space / Streaming Attention** (Mamba / GRU / TeSTra / MiniROAD) operating at **10–15 Hz** (every 2–3 frames at 30 Hz), with a receptive field of **30–90 seconds** instead of 6 seconds.
2. **Online TAS Memory & Procedural Priors (NeurIPS 2024 & CVPR 2024):**
   - **OnlineTAS** (Zhong, Ding, Yao, NeurIPS 2024) separates **short-term memory** (recent 2–4 s kinematics for crisp boundaries and 0.4 s actions) from **compressed long-term memory** (30–120 s procedural history) via context-aware cross-attention, plus lightweight causal boundary smoothing (without a 1.0 s sustain wall that erases short actions).
   - **ProTAS** (Shen & Elhamifar, CVPR 2024) learns a **causal transition / task graph** from training transcripts and combines it with online **action progress** to regularize streaming predictions. On InHARD, where `Picking → Put down component` is 92.6% and `Assemble → Put down screwdriver` is 95.3%, a causal sequence model / learned transition prior naturally resolves these transitions *and* dramatically lowers background false positives and over-segmentation.
   - **MiniROAD** (ICCV 2023) demonstrates that a simple **causal GRU/RNN** on frame-level features with **non-uniform loss weighting** (upweighting recent frames / onset frames) often beats heavier Transformers for online action detection while running in sub-millisecond streaming latency.
3. **Physical Object Permanence & Multi-View / Foundation-Model HOI (2024–2026):**
   - Instead of a hand-coded dark-pixel blob heuristic on 1 camera + random Gaussian projection of DINOv2 CLS:
     - **Real hand localization:** use either (a) a pretrained hand/pose detector (MediaPipe Hands / RTMPose / 100DOH) or (b) **camera-projected 3D BVH hand joints** (if camera extrinsics are calibrated once per fixed rig) on **all 3 views** (`overhead`, `left45`, `right45`).
     - **Explicit object & workstation state (Grounded-SAM-2 / YOLO-World / OWLv2 / DINOv2 without random crushing):** detect/track the **orange screwdriver**, **wooden cradle occupancy**, **green component bins**, **measuring rod**, **tablet**, and **hands** across frames with temporal persistence (object permanence through brief hand occlusion!).
     - **End-to-end or full-rank cross-modal fusion:** never crush a 768-d DINOv2 embedding with an untrained random `768→32` Gaussian matrix. Use full-rank (or fit-learned PCA / Bottleneck MLP with LayerNorm + dropout + modality dropout) features, and allow the visual/object-state stream to inform **both** action/background/boundary detection *and* object identity—while **still preserving the exact `a(t)=0 ⇒ p_fused = p_skel` fallback** via a gated residual architecture!

---

## 5. Concrete Rethink: Three Strategic Tracks

Before touching any training script on your Mac, choose the strategic objective that matches your goal:

### Track 1 (Highest ROI, Recommended First): Rebuild Online Skeleton + Object-State Segmentation on Existing InHARD (No New Data Collection Yet)
**Thesis:** You can gain **+15 to +25 points** in online F1@50, macro-F1, and `<1 s` recall on existing InHARD *before* spending a single day recording G2 data.

**Architecture (First-Principles Design):**
1. **Per-frame kinematic stream (15 Hz, i.e., stride 2 at 30 Hz — every 67 ms):**
   - Body-centered (per-frame Hip-subtracted + torso-yaw canonicalized) 3D joint positions + bone vectors + frame-to-frame velocities + accelerations + hand-to-torso/hand-to-hand distances + global root velocity.
   - *First-day check on Mac:* inspect raw BVH files to check whether InHARD's **38 dropped finger joints** carry real grasp variance; if yes, add compact hand-closure / finger-spread features!
   - *Fix the augmentation bug:* apply 3D rotation/scale/speed/joint-jitter/channel-dropout augmentation **inside the dataloader before** computing bones & velocities.
2. **End-to-end Causal Spatial-Temporal Segmentation Backbone (no frozen window average pooling!):**
   - Per-frame **Spatial GCN** (lightweight 2–3 block GCN or MLP over 21 joints → 128-d per frame at 15 Hz).
   - **Multi-stage Causal Temporal Head:** either **Causal MS-TCN++** (2 stages × 10 layers, dilations $1, 2, 4, \dots, 512$ → **68-second causal receptive field** at 15 Hz!) OR **MiniROAD-style Causal GRU + Short/Long Attention (OnlineTAS)**.
   - **Loss:** per-frame class-balanced / logit-adjusted CE + **MS-TCN truncated MSE smoothing loss** on log-probabilities (eliminates flicker without a 1.0 s sustain wall!) + **causal boundary BCE** + **onset-weighted loss** for short actions.
   - **Decoder:** class-conditional or duration-aware hysteresis / causal Viterbi with learned training-only bigram/duration prior (no 1.0 s sustain threshold that kills 0.40 s actions!).
3. **Evaluation Protocol Upgrade (Strict, Zero Leakage, 5× More Statistical Power):**
   - Keep `P02, P05, P06, P07` **100% sealed** as final test subjects.
   - Replace the noisy 2-subject P13/P14 conjunction gate with **5-fold subject-grouped CV across the 10–12 dev subjects** (reporting pooled + subject-clustered bootstrap 95% CIs on Frame Acc, Macro-F1, Target Macro-F1, F1@{10,25,50}, Edit, BG FP, `<1 s` recall, and onset latency).

### Track 2 (Fix the Multimodal / Object-State Branch Properly — InHARD + IKEA ASM)
Once Track 1 gives a strong, clean frame-level online skeleton backbone (~65–75% Frame Acc, ~0.60+ F1@50):
1. **Immediate Zero-Retraining Diagnostic on Mac (takes <2 minutes):**
   - Re-run the Phase 38 appearance fusion screen using the **uncrushed 1536-d `frame_cls`** (or fit-only PCA-128, NOT random Gaussian `768→32`) and inspect the **full 14×14 confusion matrix** of the skeleton stream on P13/P14 & P15/P16 so you see *exactly* what errors exist before designing the fusion head.
2. **Real Online Object-State Stream (replacing `glove_center`):**
   - Run a real lightweight detector/tracker (**YOLO-World / GroundingDINO + ByteTrack** or **MediaPipe Hands + full-frame/wide-ROI DINOv2**) on **`overhead` + `left45`/`right45`** to emit an explicit causal **object-and-workstation state vector** at 6 Hz:
     - `screwdriver_in_cradle`, `screwdriver_near_hand`, `hand_in_component_bins`, `hand_on_fixture`, `hand_on_tablet`, plus uncrushed wide-hand-crop DINOv2 features.
   - Feed that stream into a **gated-residual multimodal fusion layer** inside the causal temporal model with **modality dropout (p=0.5)** during training and an **exact hard gate `a(t)=0 ⇒ zero residual ⇒ exact skeleton logits`**.
   - Test the **same architecture** on **online IKEA ASM** (where same-verb object confusion is 32.4% instead of 1.3%!), proving genuine cross-dataset object disambiguation that beats temporal-shuffle and wrong-object controls!

### Track 3 (If You Need to Submit the Current Workshop Paper Soon)
If the Aug 4 IEEE paper ([root.tex](../docs/paper/latex/root.tex)) has an imminent deadline before Track 1–2 retraining finishes:
- **Must fix the Table 2 vs. Table 3 contradiction** before submission: clearly explain why `phase38_target_probe` (full 1536-d CLS, 4 target classes only) reached `0.5149` vs. `0.2201` shuffle / `0.1158` wrong-object, whereas `run_appearance_skeleton_screen` (random-projected 64-d CLS, 14 classes including background) scored `0.1150`, AND explicitly report that `skeleton_only` had only 3 `2↔8` and 0 `3↔9` confusions in the calibration target families!
- Better yet: **run Track 1 + Track 2 on your M3 Max Mac first** (the skeleton model takes minutes per fold on MPS!) so the paper reports an honest, compelling **positive breakthrough** instead of a confounded negative result.

---

## 6. Ordered Execution Plan (Cheapest Falsification First, on Mac M3 Max)

| Step | Experiment | Compute Cost (M3 Max) | Falsification Question |
|---:|---|---|---|
| **0** | **Mac Data & BVH Audit:** (a) check variance of all 59 BVH joints (do the 38 finger joints carry real grasp motion?); (b) dump full 14×14 confusion matrix of current Phase 16 / Phase 32 skeleton on dev subjects; (c) verify `frame_cls` 1536-d vs `projected_cls` 64-d in the appearance screen. | ~2 minutes (CPU) | Confirms finger-joint utility, exact skeleton error anatomy, and how much of the appearance collapse was random-projection damage. |
| **1** | **End-to-End Frame-Level Causal Skeleton TAS (15 Hz):** lightweight per-frame Spatial GCN + 2-stage Causal MS-TCN++ (68 s receptive field) with joint+bone+vel + online augmentation + truncated-MSE smoothness loss, evaluated via 5-fold subject-grouped CV on dev subjects (P02/P05/P06/P07 untouched). | ~15–25 min total on MPS | Does removing windowed average pooling + 6 s memory ceiling jump InHARD online F1@50 from ~0.36–0.49 toward 0.60–0.70+ and `<1 s` recall from 0.04 to >0.40? |
| **2** | **Causal Temporal Architecture & Grammar Ablation:** compare Causal MS-TCN++ vs. Causal GRU + OnlineTAS short/long memory bank vs. + causal transition/duration decoder. | ~20–30 min on MPS | Which causal temporal mechanism best captures InHARD's 95% procedural grammar (`Picking→Put down component`, `Assemble→Put down screwdriver`) without lag? |
| **3** | **Workstation & Multi-View Object-State Stream:** replace `glove_center` with real hand/tool/cradle/bin detection (or wide-ROI + `left45`/`right45` + uncrushed DINOv2) + gated residual fusion with exact missing-RGB fallback and shuffle/wrong-object controls. | ~1–2 hours on MPS | Does aligned visual/object state beat skeleton-only AND beat temporal-shuffle & wrong-object controls on both **online InHARD** and **online IKEA ASM**? |
| **4** | **Decide on G2 New Data Collection:** only *after* Steps 1–3 show the true ceiling of InHARD + IKEA ASM. | Decision gate | Avoids spending weeks collecting 480–1,440 events to "fix" problems that were actually architectural bugs. |

Results of Steps 0–2: [tas_results/README.md](tas_results/README.md).
