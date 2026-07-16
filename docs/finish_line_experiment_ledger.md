# HAR finish-line experiment ledger

Frozen 2026-07-09 from the published “HAR Finish Line — Improve, Freeze,
Package, Submit” plan. These are the only new scientific branches permitted
before the July 26 freeze. A losing or blocked branch is not replaced.

Focused regression command:

```sh
PYTHONPATH=src:scripts .venv/bin/python -m unittest discover \
  -s tests -p 'test_*.py' -v
```

## T2 — causal temporal segmentation (Phase 16)

Status: active, explicitly authorized by the owner on 2026-07-10 as a
post-freeze branch. T2 does not reopen or modify the completed submission
package. A losing two-seed continuation check ends the branch; no replacement,
window/memory/depth sweep, RGB extension, or decoder tuning is authorized.

The initial endpoint seed-0 process exited after epoch 24 before writing
`last.pt`. Because the original trainer did not preserve optimizer/scheduler/RNG
state, that partial artifact is quarantined at
`outputs/phase16/endpoint_s0_interrupted_epoch25_20260710` and is not evidence.
The registered restart begins at epoch 0 and atomically writes exact model,
optimizer, scheduler, sampler, augmentation, Torch, NumPy, and MPS RNG state
after every epoch. Only an exact state-contract resume is permitted.

Frozen data and control contract:

- InHARD xsubject split, skeleton only, 30 Hz timeline, 45-frame causal local
  window, and one update every 15 frames.
- The endpoint target is the action/background state at the update timestamp;
  background remains class 13. The first transition interval begins at frame 0;
  later intervals begin at the preceding update. A transition target is positive
  when any annotated state change occurs in that interval.
- The endpoint-only control uses the existing ST-GCN and unmodified training
  recipe: 60 epochs, batch size 32, SGD 0.05, weight decay 1e-4, seeds 0–2.
- The endpoint control's 256-dimensional pooled embeddings are cached and the
  encoder weights stay frozen during temporal-head training.

Frozen temporal contract:

- Three residual causal Conv1d layers, 128 hidden channels, kernel 3, dilations
  1/2/3, ReLU, dropout 0.2. The exact left context and carried state are 12
  update embeddings (6 seconds).
- Training chunks contain a real 12-update warm-up excluded from loss and a
  24-update supervised body. Transition-containing chunks receive 2x sampling
  weight. AdamW uses learning rate 1e-3, weight decay 1e-4, batch size 32, and
  60 epochs. Checkpoint selection minimizes validation class CE plus weighted
  boundary BCE; the boundary positive weight is the training negative/positive
  ratio. No smoothness loss is used.
- The decoder requires two consecutive updates for an ordinary label switch,
  releases immediately at boundary probability >= 0.5, uses a one-update
  refractory period, and uses no duration prior.
- Boundary event F1 uses one-to-one matching at +/-1 update. Duration-bucket
  recall uses sustain-confirmed detection for <1 s, 1–2 s, 2–4 s, and >=4 s.

Registered execution:

```sh
PYTHONPATH=src:scripts .venv/bin/python scripts/phase16_audit.py
PYTHONPATH=src:scripts .venv/bin/python scripts/phase16_prepare.py
PYTHONPATH=src .venv/bin/python -m har.train \
  --data data/processed_xsubject_phase16 \
  --out outputs/phase16/endpoint_s0 --epochs 60 --seed 0 --save-state
PYTHONPATH=src:scripts .venv/bin/python scripts/phase16_embed_updates.py \
  --run outputs/phase16/endpoint_s0 --out data/phase16_embeddings_s0
PYTHONPATH=src:scripts .venv/bin/python scripts/phase16_train_tcn.py \
  --data data/phase16_embeddings_s0 --out outputs/phase16/temporal_s0 --seed 0
PYTHONPATH=src:scripts .venv/bin/python scripts/phase16_eval_tcn.py \
  --data data/phase16_embeddings_s0 --run outputs/phase16/temporal_s0 \
  --out outputs/phase16/temporal_stream_s0
```

Run the same fixed commands for seed 1. Continue to seed 2 only if every
two-seed gate row passes against the corresponding existing T1 seeds 0–1 mean:
F1@50 +0.015, edit +2 points, macro-F1 +0.005, frame accuracy no worse than
-0.005, and no median onset-latency regression. Final promotion requires the
three-seed mean against the existing T1 three-seed mean to reach F1@50 +0.020,
edit +3 points, macro-F1 +0.010, frame accuracy no worse than -0.005, and no
median onset-latency regression. S0 is reported diagnostically only.

## S0 — InHARD T1 stride-parity skeleton control

Status: completed and not adopted. The existing InHARD T1 recipe was
unchanged; only the training-window stride changed from 30 to the deployed /
evaluation stride 15. Seed 0 failed the registered adoption gate: at tau 0,
frame accuracy was 0.4480, macro-F1 0.2538, and F1@50 0.1333. Against the
existing seed-0 T1 result, the deltas were -0.58 point, +0.0378, and -0.0081
respectively. Seeds 1–2 subsequently ran only as S1's required matched
control. The final S0 three-seed mean was 0.4522 frame accuracy, 0.2478
macro-F1, and 0.1325 F1@50; the existing T1 remains citable.

```sh
PYTHONPATH=src .venv/bin/python scripts/phase15_t1_prepare.py \
  --dataset inhard --stride 15 --out data/processed_xsubject_t1_s15
PYTHONPATH=src .venv/bin/python -m har.train \
  --data data/processed_xsubject_t1_s15 \
  --out outputs/phase15/inhard_t1_s15_s0 --epochs 60 --seed 0
PYTHONPATH=src .venv/bin/python -m har.stream_eval \
  --data data/processed_xsubject_t1_s15 \
  --run outputs/phase15/inhard_t1_s15_s0 \
  --window 60 --stride 15 --thresholds 0.0 0.3 0.5 0.7 0.9 \
  --out outputs/phase15/s0_inhard_t1_s15_s0
```

Seed-0 gate against the existing T1 skeleton seed 0: macro-F1 and F1@50
must each improve by at least 0.01 absolute, with no more than a 0.5-point
frame-accuracy loss. Adoption additionally requires seeds 1–2 and the same
gate on the three-seed mean against the existing T1 mean.

## S1 — live-trained InHARD T1-fusion

Status: completed and not promoted. Corrected extraction and live-data
preparation passed. Seed-0 training was stopped at the user's requested
system-update boundary after epoch 7; the durable partial run (best window-val
accuracy 0.5737) is quarantined at
`outputs/phase15/inhard_t1_s15_live_fusion_s0_interrupted_epoch7_20260709`.
Because the trainer does not checkpoint optimizer/scheduler state, the registered
seed-0 run restarted from epoch 0 rather than resuming approximately.
A pre-training audit withdrew every earlier Stage B artifact and result. The
old extractor approximated the ~119 Hz BVH clock as 120 Hz, causing up to
~3.4 s of drift, and FFmpeg's 6 Hz resampler could select a native frame just
after an update. Artifact contract v3 now uses each recording's exact BVH
frame period and decimation step, verifies CSV clock residuals below 20 ms,
stores every RGB timestamp, selects the prior 6 Hz slot, rejects v1/v2 files,
and records decode-unavailable windows without recycling a stale frame.

The original P01_R01 run (136.6 s end to end; 1.07 h linear projection for
29 recordings) remains a runtime-feasibility measurement only; its pre-v3
artifact is invalid. The corrected v3 P01_R01 artifact is reusable (1,041
windows, 1,038 detections, 3 reused centers, no fallback/decode/zero windows,
47.5 s processing). Corrected local smoke tests and 15 focused regressions
pass. The production rerun completed all 38 xsubject recordings in 3,630.9 s
wall time (2,248.3 s fetch; 35 uncached recordings; 0.84 h projected for 29).
The cached validation pass confirmed 32,805 exact-grid windows: 23,603 train
and 9,202 validation. Aggregate QC is 32,367 true detections, 438 reused
centers, and zero fallback, no-crop, decode-unavailable, zero-feature, or EOF
windows; maximum annotation clock residual is 4.205 ms. Nonzero embeddings
are unit-normalized within 1.2e-7. A corrupt local P02_R02 copy was detected
by decode telemetry and replaced from the archive; the replacement decodes
all 10,477 advertised frames.

```sh
PYTHONPATH=src:scripts .venv/bin/python scripts/phase15_stageb_inhard.py \
  --out data/rgb_stream_features/inhard_s1 --recordings P01_R01
PYTHONPATH=src:scripts .venv/bin/python scripts/phase15_stageb_inhard.py \
  --out data/rgb_stream_features/inhard_s1 --split all
PYTHONPATH=src .venv/bin/python scripts/phase15_t1_prepare.py \
  --dataset inhard --stride 15 \
  --rgb-stream data/rgb_stream_features/inhard_s1 \
  --out data/processed_xsubject_t1_s15_live
PYTHONPATH=src .venv/bin/python -m har.train \
  --data data/processed_xsubject_t1_s15_live \
  --rgb-features data/processed_xsubject_t1_s15_live/rgb_dinov2_live.npz \
  --out outputs/phase15/inhard_t1_s15_live_fusion_s0 --epochs 60 --seed 0
PYTHONPATH=src .venv/bin/python -m har.stream_eval \
  --data data/processed_xsubject_t1_s15_live \
  --run outputs/phase15/inhard_t1_s15_live_fusion_s0 \
  --rgb-stream data/rgb_stream_features/inhard_s1 \
  --window 60 --stride 15 --thresholds 0.0 0.3 0.5 0.7 0.9 \
  --out outputs/phase15/s1_inhard_t1_s15_live_fusion_s0
```

Seed-0 gate against matched S0: macro-F1 and F1@50 must each improve by at
least 0.01 absolute, with no more than a 0.5-point frame-accuracy loss. Final
promotion requires the same gate on the three-seed S1 mean against both the
three-seed S0 mean and the existing three-seed T1 mean.

The restarted seed 0 passed its gate at tau 0: frame accuracy 0.4828,
macro-F1 0.2843, and F1@50 0.1517. This authorized the registered matched
confirmation and no other branch. Final tau-0 results were:

| variant | seed 0 | seed 1 | seed 2 | three-seed mean |
|---|---:|---:|---:|---:|
| S0 frame accuracy | 0.4480 | 0.4538 | 0.4549 | 0.4522 |
| S0 macro-F1 | 0.2538 | 0.2383 | 0.2514 | 0.2478 |
| S0 F1@50 | 0.1333 | 0.1331 | 0.1313 | 0.1325 |
| S1 frame accuracy | 0.4828 | 0.4741 | 0.4677 | 0.4749 |
| S1 macro-F1 | 0.2843 | 0.2719 | 0.2798 | 0.2787 |
| S1 F1@50 | 0.1517 | 0.1321 | 0.1326 | 0.1388 |

Against S0, S1 gained 0.0227 frame accuracy, 0.0308 macro-F1, and 0.00625
F1@50. Against the existing T1 three-seed mean, it gained 0.0178, 0.0521,
and 0.00298 respectively. The F1@50 gain was below the registered 0.01
minimum in both comparisons, so S1 is not promoted. No repair run,
replacement candidate, or IKEA live extension was opened.
`scripts/check_phase15_gate.py` recomputes this decision from the nine frozen
S0/S1/incumbent stream reports and verifies the shared evaluation protocol.

## A1 — NTU-60 initialization for IKEA S3 + DINOv3

Status: technical compatibility passed; operationally stopped pending proof
that the owner or institution accepted the NTU RGB+D Release Agreement and
that this is academic, non-commercial use. The OpenMMLab-derived pose file is
available and integrity-checked, but availability does not satisfy NTU’s use
terms. No NTU preprocessing or training will run without that confirmation.

If authorization is confirmed, A1 remains bounded to one repo-native COCO-17
adapter, one exact S3 backbone pretraining run, strict backbone-only transfer,
and the registered seed-0 gate: at least +0.5 top-1 point, improving exact-label
McNemar at p < 0.05, and no significant same-verb or cross-verb regression.
