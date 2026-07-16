# HAR finish-line experiment ledger

Frozen 2026-07-09 from the published “HAR Finish Line — Improve, Freeze,
Package, Submit” plan. These are the only new scientific branches permitted
before the July 26 freeze. A losing or blocked branch is not replaced.

Focused regression command:

```sh
PYTHONPATH=src:scripts .venv/bin/python -m unittest discover \
  -s tests -p 'test_*.py' -v
```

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
