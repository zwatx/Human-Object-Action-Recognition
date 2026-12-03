# Digital-twin continuous wrist-rotation comparison

InHARD-DT captures the same industrial task in a virtual workstation with the same motion-capture system. It provides clocked continuous sessions and publisher-trimmed motion captures. The clock audit compares the first eight raw motion rows of 12 publisher trims from three gradient captures with the matching full-sequence values. The numerical match is exact and all starts are within one raw frame of the annotation timestamp. [Dataset landing page](https://zenodo.org/records/7644247) · [Author data description](https://github.com/mejdidallel/InHARD-DT)

The external screen follows the 26 full BVH and CSV pairs in the immutable local manifest. It partitions 12 digital-twin participants into eight gradient, two checkpoint and two held. It uses the four component and screwdriver actions as its target vocabulary and groups other moments together. Different target actions active simultaneously are ambiguous and are masked. Annotation tails are clipped to the available video-free BVH clock, with clipped interval counts in the recording receipts. The BVH header supplies the clock for each recording. Decisions occur every 60 raw frames and use only the current and immediately preceding half-interval pose. The dataset does not establish participant disjointness across its physical and virtual releases, so this screen uses digital-twin recordings alone.

Both arms use body-root-relative locations from the same 21 body joints, their trailing position differences, and root displacement. The matched control has a zero block the size of the wrist-rotation features. The candidate adds local wrist Euler sine/cosine values and circular differences over the last 30 raw frames. Each recording resets temporal and geometric state. The two arms use the same three seeds, long causal TCN, weighted cross-entropy and boundary loss, fixed gradient-only moments, and earliest validation-loss checkpoint. Transitions have boundary supervision when both adjacent labels are known. The wrist channel is the sole input difference. All six model receipts precede held access. Record update accuracy, macro F1 over supported target classes, per-class recall, and other-class false positives. Rebuild outputs with one update at a time and verify exact class IDs and recomputed metrics.

```sh
export PYTHONPATH=src:scripts
root=data/inhard_dt_20261201
out=outputs/inhard_dt_wrist_20261201
.venv/bin/python scripts/prepare_inhard_dt_skeletons.py "$root" annotations
.venv/bin/python scripts/prepare_inhard_dt_skeletons.py "$root" skeletons
.venv/bin/python work/har-morning-20261201/audit-dt-trims.py
for role in gradient checkpoint; do
  .venv/bin/python scripts/cache_inhard_dt_updates.py "$root" "$role"
done
.venv/bin/python scripts/train_inhard_dt_wrist.py train "$root" "$out"
.venv/bin/python scripts/cache_inhard_dt_updates.py "$root" held
for stage in score verify; do
  .venv/bin/python scripts/train_inhard_dt_wrist.py "$stage" "$root" "$out"
done
```

The results apply only to the chosen digital-twin target vocabulary, current held workers and causal cadence. They carry no physical InHARD promotion authority.
