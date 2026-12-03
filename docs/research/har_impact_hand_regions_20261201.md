# Current-frame hand regions on IMPACT

The full-frame ResNet feature averages the worker, hands, bench, and background. This comparison tests whether a fixed hand-centered crop makes local manipulation more observable on the external front camera.

The registered sample contains the same 39 videos from the intersection of the official left and right training lists. The same 8 gradient, 2 checkpoint, and 3 held workers remain disjoint. Official validation and test media stay outside this pilot. The cache uses the original frame/clock and already verified Vision pose, with no labels in the crop plan. The crop is centered at the midpoint of the wrist and index knuckle, translated with the source frame recorded in presentation order. Its side is 22% of the shorter original image dimension and it is resampled to 224 pixels square. Pixels outside the camera image are black. The rectangle uses only the matched hand's Vision coordinates at this or an earlier update.

For a given hand, both crop lanes are zero whenever a required point is missing at either the current update or 12 updates earlier. Startup rows have zero hand regions. The lagged-location control uses the same current image and region size, sampled at the earlier location. It tests the value of current spatial localization with all current full-frame and pose features intact. Each recording resets the lag. The matched full-frame control keeps equal input width with a zero region block. All three arms concatenate identical global RGB and hand landmark inputs, use three paired seeds, and train a causal long TCN for 40 epochs with the existing optimizer and chunk sampler.

The per-hand cross-entropy uses square-root inverse frequency weights from gradient workers. The checkpoint score uses unweighted negative log likelihood after subtracting the log gradient weights, plus 0.25 times boundary BCE. The same correction is fixed at inference for all three arms. Selection uses the earliest minimum on the two checkpoint workers. The full nine-fit grid must exist before held scoring. A separate per-update replay recomputes the geometric crop plans, verifies the cached features by hash, and reproduces every held class ID and metric. Interpret accuracy, foreground verb macro F1, segment F1@50, null FPR, and worker counts together. The same held workers appeared in the previous IMPACT comparisons, so this is an external exploratory result with no promotion authority.

With the existing IMPACT data and feature cache, run from the HAR root.

```sh
export PYTHONPATH=src:scripts
data=data/impact_v1_1_20261201
cache="$data"/hand_regions
sampler=work/sample-impact-hand-regions
output=outputs/impact_hand_regions_20261201
swiftc -swift-version 6 -O -parse-as-library scripts/impact/SampleHandRegions.swift -o "$sampler"
for role in gradient checkpoint; do
  .venv/bin/python scripts/cache_impact_hand_regions.py "$data" "$cache" "$sampler" "$role"
done
.venv/bin/python scripts/train_impact_hand_regions.py train "$data" "$cache" "$sampler" "$output"
.venv/bin/python scripts/cache_impact_hand_regions.py "$data" "$cache" "$sampler" held
for stage in score verify; do
  .venv/bin/python scripts/train_impact_hand_regions.py "$stage" "$data" "$cache" "$sampler" "$output"
done
```
