# Add real IMPACT gradient recordings at fixed training work

The initial IMPACT temporal comparison used up to three recordings per worker. This experiment adds all 30 unused recordings from the same eight gradient workers in the intersection of the published left and right split-1 training lists. The two split-1 validation and test lists, original 39 recordings and all checkpoint and held workers are excluded from the extension. The pinned annotation archive supplies frame-level verb targets for both hands. The additional recordings use the original video verification, Vision geometry and ResNet feature producers.

Both lanes train the same causal long RGB-plus-pose TCN at three paired seeds. The original lane uses 24 gradient recordings. The expanded lane uses the original 24 plus 30 additional recordings. Both draw the same number of chunks per epoch for 40 epochs, equal to the original number of gradient chunks. Every fit has the same optimizer-step budget. Normalization, class weighting and draw probabilities use the assigned gradient recordings for each arm. Each recording remains its own causal sequence.

The two original checkpoint workers supply the same earliest-minimum policy in both arms. Checkpoint loss uses inverse-loss-weight-corrected unweighted verb NLL plus boundary BCE. Inference uses the same correction. Fit the full six-model grid before reading the nine previously used held recordings. Reproduce exact held class IDs and metrics with one-update inference and separate recording resets. Interpret accuracy alongside foreground macro F1, segment F1@50, null false positives and worker performance. The experiment estimates the effect of adding executions from these gradient workers under fixed training work. It is an exploratory external result on previously evaluated held workers.

```sh
export PYTHONPATH=src:scripts
base=data/impact_v1_1_20261201
extra=data/impact_v1_1_gradient_extension_20261201
sampler=work/sample-impact-front
output=outputs/impact_more_data_20261201
.venv/bin/python scripts/extend_impact_gradient.py download "$base" "$extra"
.venv/bin/python scripts/extend_impact_gradient.py cache "$base" "$extra" "$sampler"
for stage in train score verify; do
  .venv/bin/python scripts/train_impact_more_data.py "$stage" "$base" "$extra" "$output"
done
```
