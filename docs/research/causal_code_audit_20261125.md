# HAR code audit

The audit covered the active Python package, experiment scripts, and tests, plus syntax checks for the JavaScript and shell entry points. The first pass combined static checks with targeted tracing and reproduction of causal timing, prediction receipts, class taxonomy, and interrupted training. Archived code copies inside prior experiment bundles retain their original receipts.

## Fixes

| Area | Finding | Change |
| --- | --- | --- |
| Development protocol | The temporal trainer hashed a protected split when that file was present, even though it trained from the development split. | Hash the files the mode actually uses. Existing development resume metadata may retain its old unused digest and can resume without opening the protected array. |
| Prediction evidence | The stream audit accepted a mismatched declared prediction digest and substituted a fresh one. | Compare the recorded digest before opening predictions. Check trained temporal cache and checkpoint hashes when the relevant receipts exist. |
| Training resume | Device transfer left restored EMA tensors on the CPU. Rejected resumes rewrote run configuration. Tied validation scores could extend patience after a restart. | Restore weights into existing EMA buffers, validate before writing config, and retain the first winning epoch. Require a winning checkpoint and honor completed patience. Accept prior-format contracts when the omitted options have their historical defaults. |
| Temporal startup | Padded input rows at a recording boundary can activate biased layers, so the initial supervised chunk need not match streaming inference. A pointwise head also kept unnecessary state. | Add exact recording-start chunk alignment for new fits and share the streaming state path. The new benchmark uses model-level zero padding at the start of each recording. |
| Streaming cost | A single live update recomputes earlier hidden activations when the temporal head carries raw embeddings. | Offer an opt-in layer-input cache. It halves the long head's state and reproduces the raw and historically decoded labels on the verified development streams. |
| Causal evaluation | Onset detection could count an aligned short segment as both detected and skipped while withholding its latency. Other diagnostics used a fixed context length. | Determine observability from the actual update grid, confirm within each segment, and measure delay at the confirming update. Pass the declared input window into context reporting. |
| Clip evaluation | Missing class IDs broke confusion plots. Early recognition used a 120-frame default for shorter input tensors. | Keep the configured taxonomy in plots, and compute prefixes from the actual clip length. |
| Portability | Historical integration checks assumed complete development inputs. The LaTeX validator still required numerical claims from an older narrative and another paper branch. | Distinguish missing optional historical inputs from corrupted present inputs. Match the current preprint's metric rows and evidence, and keep its source text. |

Static checks covered undefined names, invalid syntax, duplicate definitions, and unused imports and variables across the active implementation. The numerical benchmark verification uses scikit-learn plus an independent frame segment matcher, edit distance, and onset reconstruction. The full list of experiment commands and evidence locations is in the experiment index.

Historical annotation and Phase 32 reconstruction checks need the original hashed `data/processed_xsubject_phase16/train.npz`. The new campaign uses a separate verified development payload with exact recorded windows. Its benchmark results use the same three allowed calibration recordings in every comparison. The existing preprint check verified its stored PDF and evidence. A fresh PDF build needs a LaTeX compiler.
