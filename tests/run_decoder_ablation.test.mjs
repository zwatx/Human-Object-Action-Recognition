import assert from "node:assert/strict";
import test from "node:test";
import { evaluationPredictions } from "../scripts/run_appearance_skeleton_screen.mjs";
import { runDecoderAblation } from "../scripts/run_decoder_ablation.mjs";

function fixture() {
  const data = {
    rows: 8, classes: 10, background: 0,
    labels: Int32Array.from([2, 8, 2, 2, 3, 9, 3, 3]),
    skeleton: new Float64Array(80), boundary: new Float64Array(8),
    recordings: [
      { recording: "P13_R02", subject: "P13", role: "evaluation", start: 0, stop: 4 },
      { recording: "P14_R01", subject: "P14", role: "evaluation", start: 4, stop: 8 },
    ],
    manifestSha256: "fixture", manifest: { cadence_seconds: 0.5 },
  };
  data.labels.forEach((label, i) => { data.skeleton[i * 10 + label] = 1; });
  const decoded = Array.from(evaluationPredictions(data, data.skeleton));
  const baseline = {
    input: { manifest_sha256: "fixture", evaluation_row_indices: [0, 1, 2, 3, 4, 5, 6, 7], evaluation_labels: Array.from(data.labels) },
    seeds: [0, 1, 2].map((seed) => ({ seed, conditions: {
      skeleton_only: { evaluation_predictions: decoded },
      full: { evaluation_predictions: decoded, probability_sha256_float64_le: "same" },
      full_without_decoder: { evaluation_predictions: Array.from(data.labels), probability_sha256_float64_le: "same" },
    } })),
  };
  return { data, baseline };
}

test("matched 2x2 distinguishes common decoder effect from appearance gain", () => {
  const { data, baseline } = fixture();
  const report = runDecoderAblation(data, baseline);
  for (const seed of report.seeds) {
    assert.equal(seed.conditions.skeleton_argmax.metrics.frame_accuracy, 1);
    assert.equal(seed.conditions.skeleton_decoded.metrics.frame_accuracy, 0.75);
    assert.equal(seed.contrasts.frame_accuracy.fusion_gain_without_decoder, 0);
    assert.equal(seed.contrasts.frame_accuracy.fusion_gain_with_decoder, 0);
    assert.equal(seed.contrasts.frame_accuracy.remove_decoder_from_skeleton, 0.25);
    assert.equal(seed.contrasts.frame_accuracy.fusion_by_decoder_interaction, 0);
  }
});

test("rejects mismatched row provenance and unequal fusion probabilities", () => {
  const { data, baseline } = fixture();
  baseline.input.evaluation_row_indices.reverse();
  assert.throws(() => runDecoderAblation(data, baseline), /does not match/);
  baseline.input.evaluation_row_indices.reverse();
  baseline.seeds[0].conditions.full_without_decoder.probability_sha256_float64_le = "different";
  assert.throws(() => runDecoderAblation(data, baseline), /fingerprint changed/);
});

test("rejects invalid saved labels instead of reporting plausible partial scores", () => {
  const { data, baseline } = fixture();
  baseline.seeds[1].conditions.full.evaluation_predictions = [2];
  assert.throws(() => runDecoderAblation(data, baseline), /Invalid saved predictions/);
});
