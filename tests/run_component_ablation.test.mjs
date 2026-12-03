import assert from "node:assert/strict";
import test from "node:test";

import {
  FAMILIES, evaluationPredictions, fitRows, fuse, normalizeAppearance,
  runScreen, trainAppearance, trainGate,
} from "../scripts/run_appearance_skeleton_screen.mjs";
import {
  CONDITIONS, FIXED_WEIGHTS, argmaxPredictions, fixedFamilyFusion,
  fullClassAverage, runComponentAblation,
} from "../scripts/run_component_ablation.mjs";

function fixture() {
  const classes = 10;
  const dimensions = 4;
  const labels = [];
  const skeleton = [];
  const appearance = [];
  const boundary = [];
  const availability = [];
  const fresh = [];
  const recordings = [];
  for (const [recording, role] of [["P01_R01", "fit"], ["P13_R02", "evaluation"], ["P14_R01", "evaluation"]]) {
    const start = labels.length;
    for (let local = 0; local < 16; local += 1) {
      const label = [2, 8, 3, 9][Math.floor(local / 2) % 4];
      labels.push(label);
      const opposite = { 2: 8, 8: 2, 3: 9, 9: 3 }[label];
      const probabilities = Array(classes).fill(0.01);
      probabilities[label] = 0.29;
      probabilities[opposite] = 0.63;
      skeleton.push(...probabilities);
      appearance.push(...[2, 8, 3, 9].map((classId) => classId === label ? 2 : -1));
      boundary.push(local % 3 === 0 ? 1 : 0);
      availability.push(local === 5 ? 0 : 1);
      fresh.push(local % 2);
    }
    recordings.push({ recording, subject: recording.slice(0, 3), role, start, stop: labels.length });
  }
  return {
    rows: labels.length, classes, dimensions, background: 0, recordings,
    labels: Int32Array.from(labels), skeleton: Float64Array.from(skeleton),
    appearance: Float64Array.from(appearance), boundary: Float64Array.from(boundary),
    availability: Uint8Array.from(availability), fresh: Uint8Array.from(fresh),
    manifest: { receipts: {}, cadence_seconds: 0.5 }, manifestSha256: "synthetic-test-fixture",
  };
}

test("ablation reuses unchanged six-condition screen behavior and preserves every fusion fallback", () => {
  const data = fixture();
  const original = runScreen(data, [0]);
  const ablation = runComponentAblation(data, [0]);
  const conditions = ablation.seeds[0].conditions;
  assert.deepEqual(Object.keys(conditions), Object.keys(CONDITIONS));
  for (const [name, expected] of Object.entries(original.seeds[0].reports)) {
    assert.deepEqual(conditions[name === "fused" ? "full" : name].metrics, expected);
  }
  for (const [name, condition] of Object.entries(conditions)) {
    if (["skeleton_only", "appearance_only"].includes(name)) {
      assert.equal(condition.missing_appearance_fallback, null);
    } else {
      assert.deepEqual(condition.missing_appearance_fallback, { probabilities_exact: true, predictions_exact: true });
    }
    assert.equal(condition.evaluation_predictions.length, 32);
    assert.match(condition.probability_sha256_float64_le, /^[a-f0-9]{64}$/);
    assert.equal(ablation.summary[name].target_macro_f1.population_sd, 0);
  }
  assert.equal(ablation.protocol.evaluation_previously_inspected, true);
  assert.equal(ablation.protocol.evaluation_used_for_training_or_selection, false);
});

test("fixed mixing endpoints and weights preserve family mass, other classes, and unavailable rows", () => {
  const data = fixture();
  const appearance = Float64Array.from(data.skeleton, (_, index) => index % data.classes === 2 ? 0.82 : 0.02);
  for (const weight of [0, ...FIXED_WEIGHTS, 1]) {
    const fused = fixedFamilyFusion(data, appearance, weight);
    for (let row = 0; row < data.rows; row += 1) {
      const offset = row * data.classes;
      for (const family of FAMILIES) {
        const mass = family.reduce((sum, classId) => sum + data.skeleton[offset + classId], 0);
        assert.ok(Math.abs(family.reduce((sum, classId) => sum + fused[offset + classId], 0) - mass) < 1e-14);
        for (const classId of family) {
          const appearanceMass = family.reduce((sum, c) => sum + appearance[offset + c], 0);
          const expected = !data.availability[row] ? data.skeleton[offset + classId]
            : (1 - weight) * data.skeleton[offset + classId] + weight * mass * appearance[offset + classId] / appearanceMass;
          assert.ok(Math.abs(fused[offset + classId] - expected) < 1e-14);
        }
      }
      for (const classId of [0, 1, 4, 5, 6, 7]) assert.equal(fused[offset + classId], data.skeleton[offset + classId]);
      if (!data.availability[row]) {
        assert.deepEqual(fused.subarray(offset, offset + data.classes), data.skeleton.subarray(offset, offset + data.classes));
      }
    }
  }
  assert.throws(() => fixedFamilyFusion(data, appearance, NaN), /weight/);
  const average = fullClassAverage(data, appearance);
  assert.notEqual(average[0], data.skeleton[0]);
  assert.deepEqual(average.subarray(50, 60), data.skeleton.subarray(50, 60));
});

test("intercept-only gates are retrained and cannot use boundary or freshness inputs", () => {
  const data = fixture();
  const fit = fitRows(data);
  const normalized = normalizeAppearance(data, fit).normalized;
  const appearance = trainAppearance(data, normalized, fit, 0).probabilities;
  const intercept = trainGate(data, appearance, fit, 0, false);
  const changed = { ...data, boundary: Float64Array.from(data.boundary, (value) => 1 - value), fresh: Uint8Array.from(data.fresh, (value) => 1 - value) };
  assert.deepEqual(intercept, trainGate(changed, appearance, fit, 0, false));
  assert.ok(intercept.every((parameters) => parameters.length === 1 && Math.abs(parameters[0]) > 0.002));
  assert.deepEqual(fuse(data, appearance, intercept), fuse(changed, appearance, intercept));
  const full = trainGate(data, appearance, fit, 0);
  assert.ok(full.every((parameters) => parameters.length === 5));
  assert.notDeepEqual(intercept.map((parameters) => parameters[0]), full.map((parameters) => parameters[0]));
});

test("changing evaluation labels cannot alter normalization, trained models, or predictions", () => {
  const data = fixture();
  const original = runComponentAblation(data, [0]);
  const labels = Int32Array.from(data.labels);
  for (const recording of data.recordings.filter((entry) => entry.role === "evaluation")) {
    for (let row = recording.start; row < recording.stop; row += 1) labels[row] = { 2: 8, 8: 2, 3: 9, 9: 3 }[labels[row]];
  }
  const changed = runComponentAblation({ ...data, labels }, [0]);
  assert.deepEqual(original.normalization, changed.normalization);
  assert.deepEqual(original.seeds[0].fitted, changed.seeds[0].fitted);
  for (const name of Object.keys(CONDITIONS)) {
    assert.deepEqual(original.seeds[0].conditions[name].evaluation_predictions, changed.seeds[0].conditions[name].evaluation_predictions);
    assert.equal(original.seeds[0].conditions[name].probability_sha256_float64_le, changed.seeds[0].conditions[name].probability_sha256_float64_le);
  }
});

test("decoder removal is per-update argmax with stable first-class tie breaking", () => {
  const data = { rows: 4, classes: 3, boundary: new Float64Array(4), recordings: [{ start: 0, stop: 4 }] };
  const probabilities = Float64Array.from([0.8, 0.1, 0.1, 0.1, 0.8, 0.1, 0.8, 0.1, 0.1, 0.4, 0.4, 0.2]);
  assert.deepEqual(Array.from(argmaxPredictions(data, probabilities)), [0, 1, 0, 0]);
  assert.deepEqual(Array.from(evaluationPredictions(data, probabilities)), [0, 0, 0, 0]);
});
