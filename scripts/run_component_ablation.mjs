#!/usr/bin/env node

import { createHash } from "node:crypto";
import { readFile } from "node:fs/promises";
import { resolve } from "node:path";
import { fileURLToPath } from "node:url";

import {
  EVALUATION_SUBJECTS, FAMILIES, FIT_SUBJECTS, RECIPE, SEEDS, TARGET_CLASSES,
  evaluationPredictions, fitRows, fuse, loadInput, metrics, normalizeAppearance,
  shuffledWithinRecordings, trainAppearance, trainGate, writeOnceJson, wrongObject,
} from "./run_appearance_skeleton_screen.mjs";

export const FIXED_WEIGHTS = Object.freeze([0.1, 0.3, 0.5, 0.7, 0.9]);
export const CONDITIONS = Object.freeze({
  skeleton_only: "Fixed skeleton probabilities and the original causal decoder.",
  appearance_only: "Appearance probabilities; retains skeleton boundary timing in the decoder.",
  full: "Full learned family gate and the original causal decoder.",
  ...Object.fromEntries(FIXED_WEIGHTS.map((weight) => [
    `fixed_family_${weight}`, `Appearance weight ${weight} within each skeleton verb family.`,
  ])),
  learned_intercept_only: "Retrained per-family gate with only its intercept; all reliability inputs removed.",
  full_class_average: "Equal full-class probability average; compare with fixed_family_0.5 to isolate the family constraint.",
  full_without_decoder: "Full learned fusion followed by per-update argmax, without temporal decoding.",
  within_recording_appearance_shuffle: "Frozen full gate with appearance timing shuffled within each recording.",
  wrong_object: "Frozen full gate with the two appearance object probabilities swapped in each verb family.",
  forced_missing: "Full fusion with appearance unavailable at every update.",
});

export function fixedFamilyFusion(data, appearance, weight) {
  if (!Number.isFinite(weight) || weight < 0 || weight > 1) {
    throw new Error("appearance weight must be in [0,1]");
  }
  // A one-parameter sigmoid gate gives a fixed mixing weight, including endpoints.
  const intercept = weight === 0 ? -Infinity : weight === 1 ? Infinity
    : Math.log(weight / (1 - weight));
  return fuse(data, appearance, FAMILIES.map(() => [intercept]));
}

export function fullClassAverage(data, appearance) {
  const result = Float64Array.from(data.skeleton);
  for (let row = 0; row < data.rows; row += 1) {
    if (!data.availability[row]) continue;
    for (let classId = 0; classId < data.classes; classId += 1) {
      const offset = row * data.classes + classId;
      result[offset] = (data.skeleton[offset] + appearance[offset]) / 2;
    }
  }
  return result;
}

export function argmaxPredictions(data, probabilities) {
  const predictions = new Int32Array(data.rows);
  for (let row = 0; row < data.rows; row += 1) {
    let best = 0;
    for (let classId = 1; classId < data.classes; classId += 1) {
      if (probabilities[row * data.classes + classId] > probabilities[row * data.classes + best]) {
        best = classId;
      }
    }
    predictions[row] = best;
  }
  return predictions;
}

function digest(values) {
  const bytes = Buffer.alloc(values.length * 8);
  for (let index = 0; index < values.length; index += 1) bytes.writeDoubleLE(values[index], index * 8);
  return createHash("sha256").update(bytes).digest("hex");
}

function equal(left, right) {
  return left.length === right.length && left.every((value, index) => value === right[index]);
}

function fusionConditions(data, appearance, gate, interceptGate, seed) {
  const full = fuse(data, appearance, gate);
  return {
    full,
    ...Object.fromEntries(FIXED_WEIGHTS.map((weight) => [
      `fixed_family_${weight}`, fixedFamilyFusion(data, appearance, weight),
    ])),
    learned_intercept_only: fuse(data, appearance, interceptGate),
    full_class_average: fullClassAverage(data, appearance),
    full_without_decoder: full,
    within_recording_appearance_shuffle: fuse(data, shuffledWithinRecordings(data, appearance, seed), gate),
    wrong_object: fuse(data, wrongObject(data, appearance), gate),
    forced_missing: fuse(data, appearance, gate, true),
  };
}

function summary(seedReports) {
  const summarize = (values) => {
    const mean = values.reduce((sum, value) => sum + value, 0) / values.length;
    return { mean, population_sd: Math.sqrt(values.reduce((sum, value) => sum + (value - mean) ** 2, 0) / values.length) };
  };
  return Object.fromEntries(Object.keys(CONDITIONS).map((name) => {
    const reports = seedReports.map((seed) => seed.conditions[name].metrics);
    const numeric = Object.keys(reports[0]).filter((key) => reports.every((report) => typeof report[key] === "number"));
    return [name, {
      ...Object.fromEntries(numeric.map((key) => [key, summarize(reports.map((report) => report[key]))])),
      target_macro_f1_delta_vs_full: summarize(reports.map((report, index) => (
        report.target_macro_f1 - seedReports[index].conditions.full.metrics.target_macro_f1
      ))),
      per_subject_target_macro_f1: Object.fromEntries(EVALUATION_SUBJECTS.map((subject) => [
        subject, summarize(reports.map((report) => report.per_subject_target_macro_f1[subject])),
      ])),
    }];
  }));
}

export function runComponentAblation(data, seeds = SEEDS) {
  if (!Array.isArray(seeds) || seeds.length < 1 || new Set(seeds).size !== seeds.length
      || seeds.some((seed) => !SEEDS.includes(seed))) {
    throw new Error("seeds must be a unique nonempty subset of 0, 1, and 2");
  }
  const fit = fitRows(data);
  const normalization = normalizeAppearance(data, fit);
  const evaluationRows = data.recordings.filter((recording) => recording.role === "evaluation")
    .flatMap((recording) => Array.from({ length: recording.stop - recording.start }, (_, i) => recording.start + i));
  const seedReports = [];
  for (const seed of seeds) {
    const started = performance.now();
    const model = trainAppearance(data, normalization.normalized, fit, seed);
    const gate = trainGate(data, model.probabilities, fit, seed);
    const interceptGate = trainGate(data, model.probabilities, fit, seed, false);
    const probabilities = {
      skeleton_only: data.skeleton,
      appearance_only: model.probabilities,
      ...fusionConditions(data, model.probabilities, gate, interceptGate, seed),
    };
    const absent = { ...data, availability: new Uint8Array(data.rows) };
    const fallback = fusionConditions(absent, model.probabilities, gate, interceptGate, seed);
    const conditions = {};
    for (const name of Object.keys(CONDITIONS)) {
      const decode = name === "full_without_decoder" ? argmaxPredictions : evaluationPredictions;
      const predictions = decode(data, probabilities[name]);
      const fallbackCheck = fallback[name] ? {
        probabilities_exact: equal(fallback[name], data.skeleton),
        predictions_exact: equal(decode(data, fallback[name]), decode(data, data.skeleton)),
      } : null;
      if (fallbackCheck && (!fallbackCheck.probabilities_exact || !fallbackCheck.predictions_exact)) {
        throw new Error(`missing-appearance fallback failed for ${name}`);
      }
      conditions[name] = {
        metrics: metrics(data, predictions),
        missing_appearance_fallback: fallbackCheck,
        probability_sha256_float64_le: digest(probabilities[name]),
        evaluation_predictions: evaluationRows.map((row) => predictions[row]),
      };
    }
    seedReports.push({
      seed,
      duration_seconds: (performance.now() - started) / 1000,
      fitted: {
        appearance_weights: Array.from(model.weights),
        full_gate: gate.map((parameters) => Array.from(parameters)),
        intercept_gate: interceptGate.map((parameters) => Array.from(parameters)),
      },
      conditions,
    });
  }
  return {
    artifact_version: 1,
    experiment: "causal_skeleton_appearance_component_ablation",
    protocol: {
      evidence_scope: "exploratory_development_calibration_not_untouched_test",
      fit_subjects: FIT_SUBJECTS,
      evaluation_subjects: EVALUATION_SUBJECTS,
      evaluation_used_for_training_or_selection: false,
      evaluation_previously_inspected: true,
      protected_final_accessed: false,
      target_class_ids: TARGET_CLASSES,
      seeds,
      fixed_appearance_weights: FIXED_WEIGHTS,
      conditions: CONDITIONS,
      selection: "All declared conditions reported; no winner selected or hyperparameter tuned.",
      seed_scope: "Appearance classifier and gates only; skeleton checkpoint and appearance projection are fixed.",
      uncertainty_scope: "Population SD across optimization seeds, not new-subject uncertainty.",
      appearance_only_timing: "Uses skeleton boundary probabilities in the shared causal decoder.",
    },
    recipe: RECIPE,
    input: {
      manifest_sha256: data.manifestSha256,
      receipts: data.manifest.receipts,
      rows: data.rows,
      class_count: data.classes,
      appearance_dimensions: data.dimensions,
      cadence_seconds: data.manifest.cadence_seconds ?? null,
      evaluation_row_indices: evaluationRows,
      evaluation_labels: evaluationRows.map((row) => data.labels[row]),
      recordings: data.recordings,
      available_rows: data.availability.reduce((sum, value) => sum + value, 0),
      fresh_rows: data.fresh.reduce((sum, value) => sum + value, 0),
    },
    normalization: { means: Array.from(normalization.means), scales: Array.from(normalization.scales) },
    seeds: seedReports,
    summary: summary(seedReports),
  };
}

async function main(args) {
  if ((args.length !== 4 && args.length !== 6) || args[0] !== "--input" || args[2] !== "--output"
      || (args.length === 6 && args[4] !== "--seed")) {
    throw new Error("usage: node scripts/run_component_ablation.mjs --input INPUT_DIR --output REPORT.json [--seed 0|1|2]");
  }
  const data = await loadInput(resolve(args[1]));
  const seeds = args.length === 6 ? [Number(args[5])] : SEEDS;
  const sourceHashes = {};
  for (const name of ["run_component_ablation.mjs", "run_appearance_skeleton_screen.mjs"]) {
    sourceHashes[`scripts/${name}`] = createHash("sha256").update(await readFile(new URL(name, import.meta.url))).digest("hex");
  }
  const report = runComponentAblation(data, seeds);
  report.source_sha256 = sourceHashes;
  await writeOnceJson(resolve(args[3]), report);
  process.stdout.write(`${JSON.stringify({ output: resolve(args[3]), seeds, duration_seconds: report.seeds.map((seed) => seed.duration_seconds) })}\n`);
}

if (resolve(process.argv[1] ?? "") === fileURLToPath(import.meta.url)) {
  main(process.argv.slice(2)).catch((error) => {
    process.stderr.write(`error: ${error.message}\n`);
    process.exitCode = 1;
  });
}
