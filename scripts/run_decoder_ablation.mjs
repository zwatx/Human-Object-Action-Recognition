#!/usr/bin/env node
// A matched 2x2 replay of frozen skeleton/fusion predictions and output decoding.
import { createHash } from "node:crypto";
import { readFile } from "node:fs/promises";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { loadInput, metrics, evaluationPredictions, writeOnceJson } from "./run_appearance_skeleton_screen.mjs";
import { argmaxPredictions } from "./run_component_ablation.mjs";

export function runDecoderAblation(data, baseline) {
  const rows = data.recordings.filter((r) => r.role === "evaluation")
    .flatMap((r) => Array.from({ length: r.stop - r.start }, (_, i) => r.start + i));
  if (baseline.input.manifest_sha256 !== data.manifestSha256
      || JSON.stringify(rows) !== JSON.stringify(baseline.input.evaluation_row_indices)
      || rows.some((row, i) => data.labels[row] !== baseline.input.evaluation_labels[i])) {
    throw new Error("Frozen report does not match input manifest, evaluation rows, or labels");
  }
  if (JSON.stringify(baseline.seeds.map((s) => s.seed)) !== "[0,1,2]") {
    throw new Error("Frozen report must contain seeds 0, 1, 2 in order");
  }
  const skeletonDecoded = evaluationPredictions(data, data.skeleton);
  const skeletonRaw = argmaxPredictions(data, data.skeleton);
  const seeds = baseline.seeds.map((seed) => {
    const saved = seed.conditions;
    for (const name of ["skeleton_only", "full", "full_without_decoder"]) {
      const predictions = saved[name]?.evaluation_predictions;
      if (!Array.isArray(predictions) || predictions.length !== rows.length
          || predictions.some((v) => !Number.isInteger(v) || v < 0 || v >= data.classes)) {
        throw new Error(`Invalid saved predictions for ${name}`);
      }
    }
    if (rows.some((row, i) => skeletonDecoded[row] !== saved.skeleton_only.evaluation_predictions[i])
        || saved.full.probability_sha256_float64_le !== saved.full_without_decoder.probability_sha256_float64_le) {
      throw new Error("Skeleton replay or matched fusion probability fingerprint changed");
    }
    const pairs = {
      skeleton_decoded: rows.map((row) => skeletonDecoded[row]),
      skeleton_argmax: rows.map((row) => skeletonRaw[row]),
      fusion_decoded: saved.full.evaluation_predictions,
      fusion_argmax: saved.full_without_decoder.evaluation_predictions,
    };
    const conditions = Object.fromEntries(Object.entries(pairs).map(([name, held]) => {
      const all = new Int32Array(data.rows);
      rows.forEach((row, i) => { all[row] = held[i]; });
      return [name, { metrics: metrics(data, all), evaluation_predictions: held }];
    }));
    const keys = Object.keys(conditions.skeleton_decoded.metrics)
      .filter((key) => typeof conditions.skeleton_decoded.metrics[key] === "number");
    const contrasts = Object.fromEntries(keys.map((key) => {
      const value = (name) => conditions[name].metrics[key];
      const decodedGain = value("fusion_decoded") - value("skeleton_decoded");
      const rawGain = value("fusion_argmax") - value("skeleton_argmax");
      return [key, {
        fusion_gain_with_decoder: decodedGain,
        fusion_gain_without_decoder: rawGain,
        remove_decoder_from_skeleton: value("skeleton_argmax") - value("skeleton_decoded"),
        remove_decoder_from_fusion: value("fusion_argmax") - value("fusion_decoded"),
        fusion_by_decoder_interaction: rawGain - decodedGain,
      }];
    }));
    return { seed: seed.seed, conditions, contrasts };
  });
  return {
    experiment: "matched_skeleton_fusion_decoder_ablation",
    protocol: {
      evidence_scope: "exploratory_reused_calibration_not_confirmatory",
      method: "Frozen prediction replay; no parameter fitting or model selection",
      backbone_temporal_model_retained: true,
      protected_final_accessed: false,
      decoder_is_only_removed_component: true,
    },
    input: { ...baseline.input },
    seeds,
  };
}

async function main(args) {
  if (args.length !== 4 || args[0] !== "--protocol" || args[2] !== "--output") {
    throw new Error("usage: node scripts/run_decoder_ablation.mjs --protocol CONFIG.json --output REPORT.json");
  }
  const configBytes = await readFile(resolve(args[1]));
  const config = JSON.parse(configBytes);
  const root = resolve(dirname(fileURLToPath(import.meta.url)), "..");
  const priorBytes = await readFile(resolve(root, config.baseline_report));
  const digest = (bytes) => createHash("sha256").update(bytes).digest("hex");
  if (digest(priorBytes) !== config.baseline_report_sha256) throw new Error("Frozen baseline report hash mismatch");
  const data = await loadInput(resolve(root, config.input_directory));
  if (data.manifestSha256 !== config.input_manifest_sha256) throw new Error("Protocol input hash mismatch");
  const report = runDecoderAblation(data, JSON.parse(priorBytes));
  report.provenance = { protocol_sha256: digest(configBytes), baseline_report_sha256: digest(priorBytes), source_sha256: {} };
  for (const name of ["run_decoder_ablation.mjs", "run_component_ablation.mjs", "run_appearance_skeleton_screen.mjs"]) {
    report.provenance.source_sha256[name] = digest(await readFile(new URL(name, import.meta.url)));
  }
  await writeOnceJson(resolve(args[3]), report);
  process.stdout.write(`${JSON.stringify({ output: resolve(args[3]), conditions: 4, seeds: 3 })}\n`);
}

if (resolve(process.argv[1] ?? "") === fileURLToPath(import.meta.url)) {
  main(process.argv.slice(2)).catch((error) => {
    process.stderr.write(`error: ${error.message}\n`);
    process.exitCode = 1;
  });
}
