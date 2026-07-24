import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { execFile } from "node:child_process";
import { mkdtemp, readFile, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { promisify } from "node:util";
import test from "node:test";

import {
  ALLOWED_RECORDINGS,
  loadInput,
  runScreen,
} from "../scripts/run_appearance_skeleton_screen.mjs";

const execFileAsync = promisify(execFile);
const RUNNER = fileURLToPath(new URL(
  "../scripts/run_appearance_skeleton_screen.mjs",
  import.meta.url,
));
const EXPECTED_RECORDINGS = [
  "P01_R01", "P01_R02", "P01_R03",
  "P03_R01", "P03_R03", "P03_R04",
  "P04_R01", "P04_R02",
  "P08_R01", "P08_R02", "P08_R03", "P08_R04",
  "P09_R01", "P09_R02", "P09_R03",
  "P10_R01", "P10_R02", "P10_R03",
  "P11_R01", "P11_R02",
  "P12_R01", "P12_R02",
  "P13_R02", "P14_R01", "P14_R02",
];

function encode(values, kind) {
  const width = kind === "u8" ? 1 : 4;
  const buffer = Buffer.alloc(values.length * width);
  values.forEach((value, index) => {
    if (kind === "i32") buffer.writeInt32LE(value, index * width);
    else if (kind === "f32") buffer.writeFloatLE(value, index * width);
    else buffer.writeUInt8(value, index);
  });
  return buffer;
}

async function fixture() {
  const root = await mkdtemp(join(tmpdir(), "appearance-screen-"));
  const classCount = 10;
  const dimensions = 4;
  const labels = [];
  const skeleton = [];
  const appearance = [];
  const boundary = [];
  const availability = [];
  const fresh = [];
  const recordings = [];
  for (let recordingIndex = 0; recordingIndex < ALLOWED_RECORDINGS.length; recordingIndex += 1) {
    const recording = ALLOWED_RECORDINGS[recordingIndex];
    const start = labels.length;
    for (let local = 0; local < 8; local += 1) {
      const label = [2, 8, 3, 9][local % 4];
      labels.push(label);
      const probabilities = Array(classCount).fill(0.01);
      const wrongIdentity = label === 2 ? 8 : label === 8 ? 2 : label === 3 ? 9 : 3;
      probabilities[wrongIdentity] = 0.63;
      probabilities[label] = 0.29;
      skeleton.push(...probabilities);
      appearance.push(
        label === 2 ? 2 : label === 8 ? -2 : 0,
        label === 3 ? 2 : label === 9 ? -2 : 0,
        label === 2 || label === 8 ? 1 : -1,
        (recordingIndex % 3) * 0.01,
      );
      boundary.push(local % 2 === 0 ? 1 : 0);
      availability.push(1);
      fresh.push(local % 2);
    }
    recordings.push({
      recording,
      subject: recording.slice(0, 3),
      role: recordingIndex < 22 ? "fit" : "evaluation",
      start,
      stop: labels.length,
    });
  }
  const buffers = {
    "labels.i32": encode(labels, "i32"),
    "skeleton_probabilities.f32": encode(skeleton, "f32"),
    "appearance_features.f32": encode(appearance, "f32"),
    "boundary_probabilities.f32": encode(boundary, "f32"),
    "availability.u8": encode(availability, "u8"),
    "fresh.u8": encode(fresh, "u8"),
  };
  const receipts = {};
  for (const [name, buffer] of Object.entries(buffers)) {
    receipts[name] = createHash("sha256").update(buffer).digest("hex");
    await writeFile(join(root, name), buffer);
  }
  const manifest = {
    version: 1,
    appearance_contract: "causal_localized_cls_same_update",
    skeleton_contract: "frozen_family_mass_and_timing",
    rows: labels.length,
    class_count: classCount,
    appearance_dimensions: dimensions,
    background_id: 0,
    cadence_seconds: 0.5,
    recordings,
    receipts,
  };
  await writeFile(join(root, "manifest.json"), `${JSON.stringify(manifest)}\n`);
  return { root, manifest };
}

test("loads the exact binary contract and runs deterministic three-seed controls", async () => {
  assert.deepEqual(ALLOWED_RECORDINGS, EXPECTED_RECORDINGS);
  assert.equal(ALLOWED_RECORDINGS.includes("P03_R02"), false);
  assert.equal(ALLOWED_RECORDINGS.includes("P04_R03"), false);
  assert.equal(ALLOWED_RECORDINGS.includes("P03_R04"), true);
  assert.equal(ALLOWED_RECORDINGS.includes("P08_R04"), true);

  const { root, manifest } = await fixture();
  assert.deepEqual(
    manifest.recordings.map(({ recording, role }) => [recording, role]),
    EXPECTED_RECORDINGS.map((recording, index) => [
      recording,
      index < 22 ? "fit" : "evaluation",
    ]),
  );
  const input = await loadInput(root);
  const first = runScreen(input);
  const second = runScreen(input);

  assert.deepEqual(first, second);
  assert.deepEqual(first.seeds.map(({ seed }) => seed), [0, 1, 2]);
  assert.equal(first.protocol.evaluation_used_for_training_or_selection, false);
  for (const seed of first.seeds) {
    assert.deepEqual(seed.reports.forced_missing, seed.reports.skeleton_only);
    assert.equal(seed.acceptance.checks.exact_missing_fallback, true);
    assert.ok("within_recording_appearance_shuffle" in seed.reports);
    assert.ok("wrong_object" in seed.reports);
    assert.notEqual(seed.reports.fused.latency_proxy_seconds, null);
    assert.deepEqual(Object.keys(seed.reports.fused.target_per_class), ["2", "3", "8", "9"]);
    assert.deepEqual(
      Object.keys(seed.reports.fused.per_subject_target_macro_f1),
      ["P13", "P14"],
    );
    assert.deepEqual(
      Object.keys(seed.acceptance.checks),
      [
        "target_macro_f1_at_least_plus_0_05",
        "confusion_reduction_at_least_20_percent_each_family",
        "nonnegative_target_macro_f1_delta_each_evaluation_subject",
        "global_macro_f1_no_worse_than_minus_0_02",
        "edit_no_worse_than_minus_2",
        "ordered_fused_strictly_beats_within_recording_appearance_shuffle",
        "ordered_fused_strictly_beats_wrong_object",
        "exact_missing_fallback",
      ],
    );
  }
});

test("fails closed on a recording outside the frozen allowlist", async () => {
  const { root, manifest } = await fixture();
  manifest.recordings[0].recording = "P01_R99";
  await writeFile(join(root, "manifest.json"), `${JSON.stringify(manifest)}\n`);
  await assert.rejects(loadInput(root), /recording allowlist or order drifted/);
});

test("rejects receipt drift before using an input array", async () => {
  const { root } = await fixture();
  const path = join(root, "availability.u8");
  const bytes = await readFile(path);
  bytes[0] = 0;
  await writeFile(path, bytes);
  await assert.rejects(loadInput(root), /SHA-256 receipt mismatch for availability\.u8/);
});

test("CLI creates an immutable report and refuses to overwrite it", async () => {
  const { root } = await fixture();
  const output = join(root, "report.json");
  const arguments_ = [RUNNER, "--input", root, "--output", output];
  await execFileAsync(process.execPath, arguments_);
  const report = JSON.parse(await readFile(output, "utf8"));
  assert.equal(report.artifact_version, 1);
  await assert.rejects(
    execFileAsync(process.execPath, arguments_),
    (error) => error.code !== 0,
  );
});
