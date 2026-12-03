#!/usr/bin/env node

import { createHash } from "node:crypto";
import { open, readFile } from "node:fs/promises";
import { basename, dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

export const TARGET_CLASSES = Object.freeze([2, 3, 8, 9]);
export const FAMILIES = Object.freeze([[2, 8], [3, 9]]);
export const SEEDS = Object.freeze([0, 1, 2]);
export const FIT_SUBJECTS = Object.freeze([
  "P01", "P03", "P04", "P08", "P09", "P10", "P11", "P12",
]);
export const EVALUATION_SUBJECTS = Object.freeze(["P13", "P14"]);
export const ALLOWED_RECORDINGS = Object.freeze([
  "P01_R01", "P01_R02", "P01_R03",
  "P03_R01", "P03_R03", "P03_R04",
  "P04_R01", "P04_R02",
  "P08_R01", "P08_R02", "P08_R03", "P08_R04",
  "P09_R01", "P09_R02", "P09_R03",
  "P10_R01", "P10_R02", "P10_R03",
  "P11_R01", "P11_R02",
  "P12_R01", "P12_R02",
  "P13_R02", "P14_R01", "P14_R02",
]);

const INPUT_FILES = Object.freeze({
  labels: ["labels.i32", Int32Array, 4],
  skeleton: ["skeleton_probabilities.f32", Float32Array, 4],
  appearance: ["appearance_features.f32", Float32Array, 4],
  boundary: ["boundary_probabilities.f32", Float32Array, 4],
  availability: ["availability.u8", Uint8Array, 1],
  fresh: ["fresh.u8", Uint8Array, 1],
});
export const RECIPE = Object.freeze({
  appearanceEpochs: 240,
  appearanceLearningRate: 0.12,
  appearanceL2: 1e-4,
  gateEpochs: 160,
  gateLearningRate: 0.08,
  gateL2: 1e-3,
  decoderSustain: 2,
  decoderBoundaryThreshold: 0.5,
  decoderRefractory: 1,
});
const EPSILON = 1e-12;

function fail(message) {
  throw new Error(message);
}

function integer(value, name, minimum = 0) {
  if (!Number.isSafeInteger(value) || value < minimum) {
    fail(`${name} must be an integer at least ${minimum}`);
  }
  return value;
}

function subjectOf(recording) {
  return recording.slice(0, 3);
}

async function sha256(path) {
  const hash = createHash("sha256");
  const handle = await open(path, "r");
  try {
    for await (const chunk of handle.createReadStream()) hash.update(chunk);
  } finally {
    await handle.close();
  }
  return hash.digest("hex");
}

function readLittleEndian(buffer, Type, count, name) {
  const values = new Type(count);
  const view = new DataView(buffer.buffer, buffer.byteOffset, buffer.byteLength);
  for (let i = 0; i < count; i += 1) {
    const offset = i * Type.BYTES_PER_ELEMENT;
    if (Type === Float32Array) values[i] = view.getFloat32(offset, true);
    else if (Type === Int32Array) values[i] = view.getInt32(offset, true);
    else values[i] = view.getUint8(offset);
  }
  if (values.length !== count) fail(`${name} element count drifted`);
  return values;
}

function validateManifest(manifest) {
  if (!manifest || typeof manifest !== "object" || Array.isArray(manifest)) {
    fail("manifest.json must contain an object");
  }
  if (manifest.version !== 1) fail("manifest version must be exactly 1");
  if (manifest.appearance_contract !== "causal_localized_cls_same_update") {
    fail("manifest must declare causal same-update localized CLS appearance");
  }
  if (manifest.skeleton_contract !== "frozen_family_mass_and_timing") {
    fail("manifest must declare frozen skeleton family mass and timing");
  }
  const rows = integer(manifest.rows, "manifest.rows", 1);
  const classes = integer(manifest.class_count, "manifest.class_count", 10);
  const dimensions = integer(manifest.appearance_dimensions, "manifest.appearance_dimensions", 1);
  const background = integer(manifest.background_id, "manifest.background_id");
  if (background >= classes || TARGET_CLASSES.includes(background)) {
    fail("background_id must be a non-target model class ID");
  }
  const recordings = manifest.recordings;
  if (!Array.isArray(recordings) || recordings.length !== ALLOWED_RECORDINGS.length) {
    fail("manifest must contain exactly 25 recording slices");
  }
  const names = recordings.map((row) => row?.recording);
  if (names.some((name, index) => name !== ALLOWED_RECORDINGS[index])) {
    fail("recording allowlist or order drifted");
  }
  let cursor = 0;
  for (const row of recordings) {
    if (!row || typeof row !== "object" || Array.isArray(row)) fail("recording slice must be an object");
    if (row.subject !== subjectOf(row.recording)) fail("recording subject does not match its name");
    const expectedRole = FIT_SUBJECTS.includes(row.subject) ? "fit"
      : EVALUATION_SUBJECTS.includes(row.subject) ? "evaluation" : null;
    if (expectedRole === null || row.role !== expectedRole) {
      fail("recording has an unknown subject or role");
    }
    if (integer(row.start, `${row.recording}.start`) !== cursor) {
      fail(`recording slices are not contiguous at ${row.recording}`);
    }
    const stop = integer(row.stop, `${row.recording}.stop`, cursor + 1);
    cursor = stop;
  }
  if (cursor !== rows) fail("recording slices do not exactly cover all rows");
  if (!manifest.receipts || typeof manifest.receipts !== "object") {
    fail("manifest.receipts must be an object");
  }
  const expectedReceiptNames = Object.values(INPUT_FILES).map(([name]) => name).sort();
  if (Object.keys(manifest.receipts).sort().join("\0") !== expectedReceiptNames.join("\0")) {
    fail("manifest receipts must name exactly the six input arrays");
  }
  for (const [name, digest] of Object.entries(manifest.receipts)) {
    if (typeof digest !== "string" || !/^[0-9a-f]{64}$/.test(digest)) {
      fail(`invalid SHA-256 receipt for ${name}`);
    }
  }
  if (manifest.cadence_seconds !== undefined
      && (!Number.isFinite(manifest.cadence_seconds) || manifest.cadence_seconds <= 0)) {
    fail("cadence_seconds must be a positive finite number when provided");
  }
  return { rows, classes, dimensions, background, recordings };
}

function checkFinite(values, name) {
  for (const value of values) {
    if (!Number.isFinite(value)) fail(`${name} contains a non-finite value`);
  }
}

function validateArrays(data) {
  const { rows, classes, dimensions, background, recordings } = data;
  checkFinite(data.skeleton, "skeleton probabilities");
  checkFinite(data.appearance, "appearance features");
  checkFinite(data.boundary, "boundary probabilities");
  const fitSupport = new Set();
  const evaluationSupport = new Set();
  for (let row = 0; row < rows; row += 1) {
    const label = data.labels[row];
    if (label < 0 || label >= classes) fail("labels contain an unknown model class ID");
    const boundary = data.boundary[row];
    if (boundary < 0 || boundary > 1) fail("boundary probabilities must be in [0,1]");
    if (data.availability[row] > 1 || data.fresh[row] > 1) {
      fail("availability and fresh must contain only 0 or 1");
    }
    let sum = 0;
    for (let classId = 0; classId < classes; classId += 1) {
      const probability = data.skeleton[row * classes + classId];
      if (probability < 0 || probability > 1) fail("skeleton probabilities must be in [0,1]");
      sum += probability;
    }
    if (Math.abs(sum - 1) > 1e-4) fail("skeleton probability rows must sum to one");
  }
  for (const recording of recordings) {
    const support = recording.role === "fit" ? fitSupport : evaluationSupport;
    for (let row = recording.start; row < recording.stop; row += 1) {
      if (TARGET_CLASSES.includes(data.labels[row])) support.add(data.labels[row]);
    }
  }
  for (const target of TARGET_CLASSES) {
    if (!fitSupport.has(target) || !evaluationSupport.has(target)) {
      fail(`target class ${target} lacks support in both roles`);
    }
  }
  if (data.labels.length !== rows || data.skeleton.length !== rows * classes
      || data.appearance.length !== rows * dimensions || data.boundary.length !== rows
      || data.availability.length !== rows || data.fresh.length !== rows) {
    fail("input array dimensions do not match the manifest");
  }
  if (background >= classes) fail("background class is out of range");
}

export async function loadInput(inputDirectory) {
  const root = resolve(inputDirectory);
  let manifest;
  let manifestBytes;
  try {
    manifestBytes = await readFile(join(root, "manifest.json"));
    manifest = JSON.parse(manifestBytes.toString("utf8"));
  } catch (error) {
    fail(`cannot read manifest.json: ${error.message}`);
  }
  const dimensions = validateManifest(manifest);
  const data = {
    manifest,
    manifestSha256: createHash("sha256").update(manifestBytes).digest("hex"),
    ...dimensions,
  };
  for (const [key, [name, Type, width]] of Object.entries(INPUT_FILES)) {
    const path = join(root, name);
    const expectedBytes = dimensions.rows * (
      key === "skeleton" ? dimensions.classes : key === "appearance" ? dimensions.dimensions : 1
    ) * width;
    const buffer = await readFile(path);
    if (buffer.byteLength !== expectedBytes) {
      fail(`${name} has ${buffer.byteLength} bytes; expected ${expectedBytes}`);
    }
    const actual = await sha256(path);
    if (actual !== manifest.receipts[name]) fail(`SHA-256 receipt mismatch for ${name}`);
    data[key] = readLittleEndian(
      buffer,
      Type,
      expectedBytes / Type.BYTES_PER_ELEMENT,
      name,
    );
  }
  validateArrays(data);
  return data;
}

function mulberry32(seed) {
  let state = (seed + 0x6d2b79f5) >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let value = state;
    value = Math.imul(value ^ (value >>> 15), value | 1);
    value ^= value + Math.imul(value ^ (value >>> 7), value | 61);
    return ((value ^ (value >>> 14)) >>> 0) / 4294967296;
  };
}

export function fitRows(data) {
  const rows = [];
  for (const recording of data.recordings) {
    if (recording.role !== "fit") continue;
    for (let row = recording.start; row < recording.stop; row += 1) rows.push(row);
  }
  return rows;
}

export function normalizeAppearance(data, rows) {
  const means = new Float64Array(data.dimensions);
  const scales = new Float64Array(data.dimensions);
  for (const row of rows) {
    for (let d = 0; d < data.dimensions; d += 1) means[d] += data.appearance[row * data.dimensions + d];
  }
  for (let d = 0; d < data.dimensions; d += 1) means[d] /= rows.length;
  for (const row of rows) {
    for (let d = 0; d < data.dimensions; d += 1) {
      const delta = data.appearance[row * data.dimensions + d] - means[d];
      scales[d] += delta * delta;
    }
  }
  for (let d = 0; d < data.dimensions; d += 1) {
    scales[d] = Math.sqrt(scales[d] / rows.length);
    if (scales[d] < 1e-6) scales[d] = 1;
  }
  const normalized = new Float64Array(data.rows * data.dimensions);
  for (let row = 0; row < data.rows; row += 1) {
    for (let d = 0; d < data.dimensions; d += 1) {
      normalized[row * data.dimensions + d] = (
        data.appearance[row * data.dimensions + d] - means[d]
      ) / scales[d];
    }
  }
  return { normalized, means, scales };
}

function softmaxInto(logits, output, offset, classes) {
  let maximum = -Infinity;
  for (let c = 0; c < classes; c += 1) maximum = Math.max(maximum, logits[c]);
  let total = 0;
  for (let c = 0; c < classes; c += 1) {
    output[offset + c] = Math.exp(logits[c] - maximum);
    total += output[offset + c];
  }
  for (let c = 0; c < classes; c += 1) output[offset + c] /= total;
}

export function trainAppearance(data, normalized, rows, seed) {
  const random = mulberry32(seed);
  const width = data.dimensions + 1;
  const weights = new Float64Array(data.classes * width);
  for (let i = 0; i < weights.length; i += 1) weights[i] = (random() - 0.5) * 0.002;
  const counts = new Float64Array(data.classes);
  for (const row of rows) counts[data.labels[row]] += 1;
  const classWeights = new Float64Array(data.classes);
  for (let c = 0; c < data.classes; c += 1) {
    classWeights[c] = counts[c] === 0 ? 0 : rows.length / (data.classes * counts[c]);
  }
  const gradient = new Float64Array(weights.length);
  const logits = new Float64Array(data.classes);
  const probabilities = new Float64Array(data.classes);
  for (let epoch = 0; epoch < RECIPE.appearanceEpochs; epoch += 1) {
    gradient.fill(0);
    let weightTotal = 0;
    for (const row of rows) {
      for (let c = 0; c < data.classes; c += 1) {
        let value = weights[c * width + data.dimensions];
        for (let d = 0; d < data.dimensions; d += 1) {
          value += weights[c * width + d] * normalized[row * data.dimensions + d];
        }
        logits[c] = value;
      }
      softmaxInto(logits, probabilities, 0, data.classes);
      const sampleWeight = classWeights[data.labels[row]];
      weightTotal += sampleWeight;
      for (let c = 0; c < data.classes; c += 1) {
        const error = sampleWeight * (probabilities[c] - (data.labels[row] === c ? 1 : 0));
        for (let d = 0; d < data.dimensions; d += 1) {
          gradient[c * width + d] += error * normalized[row * data.dimensions + d];
        }
        gradient[c * width + data.dimensions] += error;
      }
    }
    for (let i = 0; i < weights.length; i += 1) {
      const regularization = i % width === data.dimensions ? 0 : RECIPE.appearanceL2 * weights[i];
      weights[i] -= RECIPE.appearanceLearningRate * (gradient[i] / weightTotal + regularization);
    }
  }
  const output = new Float64Array(data.rows * data.classes);
  for (let row = 0; row < data.rows; row += 1) {
    for (let c = 0; c < data.classes; c += 1) {
      let value = weights[c * width + data.dimensions];
      for (let d = 0; d < data.dimensions; d += 1) {
        value += weights[c * width + d] * normalized[row * data.dimensions + d];
      }
      logits[c] = value;
    }
    softmaxInto(logits, output, row * data.classes, data.classes);
  }
  return { probabilities: output, weights };
}

function familyFeatures(data, appearance, row, family) {
  const [left, right] = family;
  const skeletonTotal = data.skeleton[row * data.classes + left] + data.skeleton[row * data.classes + right];
  const appearanceTotal = appearance[row * data.classes + left] + appearance[row * data.classes + right];
  const skeletonLeft = data.skeleton[row * data.classes + left] / Math.max(skeletonTotal, EPSILON);
  const appearanceLeft = appearance[row * data.classes + left] / Math.max(appearanceTotal, EPSILON);
  const skeletonEntropy = -(skeletonLeft * Math.log(Math.max(skeletonLeft, EPSILON))
    + (1 - skeletonLeft) * Math.log(Math.max(1 - skeletonLeft, EPSILON))) / Math.log(2);
  return [
    1,
    data.fresh[row],
    data.boundary[row],
    skeletonEntropy,
    Math.abs(2 * appearanceLeft - 1),
  ];
}

function sigmoid(value) {
  return value >= 0 ? 1 / (1 + Math.exp(-value)) : Math.exp(value) / (1 + Math.exp(value));
}

export function trainGate(data, appearance, rows, seed, reliability = true) {
  const width = reliability ? 5 : 1;
  const random = mulberry32(seed + 1009);
  const parameters = FAMILIES.map(() => Float64Array.from(
    { length: width }, () => (random() - 0.5) * 0.002,
  ));
  for (let epoch = 0; epoch < RECIPE.gateEpochs; epoch += 1) {
    const gradients = FAMILIES.map(() => new Float64Array(width));
    const counts = new Float64Array(FAMILIES.length);
    for (const row of rows) {
      const familyIndex = FAMILIES.findIndex((family) => family.includes(data.labels[row]));
      if (familyIndex < 0 || !data.availability[row]) continue;
      const family = FAMILIES[familyIndex];
      const features = familyFeatures(data, appearance, row, family).slice(0, width);
      const gate = sigmoid(parameters[familyIndex].reduce(
        (sum, value, index) => sum + value * features[index], 0,
      ));
      const [left, right] = family;
      const target = data.labels[row];
      const skeletonTotal = data.skeleton[row * data.classes + left] + data.skeleton[row * data.classes + right];
      const appearanceTotal = appearance[row * data.classes + left] + appearance[row * data.classes + right];
      const skeletonConditional = data.skeleton[row * data.classes + target] / Math.max(skeletonTotal, EPSILON);
      const appearanceConditional = appearance[row * data.classes + target] / Math.max(appearanceTotal, EPSILON);
      const mixed = (1 - gate) * skeletonConditional + gate * appearanceConditional;
      const derivative = -(appearanceConditional - skeletonConditional)
        / Math.max(mixed, EPSILON) * gate * (1 - gate);
      for (let i = 0; i < features.length; i += 1) gradients[familyIndex][i] += derivative * features[i];
      counts[familyIndex] += 1;
    }
    for (let familyIndex = 0; familyIndex < FAMILIES.length; familyIndex += 1) {
      if (!counts[familyIndex]) fail("fit rows do not support every target family");
      for (let i = 0; i < parameters[familyIndex].length; i += 1) {
        const regularization = i === 0 ? 0 : RECIPE.gateL2 * parameters[familyIndex][i];
        parameters[familyIndex][i] -= RECIPE.gateLearningRate
          * (gradients[familyIndex][i] / counts[familyIndex] + regularization);
      }
    }
  }
  return parameters;
}

export function fuse(data, appearance, gateParameters, forceMissing = false) {
  const output = Float64Array.from(data.skeleton);
  for (let row = 0; row < data.rows; row += 1) {
    if (forceMissing || !data.availability[row]) continue;
    for (let familyIndex = 0; familyIndex < FAMILIES.length; familyIndex += 1) {
      const family = FAMILIES[familyIndex];
      const features = familyFeatures(data, appearance, row, family);
      const gate = sigmoid(gateParameters[familyIndex].reduce(
        (sum, value, index) => sum + value * features[index], 0,
      ));
      const familyMass = family.reduce(
        (sum, classId) => sum + data.skeleton[row * data.classes + classId], 0,
      );
      const appearanceMass = family.reduce(
        (sum, classId) => sum + appearance[row * data.classes + classId], 0,
      );
      for (const classId of family) {
        const skeletonConditional = data.skeleton[row * data.classes + classId] / Math.max(familyMass, EPSILON);
        const appearanceConditional = appearance[row * data.classes + classId] / Math.max(appearanceMass, EPSILON);
        output[row * data.classes + classId] = familyMass
          * ((1 - gate) * skeletonConditional + gate * appearanceConditional);
      }
    }
  }
  return output;
}

export function shuffledWithinRecordings(data, values, seed) {
  const output = new Float64Array(values.length);
  const random = mulberry32(seed + 2003);
  for (const recording of data.recordings) {
    const indices = Array.from(
      { length: recording.stop - recording.start },
      (_, index) => recording.start + index,
    );
    for (let i = indices.length - 1; i > 0; i -= 1) {
      const j = Math.floor(random() * (i + 1));
      [indices[i], indices[j]] = [indices[j], indices[i]];
    }
    for (let destination = recording.start; destination < recording.stop; destination += 1) {
      const source = indices[destination - recording.start];
      output.set(
        values.subarray(source * data.classes, (source + 1) * data.classes),
        destination * data.classes,
      );
    }
  }
  return output;
}

export function wrongObject(data, values) {
  const output = Float64Array.from(values);
  for (let row = 0; row < data.rows; row += 1) {
    for (const [left, right] of FAMILIES) {
      const offset = row * data.classes;
      [output[offset + left], output[offset + right]] = [output[offset + right], output[offset + left]];
    }
  }
  return output;
}

function decodeRecording(probabilities, boundary, start, stop, classes) {
  const decoded = new Int32Array(stop - start);
  let current = 0;
  let pending = -1;
  let pendingCount = 0;
  let refractory = 0;
  for (let row = start; row < stop; row += 1) {
    let candidate = 0;
    let maximum = -Infinity;
    for (let classId = 0; classId < classes; classId += 1) {
      const value = probabilities[row * classes + classId];
      if (value > maximum) {
        maximum = value;
        candidate = classId;
      }
    }
    const index = row - start;
    if (index === 0) current = candidate;
    else {
      const refractoryActive = refractory > 0;
      if (candidate === current) {
        pending = -1;
        pendingCount = 0;
      } else if (boundary[row] >= RECIPE.decoderBoundaryThreshold && !refractoryActive) {
        current = candidate;
        pending = -1;
        pendingCount = 0;
        refractory = RECIPE.decoderRefractory;
      } else {
        if (pending === candidate) pendingCount += 1;
        else {
          pending = candidate;
          pendingCount = 1;
        }
        if (pendingCount >= RECIPE.decoderSustain) {
          current = candidate;
          pending = -1;
          pendingCount = 0;
        }
      }
      if (refractoryActive) refractory -= 1;
    }
    decoded[index] = current;
  }
  return decoded;
}

export function evaluationPredictions(data, probabilities) {
  const predictions = new Int32Array(data.rows);
  for (const recording of data.recordings) {
    predictions.set(
      decodeRecording(probabilities, data.boundary, recording.start, recording.stop, data.classes),
      recording.start,
    );
  }
  return predictions;
}

function segments(labels, background) {
  const output = [];
  for (let start = 0; start < labels.length;) {
    let stop = start + 1;
    while (stop < labels.length && labels[stop] === labels[start]) stop += 1;
    if (labels[start] !== background) output.push([labels[start], start, stop - 1]);
    start = stop;
  }
  return output;
}

function editScore(truth, prediction, background) {
  const left = segments(truth, background).map(([label]) => label);
  const right = segments(prediction, background).map(([label]) => label);
  if (!left.length && !right.length) return 100;
  let distances = Array.from({ length: right.length + 1 }, (_, index) => index);
  for (let i = 1; i <= left.length; i += 1) {
    const next = [i];
    for (let j = 1; j <= right.length; j += 1) {
      next[j] = Math.min(
        distances[j] + 1,
        next[j - 1] + 1,
        distances[j - 1] + (left[i - 1] === right[j - 1] ? 0 : 1),
      );
    }
    distances = next;
  }
  return 100 * (1 - distances[right.length] / Math.max(left.length, right.length));
}

function f1At50Counts(truth, prediction, background) {
  const actual = segments(truth, background);
  const predicted = segments(prediction, background);
  const hit = new Uint8Array(actual.length);
  let tp = 0;
  let fp = 0;
  for (const [label, start, stop] of predicted) {
    let best = -1;
    let bestIou = 0;
    for (let index = 0; index < actual.length; index += 1) {
      const [actualLabel, actualStart, actualStop] = actual[index];
      if (actualLabel !== label) continue;
      const intersection = Math.min(stop, actualStop) - Math.max(start, actualStart) + 1;
      if (intersection <= 0) continue;
      const union = Math.max(stop, actualStop) - Math.min(start, actualStart) + 1;
      if (intersection / union > bestIou) {
        bestIou = intersection / union;
        best = index;
      }
    }
    if (best >= 0 && bestIou >= 0.5 && !hit[best]) {
      hit[best] = 1;
      tp += 1;
    } else fp += 1;
  }
  return [tp, fp, actual.length - hit.reduce((sum, value) => sum + value, 0)];
}

function classMetrics(labels, predictions, classIds) {
  const perClass = {};
  let macro = 0;
  for (const classId of classIds) {
    let tp = 0;
    let fp = 0;
    let fn = 0;
    let support = 0;
    for (let i = 0; i < labels.length; i += 1) {
      if (labels[i] === classId) support += 1;
      if (labels[i] === classId && predictions[i] === classId) tp += 1;
      else if (labels[i] !== classId && predictions[i] === classId) fp += 1;
      else if (labels[i] === classId && predictions[i] !== classId) fn += 1;
    }
    const precision = tp / Math.max(tp + fp, 1);
    const recall = tp / Math.max(tp + fn, 1);
    const f1 = 2 * tp / Math.max(2 * tp + fp + fn, 1);
    perClass[classId] = { precision, recall, f1, support };
    macro += f1;
  }
  return { macroF1: macro / classIds.length, perClass };
}

export function metrics(data, predictions) {
  const evaluation = data.recordings.filter((recording) => recording.role === "evaluation");
  const labels = [];
  const predicted = [];
  const perSubjectRows = new Map(EVALUATION_SUBJECTS.map((subject) => [subject, [[], []]]));
  let correct = 0;
  let backgroundFalsePositive = 0;
  let backgroundCount = 0;
  let edit = 0;
  const overlap = [0, 0, 0];
  const latency = [];
  for (const recording of evaluation) {
    const truth = Array.from(data.labels.subarray(recording.start, recording.stop));
    const current = Array.from(predictions.subarray(recording.start, recording.stop));
    labels.push(...truth);
    predicted.push(...current);
    perSubjectRows.get(recording.subject)[0].push(...truth);
    perSubjectRows.get(recording.subject)[1].push(...current);
    edit += editScore(truth, current, data.background);
    const counts = f1At50Counts(truth, current, data.background);
    for (let i = 0; i < counts.length; i += 1) overlap[i] += counts[i];
    if (data.manifest.cadence_seconds !== undefined) {
      for (let i = 1; i < truth.length; i += 1) {
        if (truth[i] === truth[i - 1]) continue;
        let lag = 0;
        while (i + lag < current.length && current[i + lag] !== truth[i]) lag += 1;
        if (i + lag < current.length) latency.push(lag * data.manifest.cadence_seconds);
      }
    }
  }
  for (let i = 0; i < labels.length; i += 1) {
    if (labels[i] === predicted[i]) correct += 1;
    if (labels[i] === data.background) {
      backgroundCount += 1;
      if (predicted[i] !== data.background) backgroundFalsePositive += 1;
    }
  }
  const global = classMetrics(labels, predicted, Array.from({ length: data.classes }, (_, index) => index));
  const target = classMetrics(labels, predicted, TARGET_CLASSES);
  const perSubjectTargetMacroF1 = {};
  for (const [subject, [truth, current]] of perSubjectRows) {
    perSubjectTargetMacroF1[subject] = classMetrics(truth, current, TARGET_CLASSES).macroF1;
  }
  const [tp, fp, fn] = overlap;
  return {
    frame_accuracy: correct / labels.length,
    global_macro_f1: global.macroF1,
    f1_at_50: 2 * tp / Math.max(2 * tp + fp + fn, 1),
    edit: edit / evaluation.length,
    background_false_positive_rate: backgroundFalsePositive / Math.max(backgroundCount, 1),
    latency_proxy_seconds: data.manifest.cadence_seconds === undefined ? null
      : latency.length ? latency.reduce((sum, value) => sum + value, 0) / latency.length : 0,
    target_macro_f1: target.macroF1,
    target_per_class: target.perClass,
    per_subject_target_macro_f1: perSubjectTargetMacroF1,
  };
}

function sameFamilyConfusions(data, predictions, family) {
  let errors = 0;
  const evaluation = data.recordings.filter((recording) => recording.role === "evaluation");
  for (const recording of evaluation) {
    for (let row = recording.start; row < recording.stop; row += 1) {
      if (family.includes(data.labels[row])
          && family.includes(predictions[row])
          && predictions[row] !== data.labels[row]) errors += 1;
    }
  }
  return errors;
}

function exactEqual(left, right) {
  return left.length === right.length && left.every((value, index) => Object.is(value, right[index]));
}

function acceptance(data, reports, probabilities) {
  const skeleton = reports.skeleton_only;
  const fused = reports.fused;
  const reductions = {};
  let reductionsPass = true;
  for (const family of FAMILIES) {
    const key = family.join("_");
    const before = sameFamilyConfusions(data, probabilities.skeletonDecoded, family);
    const after = sameFamilyConfusions(data, probabilities.fusedDecoded, family);
    const reduction = before === 0 ? null : (before - after) / before;
    reductions[key] = { skeleton_errors: before, fused_errors: after, reduction };
    reductionsPass &&= reduction !== null && reduction >= 0.2;
  }
  const subjectDeltas = Object.fromEntries(EVALUATION_SUBJECTS.map((subject) => [
    subject,
    fused.per_subject_target_macro_f1[subject] - skeleton.per_subject_target_macro_f1[subject],
  ]));
  const checks = {
    target_macro_f1_at_least_plus_0_05:
      fused.target_macro_f1 - skeleton.target_macro_f1 >= 0.05,
    confusion_reduction_at_least_20_percent_each_family: reductionsPass,
    nonnegative_target_macro_f1_delta_each_evaluation_subject:
      Object.values(subjectDeltas).every((value) => value >= 0),
    global_macro_f1_no_worse_than_minus_0_02:
      fused.global_macro_f1 - skeleton.global_macro_f1 >= -0.02,
    edit_no_worse_than_minus_2: fused.edit - skeleton.edit >= -2,
    ordered_fused_strictly_beats_within_recording_appearance_shuffle:
      fused.target_macro_f1 > reports.within_recording_appearance_shuffle.target_macro_f1,
    ordered_fused_strictly_beats_wrong_object:
      fused.target_macro_f1 > reports.wrong_object.target_macro_f1,
    exact_missing_fallback: probabilities.missingProbabilityExact
      && probabilities.missingDecodedExact,
  };
  return {
    passed: Object.values(checks).every(Boolean),
    checks,
    deltas: {
      target_macro_f1: fused.target_macro_f1 - skeleton.target_macro_f1,
      global_macro_f1: fused.global_macro_f1 - skeleton.global_macro_f1,
      edit: fused.edit - skeleton.edit,
      per_subject_target_macro_f1: subjectDeltas,
    },
    family_confusion_reduction: reductions,
  };
}

export function runScreen(data, seeds = SEEDS) {
  if (!Array.isArray(seeds) || seeds.length < 1
      || seeds.some((seed) => !SEEDS.includes(seed))
      || new Set(seeds).size !== seeds.length) {
    fail("screen seeds must be a unique subset of 0, 1, and 2");
  }
  const trainingRows = fitRows(data);
  const normalization = normalizeAppearance(data, trainingRows);
  const seedReports = [];
  for (const seed of seeds) {
    const appearanceModel = trainAppearance(data, normalization.normalized, trainingRows, seed);
    const gate = trainGate(data, appearanceModel.probabilities, trainingRows, seed);
    const fused = fuse(data, appearanceModel.probabilities, gate);
    const shuffledAppearance = shuffledWithinRecordings(data, appearanceModel.probabilities, seed);
    const shuffled = fuse(data, shuffledAppearance, gate);
    const wrongAppearance = wrongObject(data, appearanceModel.probabilities);
    const wrong = fuse(data, wrongAppearance, gate);
    const missing = fuse(data, appearanceModel.probabilities, gate, true);
    const skeletonDecoded = evaluationPredictions(data, data.skeleton);
    const fusedDecoded = evaluationPredictions(data, fused);
    const missingDecoded = evaluationPredictions(data, missing);
    const reports = {
      skeleton_only: metrics(data, skeletonDecoded),
      appearance_only: metrics(data, evaluationPredictions(data, appearanceModel.probabilities)),
      fused: metrics(data, fusedDecoded),
      within_recording_appearance_shuffle: metrics(data, evaluationPredictions(data, shuffled)),
      wrong_object: metrics(data, evaluationPredictions(data, wrong)),
      forced_missing: metrics(data, missingDecoded),
    };
    seedReports.push({
      seed,
      reports,
      acceptance: acceptance(data, reports, {
        skeletonDecoded,
        fusedDecoded,
        missingProbabilityExact: exactEqual(missing, data.skeleton),
        missingDecodedExact: exactEqual(missingDecoded, skeletonDecoded),
      }),
    });
  }
  return {
    artifact_version: 1,
    experiment: "localized_appearance_skeleton_screen",
    protocol: {
      target_class_ids: TARGET_CLASSES,
      families: { take: FAMILIES[0], put_down: FAMILIES[1] },
      fit_subjects: FIT_SUBJECTS,
      evaluation_subjects: EVALUATION_SUBJECTS,
      recordings: ALLOWED_RECORDINGS,
      seeds,
      evaluation_used_for_training_or_selection: false,
    },
    recipe: RECIPE,
    input: {
      manifest_sha256: data.manifestSha256,
      receipts: data.manifest.receipts,
      rows: data.rows,
      class_count: data.classes,
      appearance_dimensions: data.dimensions,
      cadence_seconds: data.manifest.cadence_seconds ?? null,
    },
    seeds: seedReports,
    acceptance_passed_all_seeds: seedReports.every((row) => row.acceptance.passed),
  };
}

export async function writeOnceJson(path, value) {
  const handle = await open(path, "wx", 0o444);
  try {
    await handle.writeFile(`${JSON.stringify(value, null, 2)}\n`, "utf8");
  } catch (error) {
    await handle.close();
    try {
      const { unlink } = await import("node:fs/promises");
      await unlink(path);
    } catch {
      // Preserve the original write error.
    }
    throw error;
  }
  await handle.close();
}

async function main(arguments_) {
  if ((arguments_.length !== 4 && arguments_.length !== 6)
      || arguments_[0] !== "--input" || arguments_[2] !== "--output"
      || (arguments_.length === 6 && arguments_[4] !== "--seed")) {
    fail("usage: node scripts/run_appearance_skeleton_screen.mjs --input INPUT_DIR --output REPORT.json [--seed 0|1|2]");
  }
  const input = resolve(arguments_[1]);
  const output = resolve(arguments_[3]);
  if (resolve(dirname(output)) === input && basename(output) === "manifest.json") {
    fail("output cannot replace the input manifest");
  }
  const data = await loadInput(input);
  const seeds = arguments_.length === 6 ? [Number(arguments_[5])] : SEEDS;
  const report = runScreen(data, seeds);
  await writeOnceJson(output, report);
  process.stdout.write(`${JSON.stringify({
    output,
    seeds,
    acceptance_passed_all_seeds: report.acceptance_passed_all_seeds,
  })}\n`);
}

if (resolve(process.argv[1] ?? "") === fileURLToPath(import.meta.url)) {
  main(process.argv.slice(2)).catch((error) => {
    process.stderr.write(`error: ${error.message}\n`);
    process.exitCode = 1;
  });
}
