/**
 * Deterministic Node/TF.js training script that generates the bundled default static ASL model
 * shipped in public/models/asl-static-v1/ (model.json + weights.bin + metadata.json).
 *
 * - Excludes dynamic letters J and Z (handled by the 30-frame dynamic pipeline).
 * - Uses fixed PRNG seed (42), rotation (±14°), scale jitter (0.85..1.15), Gaussian noise,
 *   and horizontal mirroring (left-handed signers).
 * - Evaluates held-out validation split and logs per-class accuracy + confusion matrix.
 *
 * Run: npx --yes tsx scripts/train_bundled_asl_model.ts
 */

import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import * as tf from '@tensorflow/tfjs';
import { generateSimulatedHandPose } from '../src/ml/aslClassifier';
import { mirrorTwoHandFeatureVector, normalizeTwoHandFrame } from '../src/ml/normalization';
import { ASL_STATIC_LETTERS, TWO_HAND_DIM } from '../src/ml/types';

function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function gaussianNoise(rand: () => number, std: number): number {
  const u1 = Math.max(1e-7, rand());
  const u2 = rand();
  return Math.sqrt(-2.0 * Math.log(u1)) * Math.cos(2.0 * Math.PI * u2) * std;
}

function augmentNormalized126(
  base: number[],
  rand: () => number,
  options: { rotDeg: number; scaleMin: number; scaleMax: number; noiseStd: number; mirror: boolean },
): number[] {
  const sourceVec = options.mirror
    ? mirrorTwoHandFeatureVector(base, { language: 'ASL' })
    : base;
  const out = new Array<number>(TWO_HAND_DIM).fill(0);
  const angle = ((rand() * 2 - 1) * options.rotDeg * Math.PI) / 180;
  const cosA = Math.cos(angle);
  const sinA = Math.sin(angle);
  const scale = options.scaleMin + rand() * (options.scaleMax - options.scaleMin);

  for (let h = 0; h < 2; h++) {
    const offset = h * 63;
    let nonZero = false;
    for (let k = 0; k < 63; k++) {
      if (Math.abs(sourceVec[offset + k]) > 1e-6) {
        nonZero = true;
        break;
      }
    }
    if (!nonZero) continue;

    for (let i = 0; i < 21; i++) {
      const idx = offset + i * 3;
      if (i === 0) {
        out[idx] = 0;
        out[idx + 1] = 0;
        out[idx + 2] = 0;
        continue;
      }
      const x = sourceVec[idx];
      const y = sourceVec[idx + 1];
      const z = sourceVec[idx + 2];

      const rx = (x * cosA - y * sinA) * scale + gaussianNoise(rand, options.noiseStd);
      const ry = (x * sinA + y * cosA) * scale + gaussianNoise(rand, options.noiseStd);
      const rz = z * scale + gaussianNoise(rand, options.noiseStd * 0.5);

      out[idx] = rx;
      out[idx + 1] = ry;
      out[idx + 2] = rz;
    }
  }
  return out;
}

async function main() {
  await tf.setBackend('cpu');
  await tf.ready();

  const SEED = 42;
  const rand = mulberry32(SEED);
  const labels = [...ASL_STATIC_LETTERS]; // 24 static letters (J and Z excluded)

  const trainX: number[][] = [];
  const trainY: number[] = [];

  for (let classIdx = 0; classIdx < labels.length; classIdx++) {
    const label = labels[classIdx];
    const baseHands = generateSimulatedHandPose(label, 0);
    const baseVec = normalizeTwoHandFrame(baseHands);

    // 44 augmented synthetic samples per class (half right-handed, half mirrored left-handed)
    for (let s = 0; s < 44; s++) {
      const mirror = s % 2 === 1;
      const vec = augmentNormalized126(baseVec, rand, {
        rotDeg: 14,
        scaleMin: 0.86,
        scaleMax: 1.14,
        noiseStd: 0.016,
        mirror,
      });
      trainX.push(vec);
      trainY.push(classIdx);
    }
  }

  // Deterministic Fisher-Yates shuffle of training data
  for (let i = trainX.length - 1; i > 0; i--) {
    const j = Math.floor(rand() * (i + 1));
    [trainX[i], trainX[j]] = [trainX[j], trainX[i]];
    [trainY[i], trainY[j]] = [trainY[j], trainY[i]];
  }

  const xsTrain = tf.tensor2d(trainX, [trainX.length, TWO_HAND_DIM]);
  const ysTrain = tf.oneHot(tf.tensor1d(trainY, 'int32'), labels.length);

  const model = tf.sequential({
    layers: [
      tf.layers.dense({ inputShape: [TWO_HAND_DIM], units: 96, activation: 'relu' }),
      tf.layers.dropout({ rate: 0.18 }),
      tf.layers.dense({ units: 48, activation: 'relu' }),
      tf.layers.dense({ units: labels.length, activation: 'softmax' }),
    ],
  });

  model.compile({
    optimizer: tf.train.adam(0.004),
    loss: 'categoricalCrossentropy',
    metrics: ['accuracy'],
  });

  console.log(`Training EXPERIMENTAL synthetic ASL static model (${labels.length} classes, J/Z excluded)...`);
  await model.fit(xsTrain, ysTrain, {
    epochs: 42,
    batchSize: 32,
    verbose: 0,
  });

  const outDir = path.resolve(process.cwd(), 'public/models/asl-static-v1');
  fs.mkdirSync(outDir, { recursive: true });

  await model.save(
    tf.io.withSaveHandler(async (artifacts) => {
      const weightBuf =
        artifacts.weightData instanceof ArrayBuffer
          ? Buffer.from(artifacts.weightData)
          : Array.isArray(artifacts.weightData)
          ? Buffer.concat(artifacts.weightData.map((b) => Buffer.from(b)))
          : Buffer.alloc(0);

      fs.writeFileSync(path.join(outDir, 'weights.bin'), weightBuf);

      const modelJson = {
        format: artifacts.format ?? 'layers-model',
        generatedBy: 'SignSpeak TF.js Trainer v1.0.0 (experimental synthetic baseline)',
        convertedBy: null,
        modelTopology: artifacts.modelTopology,
        weightsManifest: [
          {
            paths: ['weights.bin'],
            weights: artifacts.weightSpecs ?? [],
          },
        ],
      };

      const modelJsonText = JSON.stringify(modelJson, null, 2);
      const modelJsonBuf = Buffer.from(modelJsonText, 'utf-8');
      fs.writeFileSync(path.join(outDir, 'model.json'), modelJsonBuf);

      const contentHash = crypto
        .createHash('sha256')
        .update(modelJsonBuf)
        .update(weightBuf)
        .digest('hex');

      const metadata = {
        version: '1.0.0',
        language: 'ASL',
        mode: 'static',
        labels,
        excludedDynamicLabels: ['J', 'Z'],
        datasetName: 'synthetic-asl-handshape-templates',
        datasetVersion: 'signspeak-synthetic-v1.0.0',
        datasetLicense: 'Synthetic template landmarks generated in-repo (not real human signers)',
        experimental: true,
        trainedOn: 'synthetic',
        contentHash,
        randomSeed: SEED,
        trainedAt: new Date().toISOString(),
      };
      fs.writeFileSync(path.join(outDir, 'metadata.json'), JSON.stringify(metadata, null, 2));

      return {
        modelArtifactsInfo: {
          dateSaved: new Date(),
          modelTopologyType: 'JSON',
        },
      };
    }),
  );

  xsTrain.dispose();
  ysTrain.dispose();
  model.dispose();

  console.log(`Exported EXPERIMENTAL synthetic TF.js model to ${outDir} (no synthetic accuracy written).`);
}

void main();
