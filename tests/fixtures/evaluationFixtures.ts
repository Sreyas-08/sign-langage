/**
 * TEST-ONLY FIXTURES — EXCLUDED FROM PRODUCTION BUNDLE.
 *
 * Never import this file from src/App.tsx or any runtime component, and never copy
 * these fixtures into public/. They exist solely to unit-test provenance enforcement
 * in src/ml/modelEvaluation.ts without shipping fake evaluation data.
 */

import type { BundledModelMetadata, EvaluationManifest } from '../../src/ml/types';

export const FIXTURE_VERIFIED_MODEL_HASH =
  'aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa';

export const FIXTURE_MISMATCHED_MODEL_HASH =
  'bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb';

export const FIXTURE_REAL_METADATA: BundledModelMetadata = {
  version: '2.0.0',
  language: 'ASL',
  mode: 'static',
  labels: ['A', 'B', 'C'],
  excludedDynamicLabels: ['J', 'Z'],
  datasetName: 'fixture-multi-signer-asl',
  datasetVersion: '2026.1-fixture',
  datasetLicense: 'CC-BY-4.0',
  experimental: false,
  trainedOn: 'real-dataset',
  contentHash: FIXTURE_VERIFIED_MODEL_HASH,
  randomSeed: 42,
  trainedAt: '2026-12-01T00:00:00Z',
};

export const FIXTURE_SYNTHETIC_METADATA: BundledModelMetadata = {
  ...FIXTURE_REAL_METADATA,
  version: '1.0.0',
  experimental: true,
  trainedOn: 'synthetic',
  datasetName: 'synthetic-asl-handshape-templates',
};

export const FIXTURE_VERIFIED_EVALUATION_MANIFEST: EvaluationManifest = {
  schemaVersion: 'signspeak-evaluation-v1',
  modelVersion: '2.0.0',
  modelContentHash: FIXTURE_VERIFIED_MODEL_HASH,
  dataset: {
    name: 'fixture-multi-signer-asl',
    version: '2026.1-fixture',
    license: 'CC-BY-4.0',
    source: 'https://example.org/fixture-dataset',
    isSynthetic: false,
  },
  splits: {
    trainSigners: 18,
    valSigners: 6,
    testSigners: 6,
    trainSamples: 1800,
    valSamples: 600,
    testSamples: 600,
  },
  heldOutBySigner: true,
  splitMethod: 'signer-held-out-3way',
  randomSeed: 42,
  evaluatedAt: '2026-12-01T00:00:00Z',
  labels: ['A', 'B', 'C'],
  overallTestAccuracy: 0.91,
  perClassAccuracy: {
    A: 0.9,
    B: 0.93,
    C: 0.9,
  },
  confusionMatrix: [
    [180, 10, 10],
    [8, 186, 6],
    [12, 8, 180],
  ],
  perClassDetectionRate: {
    A: { totalImages: 1000, detected: 960, failed: 40, rate: 0.96 },
    B: { totalImages: 1000, detected: 990, failed: 10, rate: 0.99 },
    C: { totalImages: 1000, detected: 970, failed: 30, rate: 0.97 },
  },
  warnings: [],
};

export const FIXTURE_UNHELD_EVALUATION_MANIFEST: EvaluationManifest = {
  ...FIXTURE_VERIFIED_EVALUATION_MANIFEST,
  heldOutBySigner: false,
  splitMethod: 'random-not-signer-held-out',
  splits: {
    trainSigners: 0,
    valSigners: 0,
    testSigners: 0,
    trainSamples: 1800,
    valSamples: 600,
    testSamples: 600,
  },
  warnings: ['Dataset lacked signer IDs; split is NOT signer-held-out.'],
};

export const FIXTURE_TEACH_SINGLE_SIGNER_MANIFEST: EvaluationManifest = {
  ...FIXTURE_VERIFIED_EVALUATION_MANIFEST,
  dataset: {
    ...FIXTURE_VERIFIED_EVALUATION_MANIFEST.dataset,
    name: 'teach-personal-asl',
    source: 'teach-tab-single-signer',
  },
  heldOutBySigner: false,
  splitMethod: 'session-held-out-single-signer',
  splits: {
    trainSigners: 1,
    valSigners: 0,
    testSigners: 0,
    trainSamples: 120,
    valSamples: 40,
    testSamples: 40,
  },
  warnings: ['Teach-tab exports are single-signer personal data.'],
};
