import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import crypto from 'node:crypto';
import * as tf from '@tensorflow/tfjs';
import { normalizeTwoHandFrame } from './normalization';
import {
  checkDynamicModelExportEligibility,
  computeSha256Hex,
  formatCrossValidationHeadline,
  formatModelStatusBadge,
  formatVerifiedHeadlineAccuracy,
  getWorstConfusions,
  isModelHashVerified,
  validateEvaluationManifestShape,
  verifyModelEvaluation,
} from './modelEvaluation';
import { getKnownTrainingAspectRatio, lookupModelInputAspect } from './modelInputAspect';
import { formatWeakLettersDisclosure, getRecommendedCalibrationLetters, getWeakLettersConfig } from './confusableGroups';
import {
  BUNDLED_STATIC_MODEL_BASE,
  USER_DATASET_STORAGE_KEY,
  USER_DYNAMIC_META_KEY,
  USER_DYNAMIC_MODEL_DB_URL,
  USER_STATIC_META_KEY,
  USER_STATIC_MODEL_DB_URL,
  getUserStoragePaths,
} from './tfjsTrainer';
import { formatClassifierSourceLabel, resolveActiveClassifierState } from './classifierSource';
import {
  FIXTURE_MISMATCHED_MODEL_HASH,
  FIXTURE_REAL_METADATA,
  FIXTURE_SYNTHETIC_METADATA,
  FIXTURE_TEACH_SINGLE_SIGNER_MANIFEST,
  FIXTURE_UNHELD_EVALUATION_MANIFEST,
  FIXTURE_VERIFIED_EVALUATION_MANIFEST,
  FIXTURE_VERIFIED_MODEL_HASH,
} from '../../tests/fixtures/evaluationFixtures';
import { generateSimulatedHandPose } from './aslClassifier';
import {
  DEFAULT_DO_NO_HARM_MAX_DROP,
  MIN_CALIBRATION_ATTEMPTS_PER_LETTER,
  PERSONAL_CALIBRATION_META_KEY,
  PERSONAL_CALIBRATION_MODEL_DB_URL,
  PERSONAL_CALIBRATION_PRIVACY_COPY,
  PERSONAL_CALIBRATION_SAMPLES_KEY,
  PERSONAL_CHECK_LABEL,
  type CalibrationAttemptSample,
  type PersonalCalibrationMetadata,
  checkNearDuplicateCalibrationAttempt,
  checkPersonalCalibrationCompatibility,
  evaluateDoNoHarmGate,
  getCalibrationAttemptGuidance,
  splitCalibrationSamplesByAttempt,
  trainPersonalCalibrationHead,
} from './personalCalibration';
import { SELF_HOSTED_MODEL_URL, SELF_HOSTED_WASM_ROOT } from './handTracker';
import { BundledModelMetadata } from './types';

test('MediaPipe paths are self-hosted with zero external CDN dependencies', () => {
  assert.ok(SELF_HOSTED_WASM_ROOT.startsWith('/'));
  assert.ok(SELF_HOSTED_MODEL_URL.startsWith('/'));
  assert.equal(SELF_HOSTED_WASM_ROOT.includes('http'), false);
  assert.equal(SELF_HOSTED_MODEL_URL.includes('http'), false);
  assert.equal(fs.existsSync(path.resolve(process.cwd(), 'public/mediapipe/hand_landmarker.task')), true);
  assert.equal(fs.existsSync(path.resolve(process.cwd(), 'public/mediapipe/vision_wasm_internal.wasm')), true);
});

test('verifyModelEvaluation enforces SHA-256 hash match, heldOutBySigner, and rejects synthetic/Teach manifests', async () => {
  // 1. Valid multi-signer held-out manifest with matching hash
  assert.equal(validateEvaluationManifestShape(FIXTURE_VERIFIED_EVALUATION_MANIFEST), true);
  assert.equal(
    formatVerifiedHeadlineAccuracy(FIXTURE_VERIFIED_EVALUATION_MANIFEST),
    '91% on 6 unseen signers',
  );
  const ok = verifyModelEvaluation({
    metadata: FIXTURE_REAL_METADATA,
    loadedModelHash: FIXTURE_VERIFIED_MODEL_HASH,
    manifest: FIXTURE_VERIFIED_EVALUATION_MANIFEST,
  });
  assert.equal(ok.verified, true);
  if (ok.verified) {
    assert.equal(ok.headline, '91% on 6 unseen signers');
  }

  // 2. Hash mismatch -> Not independently evaluated, no accuracy exposed
  const hashMismatch = verifyModelEvaluation({
    metadata: FIXTURE_REAL_METADATA,
    loadedModelHash: FIXTURE_MISMATCHED_MODEL_HASH,
    manifest: FIXTURE_VERIFIED_EVALUATION_MANIFEST,
  });
  assert.equal(hashMismatch.verified, false);
  if (!hashMismatch.verified) {
    assert.equal(hashMismatch.displayLabel, 'Not independently evaluated');
    assert.equal(hashMismatch.reason, 'hash-mismatch');
  }

  // 3. heldOutBySigner: false -> rejected
  const unheld = verifyModelEvaluation({
    metadata: FIXTURE_REAL_METADATA,
    loadedModelHash: FIXTURE_VERIFIED_MODEL_HASH,
    manifest: FIXTURE_UNHELD_EVALUATION_MANIFEST,
  });
  assert.equal(unheld.verified, false);
  if (!unheld.verified) {
    assert.equal(unheld.displayLabel, 'Not independently evaluated');
    assert.equal(unheld.reason, 'not-signer-held-out');
  }

  // 4. Teach-tab single-signer manifest -> rejected even if forced
  const teachManifest = verifyModelEvaluation({
    metadata: FIXTURE_REAL_METADATA,
    loadedModelHash: FIXTURE_VERIFIED_MODEL_HASH,
    manifest: FIXTURE_TEACH_SINGLE_SIGNER_MANIFEST,
  });
  assert.equal(teachManifest.verified, false);
  if (!teachManifest.verified) {
    assert.equal(teachManifest.displayLabel, 'Not independently evaluated');
    assert.equal(teachManifest.reason, 'single-signer-only');
  }

  // 5. Synthetic experimental bundled metadata -> rejected even if a manifest exists
  const synthetic = verifyModelEvaluation({
    metadata: FIXTURE_SYNTHETIC_METADATA,
    loadedModelHash: FIXTURE_VERIFIED_MODEL_HASH,
    manifest: FIXTURE_VERIFIED_EVALUATION_MANIFEST,
  });
  assert.equal(synthetic.verified, false);
  if (!synthetic.verified) {
    assert.equal(synthetic.displayLabel, 'Not independently evaluated');
    assert.equal(synthetic.reason, 'synthetic-experimental');
    assert.equal(synthetic.isExperimentalSynthetic, true);
  }

  // 5b. <6 unseen test signers MUST keep isExperimentalReal=true even when metadata.experimental=false
  const fiveSignerCheck = verifyModelEvaluation({
    metadata: FIXTURE_REAL_METADATA,
    loadedModelHash: FIXTURE_VERIFIED_MODEL_HASH,
    manifest: {
      ...FIXTURE_VERIFIED_EVALUATION_MANIFEST,
      splits: { ...FIXTURE_VERIFIED_EVALUATION_MANIFEST.splits, testSigners: 5 },
    },
  });
  assert.equal(fiveSignerCheck.verified, true);
  if (fiveSignerCheck.verified) {
    assert.equal(fiveSignerCheck.isExperimentalReal, true);
    assert.equal(fiveSignerCheck.headline, '91% on 5 unseen signers');
  }
  // And 6 unseen test signers with >=80% accuracy & experimental=false clears Experimental
  if (ok.verified) {
    assert.equal(ok.isExperimentalReal, false);
  }

  // 6. Bundled public/models/asl-static-v5 real model integrity & provenance verification
  const bundledDir = path.resolve(process.cwd(), 'public/models/asl-static-v5');
  const bundledMetaRaw = JSON.parse(
    fs.readFileSync(path.join(bundledDir, 'metadata.json'), 'utf8'),
  ) as BundledModelMetadata & Record<string, unknown>;
  const bundledEvalRaw = JSON.parse(
    fs.readFileSync(path.join(bundledDir, 'evaluation.json'), 'utf8'),
  );
  assert.equal(bundledMetaRaw.version, '5.0.0');
  assert.equal(bundledMetaRaw.featureSetVersion, 'geom-v1');
  assert.equal(bundledMetaRaw.inputDim, 164);
  assert.equal(bundledMetaRaw.trainedOn, 'real-dataset');
  assert.equal('validationAccuracy' in bundledMetaRaw, false);

  const modelJsonBytes = new Uint8Array(fs.readFileSync(path.join(bundledDir, 'model.json')));
  const weightsBytes = new Uint8Array(fs.readFileSync(path.join(bundledDir, 'weights.bin')));
  const computedHash = await computeSha256Hex([modelJsonBytes, weightsBytes]);
  const nodeHash = crypto
    .createHash('sha256')
    .update(modelJsonBytes)
    .update(weightsBytes)
    .digest('hex');
  assert.equal(computedHash, nodeHash);
  assert.equal(bundledMetaRaw.contentHash, computedHash);

  const realCheck = verifyModelEvaluation({
    metadata: bundledMetaRaw,
    loadedModelHash: computedHash,
    manifest: bundledEvalRaw,
  });
  assert.equal(realCheck.verified, true);
  if (realCheck.verified) {
    assert.equal(realCheck.isExperimentalSynthetic, false);
    assert.equal(realCheck.isExperimentalReal, true);
    assert.equal(realCheck.testSetPreviouslyInspected, true);
    assert.equal(realCheck.manifest.featureSetVersion, 'geom-v1');
    assert.match(realCheck.headline, /^\d+% on \d+ unseen signers?$/);
    assert.ok(
      (realCheck.manifest.crossDatasetEvaluations?.length ?? 0) >= 1,
      'asl-static-v5 evaluation.json must record cross-dataset evaluations',
    );
    assert.equal(
      realCheck.manifest.crossDatasetEvaluations?.[0].testSetPreviouslyInspected,
      true,
    );
    assert.equal(
      realCheck.manifest.crossDatasetEvaluations?.[0].label,
      'cross-dataset check, signer count unknown, previously inspected',
    );
    assert.equal(realCheck.manifest.crossDatasetEvaluations?.[0].heldOutBySigner, false);
    const worst = getWorstConfusions(realCheck.manifest, 5);
    assert.equal(worst.length, 5);
    assert.ok(worst[0].count >= worst[1].count);
  }
});

test('checkDynamicModelExportEligibility enforces minimum 10 clips per class before export', () => {
  const fewClips = [
    ...Array.from({ length: 9 }, () => ({ label: 'Hello' })),
    ...Array.from({ length: 12 }, () => ({ label: 'Thank you' })),
  ];
  const blocked = checkDynamicModelExportEligibility(fewClips);
  assert.equal(blocked.eligible, false);
  assert.equal(blocked.minRequiredPerClass, 10);
  assert.equal(blocked.minClassCount, 9);
  assert.equal(blocked.classesBelowThreshold.length, 1);
  assert.equal(blocked.classesBelowThreshold[0].label, 'Hello');
  assert.equal(blocked.classesBelowThreshold[0].needed, 1);
  assert.ok(blocked.reason?.includes('Hello'));

  const singleClass = Array.from({ length: 15 }, () => ({ label: 'Hello' }));
  assert.equal(checkDynamicModelExportEligibility(singleClass).eligible, false);

  const readyClips = [
    ...Array.from({ length: 10 }, () => ({ label: 'Hello' })),
    ...Array.from({ length: 10 }, () => ({ label: 'Thank you' })),
  ];
  const eligible = checkDynamicModelExportEligibility(readyClips);
  assert.equal(eligible.eligible, true);
  assert.equal(eligible.classesBelowThreshold.length, 0);
  assert.equal(eligible.reason, null);
});

test('User-trained model storage keys and IndexedDB URLs are isolated from bundled model paths', () => {
  const storageIds = [
    USER_STATIC_MODEL_DB_URL,
    USER_DYNAMIC_MODEL_DB_URL,
    USER_STATIC_META_KEY,
    USER_DYNAMIC_META_KEY,
    USER_DATASET_STORAGE_KEY,
    BUNDLED_STATIC_MODEL_BASE,
  ];
  assert.equal(new Set(storageIds).size, storageIds.length, 'All storage locations must be distinct');
  assert.ok(USER_STATIC_MODEL_DB_URL.startsWith('indexeddb://signspeak-user-'));
  assert.ok(USER_DYNAMIC_MODEL_DB_URL.startsWith('indexeddb://signspeak-user-'));
  assert.ok(!USER_STATIC_MODEL_DB_URL.includes(BUNDLED_STATIC_MODEL_BASE));
  assert.ok(!USER_DYNAMIC_MODEL_DB_URL.includes(BUNDLED_STATIC_MODEL_BASE));
});

test('Bundled asl-static-v5 evaluation leads badge with conservative 4-signer CV mean while preserving test headline, cross-dataset check, and SHA-256 integrity', async () => {
  const modelDir = path.resolve(process.cwd(), 'public/models/asl-static-v5');
  const meta = JSON.parse(
    fs.readFileSync(path.join(modelDir, 'metadata.json'), 'utf-8'),
  ) as BundledModelMetadata;
  const manifest = JSON.parse(fs.readFileSync(path.join(modelDir, 'evaluation.json'), 'utf-8'));

  assert.equal(validateEvaluationManifestShape(manifest), true);
  assert.equal(
    formatCrossValidationHeadline(manifest),
    '89% mean across 4 unseen signers (cross-validation)',
  );

  const computedHash = await computeSha256Hex([
    new Uint8Array(fs.readFileSync(path.join(modelDir, 'model.json'))),
    new Uint8Array(fs.readFileSync(path.join(modelDir, 'weights.bin'))),
  ]);
  const res = verifyModelEvaluation({
    metadata: meta,
    loadedModelHash: computedHash,
    manifest,
  });
  assert.equal(res.verified, true);
  if (res.verified) {
    assert.equal(res.isExperimentalReal, true);
    assert.equal(res.testSetPreviouslyInspected, true);
    assert.equal(res.badgeHeadline, '89% mean across 4 unseen signers (cross-validation)');
    assert.equal(res.headline, '94% on 2 unseen signers');
  }
});

test('Stage 2: Known weak letters disclosure reads from config and contains ZERO accuracy numbers', () => {
  const weak = getWeakLettersConfig('ASL');
  assert.ok(weak !== null);
  assert.deepEqual(weak.staticConfusable, ['T', 'M', 'N', 'S', 'C', 'I']);
  assert.deepEqual(weak.closedFist, ['A', 'E', 'M', 'N', 'O', 'S', 'T']);
  assert.deepEqual(weak.experimentalDynamic, ['J', 'Z']);
  assert.deepEqual(getRecommendedCalibrationLetters('ASL'), ['T', 'M', 'N', 'S', 'C', 'I', 'R', 'O', 'E', 'A']);

  const note = formatWeakLettersDisclosure('ASL');
  assert.ok(note.startsWith('Known weak letters:'));
  assert.ok(note.includes('T, M, N, S, C, I'));
  assert.ok(note.includes('A, E, M, N, O, S, T'));
  assert.ok(note.includes('J and Z'));
  assert.ok(note.toLowerCase().includes('experimental'));
  // Strictly zero accuracy numbers or digits anywhere in the disclosure text
  assert.equal(/%/.test(note), false, `Disclosure must not contain percentages: ${note}`);
  assert.equal(/\d/.test(note), false, `Disclosure must not contain numeric accuracy figures: ${note}`);
});

test('Stage 4: Personal calibration storage isolation, attempt guidance, near-duplicate rejection, and attempt-level split', () => {
  // Exact privacy copy required by user
  assert.equal(
    PERSONAL_CALIBRATION_PRIVACY_COPY,
    "This tunes SignSpeak to your hands on this device. It doesn't change the shared model. Everything stays on your device.",
  );
  assert.equal(
    PERSONAL_CHECK_LABEL,
    'your personal check, from your own samples, not a general accuracy.',
  );

  // Storage isolation from bundled AND Teach user models
  const aslPaths = getUserStoragePaths('ASL');
  const islPaths = getUserStoragePaths('ISL');
  const allStorageIds = [
    PERSONAL_CALIBRATION_MODEL_DB_URL,
    PERSONAL_CALIBRATION_META_KEY,
    PERSONAL_CALIBRATION_SAMPLES_KEY,
    aslPaths.staticModelUrl,
    aslPaths.dynamicModelUrl,
    aslPaths.staticMetaKey,
    aslPaths.datasetKey,
    islPaths.staticModelUrl,
    islPaths.staticMetaKey,
    BUNDLED_STATIC_MODEL_BASE,
  ];
  assert.equal(new Set(allStorageIds).size, allStorageIds.length);
  assert.ok(PERSONAL_CALIBRATION_MODEL_DB_URL.startsWith('indexeddb://signspeak-personal-calibration'));

  // Guidance covers >= 10 attempts with re-form + distance/angle variation
  assert.ok(MIN_CALIBRATION_ATTEMPTS_PER_LETTER >= 10);
  const g0 = getCalibrationAttemptGuidance(0, 10);
  const g5 = getCalibrationAttemptGuidance(5, 10);
  assert.notEqual(g0.instruction, g5.instruction);
  assert.equal(g0.requiresHandDrop, false);
  assert.equal(g5.requiresHandDrop, true);

  // Near-duplicate rejection
  const basePose = normalizeTwoHandFrame(generateSimulatedHandPose('P', 0, 'ASL'));
  const nearDupPose = basePose.map((v, i) => (i < 63 ? v + 0.001 : v));
  const variedPose = basePose.map((v, i) => (i < 63 && i >= 3 ? v + (i % 3 === 0 ? 0.04 : -0.03) : v));

  const existing: CalibrationAttemptSample[] = [
    {
      id: 's1',
      label: 'P',
      attemptId: 'att-P-1',
      features: basePose,
      signerId: 'local-signer-1',
      sessionId: 'sess-1',
      promptVariation: 'center-normal',
      createdAt: Date.now(),
    },
  ];
  const dupCheck = checkNearDuplicateCalibrationAttempt(nearDupPose, existing);
  assert.equal(dupCheck.rejected, true);
  assert.ok(dupCheck.reason?.toLowerCase().includes('similar'));

  const variedCheck = checkNearDuplicateCalibrationAttempt(variedPose, existing);
  assert.equal(variedCheck.rejected, false);

  // Attempt-level split: NEVER split by frame — multiple frames sharing an attemptId stay together
  const samples: CalibrationAttemptSample[] = [];
  for (const label of ['P', 'T']) {
    for (let a = 1; a <= 10; a++) {
      const attemptId = `${label}-attempt-${a}`;
      // Put 2 frames in the same attempt to prove attempt-level grouping
      for (let f = 0; f < 2; f++) {
        samples.push({
          id: `${attemptId}-f${f}`,
          label,
          attemptId,
          features: basePose,
          signerId: 'local-signer-1',
          sessionId: 'sess-1',
          promptVariation: `step-${a}`,
          createdAt: Date.now() + a * 1000 + f,
        });
      }
    }
  }
  const split = splitCalibrationSamplesByAttempt(samples);
  assert.ok(split.trainSamples.length > 0 && split.heldOutSamples.length > 0);
  const trainSet = new Set(split.trainAttemptIds);
  for (const heldId of split.heldOutAttemptIds) {
    assert.equal(trainSet.has(heldId), false, `Attempt ${heldId} leaked into both train and held-out!`);
  }
  // Every letter with 10 attempts gets at least 2 held-out attempts (4 frames here)
  for (const label of ['P', 'T']) {
    const heldAttemptsForLabel = new Set(
      split.heldOutSamples.filter((s) => s.label === label).map((s) => s.attemptId),
    );
    assert.ok(heldAttemptsForLabel.size >= 2, `Expected >=2 held-out attempts for ${label}`);
  }
});

test('Stage 4: Personal calibration do-no-harm gate and base-model version/hash mismatch auto-disable', () => {
  // 1. Passing case: improves P, holds G within margin -> activates with exact personal-check label
  const passEval = evaluateDoNoHarmGate({
    heldOutLabels: ['P', 'P', 'P', 'P', 'G', 'G', 'G', 'G'],
    basePredictions: ['G', 'G', 'P', 'P', 'G', 'G', 'G', 'G'],
    calibratedPredictions: ['P', 'P', 'P', 'P', 'G', 'G', 'G', 'G'],
    maxAllowedDrop: DEFAULT_DO_NO_HARM_MAX_DROP,
  });
  assert.equal(passEval.activated, true);
  assert.equal(passEval.personalCheckDisclaimer, PERSONAL_CHECK_LABEL);
  assert.equal(passEval.perClassComparison.some((c) => c.regressedBeyondMargin), false);
  assert.ok(passEval.calibratedHitRate > passEval.baseHitRate);

  // 2. Failing case: P improves, but G drops by 25% (> 5% margin) -> MUST keep base model
  const failEval = evaluateDoNoHarmGate({
    heldOutLabels: ['P', 'P', 'P', 'P', 'G', 'G', 'G', 'G'],
    basePredictions: ['G', 'G', 'P', 'P', 'G', 'G', 'G', 'G'],
    calibratedPredictions: ['P', 'P', 'P', 'P', 'P', 'G', 'G', 'G'],
    maxAllowedDrop: 0.05,
  });
  assert.equal(failEval.activated, false);
  assert.equal(failEval.worstRegression?.label, 'G');
  assert.ok(failEval.perClassComparison.find((c) => c.label === 'G')?.regressedBeyondMargin);
  assert.ok(failEval.reason.includes('G'));
  assert.equal(failEval.personalCheckDisclaimer, PERSONAL_CHECK_LABEL);

  // 3. Base model version or hash mismatch disables personal calibration cleanly
  const meta: PersonalCalibrationMetadata = {
    format: 'signspeak-personal-calibration-meta-v1',
    language: 'ASL',
    baseModelVersion: '4.0.0',
    baseModelContentHash: '487947dafa78ef7827e4f86b0e1f42b7d81b31695b502e8afbc91eac104ed258',
    labels: ['A', 'B', 'C'],
    calibratedLetters: ['P', 'T'],
    signerId: 'local-signer-1',
    sessionId: 'sess-1',
    totalSamples: 20,
    createdAt: '2026-12-05T00:00:00Z',
    trainingDurationMs: 420,
    epochsTrained: 10,
    active: true,
    gateResult: passEval,
  };

  assert.equal(
    checkPersonalCalibrationCompatibility(
      meta,
      '4.0.0',
      '487947dafa78ef7827e4f86b0e1f42b7d81b31695b502e8afbc91eac104ed258',
    ).compatible,
    true,
  );

  const versionMismatch = checkPersonalCalibrationCompatibility(
    meta,
    '5.0.0',
    '487947dafa78ef7827e4f86b0e1f42b7d81b31695b502e8afbc91eac104ed258',
  );
  assert.equal(versionMismatch.compatible, false);
  assert.ok(versionMismatch.reason?.includes('4.0.0'));
  assert.ok(versionMismatch.reason?.includes('5.0.0'));

  const hashMismatch = checkPersonalCalibrationCompatibility(
    meta,
    '4.0.0',
    'deadbeef00000000000000000000000000000000000000000000000000000000',
  );
  assert.equal(hashMismatch.compatible, false);
  assert.ok(hashMismatch.reason?.toLowerCase().includes('disabled'));
});

test('Stage 4: Frozen-base personal calibration head trains within time cap without modifying bundled asl-static-v5 weights or files', async () => {
  await tf.setBackend('cpu');
  await tf.ready();

  // 1. Verify bundled asl-static-v5 files are completely untouched (exact SHA-256 & evaluation.json numbers)
  const bundledDir = path.resolve(process.cwd(), 'public/models/asl-static-v5');
  const modelJsonText = fs.readFileSync(path.join(bundledDir, 'model.json'), 'utf8');
  const modelJsonBytes = new Uint8Array(Buffer.from(modelJsonText, 'utf8'));
  const weightsBuf = fs.readFileSync(path.join(bundledDir, 'weights.bin'));
  const weightsBytes = new Uint8Array(weightsBuf);
  const bundledHash = await computeSha256Hex([modelJsonBytes, weightsBytes]);
  assert.equal(
    bundledHash,
    '62a3e698294a8d90e66cb153648a890d8b1440cf35d0128f7f9b08293060de1f',
    'Bundled asl-static-v5 model files must remain completely untouched',
  );

  const evalJson = JSON.parse(fs.readFileSync(path.join(bundledDir, 'evaluation.json'), 'utf8'));
  const metaJson = JSON.parse(
    fs.readFileSync(path.join(bundledDir, 'metadata.json'), 'utf8'),
  ) as BundledModelMetadata;
  assert.equal(evalJson.modelVersion, '5.0.0');
  assert.equal(evalJson.overallTestAccuracy, 0.9395);
  assert.equal(evalJson.crossValidation.meanAccuracy, 0.8892);

  // 2. Load real asl-static-v5 into TF.js from memory and snapshot its weights
  const parsedModel = JSON.parse(modelJsonText);
  const weightData = weightsBuf.buffer.slice(
    weightsBuf.byteOffset,
    weightsBuf.byteOffset + weightsBuf.byteLength,
  );
  const baseModel = await tf.loadLayersModel(
    tf.io.fromMemory({
      modelTopology: parsedModel.modelTopology,
      weightSpecs: parsedModel.weightsManifest[0].weights,
      weightData,
    }),
  );
  const beforeWeights = baseModel.getWeights().map((w) => Array.from(w.dataSync()));

  // Build 10 varied attempts each for P and T
  const samples: CalibrationAttemptSample[] = [];
  for (const label of ['P', 'T']) {
    const baseVec = normalizeTwoHandFrame(generateSimulatedHandPose(label, 0, 'ASL'));
    for (let a = 1; a <= 10; a++) {
      const jitter = (a - 5.5) * 0.012;
      const vec = baseVec.map((v, idx) => (idx >= 3 && idx < 63 ? v + jitter * ((idx % 3) - 1) : v));
      samples.push({
        id: `${label}-${a}`,
        label,
        attemptId: `${label}-att-${a}`,
        features: vec,
        signerId: 'test-signer-local',
        sessionId: 'test-session-1',
        promptVariation: `step-${a}`,
        createdAt: Date.now() + a * 500,
      });
    }
  }

  const trained = await trainPersonalCalibrationHead({
    baseModel,
    baseMetadata: metaJson,
    baseContentHash: bundledHash,
    samples,
    signerId: 'test-signer-local',
    sessionId: 'test-session-1',
    maxAllowedDrop: 0.05,
    maxTrainingMs: 2500,
    epochs: 10,
  });

  // Confirm base model weights are bit-for-bit unchanged after calibration training
  const afterWeights = baseModel.getWeights().map((w) => Array.from(w.dataSync()));
  assert.equal(beforeWeights.length, afterWeights.length);
  for (let i = 0; i < beforeWeights.length; i++) {
    assert.deepEqual(afterWeights[i], beforeWeights[i], `Base model weight tensor ${i} was mutated!`);
  }

  assert.equal(trained.metadata.baseModelVersion, '5.0.0');
  assert.equal(trained.metadata.baseModelContentHash, bundledHash);
  assert.equal(trained.metadata.gateResult.personalCheckDisclaimer, PERSONAL_CHECK_LABEL);
  assert.equal(trained.metadata.gateResult.heldOutCount, 6); // round(10 * 0.25) = 3 held-out attempts x 2 letters
  assert.ok(trained.metadata.trainingDurationMs < 5000);

  trained.headModel?.dispose();
  baseModel.dispose();
});

test('Stage 5.1: In-app status badge reads version, hash, signer count, and test type directly from shipped evaluation.json', async () => {
  const bundledDir = path.resolve(process.cwd(), 'public/models/asl-static-v5');
  const bundledMeta = JSON.parse(
    fs.readFileSync(path.join(bundledDir, 'metadata.json'), 'utf8'),
  ) as BundledModelMetadata;
  const bundledEval = JSON.parse(fs.readFileSync(path.join(bundledDir, 'evaluation.json'), 'utf8'));
  const loadedHash = await computeSha256Hex([
    new Uint8Array(fs.readFileSync(path.join(bundledDir, 'model.json'))),
    new Uint8Array(fs.readFileSync(path.join(bundledDir, 'weights.bin'))),
  ]);

  const evalState = verifyModelEvaluation({
    metadata: bundledMeta,
    loadedModelHash: loadedHash,
    manifest: bundledEval,
  });
  const badge = formatModelStatusBadge({ evaluation: evalState, metadata: bundledMeta });

  // Badge MUST strictly agree with shipped evaluation.json
  assert.equal(badge.version, bundledEval.modelVersion);
  assert.equal(badge.contentHash, bundledEval.modelContentHash);
  assert.equal(badge.signerCount, bundledEval.crossValidation.unseenSigners);
  assert.equal(badge.testType, 'cross-validation');
  assert.ok(badge.badgeText.includes(`v${bundledEval.modelVersion}`));
  assert.ok(badge.badgeText.includes('Experimental'));
  assert.ok(
    badge.badgeText.includes(`${Math.round(bundledEval.crossValidation.meanAccuracy * 100)}%`),
  );
  assert.ok(
    badge.badgeText.includes(`${bundledEval.crossValidation.unseenSigners} unseen signers`),
  );
  assert.ok(badge.badgeText.includes('cross-validation'));

  // Guard: if evaluation.json version/accuracy/signers changes, badge must reflect the new manifest (never hardcoded!)
  const alteredEval = {
    ...bundledEval,
    modelVersion: '5.9.9',
    crossValidation: {
      ...bundledEval.crossValidation,
      unseenSigners: 7,
      meanAccuracy: 0.77,
    },
  };
  const alteredState = verifyModelEvaluation({
    metadata: { ...bundledMeta, version: '5.9.9' },
    loadedModelHash: loadedHash,
    manifest: alteredEval,
  });
  const alteredBadge = formatModelStatusBadge({
    evaluation: alteredState,
    metadata: { ...bundledMeta, version: '5.9.9' },
  });
  assert.equal(alteredBadge.version, '5.9.9');
  assert.equal(alteredBadge.signerCount, 7);
  assert.notEqual(alteredBadge.badgeText, badge.badgeText);
  assert.ok(alteredBadge.badgeText.includes('v5.9.9'));
  assert.ok(alteredBadge.badgeText.includes('77% mean across 7 unseen signers (cross-validation)'));
});

test('Stage 1.3: isModelHashVerified rejects missing or mismatched models and accepts hash-verified non-held-out models', () => {
  const missingEval = verifyModelEvaluation({
    metadata: null,
    loadedModelHash: null,
    manifest: null,
  });
  assert.equal(isModelHashVerified(missingEval), false);

  const mismatchEval = verifyModelEvaluation({
    metadata: FIXTURE_REAL_METADATA,
    loadedModelHash: FIXTURE_MISMATCHED_MODEL_HASH,
    manifest: FIXTURE_VERIFIED_EVALUATION_MANIFEST,
  });
  assert.equal(isModelHashVerified(mismatchEval), false);

  const verifiedEval = verifyModelEvaluation({
    metadata: FIXTURE_REAL_METADATA,
    loadedModelHash: FIXTURE_VERIFIED_MODEL_HASH,
    manifest: FIXTURE_VERIFIED_EVALUATION_MANIFEST,
  });
  assert.equal(isModelHashVerified(verifiedEval), true);

  const nonHeldOutMatchedHash = verifyModelEvaluation({
    metadata: FIXTURE_REAL_METADATA,
    loadedModelHash: FIXTURE_VERIFIED_MODEL_HASH,
    manifest: FIXTURE_UNHELD_EVALUATION_MANIFEST,
  });
  assert.equal(nonHeldOutMatchedHash.verified, false);
  assert.equal(isModelHashVerified(nonHeldOutMatchedHash), true);
});

test('Stage 0: Missing bundled model emits plain unreliable-letters warning instead of silent Geometric Fallback', () => {
  const missingEval = verifyModelEvaluation({
    metadata: null,
    loadedModelHash: null,
    manifest: null,
  });
  assert.equal(missingEval.verified, false);
  assert.equal(missingEval.reason, 'no-bundled-model');
  assert.ok(
    missingEval.reasonDetail.includes('The recognition model could not be loaded. Letters will be unreliable.'),
    `Expected plain missing-model warning, got: ${missingEval.reasonDetail}`,
  );

  const badge = formatModelStatusBadge({ evaluation: missingEval, metadata: null });
  assert.ok(
    badge.badgeText.toLowerCase().includes('model could not be loaded') &&
      badge.badgeText.toLowerCase().includes('unreliable'),
    `Expected plain status badge warning, got: ${badge.badgeText}`,
  );
});

test('Stage 5: modelInputAspect.json resolves asl-static-v5 as 1:1 isotropic and personal calibration disables cleanly on v4->v5 version mismatch', () => {
  const evalV5 = JSON.parse(
    fs.readFileSync(path.resolve(process.cwd(), 'public/models/asl-static-v5/evaluation.json'), 'utf8'),
  );
  const v5Entry = lookupModelInputAspect({
    modelId: 'asl-static-v5',
    version: '5.0.0',
    hash: evalV5.modelContentHash,
  });
  assert.ok(v5Entry !== null);
  assert.equal(v5Entry.modelId, 'asl-static-v5');
  assert.equal(v5Entry.trainingFrameAspectRatio, 1);
  assert.equal(v5Entry.strategy, 'isotropic-1-to-1');
  assert.equal(
    getKnownTrainingAspectRatio({ modelId: 'asl-static-v5', version: '5.0.0', hash: evalV5.modelContentHash }),
    1,
  );

  // Personal calibration built on v4 must cleanly disable itself when v5 is active
  const v4PersonalMeta: PersonalCalibrationMetadata = {
    format: 'signspeak-personal-calibration-meta-v1',
    language: 'ASL',
    baseModelVersion: '4.0.0',
    baseModelContentHash: '487947dafa78ef7827e4f86b0e1f42b7d81b31695b502e8afbc91eac104ed258',
    labels: evalV5.labels,
    calibratedLetters: ['A', 'M', 'N'],
    signerId: 'local-user-1',
    sessionId: 'session-1',
    totalSamples: 15,
    createdAt: '2026-12-01T00:00:00Z',
    trainingDurationMs: 1200,
    epochsTrained: 10,
    active: true,
    gateResult: {
      activated: true,
      reason: 'ok',
      maxAllowedDrop: 0.05,
      heldOutCount: 6,
      baseHitRate: 0.8,
      calibratedHitRate: 0.9,
      worstRegression: { label: 'A', delta: 0 },
      perClassComparison: [],
      personalCheckDisclaimer: PERSONAL_CHECK_LABEL,
    },
  };
  const compat = checkPersonalCalibrationCompatibility(
    v4PersonalMeta,
    '5.0.0',
    evalV5.modelContentHash,
  );
  assert.equal(compat.compatible, false);
  assert.ok(compat.reason && compat.reason.includes('v4.0.0') && compat.reason.includes('v5.0.0'));
});

test('Part 1: formatClassifierSourceLabel returns exact plain words for all 4 classifiers', () => {
  assert.equal(formatClassifierSourceLabel('bundled-static', '5.0.0'), 'Bundled model v5.0.0');
  assert.equal(formatClassifierSourceLabel('custom-static', '5.0.0'), 'Your Teach model');
  assert.equal(formatClassifierSourceLabel('custom-dynamic', '5.0.0'), 'Your Teach model');
  assert.equal(formatClassifierSourceLabel('personal-calibration', '5.0.0'), 'Your calibration');
  assert.equal(formatClassifierSourceLabel('builtin-static', '5.0.0'), 'Geometric fallback (unreliable)');
  assert.equal(formatClassifierSourceLabel('builtin-dynamic', '5.0.0'), 'Geometric fallback (unreliable)');
});

test('Part 1: resolveActiveClassifierState triggers missing-model banner on load failure or fallback output and gentle override notice for Teach/calibration', () => {
  const base = {
    language: 'ASL' as const,
    bundledStaticMeta: { version: '5.0.0' },
    bundledStaticLoadAttempted: true,
    bundledStaticLoadError: null,
    bundledDynamicMeta: null,
    bundledDynamicHashVerified: false,
    useCustomModels: false,
    hasCustomStatic: false,
    hasCustomDynamic: false,
    personalCalibrationActive: false,
    lastPredictionSource: 'bundled-static' as const,
    lastPredictError: null,
  };

  // Normal bundled v5 active
  const bundled = resolveActiveClassifierState(base);
  assert.equal(bundled.activeSourceLabel, 'Bundled model v5.0.0');
  assert.equal(bundled.liveSourceLabel, 'Bundled model v5.0.0');
  assert.equal(bundled.showMissingModelBanner, false);
  assert.equal(bundled.overrideNotice, null);

  // Teach model overriding loaded bundled v5 -> gentle notice, NO missing-model error banner
  const teachOverride = resolveActiveClassifierState({
    ...base,
    useCustomModels: true,
    hasCustomStatic: true,
    lastPredictionSource: 'custom-static',
  });
  assert.equal(teachOverride.activeSourceLabel, 'Your Teach model');
  assert.equal(teachOverride.showMissingModelBanner, false);
  assert.equal(teachOverride.overrideNotice, 'Your Teach model is overriding Bundled model v5.0.0.');

  // Personal calibration overriding loaded bundled v5 -> gentle notice, NO missing-model error banner
  const calOverride = resolveActiveClassifierState({
    ...base,
    personalCalibrationActive: true,
    lastPredictionSource: 'personal-calibration',
  });
  assert.equal(calOverride.activeSourceLabel, 'Your calibration');
  assert.equal(calOverride.showMissingModelBanner, false);
  assert.equal(calOverride.overrideNotice, 'Your calibration is overriding Bundled model v5.0.0.');

  // Bundled model failed to load EVEN IF a Teach model exists -> banner still fires
  const loadFailedWithTeach = resolveActiveClassifierState({
    ...base,
    bundledStaticMeta: null,
    bundledStaticLoadError: 'HTTP 404',
    useCustomModels: true,
    hasCustomStatic: true,
    lastPredictionSource: 'custom-static',
  });
  assert.equal(loadFailedWithTeach.showMissingModelBanner, true);
  assert.ok(loadFailedWithTeach.missingModelBannerDetail?.includes('HTTP 404'));

  // Geometric fallback actually producing letters while bundled v5 was loaded (e.g., after predict error)
  const fallbackProducing = resolveActiveClassifierState({
    ...base,
    lastPredictionSource: 'builtin-static',
    lastPredictError: 'Feature dimension mismatch: expected 164, got 126',
  });
  assert.equal(fallbackProducing.isFallbackProducingLetters, true);
  assert.equal(fallbackProducing.showMissingModelBanner, true);
  assert.equal(fallbackProducing.activeSourceLabel, 'Geometric fallback (unreliable)');
  assert.equal(fallbackProducing.liveSourceLabel, 'Geometric fallback (unreliable)');
  assert.ok(fallbackProducing.missingModelBannerDetail?.includes('Feature dimension mismatch'));
});
