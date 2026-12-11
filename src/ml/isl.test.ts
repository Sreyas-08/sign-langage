import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import * as tf from '@tensorflow/tfjs';
import {
  adaptLandmarksToTargetAspectRatio,
  buildModelInputFeatures,
  mirrorTwoHandFeatureVector,
  normalizeTwoHandFrame,
} from './normalization';
import {
  computeSha256Hex,
  isModelHashVerified,
  validateEvaluationManifestShape,
  verifyModelEvaluation,
} from './modelEvaluation';
import { getKnownTrainingAspectRatio } from './modelInputAspect';
import {
  BUNDLED_ISL_DYNAMIC_MODEL_BASE,
  BUNDLED_ISL_STATIC_MODEL_BASE,
  BUNDLED_STATIC_MODEL_BASE,
  getBundledDynamicModelBaseUrl,
  getBundledModelBaseUrl,
  getUserStoragePaths,
} from './tfjsTrainer';
import { ISL_UNAVAILABLE_MESSAGE, resolveActiveClassifierState } from './classifierSource';
import { ISL_HEURISTIC_PREVIEW_LABELS, ISL_SINGLE_HAND_LABELS, generateSimulatedIslHandPose } from './islClassifier';
import { FIXTURE_MISMATCHED_MODEL_HASH } from '../../tests/fixtures/evaluationFixtures';
import { SlidingWindowBuffer } from './smoother';
import { classifyDynamicWindow, classifyStaticSign, generateSimulatedHandPose } from './aslClassifier';
import { getAllWalkthroughs, getWalkthroughForSign, projectTargetGhostOntoUserHand } from './walkthrough';
import {
  BundledModelMetadata,
  DEFAULT_APP_SETTINGS,
  DEFAULT_WINDOW_SIZE,
  Landmark3D,
  TWO_HAND_DIM,
} from './types';
import { assessHandCaptureQuality } from './teachQuality';
import {
  ISL_NO_RECOGNITION_LABEL,
  ISL_UNREVIEWED_GUIDANCE_BANNER,
  ISL_UNREVIEWED_TAG,
  ISL_VOCABULARY_CONFIG,
  ISL_VOCABULARY_ENTRIES,
  type IslVocabularyConfig,
  type IslVocabularyEntry,
  canShowIslGuidanceForLabel,
  findIslVocabularyEntry,
  getIslVocabularyStatusCounts,
  getVisibleIslVocabularyEntries,
  isIslOutputUnreviewed,
  isIslWordReviewed,
  validateIslVocabularyConfig,
} from './islVocabulary';

test('mirrorTwoHandFeatureVector swaps hand slots and mirrors x for two-hand frames, preserves single-hand padding, and gates ISL', () => {
  // Construct two asymmetric hands at distinct horizontal positions (left hand at x~0.25, right hand at x~0.75)
  const leftHandRaw = generateSimulatedHandPose('A', 0)[0].map((p) => ({
    x: p.x * 0.4 + 0.08,
    y: p.y,
    z: p.z,
  }));
  const rightHandRaw = generateSimulatedHandPose('B', 0)[0].map((p) => ({
    x: p.x * 0.4 + 0.56,
    y: p.y,
    z: p.z,
  }));

  const origVec = normalizeTwoHandFrame([leftHandRaw, rightHandRaw]);
  const mirroredVec = mirrorTwoHandFeatureVector(origVec, { language: 'ASL', label: 'Help' });

  // Independently mirror raw camera coordinates (x -> 1 - x) and re-normalize via normalizeTwoHandFrame
  const rawMirroredLeft = leftHandRaw.map((p) => ({ x: 1 - p.x, y: p.y, z: p.z }));
  const rawMirroredRight = rightHandRaw.map((p) => ({ x: 1 - p.x, y: p.y, z: p.z }));
  const expectedVec = normalizeTwoHandFrame([rawMirroredLeft, rawMirroredRight]);

  assert.equal(mirroredVec.length, 126);
  for (let i = 0; i < 126; i++) {
    assert.ok(
      Math.abs(mirroredVec[i] - expectedVec[i]) < 1e-5,
      `Mismatch at index ${i}: got ${mirroredVec[i]}, expected ${expectedVec[i]}`,
    );
  }
  // Confirm slot swap actually occurred (slot 0 in mirrored came from slot 1 in original, not slot 0)
  assert.ok(
    Math.abs(mirroredVec[8 * 3 + 1] - origVec[63 + 8 * 3 + 1]) < 1e-6,
    'Slot 0 y-coord should come from original slot 1 after swap',
  );
  assert.ok(
    Math.abs(mirroredVec[63 + 8 * 3 + 1] - origVec[8 * 3 + 1]) < 1e-6,
    'Slot 1 y-coord should come from original slot 0 after swap',
  );
  // Both wrists remain at [0, 0, 0]
  assert.deepEqual(mirroredVec.slice(0, 3), [0, 0, 0]);
  assert.deepEqual(mirroredVec.slice(63, 66), [0, 0, 0]);

  // Single-hand frame: mirrors slot 0 x and keeps slot 1 zero-padded
  const singleVec = normalizeTwoHandFrame([leftHandRaw]);
  const singleMirrored = mirrorTwoHandFeatureVector(singleVec, { language: 'ASL', label: 'A' });
  assert.ok(singleMirrored.slice(63).every((v) => v === 0), 'Single-hand slot 1 must stay zero-padded');
  assert.ok(Math.abs(singleMirrored[8 * 3] - -singleVec[8 * 3]) < 1e-6);
  assert.ok(Math.abs(singleMirrored[8 * 3 + 1] - singleVec[8 * 3 + 1]) < 1e-6);

  // ISL two-hand signs: mirroring disabled by default unless explicitly allowlisted
  const islUnchanged = mirrorTwoHandFeatureVector(origVec, { language: 'ISL', label: 'A' });
  assert.deepEqual(islUnchanged, origVec);

  const islAllowed = mirrorTwoHandFeatureVector(origVec, {
    language: 'ISL',
    label: 'A',
    allowIslMirrorLabels: new Set(['A']),
  });
  assert.deepEqual(islAllowed, mirroredVec);
});

test('ISL static classifier recognizes all two-hand & single-hand preview signs and rejects 1-hand ASL poses', () => {
  for (const label of ISL_HEURISTIC_PREVIEW_LABELS) {
    const pose = generateSimulatedHandPose(label, 0, 'ISL');
    const expectedHands = ISL_SINGLE_HAND_LABELS.has(label) ? 1 : 2;
    assert.equal(pose.length, expectedHands, `ISL ${label} should generate ${expectedHands} hand(s)`);

    const pred = classifyStaticSign(pose, 'ISL');
    assert.ok(pred !== null, `ISL classifier should recognize simulated ISL "${label}"`);
    assert.equal(pred?.label, label, `Expected ISL "${label}", got "${pred?.label}"`);
    assert.ok((pred?.confidence ?? 0) >= 0.72, `Low confidence for ISL "${label}": ${pred?.confidence}`);
  }

  // Single-hand ASL poses (L, V, Y, A) must NOT silently fire as ISL letters
  for (const aslLetter of ['L', 'V', 'Y', 'A']) {
    const aslPose = generateSimulatedHandPose(aslLetter, 0, 'ASL');
    const islPred = classifyStaticSign(aslPose, 'ISL');
    assert.equal(
      islPred,
      null,
      `ASL 1-hand "${aslLetter}" must not misclassify as ISL (got "${islPred?.label}")`,
    );
  }
});

test('Complete 32-sign ISL Guide walkthroughs have authentic 2-hand metadata, valid landmarks, and 2-hand ghosts', () => {
  const islAll = getAllWalkthroughs('ISL');
  assert.equal(islAll.length, 32, 'ISL walkthrough catalog should cover all 26 letters + 6 words');

  const letterZ = getWalkthroughForSign('Z', 'ISL');
  assert.equal(letterZ.handsRequired, 2);
  assert.equal(letterZ.isDynamic, false, 'Letter Z is static two-handed in ISL');

  const letterJ = getWalkthroughForSign('J', 'ISL');
  assert.equal(letterJ.handsRequired, 2);
  assert.equal(letterJ.isDynamic, true, 'Letter J is dynamic two-handed in ISL');

  const letterC = getWalkthroughForSign('C', 'ISL');
  assert.equal(letterC.handsRequired, 1, 'Letter C is single-handed in ISL');

  for (const wt of islAll) {
    assert.equal(wt.language, 'ISL');
    assert.ok(wt.steps.length >= 2, `ISL "${wt.label}" should have at least 2 guided steps`);
    if (wt.category === 'letter' && wt.label !== 'C') {
      assert.equal(wt.handsRequired, 2, `ISL letter "${wt.label}" must require 2 hands`);
    }

    for (const step of wt.steps) {
      for (const idx of step.highlightLandmarks) {
        assert.ok(idx >= 0 && idx <= 20, `Invalid primary landmark ${idx} in ISL "${wt.label}"`);
      }
      for (const idx of step.secondaryLandmarks ?? []) {
        assert.ok(idx >= 0 && idx <= 20, `Invalid secondary landmark ${idx} in ISL "${wt.label}"`);
      }
      for (const [a, b] of step.crossHandPairs ?? []) {
        assert.ok(a >= 0 && a <= 20 && b >= 0 && b <= 20, `Invalid crossHandPair [${a},${b}] in ISL "${wt.label}"`);
      }
    }

    const ghost = projectTargetGhostOntoUserHand(wt.label, 'ISL', [], 0);
    assert.equal(
      ghost.length,
      wt.handsRequired,
      `ISL target ghost for "${wt.label}" should render ${wt.handsRequired} hand(s)`,
    );
  }
  // Confirm ALL 32 ISL walkthroughs (including letter C) start unreviewed until a fluent Deaf ISL signer confirms them
  const flaggedIsl = islAll.filter((w) => w.needsSignerReview);
  assert.equal(flaggedIsl.length, 32, 'All 32 ISL walkthroughs should start flagged for signer review');
  assert.equal(letterC.needsSignerReview, true);
  assert.equal(getWalkthroughForSign('Yes', 'ISL').needsSignerReview, true);
  assert.equal(getWalkthroughForSign('Help', 'ISL').needsSignerReview, true);
  assert.equal(getWalkthroughForSign('Hello', 'ISL').needsSignerReview, true);
  assert.equal(getWalkthroughForSign('I', 'ISL').needsSignerReview, true);
  assert.equal(getWalkthroughForSign('A', 'ASL').needsSignerReview, false);
});

test('assessHandCaptureQuality warns when ISL two-hand sign only has 1 hand in frame', () => {
  const oneHand = generateSimulatedHandPose('C', 0, 'ISL');
  const warnResult = assessHandCaptureQuality(oneHand, 0.92, { requireTwoHands: true });
  assert.equal(warnResult.status, 'warn');
  assert.ok(warnResult.issues.includes('missing-second-hand'));
  assert.ok(warnResult.message.toLowerCase().includes('both hands'));

  const twoHands = generateSimulatedIslHandPose('A', 0);
  const goodResult = assessHandCaptureQuality(twoHands, 0.94, { requireTwoHands: true });
  assert.equal(goodResult.status, 'good');
  assert.equal(goodResult.handCount, 2);
  assert.equal(goodResult.issues.length, 0);
});

test('ASL and ISL user storage namespaces and bundled model bases are isolated, and ISL models enforce Not independently evaluated', async () => {
  const aslPaths = getUserStoragePaths('ASL');
  const islPaths = getUserStoragePaths('ISL');
  const allPaths = [
    aslPaths.staticModelUrl,
    aslPaths.dynamicModelUrl,
    aslPaths.staticMetaKey,
    aslPaths.dynamicMetaKey,
    aslPaths.datasetKey,
    islPaths.staticModelUrl,
    islPaths.dynamicModelUrl,
    islPaths.staticMetaKey,
    islPaths.dynamicMetaKey,
    islPaths.datasetKey,
    getBundledModelBaseUrl('ASL'),
    getBundledModelBaseUrl('ISL'),
    getBundledDynamicModelBaseUrl('ISL'),
  ];
  assert.equal(new Set(allPaths).size, allPaths.length, 'ASL and ISL storage keys/URLs must never collide');
  assert.equal(getBundledModelBaseUrl('ASL'), BUNDLED_STATIC_MODEL_BASE);
  assert.equal(getBundledModelBaseUrl('ISL'), BUNDLED_ISL_STATIC_MODEL_BASE);
  assert.equal(getBundledDynamicModelBaseUrl('ISL'), BUNDLED_ISL_DYNAMIC_MODEL_BASE);
  assert.equal(getBundledDynamicModelBaseUrl('ASL'), null);

  // Verify bundled ISL dynamic word model (INCLUDE-50, 50 words, heldOutBySigner=false)
  const islDynDir = path.resolve(process.cwd(), 'public/models/isl-dynamic-v2');
  const islDynMeta = JSON.parse(
    fs.readFileSync(path.join(islDynDir, 'metadata.json'), 'utf8'),
  ) as BundledModelMetadata;
  const islDynEval = JSON.parse(fs.readFileSync(path.join(islDynDir, 'evaluation.json'), 'utf8'));
  const islDynHash = await computeSha256Hex([
    new Uint8Array(fs.readFileSync(path.join(islDynDir, 'model.json'))),
    new Uint8Array(fs.readFileSync(path.join(islDynDir, 'weights.bin'))),
  ]);
  assert.equal(islDynMeta.contentHash, islDynHash);
  assert.equal(islDynEval.modelContentHash, islDynHash);
  assert.equal(islDynMeta.labels.length, 50);
  assert.equal(islDynEval.heldOutBySigner, false);
  const islDynCheck = verifyModelEvaluation({
    metadata: islDynMeta,
    loadedModelHash: islDynHash,
    manifest: islDynEval,
  });
  assert.equal(islDynCheck.verified, false, 'UI must NOT display accuracy when heldOutBySigner=false');
  if (!islDynCheck.verified) {
    assert.equal(islDynCheck.displayLabel, 'Not independently evaluated');
    assert.equal(islDynCheck.reason, 'not-signer-held-out');
    assert.equal(islDynCheck.manifestMeta?.documentedSigners, 7);
    assert.equal(islDynCheck.manifestMeta?.datasetLicense, 'CC-BY-4.0');
  }
});

test('Bundled isl-static-v1 verifies SHA-256 and Not independently evaluated when present', async (t) => {
  const islStaticDir = path.resolve(process.cwd(), 'public/models/isl-static-v1');
  if (!fs.existsSync(path.join(islStaticDir, 'model.json'))) {
    t.skip('isl-static-v1 model files are absent (optional ISL fingerspelling disabled by default)');
    return;
  }
  const islStaticMeta = JSON.parse(
    fs.readFileSync(path.join(islStaticDir, 'metadata.json'), 'utf8'),
  ) as BundledModelMetadata;
  const islStaticEval = JSON.parse(
    fs.readFileSync(path.join(islStaticDir, 'evaluation.json'), 'utf8'),
  );
  const islStaticHash = await computeSha256Hex([
    new Uint8Array(fs.readFileSync(path.join(islStaticDir, 'model.json'))),
    new Uint8Array(fs.readFileSync(path.join(islStaticDir, 'weights.bin'))),
  ]);
  assert.equal(islStaticMeta.contentHash, islStaticHash);
  assert.equal(islStaticEval.modelContentHash, islStaticHash);
  assert.equal(islStaticMeta.labels.length, 25);
  assert.equal(islStaticMeta.labels.includes('J'), false);
  assert.equal(islStaticMeta.inputDim, 164);
  assert.equal(islStaticEval.heldOutBySigner, false);
  const islStaticCheck = verifyModelEvaluation({
    metadata: islStaticMeta,
    loadedModelHash: islStaticHash,
    manifest: islStaticEval,
  });
  assert.equal(islStaticCheck.verified, false, 'UI must NOT display accuracy for ISL static model');
  if (!islStaticCheck.verified) {
    assert.equal(islStaticCheck.displayLabel, 'Not independently evaluated');
    assert.equal(islStaticCheck.manifestMeta?.dataLimitationLabel, 'very-limited');
    assert.equal(islStaticCheck.manifestMeta?.documentedSigners, 4);
  }
});

test('classifyDynamicWindow respects language pack and skips ASL 1-hand Hello wave in ISL mode', () => {
  const buffer = new SlidingWindowBuffer(DEFAULT_WINDOW_SIZE);
  let latestHands: Landmark3D[][] = [];
  for (let i = 0; i < 24; i++) {
    latestHands = generateSimulatedHandPose('Hello', i, 'ASL');
    buffer.push({
      features: normalizeTwoHandFrame(latestHands),
      wristPos: latestHands[0][0],
      handCount: latestHands.length,
      timestamp: i * 33,
    });
  }
  const aslPred = classifyDynamicWindow(buffer.getFrames(), latestHands, 'ASL');
  assert.equal(aslPred?.label, 'Hello');

  const islPred = classifyDynamicWindow(buffer.getFrames(), latestHands, 'ISL');
  assert.equal(islPred, null, 'ASL 1-hand Hello wave should not trigger dynamic Hello in ISL mode');
});

test('TF.js loads bundled asl-static-v5 (164-dim), isl-dynamic-v2 (30x126), and legacy 126-dim models cleanly', async () => {
  await tf.setBackend('cpu');
  await tf.ready();

  const loadLocalTfModel = async (relDir: string) => {
    const dir = path.resolve(process.cwd(), relDir);
    const modelJson = JSON.parse(fs.readFileSync(path.join(dir, 'model.json'), 'utf-8'));
    const meta = JSON.parse(
      fs.readFileSync(path.join(dir, 'metadata.json'), 'utf-8'),
    ) as BundledModelMetadata;
    const weightsBuf = fs.readFileSync(path.join(dir, 'weights.bin'));
    const weightData = weightsBuf.buffer.slice(
      weightsBuf.byteOffset,
      weightsBuf.byteOffset + weightsBuf.byteLength,
    );
    const weightSpecs = modelJson.weightsManifest.flatMap(
      (m: { weights: tf.io.WeightsManifestEntry[] }) => m.weights,
    );
    const model = await tf.loadLayersModel(
      tf.io.fromMemory({
        modelTopology: modelJson.modelTopology,
        weightSpecs,
        weightData,
      }),
    );
    return { model, meta };
  };

  // 1. Bundled ASL v5.0.0 static model (164-dim -> 24 letters)
  const { model: v5Model, meta: v5Meta } = await loadLocalTfModel('public/models/asl-static-v5');
  assert.equal(v5Model.inputs[0].shape[1], 164);
  const poseR = generateSimulatedHandPose('R', 0, 'ASL');
  const vec126 = normalizeTwoHandFrame(poseR);
  const input164 = buildModelInputFeatures(vec126, v5Meta.featureSetVersion, 164);
  assert.equal(input164.length, 164);
  const probsV5 = tf.tidy(() => {
    const x = tf.tensor2d([input164]);
    const out = v5Model.predict(x) as tf.Tensor;
    return Array.from(out.dataSync());
  });
  assert.equal(probsV5.length, 24);
  assert.ok(Math.abs(probsV5.reduce((a, b) => a + b, 0) - 1) < 1e-4);
  v5Model.dispose();

  // 2. Bundled ISL dynamic word model v2.0.0 ([null, 30, 126] -> 50 words)
  const { model: islDyn } = await loadLocalTfModel('public/models/isl-dynamic-v2');
  assert.deepEqual(islDyn.inputs[0].shape, [null, 30, 126]);
  const seq30 = Array.from({ length: 30 }, () => vec126);
  const probsIslDyn = tf.tidy(() => {
    const x = tf.tensor3d([seq30]);
    const out = islDyn.predict(x) as tf.Tensor;
    return Array.from(out.dataSync());
  });
  assert.equal(probsIslDyn.length, 50);
  assert.ok(Math.abs(probsIslDyn.reduce((a, b) => a + b, 0) - 1) < 1e-4);
  islDyn.dispose();

  // 3. Legacy 126-dim user-trained model still runs cleanly through buildModelInputFeatures
  const legacyModel = tf.sequential({
    layers: [
      tf.layers.dense({ inputShape: [126], units: 16, activation: 'relu' }),
      tf.layers.dense({ units: 3, activation: 'softmax' }),
    ],
  });
  const expectedLegacyDim = legacyModel.inputs[0].shape[1] as number;
  assert.equal(expectedLegacyDim, 126);
  const legacyInput = buildModelInputFeatures(vec126, undefined, expectedLegacyDim);
  assert.equal(legacyInput.length, 126);
  const probsLegacy = tf.tidy(() => {
    const x = tf.tensor2d([legacyInput]);
    const out = legacyModel.predict(x) as tf.Tensor;
    return Array.from(out.dataSync());
  });
  assert.equal(probsLegacy.length, 3);
  assert.ok(Math.abs(probsLegacy.reduce((a, b) => a + b, 0) - 1) < 1e-4);
  legacyModel.dispose();

  // 4. Geometric static fallback still works independently when no TF.js model is active
  const fallbackPred = classifyStaticSign(generateSimulatedHandPose('L', 0, 'ASL'), 'ASL');
  assert.ok(fallbackPred && fallbackPred.label === 'L');
});

test('TF.js loads bundled isl-static-v1 (164-dim) when present', async (t) => {
  const dir = path.resolve(process.cwd(), 'public/models/isl-static-v1');
  if (!fs.existsSync(path.join(dir, 'model.json'))) {
    t.skip('isl-static-v1 model files are absent (optional ISL fingerspelling disabled by default)');
    return;
  }
  await tf.setBackend('cpu');
  await tf.ready();
  const modelJson = JSON.parse(fs.readFileSync(path.join(dir, 'model.json'), 'utf-8'));
  const meta = JSON.parse(
    fs.readFileSync(path.join(dir, 'metadata.json'), 'utf-8'),
  ) as BundledModelMetadata;
  const weightsBuf = fs.readFileSync(path.join(dir, 'weights.bin'));
  const weightData = weightsBuf.buffer.slice(
    weightsBuf.byteOffset,
    weightsBuf.byteOffset + weightsBuf.byteLength,
  );
  const weightSpecs = modelJson.weightsManifest.flatMap(
    (m: { weights: tf.io.WeightsManifestEntry[] }) => m.weights,
  );
  const islStatic = await tf.loadLayersModel(
    tf.io.fromMemory({
      modelTopology: modelJson.modelTopology,
      weightSpecs,
      weightData,
    }),
  );
  assert.equal(islStatic.inputs[0].shape[1], 164);
  const vec126 = normalizeTwoHandFrame(generateSimulatedHandPose('R', 0, 'ASL'));
  const islStaticIn = buildModelInputFeatures(vec126, meta.featureSetVersion, 164);
  const probsIslStatic = tf.tidy(() => {
    const x = tf.tensor2d([islStaticIn]);
    const out = islStatic.predict(x) as tf.Tensor;
    return Array.from(out.dataSync());
  });
  assert.equal(probsIslStatic.length, 25);
  assert.ok(Math.abs(probsIslStatic.reduce((a, b) => a + b, 0) - 1) < 1e-4);
  islStatic.dispose();
});

test('DEFAULT_APP_SETTINGS keeps unreviewed ISL guidance and experimental ISL fingerspelling off by default', () => {
  assert.equal(DEFAULT_APP_SETTINGS.showUnreviewedIslGuidance, false);
  assert.equal(DEFAULT_APP_SETTINGS.enableExperimentalIslFingerspelling, false);
});

test('Bundled src/config/islVocabulary.json passes schema validation and matches isl-dynamic-v2 model labels', () => {
  const islDynMetaPath = path.resolve(process.cwd(), 'public/models/isl-dynamic-v2/metadata.json');
  const islDynMeta = JSON.parse(fs.readFileSync(islDynMetaPath, 'utf-8')) as BundledModelMetadata;

  const validation = validateIslVocabularyConfig(ISL_VOCABULARY_CONFIG, islDynMeta.labels);
  assert.equal(validation.valid, true, `Schema errors: ${validation.errors.join('; ')}`);
  assert.equal(validation.errors.length, 0);

  const counts = getIslVocabularyStatusCounts(ISL_VOCABULARY_ENTRIES);
  assert.equal(counts.total, 90);
  assert.equal(counts.reviewed, 0, 'Every bundled ISL vocabulary entry must start unreviewed');
  assert.equal(counts.unreviewed, 90);
  assert.equal(counts.withModelSupport, 50);
  assert.equal(counts.withoutModelSupport, 40);
  assert.equal(counts.flaggedIncorrect, 0);
  assert.equal(counts.hidden, 0);

  // Hello is supported by isl-dynamic-v1 AND flagged as not found in portal index
  const helloEntry = findIslVocabularyEntry('Hello');
  assert.ok(helloEntry);
  assert.equal(helloEntry.hasModelSupport, true);
  assert.equal(helloEntry.source, 'not found in portal index: needs ISLRTC or signer confirmation');

  // Please, Yes, No are reference-only (no model support) with the required portal-gap source
  for (const gapWord of ['Please', 'Yes', 'No']) {
    const entry = findIslVocabularyEntry(gapWord);
    assert.ok(entry, `${gapWord} must exist in islVocabulary.json`);
    assert.equal(entry.hasModelSupport, false);
    assert.equal(entry.source, 'not found in portal index: needs ISLRTC or signer confirmation');
  }

  // Exact required UI constants
  assert.equal(ISL_NO_RECOGNITION_LABEL, 'No recognition yet, not reviewed.');
  assert.equal(ISL_UNREVIEWED_TAG, 'unreviewed');
  assert.equal(ISL_UNREVIEWED_GUIDANCE_BANNER, 'Not reviewed by an ISL signer. May be incorrect.');
});

test('ISL vocabulary provenance check fails if any reviewed entry lacks reviewer name or valid ISO date', () => {
  const isoDateRe = /^\d{4}-\d{2}-\d{2}$/;

  // 1. Live check over the actual bundled config — MUST FAIL if someone marks an entry "reviewed" without provenance
  for (const entry of ISL_VOCABULARY_ENTRIES) {
    if (entry.reviewStatus === 'reviewed') {
      assert.ok(
        typeof entry.reviewedBy === 'string' && entry.reviewedBy.trim().length > 0,
        `ISL entry "${entry.english}" has reviewStatus "reviewed" without a reviewer name`,
      );
      assert.ok(
        typeof entry.reviewedDate === 'string' && isoDateRe.test(entry.reviewedDate.trim()),
        `ISL entry "${entry.english}" has reviewStatus "reviewed" without a valid YYYY-MM-DD date`,
      );
      assert.notEqual(
        entry.flaggedIncorrect,
        true,
        `ISL entry "${entry.english}" cannot be both reviewed and flaggedIncorrect`,
      );
    }
  }

  // 2. Negative tests verifying validateIslVocabularyConfig rejects missing/invalid provenance
  const baseEntry: IslVocabularyEntry = {
    id: 'isl-test-hello',
    english: 'Hello',
    category: 'Greetings & Daily',
    source: 'INCLUDE-50 dataset',
    hasModelSupport: true,
    reviewStatus: 'reviewed',
    reviewedBy: 'Asha Rao',
    reviewedDate: '2026-12-05',
    notes: '',
    flaggedIncorrect: false,
    hidden: false,
  };
  const makeCfg = (entry: IslVocabularyEntry): IslVocabularyConfig => ({
    schemaVersion: 'signspeak-isl-vocabulary-v1',
    vocabularyNote: 'Test config',
    entries: [entry],
  });

  assert.equal(validateIslVocabularyConfig(makeCfg(baseEntry)).valid, true);
  assert.equal(validateIslVocabularyConfig(makeCfg({ ...baseEntry, reviewedBy: null })).valid, false);
  assert.equal(validateIslVocabularyConfig(makeCfg({ ...baseEntry, reviewedBy: '   ' })).valid, false);
  assert.equal(validateIslVocabularyConfig(makeCfg({ ...baseEntry, reviewedDate: null })).valid, false);
  assert.equal(validateIslVocabularyConfig(makeCfg({ ...baseEntry, reviewedDate: '12/05/2026' })).valid, false);
  assert.equal(validateIslVocabularyConfig(makeCfg({ ...baseEntry, flaggedIncorrect: true })).valid, false);
});

test('Unreviewed ISL entries never show guidance by default and always carry the unreviewed tag on recognized outputs', () => {
  // All 32 ISL walkthroughs (including letter C) MUST be hidden when showUnreviewedIslGuidance=false
  const islWalkthroughs = getAllWalkthroughs('ISL');
  assert.equal(islWalkthroughs.length, 32);
  for (const wt of islWalkthroughs) {
    assert.equal(
      canShowIslGuidanceForLabel(wt.label, false),
      false,
      `Unreviewed ISL walkthrough "${wt.label}" must NOT show guidance when toggle is off`,
    );
    assert.equal(
      isIslOutputUnreviewed(wt.label),
      true,
      `Unreviewed ISL label "${wt.label}" must be marked unreviewed`,
    );
  }

  // All 90 ISL vocabulary words start unreviewed; every model-supported word must carry "unreviewed" tag
  for (const entry of ISL_VOCABULARY_ENTRIES) {
    assert.equal(isIslWordReviewed(entry.english), false);
    assert.equal(canShowIslGuidanceForLabel(entry.english, false), false);
    if (entry.hasModelSupport) {
      assert.equal(
        isIslOutputUnreviewed(entry.english),
        true,
        `Model-supported unreviewed ISL word "${entry.english}" must carry unreviewed tag`,
      );
    }
  }

  // Simulated signer-reviewed & flagged-incorrect entries
  const mockEntries: IslVocabularyEntry[] = [
    {
      id: 'isl-hello',
      english: 'Hello',
      category: 'Greetings & Daily',
      source: 'not found in portal index: needs ISLRTC or signer confirmation',
      hasModelSupport: true,
      reviewStatus: 'reviewed',
      reviewedBy: 'Meera Nair',
      reviewedDate: '2026-12-05',
      notes: 'Confirmed by Deaf ISL signer.',
      flaggedIncorrect: false,
      hidden: false,
    },
    {
      id: 'isl-bad',
      english: 'Dog',
      category: 'Animals',
      source: 'INCLUDE-50 dataset',
      hasModelSupport: true,
      reviewStatus: 'unreviewed',
      reviewedBy: 'Meera Nair',
      reviewedDate: '2026-12-05',
      notes: 'Flagged incorrect: wrong handshape.',
      flaggedIncorrect: true,
      hidden: true,
    },
    {
      id: 'isl-broken-reviewed',
      english: 'Water',
      category: 'Food & Drink',
      source: 'Ramakrishna Mission portal index (name only)',
      hasModelSupport: false,
      reviewStatus: 'reviewed',
      reviewedBy: null,
      reviewedDate: null,
      notes: '',
      flaggedIncorrect: false,
      hidden: false,
    },
  ];

  // Validly reviewed entry shows guidance and drops "unreviewed" tag
  assert.equal(isIslWordReviewed('Hello', mockEntries), true);
  assert.equal(canShowIslGuidanceForLabel('Hello', false, mockEntries), true);
  assert.equal(isIslOutputUnreviewed('Hello', mockEntries), false);

  // Flagged incorrect & hidden entry NEVER shows guidance (even if toggle is ON) and is excluded from visible list
  assert.equal(isIslWordReviewed('Dog', mockEntries), false);
  assert.equal(canShowIslGuidanceForLabel('Dog', false, mockEntries), false);
  assert.equal(canShowIslGuidanceForLabel('Dog', true, mockEntries), false);
  const visible = getVisibleIslVocabularyEntries(mockEntries);
  assert.equal(visible.some((e) => e.english === 'Dog'), false);

  // Entry marked "reviewed" WITHOUT reviewer name/date is still treated as UNREVIEWED at runtime
  assert.equal(isIslWordReviewed('Water', mockEntries), false);
  assert.equal(canShowIslGuidanceForLabel('Water', false, mockEntries), false);
  assert.equal(isIslOutputUnreviewed('Water', mockEntries), true);
});

test('Bundled ISL metadata, evaluation, and vocabulary config contain zero "official" wording', () => {
  const filesToCheck = [
    path.resolve(process.cwd(), 'src/config/islVocabulary.json'),
    path.resolve(process.cwd(), 'public/models/isl-dynamic-v1/metadata.json'),
    path.resolve(process.cwd(), 'public/models/isl-dynamic-v1/evaluation.json'),
    path.resolve(process.cwd(), 'public/models/isl-dynamic-v2/metadata.json'),
    path.resolve(process.cwd(), 'public/models/isl-dynamic-v2/evaluation.json'),
  ];
  for (const filePath of filesToCheck) {
    const content = fs.readFileSync(filePath, 'utf-8');
    assert.equal(
      /\bofficial\b/i.test(content),
      false,
      `${path.basename(filePath)} must not use the word "official" in ISL contexts`,
    );
  }
});

test('Stage 2.2 (Option B logic check only, not accuracy): 1:1, 4:3, 16:9, and 9:16 frames produce identical 126-dim features for 16:9 isl-dynamic-v1', () => {
  const twoHandsSquare = generateSimulatedIslHandPose('A', 0);
  const centerX = 0.5;
  const centerY = 0.5;

  const projectTwoHands = (width: number, height: number): Landmark3D[][] => {
    const physScale = Math.min(width, height);
    return twoHandsSquare.map((hand) =>
      hand.map((p) => ({
        x: 0.5 + ((p.x - centerX) * physScale) / width,
        y: 0.5 + ((p.y - centerY) * physScale) / height,
        z: (p.z * physScale) / width,
      })),
    );
  };

  // Reference: raw uncorrected 16:9 landmarks normalized directly (what INCLUDE-50 training saw)
  const raw16x9Hands = projectTwoHands(1920, 1080);
  const expectedTrainFeatures = normalizeTwoHandFrame(raw16x9Hands, 1, 1);

  const targetAspect = getKnownTrainingAspectRatio({ modelId: 'isl-dynamic-v2' }) ?? 16 / 9;
  const liveFrames: Array<{ name: string; width: number; height: number }> = [
    { name: '1:1 square', width: 512, height: 512 },
    { name: '4:3 webcam', width: 640, height: 480 },
    { name: '16:9 landscape', width: 1280, height: 720 },
    { name: '9:16 portrait phone', width: 720, height: 1280 },
  ];

  for (const frame of liveFrames) {
    const liveHands = projectTwoHands(frame.width, frame.height);
    const liveAspect = frame.width / frame.height;
    const adapted = normalizeTwoHandFrame(liveHands, liveAspect, targetAspect);
    assert.equal(adapted.length, TWO_HAND_DIM);
    for (let i = 0; i < TWO_HAND_DIM; i++) {
      assert.ok(
        Math.abs(adapted[i] - expectedTrainFeatures[i]) < 1e-5,
        `Option B drift on ${frame.name} dim[${i}]: got ${adapted[i]} vs expected ${expectedTrainFeatures[i]}`,
      );
    }
  }

  // Verify adaptLandmarksToTargetAspectRatio scales y by targetAspect / liveAspect
  const samplePt = [{ x: 0.6, y: 0.7, z: -0.02 }];
  const adaptedPt = adaptLandmarksToTargetAspectRatio(samplePt, 9 / 16, 16 / 9);
  assert.ok(Math.abs(adaptedPt[0].x - 0.6) < 1e-9);
  assert.ok(Math.abs(adaptedPt[0].y - 0.7 * ((16 / 9) / (9 / 16))) < 1e-6);
});

test('Part 3: resolveActiveClassifierState disables ISL recognition with exact message when ISL model files are missing or unverified', () => {
  const missingIsl = resolveActiveClassifierState({
    language: 'ISL',
    bundledStaticMeta: null,
    bundledStaticLoadAttempted: true,
    bundledDynamicMeta: null,
    bundledDynamicHashVerified: false,
    useCustomModels: false,
    hasCustomStatic: false,
    hasCustomDynamic: false,
    personalCalibrationActive: false,
    lastPredictionSource: 'none',
  });
  assert.equal(missingIsl.islWordRecognitionUnavailable, true);
  assert.equal(
    missingIsl.islUnavailableMessage,
    'ISL word recognition is unavailable: model files are missing',
  );
  assert.equal(missingIsl.islUnavailableMessage, ISL_UNAVAILABLE_MESSAGE);
  assert.equal(missingIsl.configuredStaticSource, 'none');

  // Hash mismatch also disables ISL word recognition
  const unverifiedIsl = resolveActiveClassifierState({
    language: 'ISL',
    bundledStaticMeta: null,
    bundledStaticLoadAttempted: true,
    bundledDynamicMeta: { version: '1.0.0' },
    bundledDynamicHashVerified: false,
    useCustomModels: false,
    hasCustomStatic: false,
    hasCustomDynamic: false,
    personalCalibrationActive: false,
    lastPredictionSource: 'none',
  });
  assert.equal(unverifiedIsl.islWordRecognitionUnavailable, true);

  // Verified bundled ISL dynamic model enables ISL word recognition
  const verifiedIsl = resolveActiveClassifierState({
    language: 'ISL',
    bundledStaticMeta: null,
    bundledStaticLoadAttempted: true,
    bundledDynamicMeta: { version: '1.0.0' },
    bundledDynamicHashVerified: true,
    useCustomModels: false,
    hasCustomStatic: false,
    hasCustomDynamic: false,
    personalCalibrationActive: false,
    lastPredictionSource: 'bundled-dynamic',
  });
  assert.equal(verifiedIsl.islWordRecognitionUnavailable, false);
  assert.equal(verifiedIsl.islUnavailableMessage, null);
  assert.equal(verifiedIsl.activeSourceLabel, 'Bundled model v1.0.0');
});

test('isl-dynamic-v2: bundled artifacts verify SHA-256, TF.js [1,30,126]->[1,50] inference, INCLUDE-50 labels, and Not independently evaluated guardrails', async () => {
  await tf.setBackend('cpu');
  await tf.ready();

  // 1. Active loader points to isl-dynamic-v2 (never retired isl-dynamic-v1)
  assert.equal(BUNDLED_ISL_DYNAMIC_MODEL_BASE, '/models/isl-dynamic-v2');
  assert.equal(getBundledDynamicModelBaseUrl('ISL'), '/models/isl-dynamic-v2');

  // 2. Verify all 4 files exist and SHA-256 matches metadata + evaluation
  const v2Dir = path.resolve(process.cwd(), 'public/models/isl-dynamic-v2');
  const modelJsonBytes = fs.readFileSync(path.join(v2Dir, 'model.json'));
  const weightsBytes = fs.readFileSync(path.join(v2Dir, 'weights.bin'));
  const meta = JSON.parse(fs.readFileSync(path.join(v2Dir, 'metadata.json'), 'utf8')) as BundledModelMetadata & {
    modelContentHash?: string;
    aspectRatioLabel?: string;
    aspectHandling?: string;
  };
  const evalManifest = JSON.parse(fs.readFileSync(path.join(v2Dir, 'evaluation.json'), 'utf8'));

  const computedHash = await computeSha256Hex([
    new Uint8Array(modelJsonBytes),
    new Uint8Array(weightsBytes),
  ]);
  assert.equal(computedHash, 'd11ccdbbe888e8ecfb6762fe49d6863be22d0ffeb3f263dc51b8ec47aea8e96a');
  assert.equal(meta.version, '2.0.0');
  assert.equal(meta.mode, 'dynamic');
  assert.equal(meta.sequenceLength, 30);
  assert.equal(meta.inputDim, 126);
  assert.equal(meta.featureSetVersion, 'landmarks-v1');
  assert.equal(meta.contentHash, computedHash);
  assert.equal(meta.modelContentHash, computedHash);
  assert.equal(evalManifest.modelVersion, '2.0.0');
  assert.equal(evalManifest.modelContentHash, computedHash);
  assert.equal(meta.aspectRatioLabel, '16:9');
  assert.equal(evalManifest.aspectHandling?.aspectRatioLabel, '16:9');

  // 3. Schema and non-signer-held-out guardrails
  assert.equal(validateEvaluationManifestShape(evalManifest), true);
  assert.equal(evalManifest.heldOutBySigner, false);
  assert.equal(evalManifest.testSetPreviouslyInspected, false);
  assert.equal(evalManifest.dataLimitationLabel, 'small-public-dataset');
  assert.equal(evalManifest.dataset.license, 'CC-BY-4.0');
  assert.equal(evalManifest.dataset.documentedSigners, 7);

  // UI evaluation gate MUST suppress accuracy and show "Not independently evaluated"
  const evalCheck = verifyModelEvaluation({
    metadata: meta,
    loadedModelHash: computedHash,
    manifest: evalManifest,
  });
  assert.equal(evalCheck.verified, false);
  if (!evalCheck.verified) {
    assert.equal(evalCheck.displayLabel, 'Not independently evaluated');
    assert.equal(evalCheck.reason, 'not-signer-held-out');
    assert.equal(evalCheck.manifestMeta?.documentedSigners, 7);
    assert.equal(evalCheck.manifestMeta?.datasetLicense, 'CC-BY-4.0');
  }

  // Hash integrity passes independently of signer-held-out verification
  assert.equal(isModelHashVerified(evalCheck), true);
  const badHashCheck = verifyModelEvaluation({
    metadata: meta,
    loadedModelHash: FIXTURE_MISMATCHED_MODEL_HASH,
    manifest: evalManifest,
  });
  assert.equal(isModelHashVerified(badHashCheck), false);

  // 4. Label parity with src/config/islVocabulary.json (50 model-supported words, 0 reviewed)
  assert.equal(meta.labels.length, 50);
  const vocabCheck = validateIslVocabularyConfig(ISL_VOCABULARY_CONFIG, meta.labels);
  assert.equal(vocabCheck.valid, true, `ISL vocab mismatch: ${vocabCheck.errors.join('; ')}`);
  assert.equal(getIslVocabularyStatusCounts(ISL_VOCABULARY_ENTRIES).reviewed, 0);

  // 5. TF.js loads model cleanly and predicts [1, 30, 126] -> [1, 50]
  const modelJson = JSON.parse(modelJsonBytes.toString('utf8'));
  const weightData = weightsBytes.buffer.slice(
    weightsBytes.byteOffset,
    weightsBytes.byteOffset + weightsBytes.byteLength,
  );
  const weightSpecs = modelJson.weightsManifest.flatMap(
    (m: { weights: tf.io.WeightsManifestEntry[] }) => m.weights,
  );
  const model = await tf.loadLayersModel(
    tf.io.fromMemory({
      modelTopology: modelJson.modelTopology,
      weightSpecs,
      weightData,
    }),
  );
  try {
    assert.deepEqual(model.inputs[0].shape, [null, 30, 126]);
    const sampleFrame = normalizeTwoHandFrame(generateSimulatedIslHandPose('A', 0), 1, 16 / 9);
    const seq30 = Array.from({ length: 30 }, () => sampleFrame);
    const probs = tf.tidy(() => {
      const x = tf.tensor3d([seq30]);
      const out = model.predict(x) as tf.Tensor;
      return Array.from(out.dataSync());
    });
    assert.equal(probs.length, 50);
    assert.ok(probs.every((p) => Number.isFinite(p) && p >= 0 && p <= 1));
    assert.ok(Math.abs(probs.reduce((a, b) => a + b, 0) - 1) < 1e-4);
  } finally {
    model.dispose();
  }

  // 6. Classifier source state: active when verified, unavailable banner when missing or hash-unverified
  const activeState = resolveActiveClassifierState({
    language: 'ISL',
    bundledStaticMeta: null,
    bundledStaticLoadAttempted: true,
    bundledDynamicMeta: { version: meta.version },
    bundledDynamicHashVerified: true,
    useCustomModels: false,
    hasCustomStatic: false,
    hasCustomDynamic: false,
    personalCalibrationActive: false,
    lastPredictionSource: 'bundled-dynamic',
  });
  assert.equal(activeState.islWordRecognitionUnavailable, false);
  assert.equal(activeState.islUnavailableMessage, null);
  assert.equal(activeState.activeSourceLabel, 'Bundled model v2.0.0');

  const unverifiedState = resolveActiveClassifierState({
    language: 'ISL',
    bundledStaticMeta: null,
    bundledStaticLoadAttempted: true,
    bundledDynamicMeta: { version: meta.version },
    bundledDynamicHashVerified: false,
    useCustomModels: false,
    hasCustomStatic: false,
    hasCustomDynamic: false,
    personalCalibrationActive: false,
    lastPredictionSource: 'none',
  });
  assert.equal(unverifiedState.islWordRecognitionUnavailable, true);
  assert.equal(unverifiedState.islUnavailableMessage, ISL_UNAVAILABLE_MESSAGE);

  // 7. Historical isl-dynamic-v1 metadata/evaluation remain intact and v1 weights were NOT fabricated
  const v1Dir = path.resolve(process.cwd(), 'public/models/isl-dynamic-v1');
  assert.equal(fs.existsSync(path.join(v1Dir, 'metadata.json')), true);
  assert.equal(fs.existsSync(path.join(v1Dir, 'evaluation.json')), true);
  assert.equal(fs.existsSync(path.join(v1Dir, 'model.json')), false);
  assert.equal(fs.existsSync(path.join(v1Dir, 'weights.bin')), false);
});
