import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import crypto from 'node:crypto';
import * as tf from '@tensorflow/tfjs';
import {
  SmoothedHandVelocityTracker,
  ThumbLandmarkSmoother,
  appendEngineeredHandFeatures,
  applyLowVisibilityThumbGating,
  buildModelInputFeatures,
  computeCoverOverlayAlignmentError,
  computeHandScale,
  computeHandVelocity,
  correctLandmarksForAspectRatio,
  extractEngineeredHandFeatures,
  extractFingerGeometry,
  mirrorEngineeredFeatureVector,
  mirrorTwoHandFeatureVector,
  normalizeHandLandmarks,
  normalizeTwoHandFrame,
} from './normalization';
import { formatModelStatusBadge, validateEvaluationManifestShape, verifyModelEvaluation } from './modelEvaluation';
import { MODEL_INPUT_ASPECT_CONFIG, getKnownTrainingAspectRatio, lookupModelInputAspect } from './modelInputAspect';
import { evaluateHandFraming } from './framingGuidance';
import { BUNDLED_ISL_DYNAMIC_MODEL_BASE, BUNDLED_STATIC_MODEL_BASE, getBundledModelBaseUrl } from './tfjsTrainer';
import { getReadingSpeedPreset } from './readingSpeed';
import { classifyStaticSign, generateSimulatedHandPose } from './aslClassifier';
import {
  BundledModelMetadata,
  DEFAULT_APP_SETTINGS,
  Landmark3D,
  SINGLE_HAND_DIM,
  TWO_HAND_DIM,
  TWO_HAND_ENGINEERED_DIM,
} from './types';
import { assessHandCaptureQuality, evaluateTeachCaptureGate } from './teachQuality';

function makeSampleHand(offsetX = 0, offsetY = 0, scale = 1): Landmark3D[] {
  const base = generateSimulatedHandPose('B', 0)[0];
  return base.map((p) => ({
    x: p.x * scale + offsetX,
    y: p.y * scale + offsetY,
    z: p.z * scale,
  }));
}

test('normalizeHandLandmarks is translation-invariant and centers wrist at origin', () => {
  const handA = makeSampleHand(0.1, 0.2, 1.0);
  const handB = makeSampleHand(0.75, -0.4, 1.0);

  const normA = normalizeHandLandmarks(handA);
  const normB = normalizeHandLandmarks(handB);

  assert.equal(normA.length, SINGLE_HAND_DIM);
  assert.equal(normA[0], 0);
  assert.equal(normA[1], 0);
  assert.equal(normA[2], 0);

  for (let i = 0; i < SINGLE_HAND_DIM; i++) {
    assert.ok(Math.abs(normA[i] - normB[i]) < 1e-6, `Mismatch at index ${i}`);
  }
});

test('normalizeHandLandmarks is scale-invariant across hand sizes and distances', () => {
  const nearHand = makeSampleHand(0.3, 0.5, 2.2);
  const farHand = makeSampleHand(0.3, 0.5, 0.45);

  const normNear = normalizeHandLandmarks(nearHand);
  const normFar = normalizeHandLandmarks(farHand);

  for (let i = 0; i < SINGLE_HAND_DIM; i++) {
    assert.ok(Math.abs(normNear[i] - normFar[i]) < 1e-5, `Scale mismatch at index ${i}`);
  }
});

test('computeHandScale safely handles degenerate zero-length landmarks without NaN', () => {
  const collapsed = Array.from({ length: 21 }, () => ({ x: 0.5, y: 0.5, z: 0 }));
  assert.equal(computeHandScale(collapsed), 1);
  const vec = normalizeHandLandmarks(collapsed);
  assert.ok(vec.every((v) => Number.isFinite(v) && v === 0));
});

test('normalizeTwoHandFrame produces 126 features and zero-pads single hand', () => {
  const oneHand = [makeSampleHand(0.2, 0.5, 1)];
  const vec1 = normalizeTwoHandFrame(oneHand);
  assert.equal(vec1.length, TWO_HAND_DIM);
  assert.ok(vec1.slice(SINGLE_HAND_DIM).every((v) => v === 0));

  const twoHands = [makeSampleHand(0.7, 0.5, 1), makeSampleHand(0.2, 0.5, 1)];
  const vec2 = normalizeTwoHandFrame(twoHands);
  assert.equal(vec2.length, TWO_HAND_DIM);
  assert.ok(vec2.slice(SINGLE_HAND_DIM).some((v) => v !== 0));
});

test('Bundled real static ASL v5 model ships with valid SHA-256 contentHash, geom-v1 164-dim metadata, and honest Experimental + previously-inspected flags', () => {
  const modelDir = path.resolve(process.cwd(), 'public/models/asl-static-v5');
  assert.equal(fs.existsSync(path.join(modelDir, 'model.json')), true);
  assert.equal(fs.existsSync(path.join(modelDir, 'weights.bin')), true);
  assert.equal(fs.existsSync(path.join(modelDir, 'metadata.json')), true);
  assert.equal(fs.existsSync(path.join(modelDir, 'evaluation.json')), true);

  const meta = JSON.parse(
    fs.readFileSync(path.join(modelDir, 'metadata.json'), 'utf-8'),
  ) as BundledModelMetadata & Record<string, unknown>;
  const evalManifest = JSON.parse(
    fs.readFileSync(path.join(modelDir, 'evaluation.json'), 'utf-8'),
  );

  assert.equal(meta.version, '5.0.0');
  assert.equal(meta.featureSetVersion, 'geom-v1');
  assert.equal(meta.inputDim, 164);
  assert.equal(meta.trainedOn, 'real-dataset');
  assert.equal(meta.experimental, true);
  assert.equal('validationAccuracy' in meta, false);
  assert.equal('perClassAccuracy' in meta, false);
  assert.equal(meta.labels.length, 24);
  assert.equal(meta.labels.includes('J'), false);
  assert.equal(meta.labels.includes('Z'), false);
  assert.deepEqual(meta.excludedDynamicLabels, ['J', 'Z']);

  const expectedHash = crypto
    .createHash('sha256')
    .update(fs.readFileSync(path.join(modelDir, 'model.json')))
    .update(fs.readFileSync(path.join(modelDir, 'weights.bin')))
    .digest('hex');
  assert.equal(meta.contentHash, expectedHash);
  assert.equal(evalManifest.modelContentHash, expectedHash);
  assert.equal(validateEvaluationManifestShape(evalManifest), true);
  assert.equal(evalManifest.featureSetVersion, 'geom-v1');
  assert.equal(evalManifest.testSetPreviouslyInspected, true);
  assert.equal(evalManifest.heldOutBySigner, true);
  assert.equal(evalManifest.dataset.isSynthetic, false);
  assert.equal(evalManifest.splits.testSigners >= 2, true);

  // Retired asl-static-v4 and isl-dynamic-v1 are never loaded and ship no active model weights
  assert.equal(BUNDLED_STATIC_MODEL_BASE, '/models/asl-static-v5');
  assert.equal(BUNDLED_ISL_DYNAMIC_MODEL_BASE, '/models/isl-dynamic-v2');
  const retiredAslV4 = path.resolve(process.cwd(), 'public/models/asl-static-v4');
  assert.equal(fs.existsSync(path.join(retiredAslV4, 'model.json')), false);
  assert.equal(fs.existsSync(path.join(retiredAslV4, 'weights.bin')), false);
  const retiredIslV1 = path.resolve(process.cwd(), 'public/models/isl-dynamic-v1');
  assert.equal(fs.existsSync(path.join(retiredIslV1, 'model.json')), false);
  assert.equal(fs.existsSync(path.join(retiredIslV1, 'weights.bin')), false);
});

test('assessHandCaptureQuality detects good framing, tiny hands, edge clipping, and low confidence', () => {
  // No hands
  const none = assessHandCaptureQuality([], 0);
  assert.equal(none.status, 'none');
  assert.equal(none.handCount, 0);

  // Well-framed centered hand
  const goodHand = generateSimulatedHandPose('B', 0);
  const good = assessHandCaptureQuality(goodHand, 0.92);
  assert.equal(good.status, 'good');
  assert.equal(good.issues.length, 0);
  assert.equal(good.handCount, 1);

  // Too small (distant hand shrunk to 30% around center)
  const tinyHand = [
    goodHand[0].map((p) => ({
      x: 0.5 + (p.x - 0.5) * 0.3,
      y: 0.5 + (p.y - 0.5) * 0.3,
      z: p.z * 0.3,
    })),
  ];
  const smallRes = assessHandCaptureQuality(tinyHand, 0.9);
  assert.equal(smallRes.status, 'warn');
  assert.ok(smallRes.issues.includes('too-small'));

  // Partly out of frame (shifted to right edge)
  const edgeHand = [goodHand[0].map((p) => ({ x: Math.min(0.99, p.x + 0.42), y: p.y, z: p.z }))];
  const edgeRes = assessHandCaptureQuality(edgeHand, 0.9);
  assert.equal(edgeRes.status, 'warn');
  assert.ok(edgeRes.issues.includes('out-of-frame'));

  // Low tracking confidence
  const lowConfRes = assessHandCaptureQuality(goodHand, 0.48);
  assert.equal(lowConfRes.status, 'warn');
  assert.ok(lowConfRes.issues.includes('low-confidence'));
});

test('evaluateTeachCaptureGate blocks capture when no hand is detected, label missing, feed idle, or busy', () => {
  assert.equal(
    evaluateTeachCaptureGate({ label: '', cameraState: 'active', handsDetected: 1, isBusy: false }).allowed,
    false,
  );
  assert.equal(
    evaluateTeachCaptureGate({ label: 'Coffee', cameraState: 'consent', handsDetected: 1, isBusy: false }).allowed,
    false,
  );
  const noHand = evaluateTeachCaptureGate({
    label: 'Coffee',
    cameraState: 'active',
    handsDetected: 0,
    isBusy: false,
  });
  assert.equal(noHand.allowed, false);
  assert.ok(noHand.reason?.toLowerCase().includes('no hand detected'));

  assert.equal(
    evaluateTeachCaptureGate({ label: 'Coffee', cameraState: 'active', handsDetected: 1, isBusy: true }).allowed,
    false,
  );
  assert.equal(
    evaluateTeachCaptureGate({ label: 'Coffee', cameraState: 'active', handsDetected: 1, isBusy: false }).allowed,
    true,
  );
});

test('geom-v1 engineered features match Python shared fixture within 1e-5, handle missing slots, and stay mirror-consistent', () => {
  const fixturePath = path.resolve(
    process.cwd(),
    'python_pipeline/fixtures/geom_v1_parity_fixture.json',
  );
  const fixture = JSON.parse(fs.readFileSync(fixturePath, 'utf-8')) as {
    featureSetVersion: string;
    handGeomDim: number;
    featureNames: string[];
    cases: Array<{
      name: string;
      input126: number[];
      expectedGeom38: number[];
      expectedMirroredGeom38: number[];
    }>;
  };

  assert.equal(fixture.featureSetVersion, 'geom-v1');
  assert.equal(fixture.handGeomDim, 19);
  assert.ok(fixture.cases.length >= 8);

  const signedLateral = new Set([1, 2, 9]);

  for (const c of fixture.cases) {
    const actualGeom = extractEngineeredHandFeatures(c.input126);
    assert.equal(actualGeom.length, 38);
    for (let i = 0; i < 38; i++) {
      assert.ok(
        Math.abs(actualGeom[i] - c.expectedGeom38[i]) < 1e-5,
        `TS/Python parity mismatch in ${c.name} feature[${i}]: ts=${actualGeom[i]} py=${c.expectedGeom38[i]}`,
      );
    }

    // Mirroring 126-dim landmarks then extracting geom MUST equal direct 164-dim mirror
    const full164 = appendEngineeredHandFeatures(c.input126);
    assert.equal(full164.length, 164);
    const mirroredFromLm = appendEngineeredHandFeatures(
      mirrorTwoHandFeatureVector(c.input126, { language: 'ASL' }),
    );
    const mirroredDirect = mirrorEngineeredFeatureVector(full164, { language: 'ASL' });

    for (let i = 0; i < 164; i++) {
      assert.ok(
        Math.abs(mirroredFromLm[i] - mirroredDirect[i]) < 1e-5,
        `Mirror equivariance mismatch in ${c.name}[${i}]: lm=${mirroredFromLm[i]} direct=${mirroredDirect[i]}`,
      );
    }
    for (let i = 0; i < 38; i++) {
      assert.ok(
        Math.abs(mirroredDirect[126 + i] - c.expectedMirroredGeom38[i]) < 1e-5,
        `Mirrored fixture mismatch in ${c.name} geom[${i}]`,
      );
    }

    if (c.name === 'empty_missing_slots') {
      assert.ok(actualGeom.every((v) => v === 0));
    } else if (c.name === 'two_hand_populated') {
      assert.equal(actualGeom[0], 1);
      assert.equal(actualGeom[19], 1);
      // Slot swap + signed lateral flip check
      for (let localIdx = 0; localIdx < 19; localIdx++) {
        const origH1 = actualGeom[19 + localIdx];
        const mirH0 = mirroredDirect[126 + localIdx];
        const expected = signedLateral.has(localIdx) ? -origH1 : origH1;
        assert.ok(Math.abs(mirH0 - expected) < 1e-5);
      }
    } else if (c.name.startsWith('single_hand_')) {
      assert.equal(actualGeom[0], 1);
      assert.ok(actualGeom.slice(19).every((v) => v === 0));
      for (const localIdx of signedLateral) {
        assert.ok(Math.abs(mirroredDirect[126 + localIdx] - -actualGeom[localIdx]) < 1e-5);
      }
    }
  }

  // Model input feature adapter keeps legacy 126-dim models working while extending geom-v1 models to 164 dims
  const sample126 = fixture.cases[0].input126;
  assert.equal(buildModelInputFeatures(sample126, 'landmarks-v1', 126).length, 126);
  assert.equal(buildModelInputFeatures(sample126, undefined, 126).length, 126);
  assert.equal(buildModelInputFeatures(sample126, 'geom-v1', 164).length, 164);
  assert.equal(buildModelInputFeatures(sample126, undefined, 164).length, 164);
});

test('Mirroring/handedness parity, non-square aspect-ratio correction, and object-cover canvas-to-video alignment math', () => {
  const rightHand = generateSimulatedHandPose('A', 0, 'ASL', { hand: 'Right', cameraFacing: 'user' })[0];
  const leftHand = generateSimulatedHandPose('A', 0, 'ASL', { hand: 'Left', cameraFacing: 'user' })[0];

  // 1. Mirroring parity on 126-dim and 164-dim geom-v1 features
  const right126 = normalizeTwoHandFrame([rightHand]);
  const left126 = normalizeTwoHandFrame([leftHand]);
  const mirroredRight126 = mirrorTwoHandFeatureVector(right126);
  for (let i = 0; i < 126; i++) {
    assert.ok(
      Math.abs(left126[i] - mirroredRight126[i]) < 1e-6,
      `126-dim mirror mismatch at index ${i}`,
    );
  }
  const right164 = appendEngineeredHandFeatures(right126);
  const left164 = appendEngineeredHandFeatures(left126);
  const mirroredRight164 = mirrorEngineeredFeatureVector(right164);
  for (let i = 0; i < 164; i++) {
    assert.ok(
      Math.abs(left164[i] - mirroredRight164[i]) < 1e-6,
      `164-dim geom-v1 mirror mismatch at index ${i}`,
    );
  }

  // 2. Non-square aspect-ratio correction makes 9:16 portrait and 16:9 landscape landmarks identical to 1:1 square
  const portraitAspect = 720 / 1280;
  const landscapeAspect = 1280 / 720;
  const portraitRaw = rightHand.map((p) => ({ ...p, y: p.y * portraitAspect }));
  const landscapeRaw = rightHand.map((p) => ({ ...p, y: p.y * landscapeAspect }));

  const squareVec = normalizeHandLandmarks(rightHand, 1);
  const portraitFixedVec = normalizeHandLandmarks(portraitRaw, portraitAspect);
  const landscapeFixedVec = normalizeHandLandmarks(landscapeRaw, landscapeAspect);
  const portraitBrokenVec = normalizeHandLandmarks(portraitRaw, 1);

  let maxErrPortrait = 0;
  let maxErrLandscape = 0;
  let maxErrBroken = 0;
  for (let i = 0; i < 63; i++) {
    maxErrPortrait = Math.max(maxErrPortrait, Math.abs(squareVec[i] - portraitFixedVec[i]));
    maxErrLandscape = Math.max(maxErrLandscape, Math.abs(squareVec[i] - landscapeFixedVec[i]));
    maxErrBroken = Math.max(maxErrBroken, Math.abs(squareVec[i] - portraitBrokenVec[i]));
  }
  assert.ok(maxErrPortrait < 1e-6, `9:16 portrait correction should match 1:1 (got ${maxErrPortrait})`);
  assert.ok(maxErrLandscape < 1e-6, `16:9 landscape correction should match 1:1 (got ${maxErrLandscape})`);
  assert.ok(maxErrBroken > 0.2, 'Uncorrected 9:16 portrait landmarks have severe distortion');
  assert.equal(correctLandmarksForAspectRatio(rightHand, 1), rightHand);

  // 3. Canvas-to-video object-cover alignment error: 0px when matched vs >50px when mismatched (640x480 over 9:16 phone)
  const mismatched = computeCoverOverlayAlignmentError({
    videoWidth: 720,
    videoHeight: 1280,
    canvasWidth: 640,
    canvasHeight: 480,
    containerWidth: 390,
    containerHeight: 520,
    point: { x: 0.75, y: 0.55 },
  });
  const matched = computeCoverOverlayAlignmentError({
    videoWidth: 720,
    videoHeight: 1280,
    canvasWidth: 720,
    canvasHeight: 1280,
    containerWidth: 390,
    containerHeight: 520,
    point: { x: 0.75, y: 0.55 },
  });
  assert.ok(mismatched.distPx > 50, `Expected >50px drift on mismatched 640x480 canvas, got ${mismatched.distPx}`);
  assert.ok(matched.distPx < 1e-6, `Expected 0px drift when canvas matches video, got ${matched.distPx}`);

  // 4. Scale-invariant velocity helper returns 0 on identical frames and > 1.0 on fast motion
  assert.equal(computeHandVelocity([rightHand], [rightHand], 33, 1), 0);
  const shiftedRight = rightHand.map((p) => ({ ...p, x: p.x + 0.05 }));
  assert.ok(computeHandVelocity([rightHand], [shiftedRight], 33, 1) > 1.0);
});

test('Light thumb smoothing only smooths joints 1-4; low-visibility thumb gating is off by default and treats low-vis/off-frame thumb as neutral', () => {
  assert.equal(DEFAULT_APP_SETTINGS.enableThumbSmoothing, true);
  assert.equal(DEFAULT_APP_SETTINGS.enableLowVisibilityThumbGating, false);
  assert.equal(DEFAULT_APP_SETTINGS.enableDebugTrace, false);
  assert.equal(DEFAULT_APP_SETTINGS.showThumbDebugOverlay, false);

  // 1. ThumbLandmarkSmoother only touches indices 1..4, leaving wrist (0) and fingers (5..20) exact
  const smoother = new ThumbLandmarkSmoother(0.5);
  const frame0 = generateSimulatedHandPose('Y', 0, 'ASL')[0];
  const frame1 = frame0.map((p, idx) =>
    idx === 4 || idx === 8 ? { ...p, x: p.x + 0.1 } : { ...p },
  );
  smoother.smoothHands([frame0], true);
  const out1 = smoother.smoothHands([frame1], true)[0];
  assert.ok(Math.abs(out1[4].x - (frame0[4].x + 0.05)) < 1e-6, 'Thumb tip should be EMA smoothed');
  assert.equal(out1[8].x, frame1[8].x, 'Index fingertip must remain completely untouched');
  assert.equal(out1[0].x, frame1[0].x, 'Wrist must remain completely untouched');

  // 2. Low-visibility thumb gating treats low-visibility or off-frame extended thumb as neutral (not extended)
  const extendedY = generateSimulatedHandPose('Y', 0, 'ASL')[0];
  assert.equal(extractFingerGeometry(extendedY).thumbExtended, true);

  const lowVisY = extendedY.map((p, idx) => (idx === 4 ? { ...p, visibility: 0.2 } : { ...p }));
  const gatedLowVis = applyLowVisibilityThumbGating(lowVisY, 0.5, true);
  assert.equal(gatedLowVis.gated, true);
  assert.equal(gatedLowVis.reason, 'low-visibility');
  assert.equal(extractFingerGeometry(gatedLowVis.landmarks).thumbExtended, false);

  const offFrameY = extendedY.map((p, idx) => (idx === 4 ? { ...p, x: 1.08 } : { ...p }));
  const gatedOffFrame = applyLowVisibilityThumbGating(offFrameY, 0.5, true);
  assert.equal(gatedOffFrame.gated, true);
  assert.equal(gatedOffFrame.reason, 'off-frame');
  assert.equal(extractFingerGeometry(gatedOffFrame.landmarks).thumbExtended, false);

  // When disabled (default), landmarks pass through untouched
  const disabledGate = applyLowVisibilityThumbGating(lowVisY, 0.5, false);
  assert.equal(disabledGate.gated, false);
  assert.equal(disabledGate.landmarks[4].x, lowVisY[4].x);
});

test('Stage 2.1: modelInputAspect.json records known training aspect ratios keyed by modelId, version, and hash', () => {
  assert.equal(MODEL_INPUT_ASPECT_CONFIG.models.length, 5);

  const islDynV2ByHash = lookupModelInputAspect({
    hash: 'd11ccdbbe888e8ecfb6762fe49d6863be22d0ffeb3f263dc51b8ec47aea8e96a',
  });
  assert.equal(islDynV2ByHash?.modelId, 'isl-dynamic-v2');
  assert.ok(
    typeof islDynV2ByHash?.trainingFrameAspectRatio === 'number' &&
      Math.abs(islDynV2ByHash.trainingFrameAspectRatio - 16 / 9) < 1e-4,
  );
  const knownIslDynV2 = getKnownTrainingAspectRatio({ modelId: 'isl-dynamic-v2', version: '2.0.0' });
  assert.ok(knownIslDynV2 !== null && Math.abs(knownIslDynV2 - 16 / 9) < 1e-4);

  const islDynByHash = lookupModelInputAspect({
    hash: 'cd2305745846abcc0ddf605bf190154f40687173bd840381f55c4cf1e6b84bd8',
  });
  assert.equal(islDynByHash?.modelId, 'isl-dynamic-v1');
  assert.ok(
    typeof islDynByHash?.trainingFrameAspectRatio === 'number' &&
      Math.abs(islDynByHash.trainingFrameAspectRatio - 16 / 9) < 1e-4,
  );
  const knownIslDyn = getKnownTrainingAspectRatio({ modelId: 'isl-dynamic-v1', version: '1.0.0' });
  assert.ok(knownIslDyn !== null && Math.abs(knownIslDyn - 16 / 9) < 1e-4);

  const aslStatic = lookupModelInputAspect({
    hash: '487947dafa78ef7827e4f86b0e1f42b7d81b31695b502e8afbc91eac104ed258',
  });
  assert.equal(aslStatic?.modelId, 'asl-static-v4');
  assert.equal(aslStatic?.trainingFrameAspectRatio, 'mixed-or-unknown');
  assert.equal(getKnownTrainingAspectRatio({ modelId: 'asl-static-v4' }), null);

  const islStatic = lookupModelInputAspect({ modelId: 'isl-static-v1' });
  assert.equal(islStatic?.trainingFrameAspectRatio, 1);
  assert.equal(getKnownTrainingAspectRatio({ modelId: 'isl-static-v1' }), 1);
});

test('Stage 2/3 (logic check only, not accuracy): extractFingerGeometry and classifyStaticSign stay consistent across 1:1, 4:3, 16:9, and 9:16 frames', () => {
  const projectPose = (pose: Landmark3D[], width: number, height: number): Landmark3D[] => {
    const scale = Math.min(width, height);
    return pose.map((p) => ({
      x: 0.5 + ((p.x - 0.5) * scale) / width,
      y: 0.5 + ((p.y - 0.5) * scale) / height,
      z: (p.z * scale) / width,
    }));
  };

  // Regression: previously extractFingerGeometry ignored frameAspectRatio, breaking A, L, P, S, V, Y on 16:9 and H, U on 9:16
  const aspectRatios: Array<{ name: string; width: number; height: number }> = [
    { name: '1:1', width: 512, height: 512 },
    { name: '4:3', width: 640, height: 480 },
    { name: '16:9', width: 1280, height: 720 },
    { name: '9:16', width: 720, height: 1280 },
  ];

  const allStaticLetters = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'K', 'L', 'M', 'N', 'O', 'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X', 'Y'];
  const occludedFistLetters = new Set(['N', 'T']); // thumb tucked under fingers -> geometric fallback reads S consistently
  for (const letter of allStaticLetters) {
    const basePose = generateSimulatedHandPose(letter, 0, 'ASL')[0];
    const baseGeom = extractFingerGeometry(basePose, 1);
    const basePred = classifyStaticSign([basePose], 'ASL', {
      recognitionMode: 'letters',
      frameAspectRatio: 1,
    });
    if (!occludedFistLetters.has(letter)) {
      assert.equal(
        basePred?.label,
        letter,
        `Geometric fallback regressed on ${letter} at 1:1: got ${basePred?.label ?? 'null'}`,
      );
    }
    for (const ar of aspectRatios) {
      const projected = projectPose(basePose, ar.width, ar.height);
      const ratio = ar.width / ar.height;
      const geom = extractFingerGeometry(projected, ratio);
      assert.ok(
        Math.abs(geom.ext.index - baseGeom.ext.index) < 1e-4,
        `Index extension drifted for ${letter} at ${ar.name}: ${geom.ext.index} vs ${baseGeom.ext.index}`,
      );
      const pred = classifyStaticSign([projected], 'ASL', {
        recognitionMode: 'letters',
        frameAspectRatio: ratio,
      });
      assert.equal(
        pred?.label,
        basePred?.label,
        `Aspect-ratio drift on ${letter} at ${ar.name}: got ${pred?.label ?? 'null'} vs 1:1 ${basePred?.label ?? 'null'}`,
      );
    }
  }
});

test('Stage 3: SmoothedHandVelocityTracker dampens stationary MediaPipe jitter while preserving real transition velocity', () => {
  const tracker = new SmoothedHandVelocityTracker(0.45);
  const baseA = generateSimulatedHandPose('A', 0, 'ASL')[0];
  const baseB = generateSimulatedHandPose('B', 0, 'ASL')[0];

  // Deterministic pseudo-random stationary jitter (sigma ~0.004, ~2.6px on 640px frame)
  let seed = 42;
  const randn = () => {
    seed = (seed * 1664525 + 1013904223) >>> 0;
    const u1 = Math.max(1e-6, seed / 0xffffffff);
    seed = (seed * 1664525 + 1013904223) >>> 0;
    const u2 = seed / 0xffffffff;
    return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
  };

  const stationarySmoothed: number[] = [];
  const stationaryRaw: number[] = [];
  let prevRaw: Landmark3D[] | null = null;
  for (let i = 0; i < 40; i++) {
    const noisy = baseA.map((p) => ({
      x: p.x + randn() * 0.004,
      y: p.y + randn() * 0.004,
      z: p.z + randn() * 0.004,
    }));
    const vSmooth = tracker.update([noisy], 40);
    const vRaw = prevRaw ? computeHandVelocity([prevRaw], [noisy], 40) : 0;
    prevRaw = noisy;
    if (i >= 5) {
      stationarySmoothed.push(vSmooth);
      stationaryRaw.push(vRaw);
    }
  }

  const meanRaw = stationaryRaw.reduce((a, b) => a + b, 0) / stationaryRaw.length;
  const meanSmooth = stationarySmoothed.reduce((a, b) => a + b, 0) / stationarySmoothed.length;
  const maxSmooth = Math.max(...stationarySmoothed);
  assert.ok(
    meanSmooth < meanRaw * 0.55,
    `Expected EMA velocity tracker to cut stationary jitter nearly in half (raw=${meanRaw.toFixed(2)}, smooth=${meanSmooth.toFixed(2)})`,
  );
  assert.ok(
    maxSmooth < getReadingSpeedPreset('balanced').holdVelocityThreshold,
    `Expected stationary jitter max (${maxSmooth.toFixed(2)}) below Balanced holdVelocityThreshold (${getReadingSpeedPreset('balanced').holdVelocityThreshold})`,
  );

  // Real A -> B transition over 240ms (6 frames) must still produce high velocity (> 1.2 pw/s)
  let peakTransitionVelocity = 0;
  for (let step = 1; step <= 6; step++) {
    const alpha = step / 6;
    const interp = baseA.map((p, idx) => ({
      x: p.x + (baseB[idx].x - p.x) * alpha,
      y: p.y + (baseB[idx].y - p.y) * alpha,
      z: p.z + (baseB[idx].z - p.z) * alpha,
    }));
    const v = tracker.update([interp], 40);
    if (v > peakTransitionVelocity) peakTransitionVelocity = v;
  }
  assert.ok(
    peakTransitionVelocity > getReadingSpeedPreset('fast').holdVelocityThreshold,
    `Expected real A->B transition velocity (${peakTransitionVelocity.toFixed(2)}) to exceed Fast threshold (${getReadingSpeedPreset('fast').holdVelocityThreshold})`,
  );
});

test('Stage 3: evaluateHandFraming reports no-hand before/after delay, too-small, edge-clipped, and ok cleanly', () => {
  // No hand for < 3s shows concise target-box cue without delayed lighting secondary tip
  const earlyNoHand = evaluateHandFraming({ hands: [], noHandSeconds: 1.0 });
  assert.equal(earlyNoHand.state, 'no-hand');
  assert.equal(earlyNoHand.showTargetBox, true);
  assert.ok((earlyNoHand.message ?? '').toLowerCase().includes('target box'));
  assert.equal(earlyNoHand.secondaryTip, null);

  // No hand for >= 3s prompts framing + front light tip
  const lateNoHand = evaluateHandFraming({ hands: [], noHandSeconds: 3.2 });
  assert.equal(lateNoHand.state, 'no-hand');
  assert.equal(lateNoHand.showTargetBox, true);
  assert.ok((lateNoHand.message ?? '').toLowerCase().includes('front light'));
  assert.ok((lateNoHand.secondaryTip ?? '').toLowerCase().includes('light'));

  // Tiny hand (bbox ~0.07) prompts move closer
  const basePose = generateSimulatedHandPose('A', 0, 'ASL')[0];
  const tinyHand = basePose.map((p) => ({
    x: 0.5 + (p.x - 0.5) * 0.25,
    y: 0.5 + (p.y - 0.5) * 0.25,
    z: p.z * 0.25,
  }));
  const tinyCue = evaluateHandFraming({ hands: [tinyHand], noHandSeconds: 0 });
  assert.equal(tinyCue.state, 'too-small');
  assert.ok((tinyCue.message ?? '').toLowerCase().includes('closer'));

  // Edge-clipped hand (x < 0.035) prompts keep inside box
  const edgeHand = basePose.map((p) => ({
    x: p.x - 0.45,
    y: p.y,
    z: p.z,
  }));
  const edgeCue = evaluateHandFraming({ hands: [edgeHand], noHandSeconds: 0 });
  assert.equal(edgeCue.state, 'edge-clipped');
  assert.ok((edgeCue.message ?? '').toLowerCase().includes('inside'));

  // Well-framed centered hand reports ok with no clutter message
  const okCue = evaluateHandFraming({ hands: [basePose], noHandSeconds: 0 });
  assert.equal(okCue.state, 'ok');
  assert.equal(okCue.message, null);
});

test('Stage 5: Bundled asl-static-v5 files exist, SHA-256 hash verifies, TF.js loads 164-dim geom-v1, and badge leads with dev CV + Experimental', async () => {
  assert.equal(BUNDLED_STATIC_MODEL_BASE, '/models/asl-static-v5');
  assert.equal(getBundledModelBaseUrl('ASL'), '/models/asl-static-v5');

  const modelDir = path.resolve(process.cwd(), 'public/models/asl-static-v5');
  const modelJsonBytes = fs.readFileSync(path.join(modelDir, 'model.json'));
  const weightsBytes = fs.readFileSync(path.join(modelDir, 'weights.bin'));
  const metadata = JSON.parse(fs.readFileSync(path.join(modelDir, 'metadata.json'), 'utf8'));
  const evalManifest = JSON.parse(fs.readFileSync(path.join(modelDir, 'evaluation.json'), 'utf8'));

  const computedHash = crypto
    .createHash('sha256')
    .update(modelJsonBytes)
    .update(weightsBytes)
    .digest('hex');

  assert.equal(metadata.version, '5.0.0');
  assert.equal(metadata.featureSetVersion, 'geom-v1');
  assert.equal(metadata.inputDim, TWO_HAND_ENGINEERED_DIM);
  assert.equal(metadata.contentHash, computedHash);
  assert.equal(evalManifest.modelVersion, '5.0.0');
  assert.equal(evalManifest.modelContentHash, computedHash);
  assert.equal(evalManifest.heldOutBySigner, true);
  assert.equal(evalManifest.testSetPreviouslyInspected, true);
  assert.equal(evalManifest.crossValidation?.unseenSigners, 4);
  assert.ok(
    Array.isArray(evalManifest.crossDatasetEvaluations) &&
      evalManifest.crossDatasetEvaluations.some(
        (e: { testSetPreviouslyInspected?: boolean; heldOutBySigner?: boolean }) =>
          e.testSetPreviouslyInspected === false && e.heldOutBySigner === true,
      ),
    'evaluation.json must include an untouched multi-signer cross-dataset evaluation',
  );

  // Verify through runtime provenance validator and badge formatter
  const verified = verifyModelEvaluation({
    metadata,
    loadedModelHash: computedHash,
    manifest: evalManifest,
  });
  assert.equal(verified.verified, true);
  assert.equal(verified.isExperimentalReal, true);

  const badge = formatModelStatusBadge({ evaluation: verified, metadata });
  assert.equal(badge.version, '5.0.0');
  assert.equal(badge.contentHash, computedHash);
  assert.equal(badge.signerCount, 4);
  assert.ok(badge.badgeText.includes('v5.0.0'), `Expected v5.0.0 in badge: ${badge.badgeText}`);
  assert.ok(badge.badgeText.includes('Experimental'), `Expected Experimental in badge: ${badge.badgeText}`);
  assert.ok(
    badge.badgeText.includes(`${Math.round(evalManifest.crossValidation.meanAccuracy * 100)}%`),
    `Expected CV mean in badge: ${badge.badgeText}`,
  );
  assert.ok(badge.badgeText.includes('4 unseen signers'), `Expected signer count in badge: ${badge.badgeText}`);

  // Tampered hash must fail verification cleanly
  const tampered = verifyModelEvaluation({
    metadata,
    loadedModelHash: '0'.repeat(64),
    manifest: evalManifest,
  });
  assert.equal(tampered.verified, false);

  // Load real asl-static-v5 into TF.js and verify forward pass
  const parsedModelJson = JSON.parse(modelJsonBytes.toString('utf8'));
  const loaded = await tf.loadLayersModel(
    tf.io.fromMemory({
      modelTopology: parsedModelJson.modelTopology,
      weightSpecs: parsedModelJson.weightsManifest[0].weights,
      weightData: weightsBytes.buffer.slice(
        weightsBytes.byteOffset,
        weightsBytes.byteOffset + weightsBytes.byteLength,
      ),
    }),
  );
  try {
    assert.deepEqual(loaded.inputs[0].shape, [null, TWO_HAND_ENGINEERED_DIM]);
    assert.deepEqual(loaded.outputs[0].shape, [null, 24]);
    const pose = generateSimulatedHandPose('A', 0, 'ASL');
    const v164 = appendEngineeredHandFeatures(normalizeTwoHandFrame(pose, 16 / 9, 1));
    const inp = tf.tensor2d([v164], [1, TWO_HAND_ENGINEERED_DIM]);
    const out = loaded.predict(inp) as tf.Tensor;
    const probs = (await out.array()) as number[][];
    inp.dispose();
    out.dispose();
    const sum = probs[0].reduce((a, b) => a + b, 0);
    assert.ok(Math.abs(sum - 1) < 1e-4, `Softmax probabilities must sum to 1, got ${sum}`);
  } finally {
    loaded.dispose();
  }
});

test('Stage 5: Aspect-ratio invariance across 1:1, 4:3, 16:9, 9:16 (< 1e-5) and geom-v1 mirroring consistency', () => {
  const isoHand = generateSimulatedHandPose('R', 0, 'ASL')[0];
  const ref164 = appendEngineeredHandFeatures(normalizeTwoHandFrame([isoHand], 1, 1));

  for (const aspect of [1, 4 / 3, 16 / 9, 9 / 16]) {
    const projected = isoHand.map((p) => ({ x: p.x, y: p.y * aspect, z: p.z }));
    const feat164 = appendEngineeredHandFeatures(normalizeTwoHandFrame([projected], aspect, 1));
    let maxDiff = 0;
    for (let i = 0; i < ref164.length; i++) {
      maxDiff = Math.max(maxDiff, Math.abs(feat164[i] - ref164[i]));
    }
    assert.ok(
      maxDiff < 1e-5,
      `Expected aspect invariance < 1e-5 for aspect=${aspect.toFixed(4)}, got ${maxDiff}`,
    );
  }

  // Mirroring consistency: mirrorEngineeredFeatureVector(append(v126)) === append(mirrorTwoHand(v126))
  const v126 = normalizeTwoHandFrame([isoHand], 1, 1);
  const directMirrored = appendEngineeredHandFeatures(
    mirrorTwoHandFeatureVector(v126, { language: 'ASL', label: 'R' }),
  );
  const geomMirrored = mirrorEngineeredFeatureVector(appendEngineeredHandFeatures(v126), {
    language: 'ASL',
    label: 'R',
  });
  let maxMirrorDiff = 0;
  for (let i = 0; i < directMirrored.length; i++) {
    maxMirrorDiff = Math.max(maxMirrorDiff, Math.abs(directMirrored[i] - geomMirrored[i]));
  }
  assert.ok(maxMirrorDiff < 1e-5, `Expected mirror consistency < 1e-5, got ${maxMirrorDiff}`);
});
