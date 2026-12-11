import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import crypto from 'node:crypto';
import * as tf from '@tensorflow/tfjs';
import {
  SmoothedHandVelocityTracker,
  ThumbLandmarkSmoother,
  adaptLandmarksToTargetAspectRatio,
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
import {
  MODEL_INPUT_ASPECT_CONFIG,
  getKnownTrainingAspectRatio,
  lookupModelInputAspect,
} from './modelInputAspect';
import {
  AB_COMPARISON_DISCLAIMER,
  AB_COMPARISON_RUN_CONFIGS,
  createAbRunSettingsSnapshot,
  evaluateAbLiveComparisonGate,
  exportAbComparisonRunToCsv,
  exportAbComparisonRunToJson,
  recordAbLetterOutcome,
  summarizeAbComparisonRun,
} from './abComparison';
import {
  DEFAULT_CONFUSABLE_GROUPS_CONFIG,
  EXPERIMENTAL_DYNAMIC_TAG,
  applyYOverAMarginRule,
  evaluateCandidateChips,
  findSharedConfusableGroup,
  formatWeakLettersDisclosure,
  getConfusableGroupsConfig,
  getRecommendedCalibrationLetters,
  getRequiredStabilityFrames,
  getWeakLettersConfig,
  isAYCalibrationSuggested,
  isExperimentalDynamicLetter,
  isInConfusableGroup,
  requiresConfirmationTapForSign,
  shouldAllowAutoSpeakForSign,
} from './confusableGroups';
import {
  DebugTraceRecorder,
  describeGatedPipelineStatus,
  replayLandmarkSequence,
} from './diagnostics';
import { evaluateHandFraming } from './framingGuidance';
import {
  BUNDLED_ISL_DYNAMIC_MODEL_BASE,
  BUNDLED_ISL_STATIC_MODEL_BASE,
  BUNDLED_STATIC_MODEL_BASE,
  USER_DATASET_STORAGE_KEY,
  USER_DYNAMIC_META_KEY,
  USER_DYNAMIC_MODEL_DB_URL,
  USER_STATIC_META_KEY,
  USER_STATIC_MODEL_DB_URL,
  CustomSignModelEngine,
  getBundledDynamicModelBaseUrl,
  getBundledModelBaseUrl,
  getUserStoragePaths,
} from './tfjsTrainer';
import {
  ISL_UNAVAILABLE_MESSAGE,
  formatClassifierSourceLabel,
  resolveActiveClassifierState,
} from './classifierSource';
import {
  ISL_HEURISTIC_PREVIEW_LABELS,
  ISL_SINGLE_HAND_LABELS,
  generateSimulatedIslHandPose,
} from './islClassifier';
import {
  FIXTURE_MISMATCHED_MODEL_HASH,
  FIXTURE_REAL_METADATA,
  FIXTURE_SYNTHETIC_METADATA,
  FIXTURE_TEACH_SINGLE_SIGNER_MANIFEST,
  FIXTURE_UNHELD_EVALUATION_MANIFEST,
  FIXTURE_VERIFIED_EVALUATION_MANIFEST,
  FIXTURE_VERIFIED_MODEL_HASH,
} from '../../tests/fixtures/evaluationFixtures';
import {
  SlidingWindowBuffer,
  TemporalSmoother,
  TranscriptBuilder,
} from './smoother';
import {
  DEFAULT_READING_SPEED_PRESET,
  READING_SPEED_CONFIG,
  applyReadingSpeedPreset,
  detectReadingSpeedPreset,
  getReadingSpeedPreset,
} from './readingSpeed';
import {
  classifyDynamicWindow,
  classifyStaticSign,
  detectAcceptSuggestionGesture,
  generateSimulatedHandPose,
} from './aslClassifier';
import { AdaptivePerformanceMonitor } from './performanceMonitor';
import {
  getSpellCorrectionConfig,
  getWordSuggestions,
  getWordSuggestionsWithCandidates,
  isConfiguredConfusionPair,
  loadWordList,
  rankCandidateChipsByVocabulary,
  weightedEditDistance,
} from './autocomplete';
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
import {
  detectWalkthroughRetryGesture,
  evaluateWalkthroughFrame,
  generateCloseDemoPose,
  generateRetryGesturePose,
  getAllWalkthroughs,
  getWalkthroughForSign,
  projectTargetGhostOntoUserHand,
  triggerGentleHaptic,
  WristSample,
} from './walkthrough';
import {
  BundledModelMetadata,
  DEFAULT_APP_SETTINGS,
  DEFAULT_WINDOW_SIZE,
  Landmark3D,
  SINGLE_HAND_DIM,
  TWO_HAND_DIM,
  TWO_HAND_ENGINEERED_DIM,
} from './types';
import {
  ASL_WEAK_LETTER_TARGETS,
  SELF_TEST_DISCLAIMER,
  SELF_TEST_WEAK_LETTERS_DISCLAIMER,
  createSelfTestDeck,
  exportSelfTestRunToCsv,
  exportSelfTestRunToJson,
  summarizeSelfTestRun,
  summarizeWeakLettersForSelfTest,
  type SelfTestAttemptRecord,
  type SelfTestRun,
} from './selfTest';
import { DATASET_CREDITS } from '../data/credits';
import {
  getCameraViewportClassName,
  getNavigationA11yConfig,
  getNavItemAriaCurrent,
  RETRY_NOTICE_DURATION_MS,
} from '../utils/uiHelpers';
import {
  assessHandCaptureQuality,
  evaluateTeachCaptureGate,
} from './teachQuality';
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
import {
  WALKTHROUGH_BASE_TICK_MS,
  WALKTHROUGH_TOTAL_FRAMES,
  advancePlaybackClock,
  createInitialPlaybackState,
  formatPlaybackSpeedLabel,
  getKeyFrameForStep,
  getTickIntervalMs,
  setPlaybackFrame,
  setPlaybackSpeed,
  stepPlaybackFrame,
  togglePlayPause,
  toggleSlowMotion,
  toggleStepByStepMode,
} from './walkthroughPlayback';

function makeSampleHand(offsetX = 0, offsetY = 0, scale = 1): Landmark3D[] {
  const base = generateSimulatedHandPose('B', 0)[0];
  return base.map((p) => ({
    x: p.x * scale + offsetX,
    y: p.y * scale + offsetY,
    z: p.z * scale,
  }));
}

// --- Existing Core Normalization, Smoothing & Classifier Tests ---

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

test('TemporalSmoother requires stabilityFrames above confidenceThreshold and filters flicker', () => {
  const smoother = new TemporalSmoother({
    confidenceThreshold: 0.7,
    stabilityFrames: 5,
    cooldownFrames: 8,
  });

  for (let i = 0; i < 10; i++) {
    const out = smoother.push({
      label: 'A',
      confidence: 0.5,
      source: 'builtin-static',
      isWord: false,
      isDynamic: false,
    });
    assert.equal(out.committed, null);
  }

  for (let i = 0; i < 4; i++) {
    const out = smoother.push({
      label: 'B',
      confidence: 0.9,
      source: 'builtin-static',
      isWord: false,
      isDynamic: false,
    });
    assert.equal(out.committed, null);
    assert.equal(out.candidateLabel, 'B');
  }

  const committedOut = smoother.push({
    label: 'B',
    confidence: 0.9,
    source: 'builtin-static',
    isWord: false,
    isDynamic: false,
  });
  assert.equal(committedOut.committed?.label, 'B');

  for (let i = 0; i < 6; i++) {
    const out = smoother.push({
      label: 'B',
      confidence: 0.92,
      source: 'builtin-static',
      isWord: false,
      isDynamic: false,
    });
    assert.equal(out.committed, null);
  }

  for (let i = 0; i < 6; i++) {
    smoother.push(null);
  }
  let repeatCommitted: string | null = null;
  for (let i = 0; i < 5; i++) {
    const out = smoother.push({
      label: 'B',
      confidence: 0.92,
      source: 'builtin-static',
      isWord: false,
      isDynamic: false,
    });
    if (out.committed) repeatCommitted = out.committed.label;
  }
  assert.equal(repeatCommitted, 'B');
});

test('TranscriptBuilder combines letters into words and triggers spoken segments on words/space', () => {
  const builder = new TranscriptBuilder();

  assert.equal(builder.addSign('H', false).spokenSegment, null);
  assert.equal(builder.addSign('I', false).spokenSegment, null);
  assert.equal(builder.getText(), 'HI');
  assert.equal(builder.getCurrentWord(), 'HI');

  const spaceRes = builder.addSpace();
  assert.equal(spaceRes.text, 'HI ');
  assert.equal(spaceRes.spokenSegment, 'HI');
  assert.equal(builder.getCurrentWord(), '');

  const wordRes = builder.addSign('Thank you', true);
  assert.equal(wordRes.text, 'HI Thank you ');
  assert.equal(wordRes.spokenSegment, 'Thank you');

  builder.backspace();
  assert.equal(builder.getText(), 'HI Thank you');

  builder.clear();
  assert.equal(builder.getText(), '');
  assert.equal(builder.getCurrentWord(), '');
});

test('SlidingWindowBuffer maintains 30-frame window and distinguishes static vs dynamic motion energy', () => {
  const staticBuf = new SlidingWindowBuffer(DEFAULT_WINDOW_SIZE);
  const dynamicBuf = new SlidingWindowBuffer(DEFAULT_WINDOW_SIZE);

  for (let f = 0; f < 35; f++) {
    const sHands = generateSimulatedHandPose('L', f);
    staticBuf.push({
      features: normalizeTwoHandFrame(sHands),
      wristPos: sHands[0][0],
      handCount: sHands.length,
      timestamp: f * 33,
    });

    const dHands = generateSimulatedHandPose('Hello', f);
    dynamicBuf.push({
      features: normalizeTwoHandFrame(dHands),
      wristPos: dHands[0][0],
      handCount: dHands.length,
      timestamp: f * 33,
    });
  }

  assert.equal(staticBuf.size(), DEFAULT_WINDOW_SIZE);
  assert.equal(staticBuf.toFeatureMatrix().length, DEFAULT_WINDOW_SIZE);
  assert.equal(staticBuf.toFeatureMatrix()[0].length, TWO_HAND_DIM);
  assert.ok(dynamicBuf.computeMotionEnergy() > staticBuf.computeMotionEnergy() + 0.01);
});

test('Phase 1 static classifier recognizes key ASL fingerspelling poses accurately', () => {
  const staticChecks = ['A', 'B', 'C', 'D', 'F', 'I', 'L', 'O', 'U', 'V', 'W', 'Y'];
  for (const letter of staticChecks) {
    const hands = generateSimulatedHandPose(letter, 0);
    const pred = classifyStaticSign(hands, 'ASL');
    assert.ok(pred, `Expected prediction for ${letter}`);
    assert.equal(pred.label, letter, `Expected ${letter} but got ${pred.label}`);
    assert.ok(pred.confidence >= 0.75, `Low confidence for ${letter}: ${pred.confidence}`);
  }
});

test('Phase 2 dynamic classifier recognizes movement-based words over 30-frame sliding windows', () => {
  const dynamicChecks = ['Hello', 'Thank you', 'Yes', 'No', 'Please', 'Help'];
  for (const sign of dynamicChecks) {
    const buf = new SlidingWindowBuffer(DEFAULT_WINDOW_SIZE);
    let latest: Landmark3D[][] = [];
    for (let f = 0; f < 28; f++) {
      latest = generateSimulatedHandPose(sign, f);
      buf.push({
        features: normalizeTwoHandFrame(latest),
        wristPos: latest[0][0],
        handCount: latest.length,
        timestamp: f * 33,
      });
    }
    const pred = classifyDynamicWindow(buf.getFrames(), latest);
    assert.ok(pred, `Expected dynamic prediction for ${sign}`);
    assert.equal(pred.label, sign, `Expected ${sign} but got ${pred.label}`);
    assert.equal(pred.isDynamic, true);
  }
});

// --- Stage 1: Reliability & Offline Readiness Tests ---

test('MediaPipe paths are self-hosted with zero external CDN dependencies', () => {
  assert.ok(SELF_HOSTED_WASM_ROOT.startsWith('/'));
  assert.ok(SELF_HOSTED_MODEL_URL.startsWith('/'));
  assert.equal(SELF_HOSTED_WASM_ROOT.includes('http'), false);
  assert.equal(SELF_HOSTED_MODEL_URL.includes('http'), false);
  assert.equal(fs.existsSync(path.resolve(process.cwd(), 'public/mediapipe/hand_landmarker.task')), true);
  assert.equal(fs.existsSync(path.resolve(process.cwd(), 'public/mediapipe/vision_wasm_internal.wasm')), true);
});

test('AdaptivePerformanceMonitor steps down when FPS stays below 15 and skips every 2nd frame', () => {
  const monitor = new AdaptivePerformanceMonitor({
    lowFpsThreshold: 15,
    sustainMs: 3000,
    warmupMs: 1000,
  });

  // Simulate steady 25 FPS (40ms intervals) for 4 seconds -> must stay 'full'
  let t = 0;
  for (let i = 0; i < 100; i++) {
    t += 40;
    const { action } = monitor.recordFrame(t);
    assert.equal(action.mode, 'full');
  }

  // Drop to ~10 FPS (100ms intervals) for 4 seconds -> must step down to 'frame-skip'
  let steppedToSkip = false;
  for (let i = 0; i < 45; i++) {
    t += 100;
    const { action } = monitor.recordFrame(t);
    if (action.mode === 'frame-skip') steppedToSkip = true;
  }
  assert.equal(steppedToSkip, true);
  assert.equal(monitor.getFrameStride(), 2);

  // Frame stride 2 alternates false, true, false, true
  const pattern = [
    monitor.shouldRunInference(),
    monitor.shouldRunInference(),
    monitor.shouldRunInference(),
    monitor.shouldRunInference(),
  ];
  assert.deepEqual(pattern, [false, true, false, true]);

  // Sustained low FPS escalates to 'low-res-and-skip' (320x240)
  for (let i = 0; i < 40; i++) {
    t += 100;
    monitor.recordFrame(t);
  }
  assert.equal(monitor.getMode(), 'low-res-and-skip');
  assert.deepEqual(monitor.getTargetResolution(), { width: 320, height: 240 });
});

// --- Stage 2: Bundled TF.js Static Model & J/Z Dynamic-Only Tests ---

test('Bundled real static ASL v4 model ships with valid SHA-256 contentHash, geom-v1 164-dim metadata, and honest Experimental + previously-inspected flags', () => {
  const modelDir = path.resolve(process.cwd(), 'public/models/asl-static-v4');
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

  assert.equal(meta.version, '4.0.0');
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
});

test('J and Z are excluded from static classification and recognized by the 30-frame dynamic window', () => {
  for (const dynLetter of ['J', 'Z']) {
    // Single static frame must never output J or Z
    const single = generateSimulatedHandPose(dynLetter, 0);
    const staticPred = classifyStaticSign(single, 'ASL');
    assert.notEqual(staticPred?.label, dynLetter);

    // 30-frame motion sequence must recognize J and Z dynamically
    const buf = new SlidingWindowBuffer(DEFAULT_WINDOW_SIZE);
    let latest: Landmark3D[][] = [];
    for (let f = 0; f < 28; f++) {
      latest = generateSimulatedHandPose(dynLetter, f);
      buf.push({
        features: normalizeTwoHandFrame(latest),
        wristPos: latest[0][0],
        handCount: latest.length,
        timestamp: f * 33,
      });
    }
    const dynPred = classifyDynamicWindow(buf.getFrames(), latest);
    assert.ok(dynPred, `Expected dynamic prediction for ${dynLetter}`);
    assert.equal(dynPred.label, dynLetter);
    assert.equal(dynPred.isDynamic, true);
  }
});

// --- Stage 3: Offline Word Autocomplete, Spell Correction & Gesture Accept Tests ---

test('Offline word list lazy-loads cleanly and supports prefix autocomplete + edit-distance spell correction', async () => {
  const words = await loadWordList('en-US');
  assert.ok(words.length >= 200);

  // Prefix suggestions as letters arrive
  const prefixSugs = getWordSuggestions('TH', words, 4);
  assert.ok(prefixSugs.length >= 2);
  assert.ok(prefixSugs.every((s) => s.kind === 'prefix' && s.word.startsWith('TH')));

  // Edit-distance correction for likely misclassification ("HELLP" -> "HELLO")
  const hellpSugs = getWordSuggestions('HELLP', words, 4);
  assert.ok(hellpSugs.length >= 1);
  assert.equal(hellpSugs[0].word, 'HELLO');
  assert.equal(hellpSugs[0].kind, 'correction');

  // ASL fist-letter confusion weighting (A/S confusion: "THSNK" -> "THANK")
  assert.ok(weightedEditDistance('THSNK', 'THANK') < weightedEditDistance('THXNK', 'THANK'));
  const thsnkSugs = getWordSuggestions('THSNK', words, 4);
  assert.ok(thsnkSugs.some((s) => s.word === 'THANK'));
});

test('TranscriptBuilder.replaceCurrentWord commits accepted suggestion cleanly and triggers speech', () => {
  const builder = new TranscriptBuilder();
  builder.addSign('H', false);
  builder.addSign('E', false);
  builder.addSign('L', false);
  builder.addSign('L', false);
  builder.addSign('P', false);
  assert.equal(builder.getText(), 'HELLP');

  const res = builder.replaceCurrentWord('HELLO');
  assert.equal(res.text, 'HELLO ');
  assert.equal(res.spokenSegment, 'HELLO');
  assert.equal(builder.getCurrentWord(), '');
});

test('detectAcceptSuggestionGesture recognizes configurable thumbs-up and open-palm gestures', () => {
  const thumbsUp = generateSimulatedHandPose('A', 0);
  const openPalm = generateSimulatedHandPose('Hello', 0);
  const letterL = generateSimulatedHandPose('L', 0);

  assert.equal(detectAcceptSuggestionGesture(thumbsUp, 'thumbs-up'), true);
  assert.equal(detectAcceptSuggestionGesture(letterL, 'thumbs-up'), false);
  assert.equal(detectAcceptSuggestionGesture(openPalm, 'open-palm'), true);
  assert.equal(detectAcceptSuggestionGesture(thumbsUp, 'open-palm'), false);
  assert.equal(detectAcceptSuggestionGesture(thumbsUp, 'off'), false);
});

// --- Guide Interactive Landmark Walkthrough Tests ---

test('Walkthrough catalog covers all 32 signs for ASL and ISL with valid 0..20 landmark indices', () => {
  for (const lang of ['ASL', 'ISL'] as const) {
    const items = getAllWalkthroughs(lang);
    assert.equal(items.length, 32);
    for (const item of items) {
      assert.ok(item.steps.length >= 2, `${lang} ${item.label} should have >= 2 steps`);
      for (const step of item.steps) {
        assert.ok(step.highlightLandmarks.length >= 2);
        for (const idx of step.highlightLandmarks) {
          assert.ok(idx >= 0 && idx <= 20, `Invalid landmark index ${idx} in ${lang} ${item.label}`);
        }
      }
    }
  }

  // Verify ISL two-hand overrides differ authentically from 1-hand ASL
  const aslHello = getWalkthroughForSign('Hello', 'ASL');
  const islHello = getWalkthroughForSign('Hello', 'ISL');
  assert.equal(aslHello.handsRequired, 1);
  assert.equal(islHello.handsRequired, 2);
  assert.equal(getWalkthroughForSign('A', 'ISL').handsRequired, 2);
});

test('evaluateWalkthroughFrame marks highlighted landmarks adjust on mismatch and aligned on match', () => {
  const walkF = getWalkthroughForSign('F', 'ASL');
  const openHand = generateSimulatedHandPose('Hello', 0);
  const targetF = generateSimulatedHandPose('F', 0);

  // Step 0 of F requires thumb (#4) & index (#8) pinched together
  const mismatch = evaluateWalkthroughFrame(openHand, walkF, 0, 0);
  assert.equal(mismatch.stepMatched, false);
  assert.equal(mismatch.landmarkStatuses[4], 'adjust');
  assert.equal(mismatch.landmarkStatuses[8], 'adjust');
  assert.ok(mismatch.coachTip.length > 0);

  const matched0 = evaluateWalkthroughFrame(targetF, walkF, 0, 0);
  assert.equal(matched0.stepMatched, true);
  assert.equal(matched0.landmarkStatuses[4], 'aligned');
  assert.equal(matched0.landmarkStatuses[8], 'aligned');

  // Step 1 of F requires pinch + middle/ring/pinky extended
  const matched1 = evaluateWalkthroughFrame(targetF, walkF, 1, 0);
  assert.equal(matched1.stepMatched, true);
  assert.equal(matched1.landmarkStatuses[12], 'aligned');
  assert.equal(matched1.landmarkStatuses[16], 'aligned');
  assert.equal(matched1.landmarkStatuses[20], 'aligned');
});

test('projectTargetGhostOntoUserHand anchors target skeleton wrist onto user live wrist and scale', () => {
  const userHand = makeSampleHand(0.2, 0.15, 0.75);
  const ghost = projectTargetGhostOntoUserHand('L', 'ASL', [userHand], 0);
  assert.equal(ghost.length, 1);
  assert.equal(ghost[0].length, 21);

  // Ghost wrist (#0) must align exactly to user's live wrist (#0)
  assert.ok(Math.abs(ghost[0][0].x - userHand[0].x) < 1e-6);
  assert.ok(Math.abs(ghost[0][0].y - userHand[0].y) < 1e-6);

  // Ghost palm scale should closely match user's live hand scale
  const userScale = computeHandScale(userHand);
  const ghostScale = computeHandScale(ghost[0]);
  assert.ok(Math.abs(ghostScale - userScale) < 0.02);
});

test('evaluateWalkthroughFrame detects close-but-incorrect postures with coral nudge status', () => {
  const walkF = getWalkthroughForSign('F', 'ASL');
  const openHand = generateSimulatedHandPose('Hello', 0);
  const closeF = generateCloseDemoPose('F', 'ASL', 0);
  const targetF = generateSimulatedHandPose('F', 0);

  const farEval = evaluateWalkthroughFrame(openHand, walkF, 0, 0);
  assert.equal(farEval.postureState, 'adjust');

  const closeEval = evaluateWalkthroughFrame(closeF, walkF, 0, 0);
  assert.equal(closeEval.stepMatched, false);
  assert.equal(closeEval.postureState, 'close');
  assert.ok(closeEval.closenessScore >= 0.55 && closeEval.closenessScore < 1);
  assert.ok(closeEval.closeLandmarks.includes(4) || closeEval.closeLandmarks.includes(8));
  assert.equal(closeEval.landmarkStatuses[4], 'close');
  assert.equal(closeEval.landmarkStatuses[8], 'close');

  const alignedEval = evaluateWalkthroughFrame(targetF, walkF, 0, 0);
  assert.equal(alignedEval.postureState, 'aligned');
  assert.equal(alignedEval.stepMatched, true);
});

test('detectWalkthroughRetryGesture triggers on brisk wrist shake and ignores static holds or gentle Hello waves', () => {
  // 1. Brisk wrist shake from generateRetryGesturePose must trigger retry
  const shakeSamples: WristSample[] = [];
  let triggered = false;
  for (let f = 0; f < 18; f++) {
    const pose = generateRetryGesturePose(f);
    const t = f * 45;
    shakeSamples.push({ x: pose[0][0].x, y: pose[0][0].y, t });
    const state = detectWalkthroughRetryGesture(shakeSamples, { activeLabel: 'F', nowMs: t });
    if (state.triggered) triggered = true;
  }
  assert.equal(triggered, true);

  // 2. Steady static hand must never trigger retry
  const staticSamples: WristSample[] = Array.from({ length: 16 }, (_, i) => ({
    x: 0.5 + (i % 2) * 0.002,
    y: 0.5,
    t: i * 45,
  }));
  assert.equal(
    detectWalkthroughRetryGesture(staticSamples, { activeLabel: 'F', nowMs: 15 * 45 }).triggered,
    false,
  );

  // 3. Gentle normal Hello wave must not falsely trigger retry (stricter gating for Hello)
  const gentleWave: WristSample[] = Array.from({ length: 16 }, (_, i) => ({
    x: 0.5 + Math.sin(i * 0.45) * 0.06,
    y: 0.5,
    t: i * 60,
  }));
  assert.equal(
    detectWalkthroughRetryGesture(gentleWave, { activeLabel: 'Hello', nowMs: 15 * 60 }).triggered,
    false,
  );
});

test('triggerGentleHaptic enforces cooldown throttling and respects disabled state safely', () => {
  const lastRef = { current: -5000 };

  // First 'close' pulse fires immediately
  assert.equal(triggerGentleHaptic('close', lastRef, true, 1000), true);
  // Within 1800ms cooldown -> suppressed
  assert.equal(triggerGentleHaptic('close', lastRef, true, 2200), false);
  // After 1800ms cooldown -> fires again
  assert.equal(triggerGentleHaptic('close', lastRef, true, 3000), true);
  // When disabled -> returns false without throwing
  assert.equal(triggerGentleHaptic('retry', lastRef, false, 6000), false);
});

// --- Stage 1 Quick Fixes: Mobile Camera Card, Retry Banner & Nav Accessibility Tests ---

test('getCameraViewportClassName uses aspect-auto + min-h-[320px] when idle and sm:aspect-[4/3]', () => {
  const idleClasses = getCameraViewportClassName(false);
  assert.ok(idleClasses.includes('aspect-auto'));
  assert.ok(idleClasses.includes('min-h-[320px]'));
  assert.ok(idleClasses.includes('sm:aspect-[4/3]'));
  assert.ok(idleClasses.includes('overflow-y-auto'));

  const liveClasses = getCameraViewportClassName(true);
  assert.ok(liveClasses.includes('aspect-[4/3]'));
  assert.ok(liveClasses.includes('overflow-hidden'));
});

test('Retry gesture notice stays visible for at least 6 seconds', () => {
  assert.ok(RETRY_NOTICE_DURATION_MS >= 6000);
});

test('Desktop and mobile navigation landmarks have distinct aria-labels, display:none classes, and aria-current="page"', () => {
  const desktop = getNavigationA11yConfig('desktop');
  const mobile = getNavigationA11yConfig('mobile');

  assert.notEqual(desktop.ariaLabel, mobile.ariaLabel);
  assert.ok(desktop.ariaLabel.length > 0 && mobile.ariaLabel.length > 0);
  // Desktop hidden on small screens via display:none; mobile hidden from md upward via display:none
  assert.ok(desktop.visibilityClass.includes('hidden') && desktop.visibilityClass.includes('md:flex'));
  assert.ok(mobile.visibilityClass.includes('md:hidden'));

  assert.equal(getNavItemAriaCurrent('guide', 'guide'), 'page');
  assert.equal(getNavItemAriaCurrent('guide', 'interpret'), undefined);
});

// --- Stage 2: Teach Mode Live Preview Quality Hints & Capture Gating Tests ---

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

// ---------------------------------------------------------------------------
// Stage 3: Model honesty, provenance enforcement, mirroring swap, & isolation
// ---------------------------------------------------------------------------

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

  // 6. Bundled public/models/asl-static-v4 real model integrity & provenance verification
  const bundledDir = path.resolve(process.cwd(), 'public/models/asl-static-v4');
  const bundledMetaRaw = JSON.parse(
    fs.readFileSync(path.join(bundledDir, 'metadata.json'), 'utf8'),
  ) as BundledModelMetadata & Record<string, unknown>;
  const bundledEvalRaw = JSON.parse(
    fs.readFileSync(path.join(bundledDir, 'evaluation.json'), 'utf8'),
  );
  assert.equal(bundledMetaRaw.version, '4.0.0');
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
      'asl-static-v4 evaluation.json must record fresh cross-dataset evaluation',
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

// --- Stage 4: Indian Sign Language (ISL) Two-Hand Coverage Tests ---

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

  // Verify bundled ISL static alphabet model (Mendeley, 25 letters excl. J, very-limited, heldOutBySigner=false)
  const islStaticDir = path.resolve(process.cwd(), 'public/models/isl-static-v1');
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

test('TF.js loads bundled asl-static-v4 (164-dim), isl-static-v1 (164-dim), isl-dynamic-v1 (30x126), and legacy 126-dim models cleanly', async () => {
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

  // 1. Bundled ASL v4.0.0 static model (164-dim -> 24 letters)
  const { model: v4Model, meta: v4Meta } = await loadLocalTfModel('public/models/asl-static-v4');
  assert.equal(v4Model.inputs[0].shape[1], 164);
  const poseR = generateSimulatedHandPose('R', 0, 'ASL');
  const vec126 = normalizeTwoHandFrame(poseR);
  const input164 = buildModelInputFeatures(vec126, v4Meta.featureSetVersion, 164);
  assert.equal(input164.length, 164);
  const probsV4 = tf.tidy(() => {
    const x = tf.tensor2d([input164]);
    const out = v4Model.predict(x) as tf.Tensor;
    return Array.from(out.dataSync());
  });
  assert.equal(probsV4.length, 24);
  assert.ok(Math.abs(probsV4.reduce((a, b) => a + b, 0) - 1) < 1e-4);
  v4Model.dispose();

  // 2. Bundled ISL static alphabet model (164-dim -> 25 letters)
  const { model: islStatic, meta: islStaticMeta } = await loadLocalTfModel(
    'public/models/isl-static-v1',
  );
  assert.equal(islStatic.inputs[0].shape[1], 164);
  const islStaticIn = buildModelInputFeatures(vec126, islStaticMeta.featureSetVersion, 164);
  const probsIslStatic = tf.tidy(() => {
    const x = tf.tensor2d([islStaticIn]);
    const out = islStatic.predict(x) as tf.Tensor;
    return Array.from(out.dataSync());
  });
  assert.equal(probsIslStatic.length, 25);
  assert.ok(Math.abs(probsIslStatic.reduce((a, b) => a + b, 0) - 1) < 1e-4);
  islStatic.dispose();

  // 3. Bundled ISL dynamic word model ([null, 30, 126] -> 50 words)
  const { model: islDyn } = await loadLocalTfModel('public/models/isl-dynamic-v1');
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

  // 4. Legacy 126-dim user-trained model still runs cleanly through buildModelInputFeatures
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

  // 5. Geometric static fallback still works independently when no TF.js model is active
  const fallbackPred = classifyStaticSign(generateSimulatedHandPose('L', 0, 'ASL'), 'ASL');
  assert.ok(fallbackPred && fallbackPred.label === 'L');
});

// --- Stage 3 & Stage 4: Confusable Groups, Extended Stability, Margin Chips, Vocab Preference & CV Badge ---

test('Confusable-group config defines fist, crescent, and crossed-finger groups and supports editable overrides', () => {
  for (const letter of ['A', 'E', 'M', 'N', 'O', 'S', 'T', 'C', 'R', 'U', 'V']) {
    assert.equal(isInConfusableGroup(letter), true, `Expected ${letter} to be in a confusable group`);
  }
  assert.equal(isInConfusableGroup('B'), false);
  assert.equal(isInConfusableGroup('L'), false);

  assert.equal(findSharedConfusableGroup('S', 'N')?.id, 'closed-fist');
  assert.equal(findSharedConfusableGroup('E', 'M')?.id, 'closed-fist');
  assert.equal(findSharedConfusableGroup('C', 'O')?.id, 'curved-aperture');
  assert.equal(findSharedConfusableGroup('R', 'U')?.id, 'two-finger-vertical');
  assert.equal(findSharedConfusableGroup('R', 'S'), null);

  // Editable custom config override works without modifying code
  const customCfg = {
    ...DEFAULT_CONFUSABLE_GROUPS_CONFIG,
    stabilityMultiplier: 2.0,
    topTwoMarginThreshold: 0.25,
    groups: [{ id: 'custom', name: 'Custom pair', letters: ['D', 'X'] }],
  };
  assert.equal(isInConfusableGroup('D', customCfg), true);
  assert.equal(isInConfusableGroup('E', customCfg), false);
  // ISL confusable groups use ONLY observed ISL validation confusions (not ASL's fist group)
  const islCfg = getConfusableGroupsConfig('ISL');
  assert.equal(findSharedConfusableGroup('C', 'E', islCfg)?.id, 'isl-val-c-e');
  assert.equal(findSharedConfusableGroup('K', 'P', islCfg)?.id, 'isl-val-k-p');
  assert.equal(findSharedConfusableGroup('G', 'Q', islCfg)?.id, 'isl-val-g-q');
  assert.equal(findSharedConfusableGroup('S', 'N', islCfg), null);
  assert.equal(isInConfusableGroup('A', islCfg), false);
});

test('TemporalSmoother applies 1.5x stability extension to confusable-group letters only', () => {
  const smoother = new TemporalSmoother({
    confidenceThreshold: 0.68,
    stabilityFrames: 6,
    cooldownFrames: 10,
  });

  // Non-confusable letter 'B' commits on frame 6
  for (let i = 0; i < 5; i++) {
    const out = smoother.push({
      label: 'B',
      confidence: 0.9,
      source: 'bundled-static',
      isWord: false,
      isDynamic: false,
    });
    assert.equal(out.committed, null);
    assert.equal(out.isConfusableGroup, false);
    assert.equal(out.requiredFrames, 6);
  }
  const bCommit = smoother.push({
    label: 'B',
    confidence: 0.9,
    source: 'bundled-static',
    isWord: false,
    isDynamic: false,
  });
  assert.equal(bCommit.committed?.label, 'B');

  // Confusable fist letter 'S' requires ceil(6 * 1.5) = 9 consecutive frames
  smoother.reset();
  for (let i = 0; i < 8; i++) {
    const out = smoother.push({
      label: 'S',
      confidence: 0.91,
      source: 'bundled-static',
      isWord: false,
      isDynamic: false,
    });
    assert.equal(out.committed, null, `Confusable letter S must not commit early on frame ${i + 1}`);
    assert.equal(out.isConfusableGroup, true);
    assert.equal(out.requiredFrames, 9);
  }
  const sCommit = smoother.push({
    label: 'S',
    confidence: 0.91,
    source: 'bundled-static',
    isWord: false,
    isDynamic: false,
  });
  assert.equal(sCommit.committed?.label, 'S');
});

test('evaluateCandidateChips enforces confusable-pair margin rule even above normal confidence threshold and gates auto-speak', () => {
  // 1. E (0.78) vs M (0.64): both > threshold 0.68? Top-1 is 0.78 > 0.68, margin = 0.14 < 0.20 -> MUST show top-3 chips!
  const closeFist = evaluateCandidateChips({
    handsDetected: 1,
    confidenceThreshold: 0.68,
    prediction: {
      label: 'E',
      confidence: 0.78,
      source: 'bundled-static',
      isWord: false,
      isDynamic: false,
      topCandidates: [
        { label: 'E', confidence: 0.78 },
        { label: 'M', confidence: 0.64 },
        { label: 'N', confidence: 0.08 },
      ],
    },
  });
  assert.equal(closeFist.showChips, true);
  assert.equal(closeFist.reason, 'confusable-margin');
  assert.equal(closeFist.isConfusablePair, true);
  assert.equal(closeFist.candidates.length, 3);

  // 2. E (0.88) vs M (0.55): margin = 0.33 >= 0.20 -> clear winner, no chips needed
  const clearFist = evaluateCandidateChips({
    handsDetected: 1,
    confidenceThreshold: 0.68,
    prediction: {
      label: 'E',
      confidence: 0.88,
      source: 'bundled-static',
      isWord: false,
      isDynamic: false,
      topCandidates: [
        { label: 'E', confidence: 0.88 },
        { label: 'M', confidence: 0.55 },
        { label: 'N', confidence: 0.04 },
      ],
    },
  });
  assert.equal(clearFist.showChips, false);
  assert.equal(clearFist.reason, 'none');

  // 3. Non-confusable pair B (0.76) vs L (0.66) above threshold -> no chips
  const nonConfusable = evaluateCandidateChips({
    handsDetected: 1,
    confidenceThreshold: 0.68,
    prediction: {
      label: 'B',
      confidence: 0.76,
      source: 'bundled-static',
      isWord: false,
      isDynamic: false,
      topCandidates: [
        { label: 'B', confidence: 0.76 },
        { label: 'L', confidence: 0.66 },
        { label: 'D', confidence: 0.05 },
      ],
    },
  });
  assert.equal(nonConfusable.showChips, false);

  // 4. Low-confidence non-confusable pair below threshold -> low-confidence chips
  const lowConf = evaluateCandidateChips({
    handsDetected: 1,
    confidenceThreshold: 0.68,
    prediction: {
      label: 'B',
      confidence: 0.52,
      source: 'bundled-static',
      isWord: false,
      isDynamic: false,
      topCandidates: [
        { label: 'B', confidence: 0.52 },
        { label: 'F', confidence: 0.31 },
      ],
    },
  });
  assert.equal(lowConf.showChips, true);
  assert.equal(lowConf.reason, 'low-confidence');

  // 5. Auto-speak gate: never auto-speak unconfirmed confusable pair before extended stability window
  assert.equal(
    shouldAllowAutoSpeakForSign({
      label: 'S',
      topCandidates: [
        { label: 'S', confidence: 0.72 },
        { label: 'N', confidence: 0.60 },
      ],
      stabilityMet: false,
      explicitlyConfirmed: false,
    }),
    false,
  );
  assert.equal(
    shouldAllowAutoSpeakForSign({
      label: 'S',
      topCandidates: [
        { label: 'S', confidence: 0.72 },
        { label: 'N', confidence: 0.60 },
      ],
      stabilityMet: true,
      explicitlyConfirmed: false,
    }),
    true,
  );
  assert.equal(
    shouldAllowAutoSpeakForSign({
      label: 'S',
      topCandidates: [
        { label: 'S', confidence: 0.72 },
        { label: 'N', confidence: 0.60 },
      ],
      stabilityMet: false,
      explicitlyConfirmed: true,
    }),
    true,
  );
});

test('Candidate chips feed into autocomplete and prefer letters completing known or custom vocabulary words', async () => {
  const words = await loadWordList('en-US');

  // Given "TH" and close fist candidates [M(0.41), E(0.39), N(0.15)], E completes exact known word "THE"
  const rankedKnown = rankCandidateChipsByVocabulary(
    'TH',
    [
      { label: 'M', confidence: 0.41 },
      { label: 'E', confidence: 0.39 },
      { label: 'N', confidence: 0.15 },
    ],
    words,
  );
  assert.equal(rankedKnown[0].label, 'E');
  assert.equal(rankedKnown[0].suggestedWord, 'THE');

  // Word suggestions incorporating candidate chips should surface completions like THE / THEM / THEN
  const sugs = getWordSuggestionsWithCandidates(
    'TH',
    words,
    [
      { label: 'E', confidence: 0.44 },
      { label: 'M', confidence: 0.40 },
      { label: 'N', confidence: 0.12 },
    ],
    [],
    4,
  );
  assert.ok(sugs.some((s) => s.word === 'THE'));

  // Custom Teach vocabulary word ("SIGNM") lifts candidate 'M' over slightly higher raw 'E'
  const rankedCustom = rankCandidateChipsByVocabulary(
    'SIGN',
    [
      { label: 'E', confidence: 0.44 },
      { label: 'M', confidence: 0.42 },
      { label: 'N', confidence: 0.14 },
    ],
    words,
    ['SIGNM'],
  );
  assert.equal(rankedCustom[0].label, 'M');
  assert.equal(rankedCustom[0].suggestedWord, 'SIGNM');
  assert.equal(rankedCustom[0].matchesCustomVocab, true);
});

test('Bundled asl-static-v4 evaluation leads badge with conservative 4-signer CV mean while preserving test headline, cross-dataset check, and SHA-256 integrity', async () => {
  const modelDir = path.resolve(process.cwd(), 'public/models/asl-static-v4');
  const meta = JSON.parse(
    fs.readFileSync(path.join(modelDir, 'metadata.json'), 'utf-8'),
  ) as BundledModelMetadata;
  const manifest = JSON.parse(fs.readFileSync(path.join(modelDir, 'evaluation.json'), 'utf-8'));

  assert.equal(validateEvaluationManifestShape(manifest), true);
  assert.equal(
    formatCrossValidationHeadline(manifest),
    '88% mean across 4 unseen signers (cross-validation)',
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
    assert.equal(res.badgeHeadline, '88% mean across 4 unseen signers (cross-validation)');
    assert.equal(res.headline, '93% on 2 unseen signers');
  }
});

// --- Stage 3 & Stage 4: ISL Safety Defaults, Credits Registry & Local Self-Test Mode ---

test('DEFAULT_APP_SETTINGS keeps unreviewed ISL guidance and experimental ISL fingerspelling off by default', () => {
  assert.equal(DEFAULT_APP_SETTINGS.showUnreviewedIslGuidance, false);
  assert.equal(DEFAULT_APP_SETTINGS.enableExperimentalIslFingerspelling, false);
});

test('DATASET_CREDITS documents all 8 datasets/references with CC-BY-4.0 attribution and RKMVERI vocabulary-reference caveats', () => {
  assert.equal(DATASET_CREDITS.length, 8);
  for (const entry of DATASET_CREDITS) {
    assert.ok(entry.name.length > 0);
    assert.ok(entry.authors.length > 0);
    assert.ok(entry.license.length > 0);
    assert.ok(entry.sourceUrl.startsWith('https://'));
    if (entry.license.includes('CC-BY-4.0')) {
      assert.ok(
        entry.attributionText && /CC[\s-]BY[\s-]4\.0/i.test(entry.attributionText),
        `${entry.id} must include required CC-BY-4.0 attribution text`,
      );
    }
  }
  const massey = DATASET_CREDITS.find((d) => d.id === 'massey-asl');
  const include50 = DATASET_CREDITS.find((d) => d.id === 'include-50-isl');
  const rkmveri = DATASET_CREDITS.find((d) => d.id === 'rkmveri-isl-portal');
  assert.ok(massey?.licenseNote && massey.licenseNote.toLowerCase().includes('citation'));
  assert.ok(include50?.licenseNote && include50.licenseNote.includes('danielelvs/include50_mediapipe'));
  assert.ok(rkmveri, 'rkmveri-isl-portal credit entry must exist');
  assert.equal(rkmveri.language, 'ISL');
  assert.equal(rkmveri.sourceUrl, 'https://indiansignlanguage.org/');
  const rkmCombined = `${rkmveri.name} ${rkmveri.authors} ${rkmveri.usedFor} ${rkmveri.licenseNote ?? ''} ${rkmveri.attributionText ?? ''}`;
  assert.match(rkmCombined, /permission and licensing (are )?to be requested/i);
  assert.match(rkmCombined, /no media/i);
  assert.match(rkmCombined, /not the government ISLRTC dictionary/i);
  assert.equal(/\bofficial\b/i.test(rkmCombined), false, 'RKMVERI portal credit must never be called "official"');
});

test('createSelfTestDeck creates randomized 3-attempt prompts without adjacent duplicates when >=2 labels', () => {
  const deckA = createSelfTestDeck(['A', 'B', 'C', 'D'], 3, { shuffle: true, seed: 42 });
  const deckB = createSelfTestDeck(['A', 'B', 'C', 'D'], 3, { shuffle: true, seed: 42 });
  assert.deepEqual(deckA, deckB, 'Seeded deck should be deterministic');
  assert.equal(deckA.length, 12);

  // Each label appears exactly 3 times with attemptNumber 1, 2, 3
  for (const label of ['A', 'B', 'C', 'D']) {
    const items = deckA.filter((p) => p.label === label);
    assert.equal(items.length, 3);
    assert.deepEqual(
      items.map((p) => p.attemptNumber),
      [1, 2, 3],
    );
  }
  // No adjacent identical labels
  for (let i = 1; i < deckA.length; i++) {
    assert.notEqual(deckA[i].label, deckA[i - 1].label);
  }
});

test('summarizeSelfTestRun computes exact hit rates and sorted confusions, and JSON/CSV exports include disclaimer without video', () => {
  const attempts: SelfTestAttemptRecord[] = [
    {
      promptId: 'p-1-P-1',
      targetLabel: 'P',
      attemptNumber: 1,
      predictedLabel: 'G',
      confidence: 0.81,
      source: 'bundled-static',
      matched: false,
      reformedBeforeAttempt: false,
      recordedAt: '2026-12-05T00:00:00Z',
    },
    {
      promptId: 'p-2-P-2',
      targetLabel: 'P',
      attemptNumber: 2,
      predictedLabel: 'G',
      confidence: 0.77,
      source: 'bundled-static',
      matched: false,
      reformedBeforeAttempt: true,
      recordedAt: '2026-12-05T00:00:05Z',
    },
    {
      promptId: 'p-3-P-3',
      targetLabel: 'P',
      attemptNumber: 3,
      predictedLabel: 'P',
      confidence: 0.9,
      source: 'bundled-static',
      matched: true,
      reformedBeforeAttempt: true,
      recordedAt: '2026-12-05T00:00:10Z',
    },
    {
      promptId: 'p-4-A-1',
      targetLabel: 'A',
      attemptNumber: 1,
      predictedLabel: null,
      confidence: 0,
      source: 'none',
      matched: false,
      reformedBeforeAttempt: true,
      recordedAt: '2026-12-05T00:00:15Z',
    },
  ];

  const summary = summarizeSelfTestRun(attempts);
  assert.equal(summary.totalAttempts, 4);
  assert.equal(summary.totalHits, 1);
  assert.equal(summary.totalNoDetection, 1);
  assert.equal(summary.overallHitRate, 0.25);

  const pStat = summary.perLabel.find((s) => s.label === 'P');
  assert.equal(pStat?.attempts, 3);
  assert.equal(pStat?.hits, 1);
  assert.equal(summary.confusions[0].trueLabel, 'P');
  assert.equal(summary.confusions[0].predictedLabel, 'G');
  assert.equal(summary.confusions[0].count, 2);

  const run: SelfTestRun = {
    id: 'run-test-1',
    language: 'ASL',
    presetName: 'ASL Quick Check',
    attemptsPerLabel: 3,
    randomizedOrder: true,
    startedAt: '2026-12-05T00:00:00Z',
    completedAt: '2026-12-05T00:01:00Z',
    device: {
      userAgent: 'TestBrowser',
      platform: 'Linux',
      viewportWidth: 1440,
      viewportHeight: 900,
      inputMode: 'simulated',
    },
    note: SELF_TEST_DISCLAIMER,
    attempts,
  };

  const jsonOut = exportSelfTestRunToJson(run);
  const parsed = JSON.parse(jsonOut) as Record<string, unknown>;
  assert.ok(String(parsed.disclaimer).includes('Personal check from one person — not an accuracy measurement'));
  assert.equal('video' in parsed, false);
  assert.equal('images' in parsed, false);

  const csvOut = exportSelfTestRunToCsv(run);
  assert.ok(csvOut.includes('Personal check from one person — not an accuracy measurement'));
  assert.ok(csvOut.includes('target_label,attempt_number,predicted_label'));
  assert.ok(csvOut.includes(',P,1,G,0.8100,false,bundled-static,false,'));
  assert.ok(csvOut.includes(',A,1,,0.0000,false,none,true,'));
});

// --- Stage 4: ISL Vocabulary Config, Review Provenance, Gating & Wording Safeguards ---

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

// --- SignGuide Slow-Motion & Step-by-Step Playback Controller Tests ---

test('Walkthrough playback slow-motion speeds scale tick intervals and animation clock accurately', () => {
  assert.equal(getTickIntervalMs(1), WALKTHROUGH_BASE_TICK_MS);
  assert.equal(getTickIntervalMs(0.5), WALKTHROUGH_BASE_TICK_MS * 2);
  assert.equal(getTickIntervalMs(0.25), WALKTHROUGH_BASE_TICK_MS * 4);
  assert.equal(formatPlaybackSpeedLabel(1), '1×');
  assert.equal(formatPlaybackSpeedLabel(0.5), '0.5×');
  assert.equal(formatPlaybackSpeedLabel(0.25), '0.25×');

  // 1x speed: 180ms advances 4 frames (180 / 45 = 4)
  const normal = advancePlaybackClock(createInitialPlaybackState(), 180);
  assert.equal(normal.frameIndex, 4);
  assert.equal(normal.virtualTimeMs, 180);

  // Slow-Mo toggle switches 1x -> 0.5x: 180ms advances 2 frames and 90ms virtual time
  const slowHalf = toggleSlowMotion(createInitialPlaybackState());
  assert.equal(slowHalf.speed, 0.5);
  const afterHalf = advancePlaybackClock(slowHalf, 180);
  assert.equal(afterHalf.frameIndex, 2);
  assert.equal(afterHalf.virtualTimeMs, 90);

  // 0.25x quarter speed: 180ms advances 1 frame and 45ms virtual time
  const slowQuarter = setPlaybackSpeed(createInitialPlaybackState(), 0.25);
  const afterQuarter = advancePlaybackClock(slowQuarter, 180);
  assert.equal(afterQuarter.frameIndex, 1);
  assert.equal(afterQuarter.virtualTimeMs, 45);

  // Toggling Slow-Mo off from 0.25x returns cleanly to 1x
  assert.equal(toggleSlowMotion(slowQuarter).speed, 1);
});

test('Walkthrough Step-by-Step mode, Play/Pause, frame stepping, and scrubber behave deterministically', () => {
  const initial = createInitialPlaybackState();

  // Enabling Step-by-Step mode pauses continuous playback and snaps to step keyframe
  const stepMode = toggleStepByStepMode(initial, getKeyFrameForStep(1, 2));
  assert.equal(stepMode.stepByStepMode, true);
  assert.equal(stepMode.isPlaying, false);
  assert.equal(stepMode.frameIndex, 30);

  // Advancing clock while in Step-by-Step mode leaves frame & virtualTimeMs frozen
  const frozen = advancePlaybackClock(stepMode, 200);
  assert.equal(frozen.frameIndex, 30);
  assert.equal(frozen.virtualTimeMs, stepMode.virtualTimeMs);

  // Frame stepping wraps around 0..59 cleanly and keeps playback paused
  const steppedFwd = stepPlaybackFrame(stepMode, 5);
  assert.equal(steppedFwd.frameIndex, 35);
  assert.equal(steppedFwd.isPlaying, false);

  const wrappedBack = stepPlaybackFrame(setPlaybackFrame(stepMode, 2), -5);
  assert.equal(wrappedBack.frameIndex, WALKTHROUGH_TOTAL_FRAMES - 3);
  assert.equal(wrappedBack.isPlaying, false);

  // Pressing Play while in Step-by-Step mode exits Step-by-Step and resumes smooth playback
  const resumed = togglePlayPause(stepMode);
  assert.equal(resumed.isPlaying, true);
  assert.equal(resumed.stepByStepMode, false);
  assert.equal(advancePlaybackClock(resumed, 90).frameIndex, 32);

  // Keyframe mapping distributes steps across the 60-frame motion cycle
  assert.equal(getKeyFrameForStep(0, 3), 0);
  assert.equal(getKeyFrameForStep(1, 3), 20);
  assert.equal(getKeyFrameForStep(2, 3), 40);
});

// ---------------------------------------------------------------------------
// Stage 1: Confusable groups ({P,G,K}, T/A) & config-driven spell correction
// ---------------------------------------------------------------------------

test('Stage 1: {P, G, K} confusable group and T/A closed-fist group extend stability, show top-3 chips, and gate auto-speak', () => {
  const cfg = getConfusableGroupsConfig('ASL');
  const pgkGroup = cfg.groups.find((g) => g.id === 'pointing-pgk');
  assert.ok(pgkGroup, 'pointing-pgk confusable group must exist in config');
  assert.deepEqual(pgkGroup.letters, ['P', 'G', 'K']);

  // Group membership checks
  assert.equal(isInConfusableGroup('P', cfg), true);
  assert.equal(isInConfusableGroup('G', cfg), true);
  assert.equal(isInConfusableGroup('K', cfg), true);
  assert.equal(isInConfusableGroup('T', cfg), true);
  assert.equal(isInConfusableGroup('A', cfg), true);
  assert.equal(findSharedConfusableGroup('P', 'G', cfg)?.id, 'pointing-pgk');
  assert.equal(findSharedConfusableGroup('P', 'K', cfg)?.id, 'pointing-pgk');
  assert.equal(findSharedConfusableGroup('G', 'K', cfg)?.id, 'pointing-pgk');
  assert.equal(findSharedConfusableGroup('T', 'A', cfg)?.id, 'closed-fist');

  // Stability extension (1.5x) for P/G/K and T/A
  const baseFrames = 10;
  for (const letter of ['P', 'G', 'K', 'T', 'A']) {
    assert.equal(
      getRequiredStabilityFrames({ label: letter, isDynamic: false, isWord: false }, baseFrames, cfg),
      15,
    );
  }

  // Top-3 chips appear when top-2 candidates are in {P, G, K} within margin, even above confidence threshold
  const pgkChips = evaluateCandidateChips({
    prediction: {
      label: 'G',
      confidence: 0.78,
      isWord: false,
      isDynamic: false,
      source: 'bundled-static',
      topCandidates: [
        { label: 'G', confidence: 0.78 },
        { label: 'P', confidence: 0.65 },
        { label: 'K', confidence: 0.42 },
        { label: 'D', confidence: 0.1 },
      ],
    },
    handsDetected: 1,
    confidenceThreshold: 0.7,
    config: cfg,
  });
  assert.equal(pgkChips.showChips, true);
  assert.equal(pgkChips.reason, 'confusable-margin');
  assert.equal(pgkChips.isConfusablePair, true);
  assert.ok(pgkChips.groupName?.includes('P/G/K'));
  assert.equal(pgkChips.candidates.length, 3);
  assert.deepEqual(
    pgkChips.candidates.map((c) => c.label),
    ['G', 'P', 'K'],
  );

  // Top-3 chips appear for T/A in closed-fist group
  const taChips = evaluateCandidateChips({
    prediction: {
      label: 'A',
      confidence: 0.76,
      isWord: false,
      isDynamic: false,
      source: 'bundled-static',
      topCandidates: [
        { label: 'A', confidence: 0.76 },
        { label: 'T', confidence: 0.62 },
        { label: 'S', confidence: 0.48 },
      ],
    },
    handsDetected: 1,
    confidenceThreshold: 0.7,
    config: cfg,
  });
  assert.equal(taChips.showChips, true);
  assert.equal(taChips.reason, 'confusable-margin');
  assert.equal(taChips.isConfusablePair, true);
  assert.equal(taChips.candidates.length, 3);

  // Auto-speak blocked until confirmation or extended stability for P/G/K and T/A
  assert.equal(
    shouldAllowAutoSpeakForSign({
      label: 'P',
      language: 'ASL',
      stabilityMet: false,
      explicitlyConfirmed: false,
      config: cfg,
    }),
    false,
  );
  assert.equal(
    shouldAllowAutoSpeakForSign({
      label: 'P',
      language: 'ASL',
      stabilityMet: true,
      explicitlyConfirmed: false,
      config: cfg,
    }),
    true,
  );
  assert.equal(
    shouldAllowAutoSpeakForSign({
      label: 'P',
      language: 'ASL',
      stabilityMet: false,
      explicitlyConfirmed: true,
      config: cfg,
    }),
    true,
  );
  assert.equal(
    shouldAllowAutoSpeakForSign({
      label: 'T',
      language: 'ASL',
      stabilityMet: false,
      explicitlyConfirmed: false,
      config: cfg,
    }),
    false,
  );
  assert.equal(
    shouldAllowAutoSpeakForSign({
      label: 'T',
      language: 'ASL',
      stabilityMet: true,
      explicitlyConfirmed: false,
      config: cfg,
    }),
    true,
  );
});

test('Stage 1: Spell correction loads P/G, P/K, T/A, R/U & fist pairs from config with provenance notes and only suggests (never silently mutates)', async () => {
  const spellCfg = getSpellCorrectionConfig();
  assert.ok(spellCfg.pairs.length >= 20, 'spellCorrection.json should define known confusion pairs');
  for (const entry of spellCfg.pairs) {
    assert.equal(entry.letters.length, 2);
    assert.ok(
      typeof entry.note === 'string' && entry.note.trim().length > 10 && !entry.note.includes('\n'),
      `Every spell-correction pair must have a one-line provenance note: ${entry.letters.join('/')}`,
    );
  }

  for (const [a, b] of [
    ['P', 'G'],
    ['P', 'K'],
    ['T', 'A'],
    ['R', 'U'],
    ['C', 'O'],
    ['E', 'M'],
    ['S', 'N'],
    ['M', 'N'],
  ] as const) {
    assert.equal(
      isConfiguredConfusionPair(a, b),
      true,
      `Expected ${a}/${b} in src/config/spellCorrection.json`,
    );
    assert.ok(
      weightedEditDistance(a, b) < weightedEditDistance('P', 'B'),
      `Configured confusion pair ${a}/${b} should have lower substitution cost than unrelated pair`,
    );
  }

  const words = await loadWordList('en');

  // Misread P->G: "GLEASE" -> suggests "PLEASE"
  const pgSugg = getWordSuggestions('GLEASE', words, 5);
  assert.ok(
    pgSugg.some((s) => s.word === 'PLEASE' && s.kind === 'correction'),
    `Expected PLEASE correction for GLEASE, got ${pgSugg.map((s) => s.word).join(', ')}`,
  );

  // Misread T->A: "AIME" -> suggests "TIME"
  const taSugg = getWordSuggestions('AIME', words, 5);
  assert.ok(
    taSugg.some((s) => s.word === 'TIME' && s.kind === 'correction'),
    `Expected TIME correction for AIME, got ${taSugg.map((s) => s.word).join(', ')}`,
  );

  // Misread R->U: "UOOM" -> suggests "ROOM"
  const ruSugg = getWordSuggestions('UOOM', words, 5);
  assert.ok(
    ruSugg.some((s) => s.word === 'ROOM' && s.kind === 'correction'),
    `Expected ROOM correction for UOOM, got ${ruSugg.map((s) => s.word).join(', ')}`,
  );

  // Misread A->S (fist): "THSNK" -> suggests "THANK"
  const fistSugg = getWordSuggestions('THSNK', words, 5);
  assert.ok(
    fistSugg.some((s) => s.word === 'THANK' && s.kind === 'correction'),
    `Expected THANK correction for THSNK, got ${fistSugg.map((s) => s.word).join(', ')}`,
  );

  // Suggestions are NEVER silently applied to TranscriptBuilder until explicitly accepted
  const builder = new TranscriptBuilder();
  for (const ch of ['G', 'L', 'E', 'A', 'S', 'E']) {
    builder.addSign(ch, false);
  }
  assert.equal(builder.getCurrentWord(), 'GLEASE', 'Misread letters must not be silently auto-corrected');
  assert.equal(builder.getText(), 'GLEASE');
  builder.replaceCurrentWord('PLEASE');
  assert.equal(builder.getText(), 'PLEASE ');
});

// ---------------------------------------------------------------------------
// Stage 2 & Stage 3: Honest weak-letter disclosure (0 accuracy numbers) & J/Z gating
// ---------------------------------------------------------------------------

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

test('Stage 3: ASL J and Z are labeled experimental, require confirmation tap by default, and NEVER auto-speak', () => {
  assert.equal(EXPERIMENTAL_DYNAMIC_TAG, 'experimental');
  assert.equal(DEFAULT_APP_SETTINGS.confirmExperimentalDynamicLetters, true);

  assert.equal(isExperimentalDynamicLetter('J', 'ASL'), true);
  assert.equal(isExperimentalDynamicLetter('Z', 'ASL'), true);
  assert.equal(isExperimentalDynamicLetter('A', 'ASL'), false);
  assert.equal(isExperimentalDynamicLetter('P', 'ASL'), false);
  assert.equal(isExperimentalDynamicLetter('Z', 'ISL'), false, 'ISL Z is static, not ASL motion heuristic');

  // Confirmation tap gating respects Settings toggle (default true)
  assert.equal(
    requiresConfirmationTapForSign({ label: 'J', language: 'ASL', confirmExperimentalDynamicLetters: true }),
    true,
  );
  assert.equal(
    requiresConfirmationTapForSign({ label: 'Z', language: 'ASL', confirmExperimentalDynamicLetters: true }),
    true,
  );
  assert.equal(
    requiresConfirmationTapForSign({ label: 'J', language: 'ASL', confirmExperimentalDynamicLetters: false }),
    false,
  );
  assert.equal(
    requiresConfirmationTapForSign({ label: 'Z', language: 'ASL', confirmExperimentalDynamicLetters: false }),
    false,
  );
  assert.equal(
    requiresConfirmationTapForSign({ label: 'A', language: 'ASL', confirmExperimentalDynamicLetters: true }),
    false,
  );

  // J and Z must NEVER auto-speak, even when explicitly confirmed and stability is met
  assert.equal(
    shouldAllowAutoSpeakForSign({
      label: 'J',
      language: 'ASL',
      stabilityMet: true,
      explicitlyConfirmed: true,
    }),
    false,
  );
  assert.equal(
    shouldAllowAutoSpeakForSign({
      label: 'Z',
      language: 'ASL',
      stabilityMet: true,
      explicitlyConfirmed: true,
    }),
    false,
  );
  assert.equal(
    shouldAllowAutoSpeakForSign({
      label: 'J',
      language: 'ASL',
      stabilityMet: false,
      explicitlyConfirmed: false,
    }),
    false,
  );
});

// ---------------------------------------------------------------------------
// Stage 4: On-device Personal Calibration ("Calibrate for me")
// ---------------------------------------------------------------------------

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

test('Stage 4: Frozen-base personal calibration head trains within time cap without modifying bundled asl-static-v4 weights or files', async () => {
  await tf.setBackend('cpu');
  await tf.ready();

  // 1. Verify bundled asl-static-v4 files are completely untouched (exact SHA-256 & evaluation.json numbers)
  const bundledDir = path.resolve(process.cwd(), 'public/models/asl-static-v4');
  const modelJsonText = fs.readFileSync(path.join(bundledDir, 'model.json'), 'utf8');
  const modelJsonBytes = new Uint8Array(Buffer.from(modelJsonText, 'utf8'));
  const weightsBuf = fs.readFileSync(path.join(bundledDir, 'weights.bin'));
  const weightsBytes = new Uint8Array(weightsBuf);
  const bundledHash = await computeSha256Hex([modelJsonBytes, weightsBytes]);
  assert.equal(
    bundledHash,
    '487947dafa78ef7827e4f86b0e1f42b7d81b31695b502e8afbc91eac104ed258',
    'Bundled asl-static-v4 model files must remain completely untouched',
  );

  const evalJson = JSON.parse(fs.readFileSync(path.join(bundledDir, 'evaluation.json'), 'utf8'));
  const metaJson = JSON.parse(
    fs.readFileSync(path.join(bundledDir, 'metadata.json'), 'utf8'),
  ) as BundledModelMetadata;
  assert.equal(evalJson.modelVersion, '4.0.0');
  assert.equal(evalJson.overallTestAccuracy, 0.9255);
  assert.equal(evalJson.crossValidation.meanAccuracy, 0.8839);

  // 2. Load real asl-static-v4 into TF.js from memory and snapshot its weights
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

  assert.equal(trained.metadata.baseModelVersion, '4.0.0');
  assert.equal(trained.metadata.baseModelContentHash, bundledHash);
  assert.equal(trained.metadata.gateResult.personalCheckDisclaimer, PERSONAL_CHECK_LABEL);
  assert.equal(trained.metadata.gateResult.heldOutCount, 6); // round(10 * 0.25) = 3 held-out attempts x 2 letters
  assert.ok(trained.metadata.trainingDurationMs < 5000);

  trained.headModel?.dispose();
  baseModel.dispose();
});

// ---------------------------------------------------------------------------
// Stage 5.1: Accuracy/status badge reads directly from shipped evaluation.json
// ---------------------------------------------------------------------------

test('Stage 5.1: In-app status badge reads version, hash, signer count, and test type directly from shipped evaluation.json', async () => {
  const bundledDir = path.resolve(process.cwd(), 'public/models/asl-static-v4');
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
    modelVersion: '4.9.9',
    crossValidation: {
      ...bundledEval.crossValidation,
      unseenSigners: 7,
      meanAccuracy: 0.77,
    },
  };
  const alteredState = verifyModelEvaluation({
    metadata: { ...bundledMeta, version: '4.9.9' },
    loadedModelHash: loadedHash,
    manifest: alteredEval,
  });
  const alteredBadge = formatModelStatusBadge({
    evaluation: alteredState,
    metadata: { ...bundledMeta, version: '4.9.9' },
  });
  assert.equal(alteredBadge.version, '4.9.9');
  assert.equal(alteredBadge.signerCount, 7);
  assert.notEqual(alteredBadge.badgeText, badge.badgeText);
  assert.ok(alteredBadge.badgeText.includes('v4.9.9'));
  assert.ok(alteredBadge.badgeText.includes('77% mean across 7 unseen signers (cross-validation)'));
});

// ---------------------------------------------------------------------------
// Live-Use ASL Fixes: Hold-to-Commit, Pose-Exit Repeat, Letters/Words Gating,
// Aspect-Ratio & Overlay Alignment, Thumb Smoothing/Gating, Y-over-A Margin & Diagnostics
// ---------------------------------------------------------------------------

test('Hold-to-commit blocks moving hand transitions, commits still letter once, never duplicates on long hold, and requires pose exit to repeat', () => {
  const smoother = new TemporalSmoother({
    confidenceThreshold: 0.68,
    stabilityFrames: 10,
    holdDurationMs: 600,
    holdVelocityThreshold: 0.55,
    requirePoseExitForRepeat: true,
    repeatExitVelocityThreshold: 0.85,
    repeatExitHandLostMs: 350,
    cooldownFrames: 36,
  });

  const predB = {
    label: 'B',
    confidence: 0.92,
    source: 'bundled-static' as const,
    isWord: false,
    isDynamic: false,
  };
  const predL = {
    label: 'L',
    confidence: 0.92,
    source: 'bundled-static' as const,
    isWord: false,
    isDynamic: false,
  };

  // 1. Moving hand transitioning between B and L (velocity > 0.55 pw/s) commits NEITHER
  let t = 0;
  let sawVelocityBlocked = false;
  for (let i = 0; i < 30; i++) {
    t += 33;
    const out = smoother.push(i < 15 ? predB : predL, {
      timestampMs: t,
      handVelocity: 0.95,
      handsDetected: 1,
    });
    assert.equal(out.committed, null, 'Moving hand must not commit mid-transition');
    if (out.velocityBlocked) sawVelocityBlocked = true;
  }
  assert.equal(sawVelocityBlocked, true, 'Sustained moving hand transition must trigger velocityBlocked');

  // 2. Still hand holding B for 600ms commits ONCE, then holding continuously for 3+ more seconds NEVER commits twice
  let commits = 0;
  for (let i = 0; i < 120; i++) {
    t += 33;
    const out = smoother.push(predB, {
      timestampMs: t,
      handVelocity: 0.08,
      handsDetected: 1,
    });
    if (out.committed) {
      assert.equal(out.committed.label, 'B');
      commits += 1;
    }
  }
  assert.equal(commits, 1, 'Holding a letter continuously for 4 seconds must commit exactly once');

  // 3. Deliberate repeat via velocity spike (>= repeatExitVelocityThreshold 0.85 pw/s)
  t += 33;
  smoother.push(predB, { timestampMs: t, handVelocity: 1.2, handsDetected: 1 });
  let repeatCommits = 0;
  for (let i = 0; i < 25; i++) {
    t += 33;
    const out = smoother.push(predB, { timestampMs: t, handVelocity: 0.05, handsDetected: 1 });
    if (out.committed) repeatCommits += 1;
  }
  assert.equal(repeatCommits, 1, 'Deliberate repeat after velocity spike must commit once');

  // 4. Deliberate repeat via hand lost (>= 350ms)
  for (let i = 0; i < 14; i++) {
    t += 33;
    smoother.push(null, { timestampMs: t, handVelocity: 0, handsDetected: 0 });
  }
  let repeatAfterDrop = 0;
  for (let i = 0; i < 25; i++) {
    t += 33;
    const out = smoother.push(predB, { timestampMs: t, handVelocity: 0.05, handsDetected: 1 });
    if (out.committed) repeatAfterDrop += 1;
  }
  assert.equal(repeatAfterDrop, 1, 'Deliberate repeat after hand drop (>=350ms) must commit once');

  // 5. Deliberate repeat via intermediate different candidate (>= 3 frames)
  for (let i = 0; i < 4; i++) {
    t += 33;
    smoother.push(predL, { timestampMs: t, handVelocity: 0.1, handsDetected: 1 });
  }
  let repeatAfterOther = 0;
  for (let i = 0; i < 25; i++) {
    t += 33;
    const out = smoother.push(predB, { timestampMs: t, handVelocity: 0.05, handsDetected: 1 });
    if (out.committed) repeatAfterOther += 1;
  }
  assert.equal(repeatAfterOther, 1, 'Deliberate repeat after brief different pose must commit once');

  // 6. ISL word outputs share the exact same hold-duration and pose-exit gating
  smoother.reset();
  const islWordPred = {
    label: 'Good Morning',
    confidence: 0.91,
    source: 'bundled-dynamic' as const,
    isWord: true,
    isDynamic: true,
  };
  let islCommits = 0;
  for (let i = 0; i < 90; i++) {
    t += 33;
    const out = smoother.push(islWordPred, { timestampMs: t, handVelocity: 0.15, handsDetected: 2 });
    if (out.committed) islCommits += 1;
  }
  assert.equal(islCommits, 1, 'Continuous ISL word prediction must commit once and require pose exit');
});

test('Word heuristics are completely silent in Letters mode, suppressed during stable static letters, and require >=2 pinch reversals for No in Words mode', () => {
  assert.equal(DEFAULT_APP_SETTINGS.recognitionMode, 'letters');

  const buildDynamicWindow = (word: string) => {
    const buf = new SlidingWindowBuffer(30);
    let lastHands = generateSimulatedHandPose(word, 0, 'ASL');
    for (let f = 0; f < 30; f++) {
      lastHands = generateSimulatedHandPose(word, f, 'ASL');
      buf.push({
        features: normalizeTwoHandFrame(lastHands),
        wristPos: lastHands[0][0],
        handCount: lastHands.length,
        timestamp: f * 33,
      });
    }
    return { frames: buf.getFrames(), hands: lastHands };
  };

  for (const word of ['Hello', 'Thank you', 'Yes', 'No', 'Please', 'Help']) {
    const { frames, hands } = buildDynamicWindow(word);
    const lettersModeOut = classifyDynamicWindow(frames, hands, 'ASL', {
      recognitionMode: 'letters',
    });
    assert.equal(
      lettersModeOut,
      null,
      `Word heuristic "${word}" must be silent in Letters mode`,
    );

    const suppressedOut = classifyDynamicWindow(frames, hands, 'ASL', {
      recognitionMode: 'words',
      suppressWords: true,
    });
    assert.equal(
      suppressedOut,
      null,
      `Word heuristic "${word}" must be suppressed while holding a static letter`,
    );
  }

  // Two-hand static "Help" must also stay silent in Letters mode
  const helpHands = generateSimulatedHandPose('Help', 0, 'ASL');
  const helpInLetters = classifyStaticSign(helpHands, 'ASL', { recognitionMode: 'letters' });
  assert.notEqual(helpInLetters?.label, 'Help', 'Static Help must not fire in Letters mode');

  // Monotonic single transition from F (pinched) -> G (open) must NOT trigger "No" even in Words mode
  const fHand = generateSimulatedHandPose('F', 0, 'ASL')[0];
  const gHand = generateSimulatedHandPose('G', 0, 'ASL')[0];
  const monotonicBuf = new SlidingWindowBuffer(30);
  let lastTransHand = fHand;
  for (let i = 0; i < 24; i++) {
    const u = i / 23;
    lastTransHand = fHand.map((p, idx) => ({
      x: p.x * (1 - u) + gHand[idx].x * u,
      y: p.y * (1 - u) + gHand[idx].y * u,
      z: p.z * (1 - u) + gHand[idx].z * u,
    }));
    monotonicBuf.push({
      features: normalizeTwoHandFrame([lastTransHand]),
      wristPos: lastTransHand[0],
      handCount: 1,
      timestamp: i * 33,
    });
  }
  const monotonicOut = classifyDynamicWindow(monotonicBuf.getFrames(), [lastTransHand], 'ASL', {
    recognitionMode: 'words',
    suppressWords: false,
  });
  assert.notEqual(
    monotonicOut?.label,
    'No',
    'Single monotonic finger transition must NOT fire "No" in Words mode',
  );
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

test('Y-over-A margin rule, {A, Y} confusable group & spell correction, and A/Y calibration tip', () => {
  const cfg = getConfusableGroupsConfig('ASL');
  assert.equal(findSharedConfusableGroup('A', 'Y', cfg)?.id, 'thumb-pinky-ay');
  assert.equal(isConfiguredConfusionPair('A', 'Y'), true);

  // Close Y (0.74) over A (0.65) -> margin 0.09 < 0.15 -> Y does not win outright; A promoted while preserving A/Y topCandidates
  const closeYA = applyYOverAMarginRule(
    {
      label: 'Y',
      confidence: 0.74,
      source: 'bundled-static',
      isWord: false,
      isDynamic: false,
      topCandidates: [
        { label: 'Y', confidence: 0.74 },
        { label: 'A', confidence: 0.65 },
        { label: 'S', confidence: 0.04 },
      ],
    },
    0.15,
  );
  assert.equal(closeYA.applied, true);
  assert.equal(closeYA.prediction?.label, 'A');
  assert.equal(isAYCalibrationSuggested(closeYA.prediction?.topCandidates ?? []), true);

  // Confusable chips show for A/Y and auto-speak stays blocked until extended stability or tap
  const chips = evaluateCandidateChips({
    prediction: closeYA.prediction,
    handsDetected: 1,
    confidenceThreshold: 0.68,
    config: cfg,
  });
  assert.equal(chips.showChips, true);
  assert.equal(chips.reason, 'confusable-margin');
  assert.equal(
    shouldAllowAutoSpeakForSign({
      label: 'A',
      language: 'ASL',
      topCandidates: closeYA.prediction?.topCandidates,
      stabilityMet: false,
      explicitlyConfirmed: false,
      config: cfg,
    }),
    false,
  );

  // Clear Y (0.94) over A (0.03) -> margin 0.91 >= 0.15 -> untouched
  const clearY = applyYOverAMarginRule(
    {
      label: 'Y',
      confidence: 0.94,
      source: 'bundled-static',
      isWord: false,
      isDynamic: false,
      topCandidates: [
        { label: 'Y', confidence: 0.94 },
        { label: 'A', confidence: 0.03 },
      ],
    },
    0.15,
  );
  assert.equal(clearY.applied, false);
  assert.equal(clearY.prediction?.label, 'Y');
});

test('DebugTraceRecorder (off by default, zero video/images) and replayLandmarkSequence work for Left/Right hands and Front/Back cameras', () => {
  const recorder = new DebugTraceRecorder(100);
  assert.equal(recorder.isEnabled(), false);

  // Project square simulated hand onto a 720x1280 portrait camera frame (matches real MediaPipe normalized coords)
  const squareHand = generateSimulatedHandPose('L', 0, 'ASL', { hand: 'Left', cameraFacing: 'environment' });
  const sampleHand: Landmark3D[][] = [
    squareHand[0].map((p) => ({
      x: 0.5 + (p.x - 0.5),
      y: 0.5 + ((p.y - 0.5) * 720) / 1280,
      z: p.z,
    })),
  ];
  const exportedEmpty = recorder.exportJson('ASL', 'letters');
  assert.equal(exportedEmpty.containsVideoOrImages, false);
  assert.equal(exportedEmpty.frameCount, 0);

  // Build synthetic sequence: still L (36 frames ~1.18s for Careful default) -> fast motion transition (10 frames) -> still L again (36 frames)
  const frames = [];
  let ts = 0;
  for (let i = 0; i < 36; i++) {
    ts += 33;
    frames.push({ timestampMs: ts, hands: sampleHand, handedness: 'Left' as const, trueLabel: 'L' });
  }
  for (let i = 0; i < 10; i++) {
    ts += 33;
    const dx = i % 2 === 0 ? 0.08 : -0.08;
    frames.push({
      timestampMs: ts,
      hands: [sampleHand[0].map((p) => ({ ...p, x: p.x + dx }))],
      handedness: 'Left' as const,
      trueLabel: 'transition',
    });
  }
  for (let i = 0; i < 36; i++) {
    ts += 33;
    frames.push({ timestampMs: ts, hands: sampleHand, handedness: 'Left' as const, trueLabel: 'L' });
  }

  const replay = replayLandmarkSequence(frames, {
    language: 'ASL',
    recognitionMode: 'letters',
    cameraFacing: 'environment',
    mirrored: false,
    frameWidth: 720,
    frameHeight: 1280,
  });

  assert.deepEqual(replay.transcript, ['L', 'L']);
  assert.equal(replay.events.length, 2);
  assert.equal(replay.trace.length, frames.length);
  assert.equal(replay.trace[0].handedness, 'Left');
  assert.equal(replay.trace[0].cameraFacing, 'environment');
  assert.equal(replay.trace[0].thumbRaw.length, 4);
  assert.equal(replay.trace[0].pinkyRaw.length, 4);
  assert.equal('video' in (replay.trace[0] as unknown as Record<string, unknown>), false);
  assert.equal('image' in (replay.trace[0] as unknown as Record<string, unknown>), false);
});

// ---------------------------------------------------------------------------
// Stage 2.3 & Stage 4: Aspect-Ratio Feature Invariance + Careful Mode & Probability Averaging
// ---------------------------------------------------------------------------

test('Stage 2.3: Live normalization produces identical 126-dim and 164-dim features for the same physical hand on 1:1, 4:3, 16:9, and 9:16 frames', () => {
  // Construct an isotropic physical hand in square coordinates (width === height)
  const squareHand = generateSimulatedHandPose('P', 0, 'ASL')[0];
  const centerX = 0.5;
  const centerY = 0.5;

  const projectHandOntoFrame = (width: number, height: number): Landmark3D[] => {
    // Physical hand occupies the same physical pixel size regardless of container aspect ratio:
    // In MediaPipe normalized [0, 1] image coords: dx_norm = dx_phys / width, dy_norm = dy_phys / height,
    // and MediaPipe z is scaled similarly to x (image width).
    const physScale = Math.min(width, height);
    return squareHand.map((p) => {
      const dxPhys = (p.x - centerX) * physScale;
      const dyPhys = (p.y - centerY) * physScale;
      const dzPhys = p.z * physScale;
      return {
        x: 0.5 + dxPhys / width,
        y: 0.5 + dyPhys / height,
        z: dzPhys / width,
      };
    });
  };

  const baseline126 = normalizeTwoHandFrame([projectHandOntoFrame(400, 400)], 1);
  const baseline164 = appendEngineeredHandFeatures(baseline126);

  const aspectCases: Array<{ name: string; width: number; height: number }> = [
    { name: '1:1 square', width: 400, height: 400 },
    { name: '4:3 webcam', width: 640, height: 480 },
    { name: '16:9 landscape webcam', width: 1280, height: 720 },
    { name: '9:16 portrait phone', width: 720, height: 1280 },
  ];

  for (const tc of aspectCases) {
    const projected = projectHandOntoFrame(tc.width, tc.height);
    const vec126 = normalizeTwoHandFrame([projected], tc.width / tc.height);
    const vec164 = appendEngineeredHandFeatures(vec126);
    assert.equal(vec126.length, TWO_HAND_DIM);
    assert.equal(vec164.length, 164);

    for (let i = 0; i < TWO_HAND_DIM; i++) {
      assert.ok(
        Math.abs(vec126[i] - baseline126[i]) < 1e-5,
        `${tc.name} 126-dim feature[${i}] drifted: got ${vec126[i]} vs ${baseline126[i]}`,
      );
    }
    for (let i = 0; i < 164; i++) {
      assert.ok(
        Math.abs(vec164[i] - baseline164[i]) < 1e-5,
        `${tc.name} 164-dim geom-v1 feature[${i}] drifted: got ${vec164[i]} vs ${baseline164[i]}`,
      );
    }
  }
});

test('Stage 4.1: Reading speed presets load from config and default to Balanced (~0.7s hold, 75% agreement)', () => {
  assert.equal(DEFAULT_READING_SPEED_PRESET, 'balanced');
  assert.equal(DEFAULT_APP_SETTINGS.readingSpeedPreset, 'balanced');
  assert.equal(DEFAULT_APP_SETTINGS.liveAspectCorrection, true);

  const fast = getReadingSpeedPreset('fast');
  const balanced = getReadingSpeedPreset('balanced');
  const careful = getReadingSpeedPreset('careful');

  assert.equal(fast.holdDurationMs, 400);
  assert.equal(balanced.holdDurationMs, 700);
  assert.equal(balanced.topOneAgreementFraction, 0.75);
  assert.equal(careful.holdDurationMs, 1000);
  assert.equal(careful.topOneAgreementFraction, 0.8);

  assert.equal(DEFAULT_APP_SETTINGS.holdDurationMs, balanced.holdDurationMs);
  assert.equal(DEFAULT_APP_SETTINGS.stabilityFrames, balanced.stabilityFrames);
  assert.equal(DEFAULT_APP_SETTINGS.confidenceThreshold, balanced.averagedConfidenceThreshold);
  assert.equal(DEFAULT_APP_SETTINGS.topOneAgreementFraction, balanced.topOneAgreementFraction);
  assert.equal(DEFAULT_APP_SETTINGS.holdVelocityThreshold, balanced.holdVelocityThreshold);
  assert.equal(DEFAULT_APP_SETTINGS.confusableMarginThreshold, balanced.confusableMarginThreshold);
  assert.equal(detectReadingSpeedPreset(DEFAULT_APP_SETTINGS), 'balanced');

  const switchedCareful = applyReadingSpeedPreset(DEFAULT_APP_SETTINGS, 'careful');
  assert.equal(switchedCareful.readingSpeedPreset, 'careful');
  assert.equal(switchedCareful.holdDurationMs, 1000);
  assert.equal(detectReadingSpeedPreset(switchedCareful), 'careful');

  const switchedFast = applyReadingSpeedPreset(DEFAULT_APP_SETTINGS, 'fast');
  assert.equal(switchedFast.readingSpeedPreset, 'fast');
  assert.equal(switchedFast.holdDurationMs, 400);
  assert.equal(detectReadingSpeedPreset(switchedFast), 'fast');

  const customized = { ...switchedFast, holdDurationMs: 850 };
  assert.equal(detectReadingSpeedPreset(customized), 'custom');
  assert.ok(READING_SPEED_CONFIG.presets.careful.shortHint.toLowerCase().includes('slower, steadier'));
  assert.ok(
    READING_SPEED_CONFIG.presets.fast.shortHint.toLowerCase().includes('may misfire between letters'),
  );
});

test('Stage 4.2: Probability averaging commits the true letter even when 1-2 noisy frames predict the wrong letter', () => {
  const careful = getReadingSpeedPreset('careful');
  const smoother = new TemporalSmoother({
    confidenceThreshold: careful.averagedConfidenceThreshold,
    stabilityFrames: careful.stabilityFrames,
    holdDurationMs: careful.holdDurationMs,
    topOneAgreementFraction: careful.topOneAgreementFraction,
    holdVelocityThreshold: careful.holdVelocityThreshold,
    confusableHoldMultiplier: careful.confusableHoldMultiplier,
    confusableMarginThreshold: careful.confusableMarginThreshold,
    cooldownFrames: 36,
  });

  // 32 still frames (~1056ms at 33ms/frame): 30 frames predict B (0.88), 2 noisy frames glitch to D (0.65)
  let t = 0;
  let committedLabel: string | null = null;
  let committedAgreement = 0;
  for (let i = 0; i < 34; i++) {
    t += 33;
    const isNoisy = i === 10 || i === 21;
    const pred = isNoisy
      ? {
          label: 'D',
          confidence: 0.65,
          source: 'bundled-static' as const,
          isWord: false,
          isDynamic: false,
          topCandidates: [
            { label: 'D', confidence: 0.65 },
            { label: 'B', confidence: 0.28 },
            { label: 'L', confidence: 0.07 },
          ],
          classProbabilities: { D: 0.65, B: 0.28, L: 0.07 },
        }
      : {
          label: 'B',
          confidence: 0.88,
          source: 'bundled-static' as const,
          isWord: false,
          isDynamic: false,
          topCandidates: [
            { label: 'B', confidence: 0.88 },
            { label: 'D', confidence: 0.08 },
            { label: 'L', confidence: 0.04 },
          ],
          classProbabilities: { B: 0.88, D: 0.08, L: 0.04 },
        };

    const out = smoother.push(pred, { timestampMs: t, handVelocity: 0.08, handsDetected: 1 });
    if (out.committed) {
      committedLabel = out.committed.label;
      committedAgreement = out.top1Agreement;
    }
  }

  assert.equal(committedLabel, 'B', 'Averaged hold must commit B despite 2 noisy D frames');
  assert.ok(committedAgreement >= 0.8, `Expected agreement >= 0.80, got ${committedAgreement}`);
});

test('Stage 4.3: Low agreement across frames does NOT commit and exposes top-3 averaged chips', () => {
  const careful = getReadingSpeedPreset('careful');
  const smoother = new TemporalSmoother({
    confidenceThreshold: careful.averagedConfidenceThreshold,
    stabilityFrames: careful.stabilityFrames,
    holdDurationMs: careful.holdDurationMs,
    topOneAgreementFraction: careful.topOneAgreementFraction,
    holdVelocityThreshold: careful.holdVelocityThreshold,
    confusableHoldMultiplier: careful.confusableHoldMultiplier,
    confusableMarginThreshold: careful.confusableMarginThreshold,
    cooldownFrames: 36,
  });

  // Oscillate 60% B / 40% D (below 80% agreement threshold) across > 1.2s
  let t = 0;
  let lastOut = smoother.push(null, { timestampMs: 0, handVelocity: 0, handsDetected: 0 });
  for (let i = 0; i < 40; i++) {
    t += 33;
    const isB = i % 5 < 3; // 60% B, 40% D
    const pred = isB
      ? {
          label: 'B',
          confidence: 0.82,
          source: 'bundled-static' as const,
          isWord: false,
          isDynamic: false,
          classProbabilities: { B: 0.82, D: 0.14, L: 0.04 },
        }
      : {
          label: 'D',
          confidence: 0.78,
          source: 'bundled-static' as const,
          isWord: false,
          isDynamic: false,
          classProbabilities: { D: 0.78, B: 0.18, L: 0.04 },
        };
    lastOut = smoother.push(pred, { timestampMs: t, handVelocity: 0.05, handsDetected: 1 });
    assert.equal(lastOut.committed, null, 'Low-agreement oscillation must never auto-commit');
  }

  assert.equal(lastOut.showAveragedChips, true);
  assert.ok(
    lastOut.averagedChipReason === 'low-agreement' || lastOut.averagedChipReason === 'low-confidence',
  );
  assert.equal(lastOut.averagedTopCandidates.length, 3);
  assert.equal(lastOut.averagedTopCandidates[0].label, 'B');
  assert.equal(lastOut.averagedTopCandidates[1].label, 'D');
  assert.ok(lastOut.top1Agreement < 0.8);
});

test('Stage 4.4: Hold progress advances smoothly while still and resets with adjustingDuringHold when hand moves', () => {
  const smoother = new TemporalSmoother({
    confidenceThreshold: 0.72,
    stabilityFrames: 14,
    holdDurationMs: 1000,
    topOneAgreementFraction: 0.8,
    holdVelocityThreshold: 0.48,
    cooldownFrames: 36,
  });

  const predL = {
    label: 'L',
    confidence: 0.91,
    source: 'bundled-static' as const,
    isWord: false,
    isDynamic: false,
    classProbabilities: { L: 0.91, B: 0.05, D: 0.04 },
  };

  let t = 0;
  let prevProgress = -1;
  for (let i = 0; i < 15; i++) {
    t += 33;
    const out = smoother.push(predL, { timestampMs: t, handVelocity: 0.05, handsDetected: 1 });
    assert.equal(out.committed, null);
    assert.equal(out.adjustingDuringHold, false);
    assert.ok(out.stabilityProgress >= prevProgress, 'Hold progress should advance monotonically while still');
    prevProgress = out.stabilityProgress;
  }
  assert.ok(prevProgress > 0.4 && prevProgress < 0.6, `Expected ~46% progress after ~462ms, got ${prevProgress}`);

  // Sustained hand movement during hold -> resets progress and sets adjustingDuringHold = true
  let movedOut = smoother.push(predL, { timestampMs: (t += 33), handVelocity: 0.82, handsDetected: 1 });
  for (let i = 0; i < 7; i++) {
    t += 33;
    movedOut = smoother.push(predL, { timestampMs: t, handVelocity: 0.82, handsDetected: 1 });
  }
  assert.equal(movedOut.committed, null);
  assert.equal(movedOut.stabilityProgress, 0);
  assert.equal(movedOut.holdMs, 0);
  assert.equal(movedOut.velocityBlocked, true);
  assert.equal(movedOut.adjustingDuringHold, true);
});

test('Stage 4.5: Changing reading speed preset at runtime updates hold time and agreement thresholds dynamically', () => {
  const fast = getReadingSpeedPreset('fast');
  const careful = getReadingSpeedPreset('careful');

  const smoother = new TemporalSmoother({
    confidenceThreshold: fast.averagedConfidenceThreshold,
    stabilityFrames: fast.stabilityFrames,
    holdDurationMs: fast.holdDurationMs,
    topOneAgreementFraction: fast.topOneAgreementFraction,
    holdVelocityThreshold: fast.holdVelocityThreshold,
    confusableHoldMultiplier: fast.confusableHoldMultiplier,
    confusableMarginThreshold: fast.confusableMarginThreshold,
    cooldownFrames: 36,
  });

  const predB = {
    label: 'B',
    confidence: 0.89,
    source: 'bundled-static' as const,
    isWord: false,
    isDynamic: false,
    classProbabilities: { B: 0.89, D: 0.07, L: 0.04 },
  };

  // Under Fast (~400ms), B commits by ~460ms (15 frames)
  let t = 0;
  let fastCommitMs: number | null = null;
  for (let i = 0; i < 20; i++) {
    t += 33;
    const out = smoother.push(predB, { timestampMs: t, handVelocity: 0.05, handsDetected: 1 });
    if (out.committed && fastCommitMs === null) fastCommitMs = out.holdMs;
  }
  assert.ok(fastCommitMs !== null && fastCommitMs >= 400 && fastCommitMs < 600);

  // Switch dynamically to Careful (~1000ms) and reset
  smoother.updateConfig({
    confidenceThreshold: careful.averagedConfidenceThreshold,
    stabilityFrames: careful.stabilityFrames,
    holdDurationMs: careful.holdDurationMs,
    topOneAgreementFraction: careful.topOneAgreementFraction,
    holdVelocityThreshold: careful.holdVelocityThreshold,
    confusableHoldMultiplier: careful.confusableHoldMultiplier,
    confusableMarginThreshold: careful.confusableMarginThreshold,
  });
  smoother.reset();

  // At 20 frames (~660ms) under Careful, B must NOT have committed yet
  t = 0;
  for (let i = 0; i < 20; i++) {
    t += 33;
    const out = smoother.push(predB, { timestampMs: t, handVelocity: 0.05, handsDetected: 1 });
    assert.equal(out.committed, null, 'Careful mode must not commit at 660ms');
  }
  // Continuing to ~1050ms commits B
  let carefulCommitMs: number | null = null;
  for (let i = 0; i < 16; i++) {
    t += 33;
    const out = smoother.push(predB, { timestampMs: t, handVelocity: 0.05, handsDetected: 1 });
    if (out.committed && carefulCommitMs === null) carefulCommitMs = out.holdMs;
  }
  assert.ok(carefulCommitMs !== null && carefulCommitMs >= 1000);
});

test('Stage 4.6 & 4.7: Confusable stricter hold/margin, Y-over-A margin, J/Z confirmation tap, and ISL word preset parity all hold', () => {
  const careful = getReadingSpeedPreset('careful');
  const smoother = new TemporalSmoother({
    confidenceThreshold: careful.averagedConfidenceThreshold,
    stabilityFrames: careful.stabilityFrames,
    holdDurationMs: careful.holdDurationMs,
    topOneAgreementFraction: careful.topOneAgreementFraction,
    holdVelocityThreshold: careful.holdVelocityThreshold,
    confusableHoldMultiplier: careful.confusableHoldMultiplier,
    confusableMarginThreshold: careful.confusableMarginThreshold,
    cooldownFrames: 36,
  });

  // 1. Confusable group {P, G, K}: P at 0.78 vs G at 0.66? (margin 0.12 < 0.20) -> must NOT commit even after 1.6s, shows confusable-margin chips
  let t = 0;
  let lastConfusableOut = smoother.push(null, { timestampMs: 0, handVelocity: 0, handsDetected: 0 });
  for (let i = 0; i < 52; i++) {
    t += 33;
    lastConfusableOut = smoother.push(
      {
        label: 'P',
        confidence: 0.76,
        source: 'bundled-static',
        isWord: false,
        isDynamic: false,
        classProbabilities: { P: 0.76, G: 0.62, K: 0.08 },
      },
      { timestampMs: t, handVelocity: 0.04, handsDetected: 1 },
    );
    assert.equal(lastConfusableOut.committed, null, 'Close P/G confusable margin must not auto-commit');
    assert.equal(lastConfusableOut.requiredHoldMs, 1500);
  }
  assert.equal(lastConfusableOut.showAveragedChips, true);
  assert.equal(lastConfusableOut.averagedChipReason, 'confusable-margin');

  // 2. Y-over-A margin preserves A ahead of Y even with full classProbabilities
  const margY = applyYOverAMarginRule(
    {
      label: 'Y',
      confidence: 0.56,
      source: 'bundled-static',
      isWord: false,
      isDynamic: false,
      topCandidates: [
        { label: 'Y', confidence: 0.56 },
        { label: 'A', confidence: 0.45 },
      ],
      classProbabilities: { Y: 0.56, A: 0.45, S: 0.05 },
    },
    0.15,
  );
  assert.equal(margY.applied, true);
  assert.equal(margY.prediction?.label, 'A');
  assert.ok(
    (margY.prediction?.classProbabilities?.A ?? 0) > (margY.prediction?.classProbabilities?.Y ?? 1),
  );

  // 3. J/Z confirmation tap & auto-speak suppression remain active
  assert.equal(
    requiresConfirmationTapForSign({
      label: 'J',
      language: 'ASL',
      confirmExperimentalDynamicLetters: DEFAULT_APP_SETTINGS.confirmExperimentalDynamicLetters,
    }),
    true,
  );
  assert.equal(
    shouldAllowAutoSpeakForSign({
      label: 'Z',
      language: 'ASL',
      stabilityMet: true,
      explicitlyConfirmed: true,
    }),
    false,
  );

  // 4. ISL word outputs obey the exact same Careful preset hold time (~1000ms) & agreement (80%)
  smoother.reset();
  t = 0;
  let islCommittedAt: number | null = null;
  for (let i = 0; i < 40; i++) {
    t += 33;
    const isGlitch = i === 12; // 1 noisy frame out of 32 still passes >= 80% agreement
    const islPred = isGlitch
      ? {
          label: 'Hello',
          confidence: 0.65,
          source: 'bundled-dynamic' as const,
          isWord: true,
          isDynamic: true,
          classProbabilities: { Hello: 0.65, 'Good Morning': 0.25, Thank: 0.1 },
        }
      : {
          label: 'Good Morning',
          confidence: 0.88,
          source: 'bundled-dynamic' as const,
          isWord: true,
          isDynamic: true,
          classProbabilities: { 'Good Morning': 0.88, Hello: 0.08, Thank: 0.04 },
        };
    const out = smoother.push(islPred, { timestampMs: t, handVelocity: 0.2, handsDetected: 2 });
    if (i < 28) {
      assert.equal(out.committed, null, 'ISL word must obey Careful 1000ms hold time');
    }
    if (out.committed && islCommittedAt === null) {
      assert.equal(out.committed.label, 'Good Morning');
      islCommittedAt = out.holdMs;
    }
  }
  assert.ok(islCommittedAt !== null && islCommittedAt >= 1000);
});

// --- Stage 2, 3 & 4 (Aspect-Ratio Config & Option B, Hash Gate, Live A/B Harness — Logic Checks Only) ---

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

test('Stage 2.3: liveAspectCorrection On/Off is logged in DebugTraceRecorder and respected by replayLandmarkSequence', () => {
  const recorder = new DebugTraceRecorder(20);
  recorder.setEnabled(true);
  const pose = generateSimulatedHandPose('A', 0, 'ASL');
  const dummySmoother = new TemporalSmoother().push(null, {
    timestampMs: 100,
    handVelocity: 0,
    handsDetected: 1,
  });

  recorder.record({
    timestamp: 100,
    handVelocity: 0.02,
    handedness: 'Right',
    cameraFacing: 'user',
    mirrored: true,
    frameAspectRatio: 9 / 16,
    liveAspectCorrection: false,
    rawHands: pose,
    smoothedHands: pose,
    thumbGated: false,
    top3: [{ label: 'A', confidence: 0.9 }],
    smootherOut: dummySmoother,
    emitted: null,
  });

  const exported = recorder.exportJson('ASL', 'letters', false);
  assert.equal(exported.liveAspectCorrection, false);
  assert.equal(exported.frames[0].liveAspectCorrection, false);
  assert.equal(exported.frameCount, 1);

  // Confirm replayLandmarkSequence passes distinct vectors for On vs Off on a 9:16 portrait frame
  const seenOn: number[][] = [];
  const seenOff: number[][] = [];
  const frames = [
    { timestampMs: 0, hands: pose },
    { timestampMs: 33, hands: pose },
  ];
  replayLandmarkSequence(frames, {
    language: 'ASL',
    frameWidth: 720,
    frameHeight: 1280,
    applyAspectRatioCorrection: true,
    staticClassifier: (vec) => {
      seenOn.push([...vec]);
      return null;
    },
  });
  replayLandmarkSequence(frames, {
    language: 'ASL',
    frameWidth: 720,
    frameHeight: 1280,
    applyAspectRatioCorrection: false,
    staticClassifier: (vec) => {
      seenOff.push([...vec]);
      return null;
    },
  });
  assert.equal(seenOn.length, 2);
  assert.equal(seenOff.length, 2);
  const maxDiff = Math.max(...seenOn[0].map((v, i) => Math.abs(v - seenOff[0][i])));
  assert.ok(maxDiff > 0.05, `Expected portrait 9:16 On vs Off features to differ, maxDiff=${maxDiff}`);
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

test('Stage 4 (logic check only, not accuracy): Live A/B comparison harness enforces Stage 1 gate, records outcomes, and exports JSON/CSV', () => {
  assert.equal(AB_COMPARISON_RUN_CONFIGS.length, 4);
  assert.deepEqual(
    AB_COMPARISON_RUN_CONFIGS.map((c) => [c.code, c.liveAspectCorrection, c.readingSpeedPreset]),
    [
      ['A', true, 'balanced'],
      ['B', true, 'careful'],
      ['C', false, 'balanced'],
      ['D', false, 'careful'],
    ],
  );

  // Refuses live comparison runs while Stage 1 hashes are unverified
  const blockedGate = evaluateAbLiveComparisonGate({
    aslStaticHashVerified: false,
    aslModelVersion: null,
    aslModelHash: null,
    reason: 'missing-model',
  });
  assert.equal(blockedGate.allowed, false);
  assert.ok((blockedGate.refusalReason ?? '').toLowerCase().includes('refused'));

  const allowedGate = evaluateAbLiveComparisonGate({
    aslStaticHashVerified: true,
    aslModelVersion: '4.0.0',
    aslModelHash: FIXTURE_VERIFIED_MODEL_HASH,
    reason: null,
  });
  assert.equal(allowedGate.allowed, true);
  assert.equal(allowedGate.refusalReason, null);

  // Build a small synthetic logic-check run covering correct, wrong, and timeout outcomes
  const outcomes = [
    recordAbLetterOutcome({
      targetLetter: 'A',
      committedLetter: 'A',
      startedAtMs: 1000,
      endedAtMs: 1740,
      top3Chips: [
        { label: 'A', confidence: 0.91 },
        { label: 'S', confidence: 0.05 },
      ],
      recordedAt: '2026-12-06T00:00:01Z',
    }),
    recordAbLetterOutcome({
      targetLetter: 'P',
      committedLetter: 'G',
      startedAtMs: 2000,
      endedAtMs: 3120,
      top3Chips: [
        { label: 'G', confidence: 0.72 },
        { label: 'P', confidence: 0.21 },
      ],
      recordedAt: '2026-12-06T00:00:03Z',
    }),
    recordAbLetterOutcome({
      targetLetter: 'T',
      committedLetter: null,
      startedAtMs: 4000,
      endedAtMs: 12000,
      top3Chips: [
        { label: 'S', confidence: 0.44 },
        { label: 'T', confidence: 0.41 },
      ],
      recordedAt: '2026-12-06T00:00:12Z',
    }),
  ];
  assert.equal(outcomes[0].status, 'correct');
  assert.equal(outcomes[0].timeToCommitMs, 740);
  assert.equal(outcomes[1].status, 'wrong');
  assert.equal(outcomes[1].committedLetter, 'G');
  assert.equal(outcomes[2].status, 'timeout');
  assert.equal(outcomes[2].timeToCommitMs, null);

  const summary = summarizeAbComparisonRun({ letterResults: outcomes });
  assert.equal(summary.totalLetters, 3);
  assert.equal(summary.correctCount, 1);
  assert.equal(summary.wrongCount, 1);
  assert.equal(summary.timeoutCount, 1);
  assert.equal(summary.avgTimeToCommitMs, 930);

  const runRecord = {
    schemaVersion: 'signspeak-ab-run-v1' as const,
    id: 'ab-test-1',
    configId: 'a-on-balanced' as const,
    configCode: 'A' as const,
    configLabel: AB_COMPARISON_RUN_CONFIGS[0].label,
    disclaimer: AB_COMPARISON_DISCLAIMER,
    containsVideoOrImages: false as const,
    stage1HashesVerified: true,
    modelVersion: '4.0.0',
    modelHash: FIXTURE_VERIFIED_MODEL_HASH,
    timeoutMs: 8000,
    startedAt: '2026-12-06T00:00:00Z',
    completedAt: '2026-12-06T00:00:12Z',
    settingsUsed: createAbRunSettingsSnapshot('a-on-balanced'),
    device: {
      deviceAndOs: 'Pixel 8 / Android 15',
      browser: 'Chrome Mobile',
      camera: 'front',
      orientation: 'portrait',
      hand: 'Right',
      lighting: 'Indoor window light',
      distance: 'Arm length',
      viewportWidth: 390,
      viewportHeight: 844,
    },
    committedLettersInOrder: ['A', 'G'],
    letterResults: outcomes,
  };

  const jsonStr = exportAbComparisonRunToJson(runRecord);
  const parsed = JSON.parse(jsonStr);
  assert.equal(parsed.run.settingsUsed.liveAspectCorrection, true);
  assert.equal(parsed.run.settingsUsed.readingSpeedPreset, 'balanced');
  assert.equal(parsed.run.containsVideoOrImages, false);
  assert.ok(parsed.disclaimer.includes("One person's check"));
  assert.equal('video' in parsed.run, false);
  assert.equal('images' in parsed.run, false);

  const csvStr = exportAbComparisonRunToCsv(runRecord);
  assert.ok(csvStr.includes("One person's check"));
  assert.ok(csvStr.includes('target_letter,status,committed_letter,time_to_commit_ms'));
  assert.ok(csvStr.includes('P,wrong,G,1120'));
  assert.ok(csvStr.includes('T,timeout,,'));
});

// --- Stage 0-3 ASL Live Recognition Diagnosis & Fix Regression Tests (logic checks only, not accuracy) ---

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

test('Stage 3: TemporalSmoother emits adaptive tentative chips on moderate confidence without premature auto-commit, and describeGatedPipelineStatus explains blocks', () => {
  const balanced = getReadingSpeedPreset('balanced');
  const smoother = new TemporalSmoother({
    confidenceThreshold: balanced.averagedConfidenceThreshold,
    stabilityFrames: balanced.stabilityFrames,
    holdDurationMs: balanced.holdDurationMs,
    topOneAgreementFraction: balanced.topOneAgreementFraction,
    holdVelocityThreshold: balanced.holdVelocityThreshold,
    confusableHoldMultiplier: balanced.confusableHoldMultiplier,
    confusableMarginThreshold: balanced.confusableMarginThreshold,
  });

  const moderatePred = {
    label: 'A',
    confidence: 0.54,
    source: 'bundled-static' as const,
    isWord: false,
    isDynamic: false,
    classProbabilities: { A: 0.54, S: 0.28, E: 0.18 },
  };

  // Push 8 steady frames with moderate confidence 0.54 (above 0.45 tentative floor, below 0.68 commit floor)
  let lastOut = smoother.push(null, { timestampMs: 0, handVelocity: 0, handsDetected: 0 });
  for (let i = 1; i <= 8; i++) {
    lastOut = smoother.push(moderatePred, {
      timestampMs: i * 40,
      handVelocity: 0.15,
      handsDetected: 1,
    });
    assert.equal(lastOut.committed, null, 'Moderate 0.54 confidence must not auto-commit');
  }

  assert.equal(lastOut.showTentativeChips, true, 'Expected tentative tap chips after >= 5 steady frames');
  const tentativeChips = lastOut.tentativeTopCandidates ?? [];
  assert.ok(tentativeChips.length >= 2);
  assert.equal(tentativeChips[0].label, 'A');

  const statusText = describeGatedPipelineStatus({
    handsDetected: 1,
    rawPrediction: moderatePred,
    smootherOut: lastOut,
  });
  assert.ok(statusText.length > 0);

  // Sustained fast movement triggers explicit velocity-blocked status explanation
  const highPred = {
    label: 'A',
    confidence: 0.9,
    source: 'bundled-static' as const,
    isWord: false,
    isDynamic: false,
  };
  let movingOut = smoother.push(highPred, {
    timestampMs: 400,
    handVelocity: 2.5,
    handsDetected: 1,
  });
  for (let step = 1; step <= 5; step++) {
    movingOut = smoother.push(highPred, {
      timestampMs: 400 + step * 60,
      handVelocity: 2.5,
      handsDetected: 1,
    });
  }
  const movingStatus = describeGatedPipelineStatus({
    handsDetected: 1,
    rawPrediction: highPred,
    smootherOut: movingOut,
  });
  assert.equal(movingStatus, 'velocity-blocked');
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

// ---------------------------------------------------------------------------
// Stage 5: Bundled asl-static-v5 integrity, badge, calibration mismatch,
//          aspect-ratio parity, and mirroring consistency tests
// ---------------------------------------------------------------------------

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

// --- Classifier Source Transparency, Jitter-Tolerant Velocity Gate, ISL Unavailability & Weak-Letters Summary ---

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

test('Part 1: DebugTraceRecorder records classifierSource, classifierSourceLabel, and predictError cleanly without images', () => {
  const recorder = new DebugTraceRecorder(60);
  recorder.setEnabled(true);
  const hand = generateSimulatedHandPose('A', 0, 'ASL');
  const smoother = new TemporalSmoother({
    confidenceThreshold: 0.6,
    stabilityFrames: 8,
    cooldownFrames: 10,
  });
  const smootherOut = smoother.push(null, { timestampMs: 100, handVelocity: 0.12, handsDetected: 1 });
  recorder.record({
    timestamp: 100,
    handVelocity: 0.12,
    handedness: 'Right',
    cameraFacing: 'user',
    mirrored: true,
    frameAspectRatio: 16 / 9,
    liveAspectCorrection: true,
    rawHands: hand,
    smoothedHands: hand,
    thumbGated: false,
    top3: [{ label: 'A', confidence: 0.61 }],
    classifierSource: 'builtin-static',
    classifierSourceLabel: formatClassifierSourceLabel('builtin-static', '5.0.0'),
    predictError: 'Bundled static predict threw: shape mismatch',
    smootherOut,
    emitted: null,
  });
  const exported = recorder.exportJson('ASL', 'letters', true);
  assert.equal(exported.containsVideoOrImages, false);
  assert.equal(exported.frames.length, 1);
  assert.equal(exported.frames[0].classifierSource, 'builtin-static');
  assert.equal(exported.frames[0].classifierSourceLabel, 'Geometric fallback (unreliable)');
  assert.equal(exported.frames[0].predictError, 'Bundled static predict threw: shape mismatch');

  // Calling engine.predictBundledStatic when no model is loaded returns null cleanly
  const engine = new CustomSignModelEngine();
  const res = engine.predictBundledStatic(new Array(126).fill(0), 'ASL');
  assert.equal(res, null);
  assert.equal(engine.getLastBundledStaticPredictError('ASL'), null);
});

test('Part 2: Velocity gate ignores 1-2 frame jitter spikes without resetting hold timer or flashing Adjusting', () => {
  const smoother = new TemporalSmoother({
    confidenceThreshold: 0.6,
    stabilityFrames: 8,
    cooldownFrames: 10,
    holdDurationMs: 700,
    topOneAgreementFraction: 0.75,
    holdVelocityThreshold: 0.9,
    velocitySpikeToleranceMs: 200,
    velocitySpikeMinFrames: 3,
    velocityMedianWindowSize: 5,
  });

  const predB = {
    label: 'B',
    confidence: 0.92,
    source: 'bundled-static' as const,
    isWord: false,
    isDynamic: false,
    topCandidates: [
      { label: 'B', confidence: 0.92 },
      { label: 'F', confidence: 0.04 },
    ],
  };

  // Build hold cleanly for 300ms (7 frames @ 50ms)
  let t = 1000;
  let last = smoother.push(predB, { timestampMs: t, handVelocity: 0.1, handsDetected: 1 });
  for (let i = 1; i <= 6; i++) {
    t += 50;
    last = smoother.push(predB, { timestampMs: t, handVelocity: 0.1, handsDetected: 1 });
  }
  assert.equal(last.holdMs, 300);
  assert.equal(last.adjustingDuringHold, false);

  // Inject a 1-frame spike well above threshold (2.4 pw/s)
  t += 50;
  const spike1 = smoother.push(predB, { timestampMs: t, handVelocity: 2.4, handsDetected: 1 });
  assert.equal(spike1.adjustingDuringHold, false, '1-frame spike must NOT flash Adjusting, hold steady');
  assert.equal(spike1.velocityBlocked, false, '1-frame spike must NOT mark velocityBlocked');
  assert.equal(spike1.holdMs, 300, '1-frame spike must NOT reset hold timer');

  // Inject a 2nd consecutive spike (still below 3 frames & 200ms tolerance)
  t += 50;
  const spike2 = smoother.push(predB, { timestampMs: t, handVelocity: 2.2, handsDetected: 1 });
  assert.equal(spike2.adjustingDuringHold, false, '2-frame brief spike must NOT flash Adjusting');
  assert.equal(spike2.holdMs, 300, '2-frame brief spike must NOT reset hold timer');

  // Resume steady holding -> completes hold and commits B cleanly
  let committed: string | null = null;
  for (let i = 0; i < 12; i++) {
    t += 50;
    const out = smoother.push(predB, { timestampMs: t, handVelocity: 0.1, handsDetected: 1 });
    if (out.committed) {
      committed = out.committed.label;
      break;
    }
  }
  assert.equal(committed, 'B', 'Hold should recover and commit B after brief 1-2 frame jitter spikes');
});

test('Part 2: Velocity gate resets hold on sustained movement and commits neither letter during transitions', () => {
  const smoother = new TemporalSmoother({
    confidenceThreshold: 0.6,
    stabilityFrames: 8,
    cooldownFrames: 10,
    holdDurationMs: 700,
    topOneAgreementFraction: 0.75,
    holdVelocityThreshold: 0.9,
    velocitySpikeToleranceMs: 200,
    velocitySpikeMinFrames: 3,
    velocityMedianWindowSize: 5,
  });

  const predB = {
    label: 'B',
    confidence: 0.9,
    source: 'bundled-static' as const,
    isWord: false,
    isDynamic: false,
    topCandidates: [{ label: 'B', confidence: 0.9 }],
  };
  const predL = {
    label: 'L',
    confidence: 0.9,
    source: 'bundled-static' as const,
    isWord: false,
    isDynamic: false,
    topCandidates: [{ label: 'L', confidence: 0.9 }],
  };

  // Start holding B for 350ms
  let t = 2000;
  for (let i = 0; i < 8; i++) {
    smoother.push(predB, { timestampMs: t, handVelocity: 0.1, handsDetected: 1 });
    t += 50;
  }

  // Sustained movement transition from B -> L over 400ms (8 frames @ 50ms at velocity 1.8 pw/s)
  let sawAdjusting = false;
  const committedDuringTransition: string[] = [];
  for (let i = 0; i < 8; i++) {
    const p = i < 4 ? predB : predL;
    const out = smoother.push(p, { timestampMs: t, handVelocity: 1.8, handsDetected: 1 });
    if (out.adjustingDuringHold) sawAdjusting = true;
    if (out.committed) committedDuringTransition.push(out.committed.label);
    t += 50;
  }
  assert.equal(sawAdjusting, true, 'Sustained movement must trigger adjustingDuringHold and reset hold');
  assert.deepEqual(
    committedDuringTransition,
    [],
    'Transitions between two letters must commit neither letter',
  );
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

test('Part 5: summarizeWeakLettersForSelfTest returns all 10 weak letters (A,T,S,N,M,X,Q,P,R,D) with hit rates and confusions', () => {
  assert.deepEqual([...ASL_WEAK_LETTER_TARGETS], ['A', 'T', 'S', 'N', 'M', 'X', 'Q', 'P', 'R', 'D']);
  assert.equal(
    SELF_TEST_WEAK_LETTERS_DISCLAIMER,
    'Personal check from one person, not an accuracy measurement.',
  );

  const attempts: SelfTestAttemptRecord[] = [
    {
      promptId: '1',
      targetLabel: 'T',
      attemptNumber: 1,
      predictedLabel: 'N',
      confidence: 0.72,
      source: 'bundled-static',
      matched: false,
      reformedBeforeAttempt: false,
      recordedAt: '2026-12-07T00:00:00Z',
    },
    {
      promptId: '2',
      targetLabel: 'T',
      attemptNumber: 2,
      predictedLabel: 'N',
      confidence: 0.74,
      source: 'bundled-static',
      matched: false,
      reformedBeforeAttempt: true,
      recordedAt: '2026-12-07T00:00:05Z',
    },
    {
      promptId: '3',
      targetLabel: 'T',
      attemptNumber: 3,
      predictedLabel: 'T',
      confidence: 0.85,
      source: 'bundled-static',
      matched: true,
      reformedBeforeAttempt: true,
      recordedAt: '2026-12-07T00:00:10Z',
    },
    {
      promptId: '4',
      targetLabel: 'A',
      attemptNumber: 1,
      predictedLabel: 'A',
      confidence: 0.91,
      source: 'bundled-static',
      matched: true,
      reformedBeforeAttempt: true,
      recordedAt: '2026-12-07T00:00:15Z',
    },
  ];

  const rows = summarizeWeakLettersForSelfTest(attempts);
  assert.equal(rows.length, 10);
  const tRow = rows.find((r) => r.letter === 'T');
  assert.ok(tRow);
  assert.equal(tRow.attempts, 3);
  assert.equal(tRow.hits, 1);
  assert.ok(tRow.hitRate !== null && Math.abs(tRow.hitRate - 1 / 3) < 1e-6);
  assert.deepEqual(tRow.confusions, [{ predictedLabel: 'N', count: 2 }]);

  const aRow = rows.find((r) => r.letter === 'A');
  assert.ok(aRow);
  assert.equal(aRow.hitRate, 1);
  assert.deepEqual(aRow.confusions, []);

  const dRow = rows.find((r) => r.letter === 'D');
  assert.ok(dRow);
  assert.equal(dRow.attempts, 0);
  assert.equal(dRow.hitRate, null);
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






