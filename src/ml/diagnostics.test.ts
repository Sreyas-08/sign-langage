import test from 'node:test';
import assert from 'node:assert/strict';
import { appendEngineeredHandFeatures, computeHandScale, normalizeTwoHandFrame } from './normalization';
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
import { DebugTraceRecorder, replayLandmarkSequence } from './diagnostics';
import { CustomSignModelEngine } from './tfjsTrainer';
import { formatClassifierSourceLabel } from './classifierSource';
import { FIXTURE_VERIFIED_MODEL_HASH } from '../../tests/fixtures/evaluationFixtures';
import { TemporalSmoother } from './smoother';
import { generateSimulatedHandPose } from './aslClassifier';
import { AdaptivePerformanceMonitor } from './performanceMonitor';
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
import { Landmark3D, TWO_HAND_DIM } from './types';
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
