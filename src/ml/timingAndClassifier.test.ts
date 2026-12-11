import test from 'node:test';
import assert from 'node:assert/strict';
import { computeNextMonotonicTimestamp } from './handTracker';
import { SlidingWindowBuffer } from './smoother';
import { resolveActiveClassifierState } from './classifierSource';
import { TWO_HAND_DIM } from './types';

test('computeNextMonotonicTimestamp guarantees strictly increasing timestamps across camera restarts, switches, and resumes', () => {
  let lastTs = -1;
  // Normal stream frames
  for (const raw of [100, 133.4, 166.7, 200]) {
    const next = computeNextMonotonicTimestamp(raw, lastTs);
    assert.ok(next > lastTs, `expected ${next} > ${lastTs}`);
    lastTs = next;
  }

  // Camera restart / tab resume supplies an equal, backward, or NaN timestamp
  for (const raw of [200, 150, 0, -10, Number.NaN]) {
    const next = computeNextMonotonicTimestamp(raw, lastTs);
    assert.ok(next > lastTs, `expected strictly increasing timestamp after reset (${raw} -> ${next} > ${lastTs})`);
    lastTs = next;
  }

  // Later monotonic frame catches up cleanly
  const resumed = computeNextMonotonicTimestamp(5000, lastTs);
  assert.equal(resumed, 5000);
});

test('SlidingWindowBuffer.toTimeNormalizedFeatureMatrix builds consistent 30-frame windows across 30, 24, and 15 fps', () => {
  function recordLinearMotion(fps: number): number[][] {
    const buf = new SlidingWindowBuffer(30);
    const totalDuration = 1200;
    const frameCount = Math.round((totalDuration / 1000) * fps);
    for (let k = 0; k <= frameCount; k++) {
      const t = (k / frameCount) * totalDuration;
      const val = t / 1000;
      const vec = new Array<number>(TWO_HAND_DIM).fill(0);
      vec[0] = val;
      vec[1] = val * 2;
      buf.push({
        features: vec,
        wristPos: { x: val, y: 0.5, z: 0 },
        handCount: 1,
        timestamp: t,
      });
    }
    assert.equal(buf.hasEnoughDuration(600, 9), true, `expected hasEnoughDuration at ${fps} fps`);
    return buf.toTimeNormalizedFeatureMatrix(1000, 30);
  }

  const w30 = recordLinearMotion(30);
  const w24 = recordLinearMotion(24);
  const w15 = recordLinearMotion(15);

  assert.equal(w30.length, 30);
  assert.equal(w24.length, 30);
  assert.equal(w15.length, 30);

  // Every resampled frame across 30, 24, and 15 fps should match closely over the 1000ms window
  for (let i = 0; i < 30; i++) {
    assert.ok(
      Math.abs(w30[i][0] - w24[i][0]) < 0.02,
      `frame ${i}: 30fps (${w30[i][0]}) vs 24fps (${w24[i][0]}) diverged`,
    );
    assert.ok(
      Math.abs(w30[i][0] - w15[i][0]) < 0.02,
      `frame ${i}: 30fps (${w30[i][0]}) vs 15fps (${w15[i][0]}) diverged`,
    );
  }
});

test('resolveActiveClassifierState shows missing-model banner on load failure, hash mismatch, predict failure, and geometric fallback', () => {
  const base = {
    language: 'ASL' as const,
    bundledStaticMeta: { version: '5.0.0' },
    bundledStaticLoadAttempted: true,
    bundledStaticLoadError: null,
    bundledStaticHashMismatch: false,
    bundledDynamicMeta: null,
    bundledDynamicHashVerified: false,
    useCustomModels: false,
    hasCustomStatic: false,
    hasCustomDynamic: false,
    personalCalibrationActive: false,
    lastPredictionSource: 'bundled-static' as const,
    lastPredictError: null,
  };

  // Healthy bundled v5 -> no banner
  const healthy = resolveActiveClassifierState(base);
  assert.equal(healthy.showMissingModelBanner, false);
  assert.equal(healthy.activeSourceLabel, 'Bundled model v5.0.0');

  // 1. Load failure
  const loadFail = resolveActiveClassifierState({
    ...base,
    bundledStaticMeta: null,
    bundledStaticLoadError: 'HTTP 404',
  });
  assert.equal(loadFail.showMissingModelBanner, true);
  assert.ok(loadFail.missingModelBannerDetail?.includes('HTTP 404'));

  // 2. Hash mismatch
  const hashFail = resolveActiveClassifierState({
    ...base,
    bundledStaticHashMismatch: true,
  });
  assert.equal(hashFail.showMissingModelBanner, true);
  assert.ok(hashFail.missingModelBannerDetail?.includes('SHA-256 hash mismatch'));

  // 3. Predict failure
  const predictFail = resolveActiveClassifierState({
    ...base,
    lastPredictError: 'Tensor shape mismatch',
  });
  assert.equal(predictFail.showMissingModelBanner, true);
  assert.ok(predictFail.missingModelBannerDetail?.includes('Tensor shape mismatch'));

  // 4. Geometric fallback producing letters
  const fallbackLive = resolveActiveClassifierState({
    ...base,
    lastPredictionSource: 'builtin-static',
  });
  assert.equal(fallbackLive.showMissingModelBanner, true);
  assert.equal(fallbackLive.isFallbackProducingLetters, true);
  assert.equal(fallbackLive.activeSourceLabel, 'Geometric fallback (unreliable)');

  // 5. Override notice when Teach model or calibration overrides bundled v5
  const teachOverride = resolveActiveClassifierState({
    ...base,
    useCustomModels: true,
    hasCustomStatic: true,
    lastPredictionSource: 'custom-static',
  });
  assert.equal(teachOverride.showMissingModelBanner, false);
  assert.ok(teachOverride.overrideNotice?.includes('Your Teach model is overriding'));
});
