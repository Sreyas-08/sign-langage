export const WALKTHROUGH_TOTAL_FRAMES = 60;
export const WALKTHROUGH_BASE_TICK_MS = 45;
export const WALKTHROUGH_FRAME_STEP = 5;

export type PlaybackSpeed = 0.25 | 0.5 | 1;

export const PLAYBACK_SPEED_OPTIONS: ReadonlyArray<PlaybackSpeed> = [0.25, 0.5, 1];

export interface WalkthroughPlaybackState {
  isPlaying: boolean;
  speed: PlaybackSpeed;
  stepByStepMode: boolean;
  frameIndex: number;
  frameAccumulatorMs: number;
  virtualTimeMs: number;
}

export function createInitialPlaybackState(): WalkthroughPlaybackState {
  return {
    isPlaying: true,
    speed: 1,
    stepByStepMode: false,
    frameIndex: 0,
    frameAccumulatorMs: 0,
    virtualTimeMs: 0,
  };
}

export function getTickIntervalMs(speed: PlaybackSpeed): number {
  return WALKTHROUGH_BASE_TICK_MS / speed;
}

export function formatPlaybackSpeedLabel(speed: PlaybackSpeed): string {
  if (speed === 0.25) return '0.25×';
  if (speed === 0.5) return '0.5×';
  return '1×';
}

/**
 * Advances the walkthrough animation clock by `deltaMs` (real elapsed ms).
 * - Scales both frame progression and overlay animation time (`virtualTimeMs`) by `speed`.
 * - Freezes cleanly when paused or in Step-by-Step mode so learners can inspect exact frames.
 */
export function advancePlaybackClock(
  state: WalkthroughPlaybackState,
  deltaMs: number,
): WalkthroughPlaybackState {
  if (!state.isPlaying || state.stepByStepMode || deltaMs <= 0) {
    return state;
  }

  const clampedDelta = Math.min(250, deltaMs);
  const tickInterval = getTickIntervalMs(state.speed);
  let accumulator = state.frameAccumulatorMs + clampedDelta;
  let frameIndex = state.frameIndex;

  if (accumulator >= tickInterval) {
    const steps = Math.floor(accumulator / tickInterval);
    frameIndex = (frameIndex + steps) % WALKTHROUGH_TOTAL_FRAMES;
    accumulator -= steps * tickInterval;
  }

  return {
    ...state,
    frameIndex,
    frameAccumulatorMs: accumulator,
    virtualTimeMs: state.virtualTimeMs + clampedDelta * state.speed,
  };
}

/**
 * Steps the walkthrough animation forward or backward by `deltaFrames` with wraparound,
 * automatically pausing continuous playback so the learner can examine the chosen frame.
 */
export function stepPlaybackFrame(
  state: WalkthroughPlaybackState,
  deltaFrames: number,
): WalkthroughPlaybackState {
  const nextFrame =
    ((state.frameIndex + deltaFrames) % WALKTHROUGH_TOTAL_FRAMES + WALKTHROUGH_TOTAL_FRAMES) %
    WALKTHROUGH_TOTAL_FRAMES;
  return {
    ...state,
    isPlaying: false,
    frameIndex: nextFrame,
    frameAccumulatorMs: 0,
    virtualTimeMs: nextFrame * WALKTHROUGH_BASE_TICK_MS,
  };
}

/**
 * Scrubs directly to a specific animation frame (`0 .. WALKTHROUGH_TOTAL_FRAMES - 1`),
 * pausing continuous playback so the scrubbed frame stays locked in view.
 */
export function setPlaybackFrame(
  state: WalkthroughPlaybackState,
  targetFrame: number,
): WalkthroughPlaybackState {
  const clamped = Math.max(
    0,
    Math.min(WALKTHROUGH_TOTAL_FRAMES - 1, Math.round(targetFrame)),
  );
  return {
    ...state,
    isPlaying: false,
    frameIndex: clamped,
    frameAccumulatorMs: 0,
    virtualTimeMs: clamped * WALKTHROUGH_BASE_TICK_MS,
  };
}

/**
 * One-tap Slow-Motion toggle: flips between normal speed (1x) and half-speed slow motion (0.5x).
 * If already in slow motion (0.5x or 0.25x), returns to 1x normal speed.
 */
export function toggleSlowMotion(state: WalkthroughPlaybackState): WalkthroughPlaybackState {
  const nextSpeed: PlaybackSpeed = state.speed < 1 ? 1 : 0.5;
  return {
    ...state,
    speed: nextSpeed,
    frameAccumulatorMs: 0,
  };
}

export function setPlaybackSpeed(
  state: WalkthroughPlaybackState,
  speed: PlaybackSpeed,
): WalkthroughPlaybackState {
  return {
    ...state,
    speed,
    frameAccumulatorMs: 0,
  };
}

/**
 * Toggles Play/Pause. Pressing Play while in Step-by-Step mode exits Step-by-Step mode
 * so continuous playback immediately resumes.
 */
export function togglePlayPause(state: WalkthroughPlaybackState): WalkthroughPlaybackState {
  if (!state.isPlaying || state.stepByStepMode) {
    return {
      ...state,
      isPlaying: true,
      stepByStepMode: false,
      frameAccumulatorMs: 0,
    };
  }
  return {
    ...state,
    isPlaying: false,
    frameAccumulatorMs: 0,
  };
}

/**
 * Toggles Step-by-Step learning mode:
 * - Enabling pauses continuous motion on the current frame for deliberate step/frame study.
 * - Disabling resumes smooth continuous playback.
 */
export function toggleStepByStepMode(
  state: WalkthroughPlaybackState,
  keyFrameOnEnable?: number,
): WalkthroughPlaybackState {
  if (!state.stepByStepMode) {
    const nextFrame =
      typeof keyFrameOnEnable === 'number'
        ? Math.max(0, Math.min(WALKTHROUGH_TOTAL_FRAMES - 1, Math.round(keyFrameOnEnable)))
        : state.frameIndex;
    return {
      ...state,
      stepByStepMode: true,
      isPlaying: false,
      frameIndex: nextFrame,
      frameAccumulatorMs: 0,
      virtualTimeMs: nextFrame * WALKTHROUGH_BASE_TICK_MS,
    };
  }
  return {
    ...state,
    stepByStepMode: false,
    isPlaying: true,
    frameAccumulatorMs: 0,
  };
}

/**
 * Maps a walkthrough step index to a representative keyframe in the 60-frame cycle so jumping
 * between formation steps in Step-by-Step mode previews that distinct phase of the sign.
 */
export function getKeyFrameForStep(
  stepIndex: number,
  totalSteps: number,
  totalFrames: number = WALKTHROUGH_TOTAL_FRAMES,
): number {
  if (totalSteps <= 1 || stepIndex <= 0) return 0;
  const clampedStep = Math.max(0, Math.min(totalSteps - 1, stepIndex));
  return Math.round((clampedStep / totalSteps) * totalFrames) % totalFrames;
}
