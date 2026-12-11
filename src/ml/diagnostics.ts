import { classifyDynamicWindow, classifyStaticSign } from './aslClassifier';
import {
  ConfusableGroupsConfig,
  DEFAULT_CONFUSABLE_GROUPS_CONFIG,
  applyYOverAMarginRule,
  requiresConfirmationTapForSign,
} from './confusableGroups';
import {
  SmoothedHandVelocityTracker,
  THUMB_LANDMARK_INDICES,
  ThumbLandmarkSmoother,
  applyLowVisibilityThumbGating,
  normalizeTwoHandFrame,
} from './normalization';
import { SlidingWindowBuffer, SmootherOutput, TemporalSmoother } from './smoother';
import {
  CandidateScore,
  HandednessLabel,
  Landmark3D,
  RecognitionMode,
  RecognitionPrediction,
  RecognitionSource,
  SignLanguageCode,
} from './types';

export type DebugEmittedComponent =
  | 'static-classifier'
  | 'word-heuristic'
  | 'isl-word-model'
  | 'jz-heuristic'
  | 'personal-calibration'
  | 'custom-static'
  | 'custom-dynamic'
  | 'rule-based-static';

export interface DebugTracePoint {
  index: number;
  x: number;
  y: number;
  z: number;
  visibility: number | null;
}

export interface DebugTraceSmootherState {
  candidateLabel: string | null;
  stabilityProgress: number;
  holdMs: number;
  requiredHoldMs: number;
  requiredFrames: number;
  top1Agreement: number;
  inCooldown: boolean;
  awaitingPoseExit: boolean;
  velocityBlocked: boolean;
  adjustingDuringHold: boolean;
  isConfusableGroup: boolean;
}

export interface DebugTraceEmission {
  label: string;
  confidence: number;
  component: DebugEmittedComponent;
  reason: string;
}

export interface DebugTraceFrame {
  timestamp: number;
  handVelocity: number;
  handedness: HandednessLabel;
  cameraFacing: 'user' | 'environment';
  mirrored: boolean;
  frameAspectRatio: number;
  liveAspectCorrection: boolean;
  thumbRaw: DebugTracePoint[];
  thumbSmoothed: DebugTracePoint[];
  pinkyRaw: DebugTracePoint[];
  pinkySmoothed: DebugTracePoint[];
  thumbVisibility: Array<number | null>;
  thumbGated: boolean;
  top3: CandidateScore[];
  classifierSource?: RecognitionSource;
  classifierSourceLabel?: string;
  predictError?: string | null;
  smootherState: DebugTraceSmootherState;
  emitted: DebugTraceEmission | null;
}

export interface ExportedDebugTrace {
  format: 'signspeak-debug-trace-v1';
  exportedAt: string;
  containsVideoOrImages: false;
  language: SignLanguageCode;
  recognitionMode: RecognitionMode;
  liveAspectCorrection: boolean;
  frameCount: number;
  frames: DebugTraceFrame[];
}

const PINKY_LANDMARK_INDICES = [17, 18, 19, 20] as const;

export function mapSourceToDebugComponent(
  prediction: Pick<RecognitionPrediction, 'label' | 'source' | 'isWord' | 'isDynamic'>,
  language: SignLanguageCode,
): DebugEmittedComponent {
  switch (prediction.source) {
    case 'personal-calibration':
      return 'personal-calibration';
    case 'bundled-static':
      return 'static-classifier';
    case 'bundled-dynamic':
      return language === 'ISL' ? 'isl-word-model' : 'custom-dynamic';
    case 'custom-static':
      return 'custom-static';
    case 'custom-dynamic':
      return 'custom-dynamic';
    case 'builtin-dynamic':
      return prediction.label === 'J' || prediction.label === 'Z'
        ? 'jz-heuristic'
        : 'word-heuristic';
    case 'builtin-static':
      return prediction.isWord ? 'word-heuristic' : 'rule-based-static';
    default:
      return 'static-classifier';
  }
}

function extractIndexedPoints(
  hand: Landmark3D[] | undefined,
  indices: readonly number[],
): DebugTracePoint[] {
  if (!hand || hand.length !== 21) return [];
  return indices.map((idx) => {
    const p = hand[idx];
    return {
      index: idx,
      x: Number(p.x.toFixed(5)),
      y: Number(p.y.toFixed(5)),
      z: Number(p.z.toFixed(5)),
      visibility: typeof p.visibility === 'number' ? Number(p.visibility.toFixed(4)) : null,
    };
  });
}

/**
 * On-device per-frame diagnostic trace recorder (off by default).
 * Stores zero video frames or images; landmarks are kept in a bounded in-memory ring buffer
 * only while enabled and exported only on explicit user action.
 */
export class DebugTraceRecorder {
  private frames: DebugTraceFrame[] = [];
  private readonly maxFrames: number;
  private enabled = false;

  constructor(maxFrames = 1800) {
    this.maxFrames = Math.max(60, maxFrames);
  }

  isEnabled(): boolean {
    return this.enabled;
  }

  setEnabled(next: boolean): void {
    this.enabled = next;
    if (!next) {
      this.frames = [];
    }
  }

  clear(): void {
    this.frames = [];
  }

  size(): number {
    return this.frames.length;
  }

  record(params: {
    timestamp: number;
    handVelocity: number;
    handedness: HandednessLabel;
    cameraFacing: 'user' | 'environment';
    mirrored: boolean;
    frameAspectRatio: number;
    liveAspectCorrection?: boolean;
    rawHands: Landmark3D[][];
    smoothedHands: Landmark3D[][];
    thumbGated: boolean;
    top3: CandidateScore[];
    classifierSource?: RecognitionSource;
    classifierSourceLabel?: string;
    predictError?: string | null;
    smootherOut: SmootherOutput;
    emitted: DebugTraceEmission | null;
  }): void {
    if (!this.enabled) return;

    const rawPrimary = params.rawHands[0];
    const smoothPrimary = params.smoothedHands[0];
    const thumbRaw = extractIndexedPoints(rawPrimary, THUMB_LANDMARK_INDICES);
    const thumbSmoothed = extractIndexedPoints(smoothPrimary, THUMB_LANDMARK_INDICES);
    const pinkyRaw = extractIndexedPoints(rawPrimary, PINKY_LANDMARK_INDICES);
    const pinkySmoothed = extractIndexedPoints(smoothPrimary, PINKY_LANDMARK_INDICES);

    const frame: DebugTraceFrame = {
      timestamp: Math.round(params.timestamp),
      handVelocity: Number(params.handVelocity.toFixed(4)),
      handedness: params.handedness,
      cameraFacing: params.cameraFacing,
      mirrored: params.mirrored,
      frameAspectRatio: Number(params.frameAspectRatio.toFixed(4)),
      liveAspectCorrection: params.liveAspectCorrection ?? true,
      thumbRaw,
      thumbSmoothed,
      pinkyRaw,
      pinkySmoothed,
      thumbVisibility: thumbRaw.map((p) => p.visibility),
      thumbGated: params.thumbGated,
      top3: params.top3.slice(0, 3).map((c) => ({
        label: c.label,
        confidence: Number(c.confidence.toFixed(4)),
      })),
      ...(params.classifierSource !== undefined ? { classifierSource: params.classifierSource } : {}),
      ...(params.classifierSourceLabel !== undefined
        ? { classifierSourceLabel: params.classifierSourceLabel }
        : {}),
      ...(params.predictError !== undefined ? { predictError: params.predictError } : {}),
      smootherState: {
        candidateLabel: params.smootherOut.candidateLabel,
        stabilityProgress: Number(params.smootherOut.stabilityProgress.toFixed(3)),
        holdMs: Math.round(params.smootherOut.holdMs),
        requiredHoldMs: Math.round(params.smootherOut.requiredHoldMs),
        requiredFrames: params.smootherOut.requiredFrames,
        top1Agreement: Number(params.smootherOut.top1Agreement.toFixed(3)),
        inCooldown: params.smootherOut.inCooldown,
        awaitingPoseExit: params.smootherOut.awaitingPoseExit,
        velocityBlocked: params.smootherOut.velocityBlocked,
        adjustingDuringHold: params.smootherOut.adjustingDuringHold,
        isConfusableGroup: params.smootherOut.isConfusableGroup,
      },
      emitted: params.emitted,
    };

    this.frames.push(frame);
    if (this.frames.length > this.maxFrames) {
      this.frames.shift();
    }
  }

  getFrames(): ReadonlyArray<DebugTraceFrame> {
    return this.frames;
  }

  exportJson(
    language: SignLanguageCode,
    recognitionMode: RecognitionMode,
    liveAspectCorrection = true,
  ): ExportedDebugTrace {
    return {
      format: 'signspeak-debug-trace-v1',
      exportedAt: new Date().toISOString(),
      containsVideoOrImages: false,
      language,
      recognitionMode,
      liveAspectCorrection,
      frameCount: this.frames.length,
      frames: this.frames.map((f) => ({ ...f })),
    };
  }
}

export interface ReplayInputFrame {
  timestampMs: number;
  hands: Landmark3D[][];
  handedness?: HandednessLabel;
  trueLabel?: string;
}

export interface ReplayPipelineOptions {
  language?: SignLanguageCode;
  recognitionMode?: RecognitionMode;
  cameraFacing?: 'user' | 'environment';
  mirrored?: boolean;
  frameWidth?: number;
  frameHeight?: number;
  applyAspectRatioCorrection?: boolean;
  confidenceThreshold?: number;
  stabilityFrames?: number;
  holdDurationMs?: number;
  topOneAgreementFraction?: number;
  holdVelocityThreshold?: number;
  velocitySpikeToleranceMs?: number;
  velocitySpikeMinFrames?: number;
  velocityMedianWindowSize?: number;
  confusableHoldMultiplier?: number;
  confusableMarginThreshold?: number;
  requirePoseExitForRepeat?: boolean;
  repeatExitVelocityThreshold?: number;
  repeatExitHandLostMs?: number;
  cooldownFrames?: number;
  enableDynamicSigns?: boolean;
  confirmExperimentalDynamicLetters?: boolean;
  enableThumbSmoothing?: boolean;
  thumbSmoothingAlpha?: number;
  enableLowVisibilityThumbGating?: boolean;
  thumbVisibilityThreshold?: number;
  yOverAMargin?: number;
  confusableConfig?: ConfusableGroupsConfig;
  /** Optional static classifier (e.g., bundled TF.js asl-static-v4); falls back to rule-based if omitted */
  staticClassifier?: (vec126: number[], hands: Landmark3D[][]) => RecognitionPrediction | null;
  /** Optional dynamic sequence classifier (e.g., bundled ISL word model) */
  dynamicClassifier?: (sequence: number[][]) => RecognitionPrediction | null;
}

export interface ReplayEmittedEvent {
  frameIndex: number;
  timestampMs: number;
  trueLabel?: string;
  label: string;
  confidence: number;
  component: DebugEmittedComponent;
  source: RecognitionSource;
  handVelocity: number;
  pendingConfirmation: boolean;
  reason: string;
}

export interface ReplayPipelineResult {
  transcript: string[];
  events: ReplayEmittedEvent[];
  trace: DebugTraceFrame[];
}

/**
 * Replays a recorded or synthetic landmark sequence through the full SignSpeak recognition
 * pipeline (aspect-ratio correction, thumb smoothing, optional low-visibility gating,
 * static + dynamic classifiers, Y-over-A margin rule, word-mode suppression, and TemporalSmoother).
 * Supports both Left/Right hands and front/back camera configurations.
 */
export function replayLandmarkSequence(
  frames: ReadonlyArray<ReplayInputFrame>,
  options: ReplayPipelineOptions = {},
): ReplayPipelineResult {
  const language: SignLanguageCode = options.language ?? 'ASL';
  const recognitionMode: RecognitionMode = options.recognitionMode ?? 'letters';
  const cameraFacing = options.cameraFacing ?? 'user';
  const mirrored = options.mirrored ?? (cameraFacing === 'user');
  const frameWidth = options.frameWidth ?? 640;
  const frameHeight = options.frameHeight ?? 480;
  const applyAspect = options.applyAspectRatioCorrection ?? true;
  const frameAspectRatio = applyAspect && frameHeight > 0 ? frameWidth / frameHeight : 1;
  const confidenceThreshold = options.confidenceThreshold ?? 0.68;
  const enableDynamicSigns = options.enableDynamicSigns ?? true;
  const confirmExperimentalDynamicLetters = options.confirmExperimentalDynamicLetters ?? true;
  const enableThumbSmoothing = options.enableThumbSmoothing ?? true;
  const thumbSmoothingAlpha = options.thumbSmoothingAlpha ?? 0.6;
  const enableLowVis = options.enableLowVisibilityThumbGating ?? false;
  const thumbVisThreshold = options.thumbVisibilityThreshold ?? 0.5;
  const yOverAMargin = options.yOverAMargin ?? 0.15;

  const thumbSmoother = new ThumbLandmarkSmoother(thumbSmoothingAlpha);
  const velocityTracker = new SmoothedHandVelocityTracker(0.45);
  const windowBuf = new SlidingWindowBuffer(30);
  const effectiveHoldVel = options.holdVelocityThreshold ?? 0.9;
  const smoother = new TemporalSmoother({
    confidenceThreshold,
    stabilityFrames: options.stabilityFrames ?? 10,
    holdDurationMs: options.holdDurationMs ?? 700,
    topOneAgreementFraction: options.topOneAgreementFraction ?? 0.75,
    holdVelocityThreshold: effectiveHoldVel,
    velocitySpikeToleranceMs: options.velocitySpikeToleranceMs,
    velocitySpikeMinFrames: options.velocitySpikeMinFrames,
    velocityMedianWindowSize: options.velocityMedianWindowSize,
    confusableHoldMultiplier: options.confusableHoldMultiplier ?? 1.5,
    confusableMarginThreshold: options.confusableMarginThreshold ?? 0.18,
    requirePoseExitForRepeat: options.requirePoseExitForRepeat ?? true,
    repeatExitVelocityThreshold: options.repeatExitVelocityThreshold ?? 1.15,
    repeatExitHandLostMs: options.repeatExitHandLostMs ?? 350,
    cooldownFrames: options.cooldownFrames ?? 36,
    confusableConfig: options.confusableConfig ?? DEFAULT_CONFUSABLE_GROUPS_CONFIG,
  });
  const recorder = new DebugTraceRecorder(Math.max(1800, frames.length + 10));
  recorder.setEnabled(true);

  const transcript: string[] = [];
  const events: ReplayEmittedEvent[] = [];

  let prevTs: number | null = null;
  let stableStaticFrames = 0;
  let lastStaticLabel: string | null = null;

  for (let i = 0; i < frames.length; i++) {
    const fr = frames[i];
    const rawHands = fr.hands;
    const handedness: HandednessLabel = fr.handedness ?? 'Right';

    const smoothedHands = thumbSmoother.smoothHands(rawHands, enableThumbSmoothing);

    let thumbGated = false;
    const processedHands = smoothedHands.map((h) => {
      const gate = applyLowVisibilityThumbGating(h, thumbVisThreshold, enableLowVis);
      if (gate.gated) thumbGated = true;
      return gate.landmarks;
    });

    const dtMs = prevTs !== null ? Math.max(1, fr.timestampMs - prevTs) : 33;
    const handVelocity = velocityTracker.update(processedHands, dtMs, frameAspectRatio);
    prevTs = fr.timestampMs;

    let rawPrediction: RecognitionPrediction | null = null;
    let marginRuleApplied = false;

    if (processedHands.length > 0) {
      const vec126 = normalizeTwoHandFrame(processedHands, frameAspectRatio);
      const wrist = processedHands[0][0];
      windowBuf.push({
        features: vec126,
        wristPos: { x: wrist.x, y: wrist.y, z: wrist.z },
        handCount: processedHands.length,
        timestamp: fr.timestampMs,
      });

      // 1. Evaluate static classifier first so we know if user is holding a stable letter
      let staticPred: RecognitionPrediction | null = null;
      if (options.staticClassifier) {
        staticPred = options.staticClassifier(vec126, processedHands);
      } else {
        staticPred = classifyStaticSign(processedHands, language, {
          recognitionMode,
          frameAspectRatio,
        });
      }

      if (language === 'ASL' && staticPred) {
        const marg = applyYOverAMarginRule(staticPred, yOverAMargin);
        staticPred = marg.prediction;
        marginRuleApplied = marg.applied;
      }

      if (
        staticPred &&
        !staticPred.isWord &&
        staticPred.confidence >= confidenceThreshold &&
        handVelocity <= effectiveHoldVel
      ) {
        stableStaticFrames = staticPred.label === lastStaticLabel ? stableStaticFrames + 1 : 1;
        lastStaticLabel = staticPred.label;
      } else {
        stableStaticFrames = 0;
        lastStaticLabel = null;
      }

      // 2. Dynamic / word classifier
      if (enableDynamicSigns && options.dynamicClassifier && windowBuf.isFull()) {
        const dynModelPred = options.dynamicClassifier(windowBuf.toFeatureMatrix());
        if (dynModelPred && dynModelPred.confidence >= confidenceThreshold) {
          rawPrediction = dynModelPred;
        }
      }

      if (!rawPrediction && enableDynamicSigns && windowBuf.size() >= 18) {
        const suppressWords = stableStaticFrames >= 4;
        const dynHeuristic = classifyDynamicWindow(windowBuf.getFrames(), processedHands, language, {
          recognitionMode,
          suppressWords,
          frameAspectRatio,
        });
        if (dynHeuristic) {
          rawPrediction = dynHeuristic;
        }
      }

      if (!rawPrediction) {
        rawPrediction = staticPred;
      }
    } else {
      stableStaticFrames = 0;
      lastStaticLabel = null;
      windowBuf.clear();
    }

    const smootherOut = smoother.push(rawPrediction, {
      timestampMs: fr.timestampMs,
      handVelocity,
      handsDetected: processedHands.length,
    });

    let emitted: DebugTraceEmission | null = null;
    if (smootherOut.committed) {
      const comm = smootherOut.committed;
      const component = mapSourceToDebugComponent(comm, language);
      const pendingConfirmation = requiresConfirmationTapForSign({
        label: comm.label,
        language,
        confirmExperimentalDynamicLetters,
      });
      const reasonParts = [
        `hold=${Math.round(smootherOut.holdMs)}ms`,
        `vel=${handVelocity.toFixed(2)}/s`,
        `conf=${(comm.confidence * 100).toFixed(0)}%`,
      ];
      if (marginRuleApplied) reasonParts.push('y-over-a-margin');
      if (pendingConfirmation) reasonParts.push('awaiting-confirm-tap');
      const reason = reasonParts.join(', ');

      emitted = {
        label: comm.label,
        confidence: comm.confidence,
        component,
        reason,
      };

      events.push({
        frameIndex: i,
        timestampMs: fr.timestampMs,
        trueLabel: fr.trueLabel,
        label: comm.label,
        confidence: comm.confidence,
        component,
        source: comm.source,
        handVelocity,
        pendingConfirmation,
        reason,
      });

      if (!pendingConfirmation) {
        transcript.push(comm.label);
      }
    }

    const top3: CandidateScore[] = rawPrediction
      ? (rawPrediction.topCandidates && rawPrediction.topCandidates.length > 0
          ? rawPrediction.topCandidates
          : [{ label: rawPrediction.label, confidence: rawPrediction.confidence }]
        ).slice(0, 3)
      : [];

    recorder.record({
      timestamp: fr.timestampMs,
      handVelocity,
      handedness,
      cameraFacing,
      mirrored,
      frameAspectRatio,
      liveAspectCorrection: applyAspect,
      rawHands,
      smoothedHands: processedHands,
      thumbGated,
      top3,
      smootherOut,
      emitted,
    });
  }

  return {
    transcript,
    events,
    trace: [...recorder.getFrames()],
  };
}

/**
 * Returns a short, human-readable explanation of what the gated TemporalSmoother pipeline
 * is currently doing or blocking on (used by Raw Mode side-by-side diagnostics).
 */
export function describeGatedPipelineStatus(params: {
  handsDetected: number;
  rawPrediction: RecognitionPrediction | null;
  smootherOut: SmootherOutput;
  needsConfirmTap?: boolean;
}): string {
  const { handsDetected, rawPrediction, smootherOut, needsConfirmTap } = params;
  if (handsDetected === 0) return 'no-hand';
  if (smootherOut.committed) {
    return needsConfirmTap ? `confirm-tap(${smootherOut.committed.label})` : `committed(${smootherOut.committed.label})`;
  }
  if (!rawPrediction) return 'no-raw-prediction';
  if (smootherOut.velocityBlocked || smootherOut.adjustingDuringHold) return 'velocity-blocked';
  if (smootherOut.awaitingPoseExit) return 'pose-exit-lock';
  if (smootherOut.inCooldown) return 'cooldown';
  if (smootherOut.showAveragedChips) return smootherOut.averagedChipReason;
  if (smootherOut.holdMs > 0) {
    return `holding(${Math.round(smootherOut.holdMs)}/${Math.round(smootherOut.requiredHoldMs)}ms)`;
  }
  return 'waiting';
}

