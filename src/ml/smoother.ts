import {
  CandidateChipReason,
  ConfusableGroupsConfig,
  DEFAULT_CONFUSABLE_GROUPS_CONFIG,
  findSharedConfusableGroup,
  getRequiredStabilityFrames,
  isInConfusableGroup,
} from './confusableGroups';
import {
  CandidateScore,
  DEFAULT_WINDOW_SIZE,
  RecognitionPrediction,
  TWO_HAND_DIM,
} from './types';

export interface SmootherConfig {
  confidenceThreshold: number;
  stabilityFrames: number;
  cooldownFrames: number;
  /** Minimum continuous still-hold time (ms) before committing when timestamps are provided (default 1000ms) */
  holdDurationMs?: number;
  /** Required fraction of frames in the hold window agreeing on the averaged top-1 label (default 0.80) */
  topOneAgreementFraction?: number;
  /** Maximum hand velocity (palm-widths/sec) allowed during a still hold (default 0.48) */
  holdVelocityThreshold?: number;
  /** Sustained duration (ms) hand velocity must stay above threshold before resetting a hold (default 200ms) */
  velocitySpikeToleranceMs?: number;
  /** Minimum consecutive high-velocity frames required alongside velocitySpikeToleranceMs (default 3) */
  velocitySpikeMinFrames?: number;
  /** Short rolling window size for median velocity fallback check (default 5 frames) */
  velocityMedianWindowSize?: number;
  /** Multiplier applied to hold time and frames for confusable-group letters (default 1.5) */
  confusableHoldMultiplier?: number;
  /** Minimum averaged probability gap (p1 - p2) required between confusable peers before committing (default 0.20) */
  confusableMarginThreshold?: number;
  /** Require hand to leave pose before repeating the same label (default true) */
  requirePoseExitForRepeat?: boolean;
  /** Velocity spike (palm-widths/sec) that counts as leaving the held pose (default 0.85) */
  repeatExitVelocityThreshold?: number;
  /** Hand-lost duration (ms) that counts as leaving the held pose (default 350ms) */
  repeatExitHandLostMs?: number;
  /** Minimum per-frame confidence for adaptive tentative chip surfacing (default 0.45) */
  tentativeConfidenceThreshold?: number;
  /** Consecutive frames with the same raw top-1 needed to surface tentative tap-to-accept chips (default 5) */
  tentativeMinFrames?: number;
  confusableConfig?: ConfusableGroupsConfig;
}

export interface SmootherFrameContext {
  timestampMs?: number;
  handVelocity?: number;
  handsDetected?: number;
}

export interface SmootherOutput {
  /** Newly committed sign when averaged probability, agreement, and stillness gates pass, else null */
  committed: RecognitionPrediction | null;
  /** Currently tracked candidate label (averaged top-1 while holding still) */
  candidateLabel: string | null;
  /** Progress toward commitment in [0, 1] */
  stabilityProgress: number;
  /** True while waiting for repeat cooldown or pose-exit lock after committing a sign */
  inCooldown: boolean;
  /** True when the same label is locked until the hand leaves the pose */
  awaitingPoseExit: boolean;
  /** True when the current frame was blocked because hand velocity exceeded holdVelocityThreshold */
  velocityBlocked: boolean;
  /** True when the hand moved during a hold so UI can prompt "Adjusting, hold steady" */
  adjustingDuringHold: boolean;
  /** Continuous still-hold duration accumulated for the active hold window (ms) */
  holdMs: number;
  /** Required still-hold duration for the active candidate (ms) */
  requiredHoldMs: number;
  /** Effective frames required for the active candidate */
  requiredFrames: number;
  /** True when the active candidate belongs to a configured confusable group */
  isConfusableGroup: boolean;
  /** Fraction [0, 1] of frames in the hold window whose single-frame top-1 equals averaged top-1 */
  top1Agreement: number;
  /** Top-3 averaged class candidates across the current hold window */
  averagedTopCandidates: CandidateScore[];
  /** True when the hold window completed without meeting confidence/agreement/margin, so top-3 chips should show */
  showAveragedChips: boolean;
  /** Why averaged chips are shown when hold completed without committing */
  averagedChipReason: CandidateChipReason;
  /** Confusable group name if averagedChipReason === 'confusable-margin' */
  averagedGroupName: string | null;
  /** Adaptive tentative chip flag: true when top-1 stays steady >= tentativeMinFrames above tentativeConfidenceThreshold without committing */
  showTentativeChips?: boolean;
  /** Top-3 tentative candidate chips for immediate tap-to-accept when full auto-commit has not fired */
  tentativeTopCandidates?: CandidateScore[];
}

interface HoldWindowEntry {
  timestampMs: number | null;
  top1Label: string;
  probabilities: Record<string, number>;
  prediction: RecognitionPrediction;
}

interface AveragedWindowSummary {
  topCandidates: CandidateScore[];
  averagedMap: Record<string, number>;
  top1: CandidateScore | null;
  top2: CandidateScore | null;
  top1Agreement: number;
  representativePrediction: RecognitionPrediction | null;
}

function extractFrameDistribution(prediction: RecognitionPrediction): Record<string, number> {
  if (prediction.classProbabilities && Object.keys(prediction.classProbabilities).length > 0) {
    return { ...prediction.classProbabilities };
  }
  const dist: Record<string, number> = {};
  if (prediction.topCandidates && prediction.topCandidates.length > 0) {
    for (const c of prediction.topCandidates) {
      if (c.label) {
        dist[c.label] = Math.max(dist[c.label] ?? 0, c.confidence);
      }
    }
  }
  dist[prediction.label] = Math.max(dist[prediction.label] ?? 0, prediction.confidence);
  return dist;
}

function summarizeHoldWindow(window: readonly HoldWindowEntry[]): AveragedWindowSummary {
  if (window.length === 0) {
    return {
      topCandidates: [],
      averagedMap: {},
      top1: null,
      top2: null,
      top1Agreement: 0,
      representativePrediction: null,
    };
  }

  const sums: Record<string, number> = {};
  const n = window.length;
  for (const entry of window) {
    for (const [label, prob] of Object.entries(entry.probabilities)) {
      sums[label] = (sums[label] ?? 0) + prob;
    }
  }

  const averagedMap: Record<string, number> = {};
  const ranked: CandidateScore[] = [];
  for (const [label, total] of Object.entries(sums)) {
    const avg = total / n;
    averagedMap[label] = avg;
    ranked.push({ label, confidence: avg });
  }
  ranked.sort((a, b) => b.confidence - a.confidence);

  const top1 = ranked[0] ?? null;
  const top2 = ranked[1] ?? null;
  let agreeCount = 0;
  let representativePrediction: RecognitionPrediction | null = window[n - 1].prediction;
  if (top1) {
    for (let i = 0; i < n; i++) {
      if (window[i].top1Label === top1.label) {
        agreeCount += 1;
        representativePrediction = window[i].prediction;
      }
    }
  }

  return {
    topCandidates: ranked.slice(0, 3),
    averagedMap,
    top1,
    top2,
    top1Agreement: top1 ? agreeCount / n : 0,
    representativePrediction,
  };
}

function computeMedian(values: readonly number[]): number {
  if (values.length === 0) return 0;
  const sorted = [...values].sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  if (sorted.length % 2 === 1) return sorted[mid];
  return (sorted[mid - 1] + sorted[mid]) / 2;
}

/**
 * Prevents flicker, mid-transition stray commits, and accidental duplicate commits:
 * - Collects full class probabilities across frames while the hand is still.
 * - Commits only when:
 *     (a) averaged top-1 probability >= confidenceThreshold,
 *     (b) the same label is single-frame top-1 in >= topOneAgreementFraction of frames (default 80%),
 *     (c) confusable peers exceed confusableMarginThreshold, and
 *     (d) hand velocity stays <= holdVelocityThreshold for holdDurationMs.
 * - If hold time finishes without meeting those checks, does NOT commit and exposes top-3 averaged chips.
 * - Applies identically to static letters and ISL/dynamic word outputs.
 */
export class TemporalSmoother {
  private config: Required<SmootherConfig>;
  private holdWindow: HoldWindowEntry[] = [];
  private candidateLabel: string | null = null;
  private holdMs = 0;
  private lastTimestampMs: number | null = null;
  private lastCommittedLabel: string | null = null;
  private awaitingPoseExitForLabel: string | null = null;
  private otherCandidateFrames = 0;
  private cooldownRemaining = 0;
  private emptyFrames = 0;
  private emptyDurationMs = 0;
  private lastRequiredFrames: number;
  private lastRequiredHoldMs: number;
  private tentativeLabel: string | null = null;
  private tentativeStreak = 0;
  private highVelocityFrames = 0;
  private highVelocityMs = 0;
  private recentVelocities: number[] = [];

  constructor(config?: Partial<SmootherConfig>) {
    const confusableConfig = config?.confusableConfig ?? DEFAULT_CONFUSABLE_GROUPS_CONFIG;
    const baseStability = Math.max(1, config?.stabilityFrames ?? 14);
    const holdDurationMs = Math.max(0, config?.holdDurationMs ?? 1000);
    this.config = {
      confidenceThreshold: config?.confidenceThreshold ?? 0.72,
      stabilityFrames: baseStability,
      cooldownFrames: Math.max(0, config?.cooldownFrames ?? 36),
      holdDurationMs,
      topOneAgreementFraction: Math.min(1, Math.max(0.5, config?.topOneAgreementFraction ?? 0.8)),
      holdVelocityThreshold: Math.max(0.05, config?.holdVelocityThreshold ?? 0.48),
      velocitySpikeToleranceMs: Math.max(0, config?.velocitySpikeToleranceMs ?? 200),
      velocitySpikeMinFrames: Math.max(1, Math.floor(config?.velocitySpikeMinFrames ?? 3)),
      velocityMedianWindowSize: Math.max(1, Math.floor(config?.velocityMedianWindowSize ?? 5)),
      confusableHoldMultiplier: Math.max(
        1,
        config?.confusableHoldMultiplier ?? confusableConfig.stabilityMultiplier,
      ),
      confusableMarginThreshold: Math.max(
        0,
        config?.confusableMarginThreshold ?? confusableConfig.topTwoMarginThreshold,
      ),
      requirePoseExitForRepeat: config?.requirePoseExitForRepeat ?? true,
      repeatExitVelocityThreshold: Math.max(0.1, config?.repeatExitVelocityThreshold ?? 0.85),
      repeatExitHandLostMs: Math.max(50, config?.repeatExitHandLostMs ?? 350),
      tentativeConfidenceThreshold: Math.max(0.2, Math.min(0.9, config?.tentativeConfidenceThreshold ?? 0.45)),
      tentativeMinFrames: Math.max(2, config?.tentativeMinFrames ?? 5),
      confusableConfig,
    };
    this.lastRequiredFrames = baseStability;
    this.lastRequiredHoldMs = holdDurationMs;
  }

  updateConfig(partial: Partial<SmootherConfig>): void {
    if (partial.confidenceThreshold !== undefined) {
      this.config.confidenceThreshold = partial.confidenceThreshold;
    }
    if (partial.stabilityFrames !== undefined) {
      this.config.stabilityFrames = Math.max(1, partial.stabilityFrames);
    }
    if (partial.cooldownFrames !== undefined) {
      this.config.cooldownFrames = Math.max(0, partial.cooldownFrames);
    }
    if (partial.holdDurationMs !== undefined) {
      this.config.holdDurationMs = Math.max(0, partial.holdDurationMs);
    }
    if (partial.topOneAgreementFraction !== undefined) {
      this.config.topOneAgreementFraction = Math.min(
        1,
        Math.max(0.5, partial.topOneAgreementFraction),
      );
    }
    if (partial.holdVelocityThreshold !== undefined) {
      this.config.holdVelocityThreshold = Math.max(0.05, partial.holdVelocityThreshold);
    }
    if (partial.velocitySpikeToleranceMs !== undefined) {
      this.config.velocitySpikeToleranceMs = Math.max(0, partial.velocitySpikeToleranceMs);
    }
    if (partial.velocitySpikeMinFrames !== undefined) {
      this.config.velocitySpikeMinFrames = Math.max(1, Math.floor(partial.velocitySpikeMinFrames));
    }
    if (partial.velocityMedianWindowSize !== undefined) {
      this.config.velocityMedianWindowSize = Math.max(1, Math.floor(partial.velocityMedianWindowSize));
      if (this.recentVelocities.length > this.config.velocityMedianWindowSize) {
        this.recentVelocities = this.recentVelocities.slice(-this.config.velocityMedianWindowSize);
      }
    }
    if (partial.confusableHoldMultiplier !== undefined) {
      this.config.confusableHoldMultiplier = Math.max(1, partial.confusableHoldMultiplier);
    }
    if (partial.confusableMarginThreshold !== undefined) {
      this.config.confusableMarginThreshold = Math.max(0, partial.confusableMarginThreshold);
    }
    if (partial.requirePoseExitForRepeat !== undefined) {
      this.config.requirePoseExitForRepeat = partial.requirePoseExitForRepeat;
    }
    if (partial.repeatExitVelocityThreshold !== undefined) {
      this.config.repeatExitVelocityThreshold = Math.max(0.1, partial.repeatExitVelocityThreshold);
    }
    if (partial.repeatExitHandLostMs !== undefined) {
      this.config.repeatExitHandLostMs = Math.max(50, partial.repeatExitHandLostMs);
    }
    if (partial.confusableConfig !== undefined) {
      this.config.confusableConfig = partial.confusableConfig;
    }
  }

  reset(): void {
    this.holdWindow = [];
    this.candidateLabel = null;
    this.holdMs = 0;
    this.lastTimestampMs = null;
    this.lastCommittedLabel = null;
    this.awaitingPoseExitForLabel = null;
    this.otherCandidateFrames = 0;
    this.cooldownRemaining = 0;
    this.emptyFrames = 0;
    this.emptyDurationMs = 0;
    this.tentativeLabel = null;
    this.tentativeStreak = 0;
    this.highVelocityFrames = 0;
    this.highVelocityMs = 0;
    this.recentVelocities = [];
    this.lastRequiredFrames = this.config.stabilityFrames;
    this.lastRequiredHoldMs = this.config.holdDurationMs;
  }

  private getEffectiveConfusableConfig(): ConfusableGroupsConfig {
    return {
      ...this.config.confusableConfig,
      stabilityMultiplier: this.config.confusableHoldMultiplier,
      topTwoMarginThreshold: this.config.confusableMarginThreshold,
    };
  }

  private getRequiredHoldDurationMs(prediction: RecognitionPrediction): number {
    if (this.config.holdDurationMs <= 0) return 0;
    if (
      !prediction.isWord &&
      !prediction.isDynamic &&
      isInConfusableGroup(prediction.label, this.config.confusableConfig)
    ) {
      return Math.round(this.config.holdDurationMs * this.config.confusableHoldMultiplier);
    }
    return this.config.holdDurationMs;
  }

  private computeWindowSpanMs(hasTime: boolean, now: number): number {
    if (!hasTime || this.holdWindow.length === 0) return 0;
    const firstTs = this.holdWindow[0].timestampMs;
    if (firstTs === null) return 0;
    return Math.max(0, now - firstTs);
  }

  push(prediction: RecognitionPrediction | null, context?: SmootherFrameContext): SmootherOutput {
    const hasTime = typeof context?.timestampMs === 'number' && Number.isFinite(context.timestampMs);
    const now = hasTime ? context!.timestampMs! : 0;
    let dtMs = 0;
    if (hasTime) {
      if (this.lastTimestampMs !== null && now >= this.lastTimestampMs) {
        dtMs = Math.min(250, now - this.lastTimestampMs);
      }
      this.lastTimestampMs = now;
    }

    const hasVelocity =
      typeof context?.handVelocity === 'number' && Number.isFinite(context.handVelocity);
    const velocity = hasVelocity ? context!.handVelocity! : 0;

    if (this.cooldownRemaining > 0) {
      this.cooldownRemaining -= 1;
    }

    // Check velocity spike pose-exit trigger
    if (
      this.awaitingPoseExitForLabel !== null &&
      hasVelocity &&
      velocity >= this.config.repeatExitVelocityThreshold
    ) {
      this.awaitingPoseExitForLabel = null;
      this.lastCommittedLabel = null;
      this.cooldownRemaining = 0;
      this.otherCandidateFrames = 0;
    }

    // Missing hand or empty prediction frame
    if (!prediction || !prediction.label || context?.handsDetected === 0) {
      this.emptyFrames += 1;
      if (hasTime) {
        this.emptyDurationMs += dtMs > 0 ? dtMs : 33;
      }
      // Allow 2 transient dropped-detection frames without wiping progress completely
      if (this.emptyFrames > 2) {
        this.holdWindow = [];
        this.candidateLabel = null;
        this.holdMs = 0;
        this.tentativeLabel = null;
        this.tentativeStreak = 0;
        this.highVelocityFrames = 0;
        this.highVelocityMs = 0;
        this.recentVelocities = [];
        const handLostExitMet = hasTime
          ? this.emptyDurationMs >= this.config.repeatExitHandLostMs
          : this.emptyFrames >= 5;
        if (handLostExitMet) {
          this.lastCommittedLabel = null;
          this.awaitingPoseExitForLabel = null;
          this.cooldownRemaining = 0;
          this.otherCandidateFrames = 0;
        }
      }
      const summary = summarizeHoldWindow(this.holdWindow);
      const inGroup = isInConfusableGroup(this.candidateLabel, this.config.confusableConfig);
      const progress = this.candidateLabel
        ? hasTime && this.lastRequiredHoldMs > 0
          ? Math.min(1, this.holdMs / this.lastRequiredHoldMs)
          : Math.min(1, this.holdWindow.length / Math.max(1, this.lastRequiredFrames))
        : 0;
      return {
        committed: null,
        candidateLabel: this.candidateLabel,
        stabilityProgress: progress,
        inCooldown: this.cooldownRemaining > 0 || this.awaitingPoseExitForLabel !== null,
        awaitingPoseExit: this.awaitingPoseExitForLabel !== null,
        velocityBlocked: false,
        adjustingDuringHold: false,
        holdMs: this.holdMs,
        requiredHoldMs: this.lastRequiredHoldMs,
        requiredFrames: this.lastRequiredFrames,
        isConfusableGroup: inGroup,
        top1Agreement: summary.top1Agreement,
        averagedTopCandidates: summary.topCandidates,
        showAveragedChips: false,
        averagedChipReason: 'none',
        averagedGroupName: null,
        showTentativeChips: false,
        tentativeTopCandidates: [],
      };
    }

    this.emptyFrames = 0;
    this.emptyDurationMs = 0;

    const effConfusable = this.getEffectiveConfusableConfig();

    // A different candidate held for >= 3 frames counts as leaving the previous pose
    if (this.awaitingPoseExitForLabel !== null) {
      if (prediction.label !== this.awaitingPoseExitForLabel) {
        this.otherCandidateFrames += 1;
        if (this.otherCandidateFrames >= 3) {
          this.awaitingPoseExitForLabel = null;
          this.lastCommittedLabel = null;
          this.otherCandidateFrames = 0;
        }
      } else {
        this.otherCandidateFrames = 0;
      }
    }

    // Hold-to-commit velocity gate: tolerate brief 1-2 frame landmark jitter spikes.
    // Reset the hold and show "Adjusting, hold steady" ONLY when velocity stays above
    // holdVelocityThreshold for a sustained period (>= velocitySpikeMinFrames AND
    // >= velocitySpikeToleranceMs when timestamps are present), OR when the median velocity
    // over the recent rolling window exceeds holdVelocityThreshold.
    // (Dynamic 30-frame word models and J/Z motion heuristics inherently require motion.)
    const checkVelocityGate = hasVelocity && !prediction.isDynamic;
    let isSustainedMovement = false;
    if (checkVelocityGate) {
      const medianWindowSize = Math.max(1, this.config.velocityMedianWindowSize);
      this.recentVelocities.push(velocity);
      if (this.recentVelocities.length > medianWindowSize) {
        this.recentVelocities.shift();
      }
      const isHighFrame = velocity > this.config.holdVelocityThreshold;
      if (isHighFrame) {
        this.highVelocityFrames += 1;
        this.highVelocityMs += hasTime ? (dtMs > 0 ? dtMs : 33) : 33;
      } else {
        this.highVelocityFrames = 0;
        this.highVelocityMs = 0;
      }

      if (this.config.velocitySpikeToleranceMs <= 0 && this.config.velocitySpikeMinFrames <= 1) {
        isSustainedMovement = isHighFrame;
      } else {
        const sustainedStreak =
          this.highVelocityFrames >= this.config.velocitySpikeMinFrames &&
          (!hasTime || this.highVelocityMs >= this.config.velocitySpikeToleranceMs);
        const recentMedian = computeMedian(this.recentVelocities);
        const medianExceeded =
          this.recentVelocities.length >= medianWindowSize &&
          recentMedian > this.config.holdVelocityThreshold;
        isSustainedMovement = sustainedStreak || medianExceeded;
      }
    } else {
      this.highVelocityFrames = 0;
      this.highVelocityMs = 0;
    }

    if (checkVelocityGate && isSustainedMovement) {
      const inGroup = !prediction.isWord && isInConfusableGroup(prediction.label, effConfusable);
      const requiredFrames = getRequiredStabilityFrames(
        prediction,
        this.config.stabilityFrames,
        effConfusable,
      );
      const requiredHoldMs = this.getRequiredHoldDurationMs(prediction);
      this.lastRequiredFrames = requiredFrames;
      this.lastRequiredHoldMs = requiredHoldMs;
      this.holdWindow = [];
      this.candidateLabel = prediction.label;
      this.holdMs = 0;
      const rawTop3 = prediction.topCandidates?.slice(0, 3) ?? [
        { label: prediction.label, confidence: prediction.confidence },
      ];
      if (prediction.confidence >= this.config.tentativeConfidenceThreshold) {
        this.tentativeStreak =
          this.tentativeLabel === prediction.label ? this.tentativeStreak + 1 : 1;
        this.tentativeLabel = prediction.label;
      } else {
        this.tentativeLabel = null;
        this.tentativeStreak = 0;
      }
      const tentativeReady =
        this.tentativeStreak >= this.config.tentativeMinFrames &&
        !(this.config.requirePoseExitForRepeat && prediction.label === this.awaitingPoseExitForLabel);
      return {
        committed: null,
        candidateLabel: this.candidateLabel,
        stabilityProgress: 0,
        inCooldown:
          this.cooldownRemaining > 0 || this.awaitingPoseExitForLabel === prediction.label,
        awaitingPoseExit: this.awaitingPoseExitForLabel === prediction.label,
        velocityBlocked: true,
        adjustingDuringHold: true,
        holdMs: 0,
        requiredHoldMs,
        requiredFrames,
        isConfusableGroup: inGroup,
        top1Agreement: 0,
        averagedTopCandidates: rawTop3,
        showAveragedChips: false,
        averagedChipReason: 'none',
        averagedGroupName: null,
        showTentativeChips: tentativeReady,
        tentativeTopCandidates: tentativeReady ? rawTop3 : [],
      };
    }

    // Transient 1-2 frame velocity spike (below sustained/median threshold):
    // preserve holdWindow and hold timer without resetting or flashing "Adjusting, hold steady",
    // but do NOT push the noisy spike frame or commit during the spike.
    if (checkVelocityGate && velocity > this.config.holdVelocityThreshold && !isSustainedMovement) {
      const summary = summarizeHoldWindow(this.holdWindow);
      const activeLabel = this.candidateLabel ?? prediction.label;
      const inGroup = !prediction.isWord && isInConfusableGroup(activeLabel, effConfusable);
      const requiredFrames = this.lastRequiredFrames;
      const requiredHoldMs = this.lastRequiredHoldMs;
      const progress = this.holdWindow.length > 0
        ? hasTime && requiredHoldMs > 0
          ? Math.min(1, this.holdMs / requiredHoldMs)
          : Math.min(1, this.holdWindow.length / Math.max(1, requiredFrames))
        : 0;
      const top3 =
        summary.topCandidates.length > 0
          ? summary.topCandidates
          : prediction.topCandidates?.slice(0, 3) ?? [
              { label: prediction.label, confidence: prediction.confidence },
            ];
      return {
        committed: null,
        candidateLabel: activeLabel,
        stabilityProgress: progress,
        inCooldown:
          this.cooldownRemaining > 0 || this.awaitingPoseExitForLabel === activeLabel,
        awaitingPoseExit: this.awaitingPoseExitForLabel === activeLabel,
        velocityBlocked: false,
        adjustingDuringHold: false,
        holdMs: this.holdMs,
        requiredHoldMs,
        requiredFrames,
        isConfusableGroup: inGroup,
        top1Agreement: summary.top1Agreement,
        averagedTopCandidates: top3,
        showAveragedChips: false,
        averagedChipReason: 'none',
        averagedGroupName: null,
        showTentativeChips: false,
        tentativeTopCandidates: [],
      };
    }

    // Repeat lock: same label requires pose exit (or cooldown expiry when pose-exit disabled)
    const blockedByPoseExit =
      this.config.requirePoseExitForRepeat && prediction.label === this.awaitingPoseExitForLabel;
    const blockedByCooldown =
      prediction.label === this.lastCommittedLabel && this.cooldownRemaining > 0;

    if (blockedByPoseExit || blockedByCooldown) {
      const inGroup = !prediction.isWord && isInConfusableGroup(prediction.label, effConfusable);
      const requiredFrames = getRequiredStabilityFrames(
        prediction,
        this.config.stabilityFrames,
        effConfusable,
      );
      const requiredHoldMs = this.getRequiredHoldDurationMs(prediction);
      this.lastRequiredFrames = requiredFrames;
      this.lastRequiredHoldMs = requiredHoldMs;
      this.holdWindow = [];
      this.candidateLabel = prediction.label;
      this.holdMs = 0;
      return {
        committed: null,
        candidateLabel: this.candidateLabel,
        stabilityProgress: 0,
        inCooldown: true,
        awaitingPoseExit: blockedByPoseExit,
        velocityBlocked: false,
        adjustingDuringHold: false,
        holdMs: 0,
        requiredHoldMs,
        requiredFrames,
        isConfusableGroup: inGroup,
        top1Agreement: 0,
        averagedTopCandidates: prediction.topCandidates?.slice(0, 3) ?? [
          { label: prediction.label, confidence: prediction.confidence },
        ],
        showAveragedChips: false,
        averagedChipReason: 'none',
        averagedGroupName: null,
      };
    }

    // If a previous full hold window had only low-confidence frames (no confident frames at all)
    // and a clearly confident new sign arrives, reset the stale low-confidence window so the new
    // sign begins cleanly from frame 1. Do NOT reset when frames are confident but oscillating
    // between two signs — those should remain full and surface top-3 averaged candidate chips.
    if (this.holdWindow.length > 0) {
      const prevSummary = summarizeHoldWindow(this.holdWindow);
      const prevSpanMs = this.computeWindowSpanMs(hasTime, now);
      const prevWindowFull =
        hasTime && this.lastRequiredHoldMs > 0
          ? prevSpanMs >= this.lastRequiredHoldMs
          : this.holdWindow.length >= this.lastRequiredFrames;
      const allPrevFramesLowConfidence = this.holdWindow.every(
        (entry) => entry.prediction.confidence < this.config.confidenceThreshold,
      );
      if (
        prevWindowFull &&
        allPrevFramesLowConfidence &&
        prevSummary.top1 &&
        prediction.label !== prevSummary.top1.label &&
        prediction.confidence >= this.config.confidenceThreshold
      ) {
        this.holdWindow = [];
        this.holdMs = 0;
      }
    }

    // Collect full probability distribution for this still frame
    this.holdWindow.push({
      timestampMs: hasTime ? now : null,
      top1Label: prediction.label,
      probabilities: extractFrameDistribution(prediction),
      prediction,
    });

    // Determine effective required hold duration/frames based on averaged top-1 candidate
    let summary = summarizeHoldWindow(this.holdWindow);
    const activeRep = summary.representativePrediction ?? prediction;
    const activeLabel = summary.top1?.label ?? prediction.label;
    const activeRepForConfig: RecognitionPrediction = {
      ...activeRep,
      label: activeLabel,
    };

    const inGroup =
      !activeRepForConfig.isWord &&
      !activeRepForConfig.isDynamic &&
      isInConfusableGroup(activeLabel, effConfusable);
    const requiredFrames = getRequiredStabilityFrames(
      activeRepForConfig,
      this.config.stabilityFrames,
      effConfusable,
    );
    const requiredHoldMs = this.getRequiredHoldDurationMs(activeRepForConfig);
    this.lastRequiredFrames = requiredFrames;
    this.lastRequiredHoldMs = requiredHoldMs;

    // Prune rolling window to keep only frames within the active hold duration / frame count
    const useTimeGate = hasTime && requiredHoldMs > 0;
    if (useTimeGate) {
      while (
        this.holdWindow.length > 2 &&
        this.holdWindow[1].timestampMs !== null &&
        now - this.holdWindow[1].timestampMs >= requiredHoldMs
      ) {
        this.holdWindow.shift();
      }
    } else {
      while (this.holdWindow.length > requiredFrames) {
        this.holdWindow.shift();
      }
    }

    summary = summarizeHoldWindow(this.holdWindow);
    const avgTop1 = summary.top1 ?? { label: prediction.label, confidence: prediction.confidence };
    const avgTop2 = summary.top2;
    const repPred = summary.representativePrediction ?? prediction;
    const finalInGroup =
      !repPred.isWord && !repPred.isDynamic && isInConfusableGroup(avgTop1.label, effConfusable);

    this.candidateLabel = avgTop1.label;
    this.holdMs = this.computeWindowSpanMs(hasTime, now);

    // Repeat lock check on averaged top-1 label as well
    const avgBlockedByPoseExit =
      this.config.requirePoseExitForRepeat && avgTop1.label === this.awaitingPoseExitForLabel;
    const avgBlockedByCooldown =
      avgTop1.label === this.lastCommittedLabel && this.cooldownRemaining > 0;
    if (avgBlockedByPoseExit || avgBlockedByCooldown) {
      this.holdWindow = [];
      this.holdMs = 0;
      return {
        committed: null,
        candidateLabel: avgTop1.label,
        stabilityProgress: 0,
        inCooldown: true,
        awaitingPoseExit: avgBlockedByPoseExit,
        velocityBlocked: false,
        adjustingDuringHold: false,
        holdMs: 0,
        requiredHoldMs,
        requiredFrames,
        isConfusableGroup: finalInGroup,
        top1Agreement: summary.top1Agreement,
        averagedTopCandidates: summary.topCandidates,
        showAveragedChips: false,
        averagedChipReason: 'none',
        averagedGroupName: null,
      };
    }

    const minFramesForTimeGate = repPred.isDynamic
      ? Math.max(3, Math.min(requiredFrames, 4))
      : Math.max(3, Math.round(requiredFrames * 0.4));
    const windowComplete = useTimeGate
      ? this.holdMs >= requiredHoldMs && this.holdWindow.length >= minFramesForTimeGate
      : this.holdWindow.length >= requiredFrames;

    const progress = useTimeGate
      ? Math.min(1, this.holdMs / requiredHoldMs)
      : Math.min(1, this.holdWindow.length / requiredFrames);

    if (windowComplete) {
      const confidenceOk = avgTop1.confidence >= this.config.confidenceThreshold;
      const agreementOk = summary.top1Agreement >= this.config.topOneAgreementFraction;
      const sharedGroup =
        !repPred.isWord && !repPred.isDynamic && avgTop2
          ? findSharedConfusableGroup(avgTop1.label, avgTop2.label, effConfusable)
          : null;
      const marginOk =
        !sharedGroup ||
        !avgTop2 ||
        avgTop1.confidence - avgTop2.confidence >= this.config.confusableMarginThreshold;

      if (confidenceOk && agreementOk && marginOk) {
        const committedPrediction: RecognitionPrediction = {
          label: avgTop1.label,
          confidence: avgTop1.confidence,
          source: repPred.source,
          isWord: repPred.isWord,
          isDynamic: repPred.isDynamic,
          topCandidates: summary.topCandidates,
          classProbabilities: summary.averagedMap,
        };
        const completedHoldMs = Math.max(this.holdMs, requiredHoldMs);
        this.lastCommittedLabel = avgTop1.label;
        this.awaitingPoseExitForLabel = this.config.requirePoseExitForRepeat
          ? avgTop1.label
          : null;
        this.otherCandidateFrames = 0;
        this.cooldownRemaining =
          repPred.isDynamic || repPred.isWord
            ? Math.max(this.config.cooldownFrames, 55)
            : this.config.cooldownFrames;
        this.holdWindow = [];
        this.holdMs = 0;
        this.tentativeLabel = null;
        this.tentativeStreak = 0;
        return {
          committed: committedPrediction,
          candidateLabel: avgTop1.label,
          stabilityProgress: 1,
          inCooldown: true,
          awaitingPoseExit: this.config.requirePoseExitForRepeat,
          velocityBlocked: false,
          adjustingDuringHold: false,
          holdMs: completedHoldMs,
          requiredHoldMs,
          requiredFrames,
          isConfusableGroup: finalInGroup,
          top1Agreement: summary.top1Agreement,
          averagedTopCandidates: summary.topCandidates,
          showAveragedChips: false,
          averagedChipReason: 'none',
          averagedGroupName: null,
          showTentativeChips: false,
          tentativeTopCandidates: [],
        };
      }

      // Hold finished without meeting confidence, frame agreement, or confusable-margin checks:
      // DO NOT commit — surface top-3 averaged candidate chips instead.
      const reason: CandidateChipReason = !marginOk
        ? 'confusable-margin'
        : !agreementOk
          ? 'low-agreement'
          : 'low-confidence';

      return {
        committed: null,
        candidateLabel: avgTop1.label,
        stabilityProgress: progress,
        inCooldown: false,
        awaitingPoseExit: false,
        velocityBlocked: false,
        adjustingDuringHold: false,
        holdMs: this.holdMs,
        requiredHoldMs,
        requiredFrames,
        isConfusableGroup: finalInGroup,
        top1Agreement: summary.top1Agreement,
        averagedTopCandidates: summary.topCandidates,
        showAveragedChips: summary.topCandidates.length > 0,
        averagedChipReason: reason,
        averagedGroupName: !marginOk ? sharedGroup?.name ?? null : null,
        showTentativeChips: summary.topCandidates.length > 0,
        tentativeTopCandidates: summary.topCandidates,
      };
    }

    // Track adaptive tentative streak while holding so moderate-confidence / in-progress signs
    // surface tap-to-accept chips instead of appearing silently stuck.
    if (prediction.confidence >= this.config.tentativeConfidenceThreshold) {
      this.tentativeStreak =
        this.tentativeLabel === prediction.label ? this.tentativeStreak + 1 : 1;
      this.tentativeLabel = prediction.label;
    } else {
      this.tentativeLabel = null;
      this.tentativeStreak = 0;
    }
    const tentativeReady =
      this.tentativeStreak >= this.config.tentativeMinFrames &&
      summary.topCandidates.length > 0;

    return {
      committed: null,
      candidateLabel: this.candidateLabel,
      stabilityProgress: progress,
      inCooldown: false,
      awaitingPoseExit: false,
      velocityBlocked: false,
      adjustingDuringHold: false,
      holdMs: this.holdMs,
      requiredHoldMs,
      requiredFrames,
      isConfusableGroup: finalInGroup,
      top1Agreement: summary.top1Agreement,
      averagedTopCandidates: summary.topCandidates,
      showAveragedChips: false,
      averagedChipReason: 'none',
      averagedGroupName: null,
      showTentativeChips: tentativeReady,
      tentativeTopCandidates: tentativeReady ? summary.topCandidates : [],
    };
  }
}

export interface TranscriptUpdate {
  text: string;
  /** Set whenever a word/phrase finishes and is ready to be spoken aloud */
  spokenSegment: string | null;
}

/**
 * Pure transcript accumulator:
 * - Fingerspelled single letters append into the current word ("H" + "I" -> "HI")
 * - Whole words ("Hello", "Thank you") insert spacing cleanly and trigger spokenSegment
 * - Space commits the current fingerspelled word and triggers spokenSegment
 * - Delete removes the last character, Clear resets the transcript
 */
export class TranscriptBuilder {
  private text = '';
  private currentWordBuffer = '';

  getText(): string {
    return this.text;
  }

  getCurrentWord(): string {
    return this.currentWordBuffer;
  }

  setText(value: string): void {
    this.text = value;
    const parts = value.trimEnd().split(/\s+/);
    this.currentWordBuffer = value.endsWith(' ') ? '' : (parts[parts.length - 1] ?? '');
  }

  addSign(label: string, isWord: boolean): TranscriptUpdate {
    const clean = label.trim();
    if (!clean) {
      return { text: this.text, spokenSegment: null };
    }

    if (clean === 'SPACE') {
      return this.addSpace();
    }
    if (clean === 'DELETE') {
      return this.backspace();
    }
    if (clean === 'CLEAR') {
      return this.clear();
    }

    if (isWord || clean.length > 1) {
      let spoken: string = clean;
      if (this.currentWordBuffer.length > 0) {
        // Finish pending spelled word first
        spoken = `${this.currentWordBuffer} ${clean}`;
        this.currentWordBuffer = '';
      }
      const needsLeadingSpace = this.text.length > 0 && !this.text.endsWith(' ');
      this.text = `${this.text}${needsLeadingSpace ? ' ' : ''}${clean} `;
      return { text: this.text, spokenSegment: spoken };
    }

    // Single letter (fingerspelling)
    this.text += clean;
    this.currentWordBuffer += clean;
    return { text: this.text, spokenSegment: null };
  }

  addSpace(): TranscriptUpdate {
    if (!this.text.length || this.text.endsWith(' ')) {
      return { text: this.text, spokenSegment: null };
    }
    const finished = this.currentWordBuffer.trim();
    this.text += ' ';
    this.currentWordBuffer = '';
    return {
      text: this.text,
      spokenSegment: finished.length > 0 ? finished : null,
    };
  }

  /**
   * Replaces the active partially-spelled word with a chosen autocomplete or spell-corrected word,
   * appends a trailing space, and returns the completed word for optional TTS playback.
   */
  replaceCurrentWord(replacement: string): TranscriptUpdate {
    const clean = replacement.trim();
    if (!clean) {
      return { text: this.text, spokenSegment: null };
    }
    if (this.currentWordBuffer.length > 0 && this.text.endsWith(this.currentWordBuffer)) {
      const prefix = this.text.slice(0, this.text.length - this.currentWordBuffer.length);
      this.text = `${prefix}${clean} `;
    } else {
      const needsSpace = this.text.length > 0 && !this.text.endsWith(' ');
      this.text = `${this.text}${needsSpace ? ' ' : ''}${clean} `;
    }
    this.currentWordBuffer = '';
    return { text: this.text, spokenSegment: clean };
  }

  backspace(): TranscriptUpdate {
    if (!this.text.length) {
      return { text: this.text, spokenSegment: null };
    }
    this.text = this.text.slice(0, -1);
    const trimmed = this.text.trimEnd();
    if (!trimmed.length || this.text.endsWith(' ')) {
      this.currentWordBuffer = '';
    } else {
      const parts = trimmed.split(/\s+/);
      this.currentWordBuffer = parts[parts.length - 1] ?? '';
    }
    return { text: this.text, spokenSegment: null };
  }

  clear(): TranscriptUpdate {
    this.text = '';
    this.currentWordBuffer = '';
    return { text: '', spokenSegment: null };
  }
}

export interface WindowFrame {
  features: number[]; // length 126
  wristPos: { x: number; y: number; z: number };
  handCount: number;
  timestamp: number;
}

/**
 * Fixed-length sliding window buffer (~30 frames) for Phase 2 dynamic movement-based signs.
 */
export class SlidingWindowBuffer {
  private readonly capacity: number;
  private readonly maxTimedFrames: number;
  private frames: WindowFrame[] = [];
  private timedFrames: WindowFrame[] = [];

  constructor(capacity = DEFAULT_WINDOW_SIZE) {
    this.capacity = Math.max(4, capacity);
    this.maxTimedFrames = Math.max(this.capacity * 3, 90);
  }

  getCapacity(): number {
    return this.capacity;
  }

  size(): number {
    return this.frames.length;
  }

  isFull(): boolean {
    return this.frames.length >= this.capacity;
  }

  clear(): void {
    this.frames = [];
    this.timedFrames = [];
  }

  push(frame: WindowFrame): void {
    this.frames.push(frame);
    if (this.frames.length > this.capacity) {
      this.frames.shift();
    }
    this.timedFrames.push(frame);
    if (this.timedFrames.length > this.maxTimedFrames) {
      this.timedFrames.shift();
    }
  }

  getFrames(): ReadonlyArray<WindowFrame> {
    return this.frames;
  }

  /**
   * Returns true when enough wall-clock duration and frames exist to build a
   * time-normalized dynamic sequence window across 15, 24, and 30 fps cameras.
   */
  hasEnoughDuration(minDurationMs = 600, minFrames = 8): boolean {
    if (this.timedFrames.length < minFrames) return false;
    const firstTs = this.timedFrames[0].timestamp;
    const lastTs = this.timedFrames[this.timedFrames.length - 1].timestamp;
    if (!Number.isFinite(firstTs) || !Number.isFinite(lastTs)) {
      return this.frames.length >= Math.max(minFrames, 18);
    }
    return lastTs - firstTs >= minDurationMs;
  }

  /**
   * Returns a `[capacity][126]` matrix suitable for TF.js 1D-CNN / LSTM sequence inference.
   * Pads the start with the earliest frame if fewer than `capacity` frames exist.
   */
  toFeatureMatrix(): number[][] {
    if (this.frames.length === 0) {
      return Array.from({ length: this.capacity }, () => new Array<number>(TWO_HAND_DIM).fill(0));
    }
    const padCount = Math.max(0, this.capacity - this.frames.length);
    const padFrame = this.frames[0].features;
    const out: number[][] = [];
    for (let i = 0; i < padCount; i++) {
      out.push([...padFrame]);
    }
    for (const f of this.frames) {
      out.push([...f.features]);
    }
    return out;
  }

  /**
   * Builds a time-normalized `[targetLength][126]` sequence over the most recent
   * `targetDurationMs` (default 1000 ms) using linear interpolation between frame timestamps.
   * Produces consistent 30-frame windows regardless of whether the camera runs at 30, 24, or 15 fps.
   */
  toTimeNormalizedFeatureMatrix(
    targetDurationMs = 1000,
    targetLength = this.capacity,
  ): number[][] {
    const count = Math.max(2, targetLength);
    if (this.timedFrames.length === 0) {
      return Array.from({ length: count }, () => new Array<number>(TWO_HAND_DIM).fill(0));
    }
    if (this.timedFrames.length === 1) {
      return Array.from({ length: count }, () => [...this.timedFrames[0].features]);
    }

    const endTs = this.timedFrames[this.timedFrames.length - 1].timestamp;
    const earliestTs = this.timedFrames[0].timestamp;
    if (!Number.isFinite(endTs) || !Number.isFinite(earliestTs) || endTs <= earliestTs) {
      return this.toFeatureMatrix();
    }

    const windowStartTs = Math.max(earliestTs, endTs - Math.max(100, targetDurationMs));
    const span = Math.max(1, endTs - windowStartTs);
    const dim = this.timedFrames[0].features.length || TWO_HAND_DIM;

    const out: number[][] = [];
    let cursor = 0;
    for (let i = 0; i < count; i++) {
      const sampleTs = windowStartTs + (span * i) / (count - 1);
      while (
        cursor + 1 < this.timedFrames.length - 1 &&
        this.timedFrames[cursor + 1].timestamp < sampleTs
      ) {
        cursor += 1;
      }
      const a = this.timedFrames[cursor];
      const b = this.timedFrames[Math.min(cursor + 1, this.timedFrames.length - 1)];
      if (sampleTs <= a.timestamp || b.timestamp <= a.timestamp) {
        out.push([...a.features]);
      } else if (sampleTs >= b.timestamp) {
        out.push([...b.features]);
      } else {
        const alpha = (sampleTs - a.timestamp) / (b.timestamp - a.timestamp);
        const interp = new Array<number>(dim);
        for (let d = 0; d < dim; d++) {
          interp[d] = a.features[d] + (b.features[d] - a.features[d]) * alpha;
        }
        out.push(interp);
      }
    }
    return out;
  }

  /**
   * Computes average frame-to-frame wrist displacement across recent frames.
   * Useful for separating static fingerspelling holds from dynamic movement signs.
   */
  computeMotionEnergy(recentCount = 12): number {
    const n = this.frames.length;
    if (n < 2) return 0;
    const start = Math.max(1, n - recentCount);
    let total = 0;
    let steps = 0;
    for (let i = start; i < n; i++) {
      const prev = this.frames[i - 1].wristPos;
      const curr = this.frames[i].wristPos;
      total += Math.hypot(curr.x - prev.x, curr.y - prev.y);
      steps += 1;
    }
    return steps > 0 ? total / steps : 0;
  }
}
