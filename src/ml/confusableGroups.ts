import rawConfig from '../config/confusableGroups.json';
import type { CandidateScore, RecognitionPrediction, SignLanguageCode } from './types';

export interface ConfusableGroup {
  id: string;
  name: string;
  letters: readonly string[];
}

export interface WeakLettersConfig {
  staticConfusable: readonly string[];
  closedFist: readonly string[];
  experimentalDynamic: readonly string[];
  recommendedCalibration: readonly string[];
}

export interface ConfusableGroupsConfig {
  /** Multiplier applied to base stabilityFrames for letters belonging to any confusable group (e.g. 1.5x). */
  stabilityMultiplier: number;
  /**
   * When top-1 and top-2 candidates are in the same confusable group and (p1 - p2) < topTwoMarginThreshold,
   * always show top-3 candidate chips even if p1 exceeds the normal confidence threshold.
   */
  topTwoMarginThreshold: number;
  /** Minimum top-1 probability required before showing candidate disambiguation chips. */
  minDisplayConfidence: number;
  /** Seconds without a detected hand in live camera mode before showing framing/lighting guidance. */
  noHandGuidanceDelaySeconds: number;
  groups: readonly ConfusableGroup[];
}

export type CandidateChipReason = 'none' | 'low-confidence' | 'confusable-margin' | 'low-agreement';

export interface CandidateChipDecision {
  showChips: boolean;
  reason: CandidateChipReason;
  groupName: string | null;
  candidates: CandidateScore[];
  /** True when top-1 and top-2 are an unresolved confusable pair within margin. */
  isConfusablePair: boolean;
}

export const EXPERIMENTAL_DYNAMIC_TAG = 'experimental';

function mapGroups(
  list: ReadonlyArray<{ id: string; name: string; letters: readonly string[] }>,
): ConfusableGroup[] {
  return list.map((g) => ({
    id: g.id,
    name: g.name,
    letters: g.letters.map((l) => l.toUpperCase()),
  }));
}

export const DEFAULT_CONFUSABLE_GROUPS_CONFIG: ConfusableGroupsConfig = {
  stabilityMultiplier: rawConfig.stabilityMultiplier,
  topTwoMarginThreshold: rawConfig.topTwoMarginThreshold,
  minDisplayConfidence: rawConfig.minDisplayConfidence,
  noHandGuidanceDelaySeconds: rawConfig.noHandGuidanceDelaySeconds,
  groups: mapGroups(rawConfig.groups),
};

const CONFUSABLE_CONFIG_BY_LANGUAGE: Record<SignLanguageCode, ConfusableGroupsConfig> = {
  ASL: {
    ...DEFAULT_CONFUSABLE_GROUPS_CONFIG,
    groups: mapGroups(rawConfig.byLanguage?.ASL ?? rawConfig.groups),
  },
  ISL: {
    ...DEFAULT_CONFUSABLE_GROUPS_CONFIG,
    groups: mapGroups(rawConfig.byLanguage?.ISL ?? []),
  },
};

export function getConfusableGroupsConfig(language: SignLanguageCode): ConfusableGroupsConfig {
  return CONFUSABLE_CONFIG_BY_LANGUAGE[language] ?? DEFAULT_CONFUSABLE_GROUPS_CONFIG;
}

const DEFAULT_ASL_WEAK_LETTERS: WeakLettersConfig = {
  staticConfusable: (rawConfig.weakLetters?.ASL?.staticConfusable ?? ['P', 'T', 'R']).map((l) =>
    l.toUpperCase(),
  ),
  closedFist: (
    rawConfig.weakLetters?.ASL?.closedFist ?? ['A', 'E', 'M', 'N', 'O', 'S', 'T']
  ).map((l) => l.toUpperCase()),
  experimentalDynamic: (rawConfig.weakLetters?.ASL?.experimentalDynamic ?? ['J', 'Z']).map((l) =>
    l.toUpperCase(),
  ),
  recommendedCalibration: (
    rawConfig.weakLetters?.ASL?.recommendedCalibration ?? [
      'P',
      'T',
      'R',
      'A',
      'E',
      'M',
      'N',
      'O',
      'S',
    ]
  ).map((l) => l.toUpperCase()),
};

export function getWeakLettersConfig(language: SignLanguageCode = 'ASL'): WeakLettersConfig | null {
  if (language === 'ASL') {
    return DEFAULT_ASL_WEAK_LETTERS;
  }
  return null;
}

export function getRecommendedCalibrationLetters(language: SignLanguageCode = 'ASL'): string[] {
  const cfg = getWeakLettersConfig(language);
  return cfg ? [...cfg.recommendedCalibration] : [];
}

/**
 * Generates the honest "Known weak letters" disclosure directly from src/config/confusableGroups.json.
 * Deliberately contains ZERO accuracy percentages or unverified performance claims.
 */
export function formatWeakLettersDisclosure(language: SignLanguageCode = 'ASL'): string {
  const cfg = getWeakLettersConfig(language);
  if (!cfg) return '';
  const staticList = cfg.staticConfusable.join(', ');
  const fistList = cfg.closedFist.join(', ');
  const dynList = cfg.experimentalDynamic.join(' and ');
  return `Known weak letters: ${staticList}, and closed-fist letters (${fistList}) are often confused; ${dynList} use a motion heuristic and are experimental.`;
}

function normalizeLabel(label: string | null | undefined): string {
  return (label ?? '').trim().toUpperCase();
}

/**
 * Returns true when `label` is an experimental motion-heuristic dynamic letter (ASL J or Z).
 */
export function isExperimentalDynamicLetter(
  label: string | null | undefined,
  language: SignLanguageCode = 'ASL',
): boolean {
  const clean = normalizeLabel(label);
  if (!clean) return false;
  const cfg = getWeakLettersConfig(language);
  if (!cfg) return false;
  return cfg.experimentalDynamic.includes(clean);
}

/**
 * Returns true when `label` belongs to at least one configured confusable letter group.
 */
export function isInConfusableGroup(
  label: string | null | undefined,
  config: ConfusableGroupsConfig = DEFAULT_CONFUSABLE_GROUPS_CONFIG,
): boolean {
  const clean = normalizeLabel(label);
  if (!clean) return false;
  return config.groups.some((g) => g.letters.includes(clean));
}

/**
 * Returns the first confusable group containing BOTH `labelA` and `labelB`, or null if they are not confusable peers.
 */
export function findSharedConfusableGroup(
  labelA: string | null | undefined,
  labelB: string | null | undefined,
  config: ConfusableGroupsConfig = DEFAULT_CONFUSABLE_GROUPS_CONFIG,
): ConfusableGroup | null {
  const a = normalizeLabel(labelA);
  const b = normalizeLabel(labelB);
  if (!a || !b || a === b) return null;
  for (const g of config.groups) {
    if (g.letters.includes(a) && g.letters.includes(b)) {
      return g;
    }
  }
  return null;
}

/**
 * Computes required consecutive stability frames for a prediction.
 * - Dynamic signs retain shorter confirmation (~0.45x, min 3) since they already span a 30-frame window.
 * - Static letters inside any confusable group require ceil(base * stabilityMultiplier) frames (default 1.5x).
 */
export function getRequiredStabilityFrames(
  prediction: Pick<RecognitionPrediction, 'label' | 'isDynamic' | 'isWord'>,
  baseStabilityFrames: number,
  config: ConfusableGroupsConfig = DEFAULT_CONFUSABLE_GROUPS_CONFIG,
): number {
  const safeBase = Math.max(1, Math.round(baseStabilityFrames));
  if (prediction.isDynamic) {
    return Math.max(3, Math.round(safeBase * 0.45));
  }
  if (!prediction.isWord && isInConfusableGroup(prediction.label, config)) {
    const mult = Math.max(1, config.stabilityMultiplier);
    return Math.max(safeBase, Math.ceil(safeBase * mult));
  }
  return safeBase;
}

/**
 * Determines whether the top-3 candidate chips should be shown for the current frame prediction.
 *
 * Rules:
 *  1. Confusable-margin rule: if top-1 and top-2 belong to the same confusable group and
 *     (top1.confidence - top2.confidence) < config.topTwoMarginThreshold, ALWAYS show top-3 chips
 *     even when top1.confidence >= confidenceThreshold.
 *  2. Low-confidence rule: otherwise, show top-3 chips when top1.confidence is in
 *     [config.minDisplayConfidence, confidenceThreshold).
 */
export function evaluateCandidateChips(params: {
  prediction: RecognitionPrediction | null;
  handsDetected: number;
  confidenceThreshold: number;
  config?: ConfusableGroupsConfig;
}): CandidateChipDecision {
  const {
    prediction,
    handsDetected,
    confidenceThreshold,
    config = DEFAULT_CONFUSABLE_GROUPS_CONFIG,
  } = params;

  if (handsDetected <= 0 || !prediction) {
    return {
      showChips: false,
      reason: 'none',
      groupName: null,
      candidates: [],
      isConfusablePair: false,
    };
  }

  const top3 = (
    prediction.topCandidates && prediction.topCandidates.length > 0
      ? prediction.topCandidates
      : [{ label: prediction.label, confidence: prediction.confidence }]
  ).slice(0, 3);

  const top1 = top3[0];
  const top2 = top3[1];

  if (!top1 || top1.confidence < config.minDisplayConfidence) {
    return {
      showChips: false,
      reason: 'none',
      groupName: null,
      candidates: [],
      isConfusablePair: false,
    };
  }

  if (top2) {
    const sharedGroup = findSharedConfusableGroup(top1.label, top2.label, config);
    const margin = top1.confidence - top2.confidence;
    if (sharedGroup && margin < config.topTwoMarginThreshold) {
      return {
        showChips: true,
        reason: 'confusable-margin',
        groupName: sharedGroup.name,
        candidates: top3,
        isConfusablePair: true,
      };
    }
  }

  if (top1.confidence < confidenceThreshold && top3.length >= 2) {
    return {
      showChips: true,
      reason: 'low-confidence',
      groupName: null,
      candidates: top3,
      isConfusablePair: false,
    };
  }

  return {
    showChips: false,
    reason: 'none',
    groupName: null,
    candidates: [],
    isConfusablePair: false,
  };
}

/**
 * Policy gate for auto-speak:
 *  - Never auto-speak experimental dynamic letters (ASL J or Z) under any circumstances.
 *  - Never auto-speak a letter in a confusable pair until the user explicitly confirms it
 *    (e.g. taps a candidate chip / Space / word suggestion) OR the extended stability window is met.
 */
export function shouldAllowAutoSpeakForSign(params: {
  label: string;
  language?: SignLanguageCode;
  topCandidates?: readonly CandidateScore[];
  stabilityMet: boolean;
  explicitlyConfirmed: boolean;
  config?: ConfusableGroupsConfig;
}): boolean {
  const {
    label,
    language = 'ASL',
    topCandidates,
    stabilityMet,
    explicitlyConfirmed,
    config = DEFAULT_CONFUSABLE_GROUPS_CONFIG,
  } = params;

  // Stage 3: Never auto-speak experimental dynamic letters (J and Z in ASL)
  if (isExperimentalDynamicLetter(label, language)) {
    return false;
  }

  if (explicitlyConfirmed) return true;

  const inGroup = isInConfusableGroup(label, config);
  const top2Confusable =
    topCandidates && topCandidates.length >= 2
      ? findSharedConfusableGroup(topCandidates[0].label, topCandidates[1].label, config) !== null
      : false;

  if (inGroup || top2Confusable) {
    return stabilityMet;
  }

  return true;
}

/**
 * Stage 3: Determines whether a recognized dynamic letter requires an explicit confirmation tap
 * before committing to the transcript (ASL J and Z when confirmExperimentalDynamicLetters is true).
 */
export function requiresConfirmationTapForSign(params: {
  label: string;
  language: SignLanguageCode;
  confirmExperimentalDynamicLetters: boolean;
}): boolean {
  if (!params.confirmExperimentalDynamicLetters) return false;
  return isExperimentalDynamicLetter(params.label, params.language);
}

/**
 * Margin rule for Y over A:
 * When the top-1 static prediction is Y and A is a runner-up candidate within `margin`
 * probability gap (p(Y) - p(A) < margin), Y does not win outright: A is promoted ahead
 * of Y while preserving both in topCandidates so confusable chips appear and auto-speak stays gated.
 */
export function applyYOverAMarginRule(
  prediction: RecognitionPrediction | null,
  margin: number,
): { prediction: RecognitionPrediction | null; applied: boolean } {
  if (!prediction || prediction.isWord || prediction.isDynamic || margin <= 0) {
    return { prediction, applied: false };
  }
  if (prediction.label.toUpperCase() !== 'Y') {
    return { prediction, applied: false };
  }
  const cands = prediction.topCandidates ?? [];
  const candA = cands.find((c) => c.label.toUpperCase() === 'A');
  if (!candA) {
    return { prediction, applied: false };
  }
  const candY = cands.find((c) => c.label.toUpperCase() === 'Y') ?? {
    label: 'Y',
    confidence: prediction.confidence,
  };
  if (candY.confidence - candA.confidence >= margin) {
    return { prediction, applied: false };
  }

  const others = cands.filter(
    (c) => c.label.toUpperCase() !== 'A' && c.label.toUpperCase() !== 'Y',
  );
  const reordered: CandidateScore[] = [candA, candY, ...others].slice(0, 3);
  let adjustedProbs = prediction.classProbabilities;
  if (adjustedProbs) {
    adjustedProbs = { ...adjustedProbs };
    const keyY = Object.keys(adjustedProbs).find((k) => k.toUpperCase() === 'Y');
    const keyA = Object.keys(adjustedProbs).find((k) => k.toUpperCase() === 'A');
    if (keyY && keyA && adjustedProbs[keyY] >= adjustedProbs[keyA]) {
      // Keep A slightly ahead of Y while preserving their close gap so {A, Y} confusable chips still fire
      adjustedProbs[keyY] = Math.max(0, adjustedProbs[keyA] - 0.001);
    }
  }
  return {
    prediction: {
      ...prediction,
      label: candA.label,
      confidence: candA.confidence,
      topCandidates: reordered,
      ...(adjustedProbs ? { classProbabilities: adjustedProbs } : {}),
    },
    applied: true,
  };
}

/**
 * Returns true when the current disambiguation chips involve an A/Y pair,
 * so the UI can surface a quick "Calibrate for me" suggestion for A and Y.
 */
export function isAYCalibrationSuggested(
  chips: readonly Pick<CandidateScore, 'label'>[],
): boolean {
  if (chips.length < 2) return false;
  const topLabels = new Set(chips.slice(0, 3).map((c) => c.label.toUpperCase()));
  return topLabels.has('A') && topLabels.has('Y');
}
