import { getReadingSpeedPreset } from './readingSpeed';
import { ASL_LETTERS, CandidateScore } from './types';

export type AbComparisonRunConfigId =
  | 'a-on-balanced'
  | 'b-on-careful'
  | 'c-off-balanced'
  | 'd-off-careful';

export interface AbComparisonRunConfig {
  id: AbComparisonRunConfigId;
  orderIndex: number;
  code: 'A' | 'B' | 'C' | 'D';
  label: string;
  shortLabel: string;
  liveAspectCorrection: boolean;
  readingSpeedPreset: 'balanced' | 'careful';
}

export const AB_COMPARISON_DISCLAIMER =
  "One person's check, not an accuracy measurement. Stored locally in your browser with no video or images.";

export const AB_COMPARISON_LOGIC_ONLY_NOTICE =
  'Logic check only, not accuracy — real bundled model weights are not verified.';

export const DEFAULT_AB_LETTER_TIMEOUT_MS = 8000;

export const AB_COMPARISON_RUN_CONFIGS: readonly AbComparisonRunConfig[] = [
  {
    id: 'a-on-balanced',
    orderIndex: 0,
    code: 'A',
    label: 'Run A: Aspect Correction On + Balanced',
    shortLabel: 'On + Balanced',
    liveAspectCorrection: true,
    readingSpeedPreset: 'balanced',
  },
  {
    id: 'b-on-careful',
    orderIndex: 1,
    code: 'B',
    label: 'Run B: Aspect Correction On + Careful',
    shortLabel: 'On + Careful',
    liveAspectCorrection: true,
    readingSpeedPreset: 'careful',
  },
  {
    id: 'c-off-balanced',
    orderIndex: 2,
    code: 'C',
    label: 'Run C: Aspect Correction Off + Balanced',
    shortLabel: 'Off + Balanced',
    liveAspectCorrection: false,
    readingSpeedPreset: 'balanced',
  },
  {
    id: 'd-off-careful',
    orderIndex: 3,
    code: 'D',
    label: 'Run D: Aspect Correction Off + Careful',
    shortLabel: 'Off + Careful',
    liveAspectCorrection: false,
    readingSpeedPreset: 'careful',
  },
];

export interface Stage1VerificationStatus {
  aslStaticHashVerified: boolean;
  aslModelVersion: string | null;
  aslModelHash: string | null;
  reason?: string | null;
}

export interface AbRunGateResult {
  allowed: boolean;
  refusalReason: string | null;
}

/**
 * Enforces the Stage 1 model hash verification gate before allowing live A/B comparison runs.
 * Refuses to run live comparisons while bundled asl-static-v5 files are missing or hash-mismatched.
 */
export function evaluateAbLiveComparisonGate(
  status: Stage1VerificationStatus,
): AbRunGateResult {
  if (status.aslStaticHashVerified && status.aslModelHash) {
    return { allowed: true, refusalReason: null };
  }
  const detail = status.reason
    ? ` (${status.reason})`
    : '';
  return {
    allowed: false,
    refusalReason:
      `Live comparison test refused until Stage 1 model hashes verify${detail}. ` +
      'Restore public/models/asl-static-v5/{model.json, metadata.json, weights.bin} matching evaluation.json before running live A/B comparisons.',
  };
}

export interface AbComparisonDeviceMetadata {
  deviceAndOs: string;
  browser: string;
  camera: string;
  orientation: string;
  hand: string;
  lighting: string;
  distance: string;
  viewportWidth: number;
  viewportHeight: number;
}

export interface AbRunSettingsSnapshot {
  liveAspectCorrection: boolean;
  readingSpeedPreset: 'balanced' | 'careful';
  holdDurationMs: number;
  stabilityFrames: number;
  confidenceThreshold: number;
  topOneAgreementFraction: number;
  holdVelocityThreshold: number;
  confusableHoldMultiplier: number;
  confusableMarginThreshold: number;
}

export type AbLetterResultStatus = 'correct' | 'wrong' | 'timeout';

export interface AbLetterOutcome {
  targetLetter: string;
  status: AbLetterResultStatus;
  committedLetter: string | null;
  timeToCommitMs: number | null;
  top3Chips: CandidateScore[];
  recordedAt: string;
}

export interface AbComparisonRunRecord {
  schemaVersion: 'signspeak-ab-run-v1';
  id: string;
  configId: AbComparisonRunConfigId;
  configCode: 'A' | 'B' | 'C' | 'D';
  configLabel: string;
  disclaimer: string;
  containsVideoOrImages: false;
  stage1HashesVerified: boolean;
  modelVersion: string | null;
  modelHash: string | null;
  timeoutMs: number;
  startedAt: string;
  completedAt: string;
  device: AbComparisonDeviceMetadata;
  settingsUsed: AbRunSettingsSnapshot;
  committedLettersInOrder: string[];
  letterResults: AbLetterOutcome[];
}

export interface AbComparisonRunSummary {
  totalLetters: number;
  correctCount: number;
  wrongCount: number;
  timeoutCount: number;
  correctRate: number;
  wrongRate: number;
  timeoutRate: number;
  avgTimeToCommitMs: number | null;
}

export function getAbComparisonRunConfig(
  configId: AbComparisonRunConfigId,
): AbComparisonRunConfig {
  return (
    AB_COMPARISON_RUN_CONFIGS.find((c) => c.id === configId) ?? AB_COMPARISON_RUN_CONFIGS[0]
  );
}

export function getAbComparisonAlphabet(): string[] {
  return [...ASL_LETTERS];
}

export function createAbRunSettingsSnapshot(
  configId: AbComparisonRunConfigId,
): AbRunSettingsSnapshot {
  const cfg = getAbComparisonRunConfig(configId);
  const preset = getReadingSpeedPreset(cfg.readingSpeedPreset);
  return {
    liveAspectCorrection: cfg.liveAspectCorrection,
    readingSpeedPreset: cfg.readingSpeedPreset,
    holdDurationMs: preset.holdDurationMs,
    stabilityFrames: preset.stabilityFrames,
    confidenceThreshold: preset.averagedConfidenceThreshold,
    topOneAgreementFraction: preset.topOneAgreementFraction,
    holdVelocityThreshold: preset.holdVelocityThreshold,
    confusableHoldMultiplier: preset.confusableHoldMultiplier,
    confusableMarginThreshold: preset.confusableMarginThreshold,
  };
}

export function buildDefaultAbDeviceMetadata(
  facingMode: 'user' | 'environment' = 'user',
): AbComparisonDeviceMetadata {
  if (typeof window === 'undefined' || typeof navigator === 'undefined') {
    return {
      deviceAndOs: 'unknown',
      browser: 'unknown',
      camera: facingMode === 'environment' ? 'back' : 'front',
      orientation: 'landscape',
      hand: 'Right',
      lighting: '',
      distance: '',
      viewportWidth: 0,
      viewportHeight: 0,
    };
  }
  const vw = window.innerWidth;
  const vh = window.innerHeight;
  return {
    deviceAndOs: navigator.platform || 'unknown',
    browser: navigator.userAgent || 'unknown',
    camera: facingMode === 'environment' ? 'back' : 'front',
    orientation: vh > vw ? 'portrait' : 'landscape',
    hand: 'Right',
    lighting: '',
    distance: '',
    viewportWidth: vw,
    viewportHeight: vh,
  };
}

/**
 * Records a single A–Z letter outcome for a Live Comparison A/B run.
 * - If committedLetter is null/empty -> status: 'timeout', timeToCommitMs: null.
 * - If committedLetter matches targetLetter (case-insensitive) -> status: 'correct'.
 * - Otherwise -> status: 'wrong', preserving the wrong committedLetter.
 */
export function recordAbLetterOutcome(params: {
  targetLetter: string;
  committedLetter: string | null;
  startedAtMs: number;
  endedAtMs: number;
  top3Chips: ReadonlyArray<CandidateScore>;
  recordedAt?: string;
}): AbLetterOutcome {
  const target = params.targetLetter.trim().toUpperCase();
  const committed = params.committedLetter?.trim().toUpperCase() || null;
  const chips = params.top3Chips.slice(0, 3).map((c) => ({
    label: c.label,
    confidence: Number(c.confidence.toFixed(4)),
  }));
  const recordedAt = params.recordedAt ?? new Date().toISOString();

  if (!committed) {
    return {
      targetLetter: target,
      status: 'timeout',
      committedLetter: null,
      timeToCommitMs: null,
      top3Chips: chips,
      recordedAt,
    };
  }

  const elapsed = Math.max(0, Math.round(params.endedAtMs - params.startedAtMs));
  return {
    targetLetter: target,
    status: committed === target ? 'correct' : 'wrong',
    committedLetter: committed,
    timeToCommitMs: elapsed,
    top3Chips: chips,
    recordedAt,
  };
}

export function summarizeAbComparisonRun(
  run: Pick<AbComparisonRunRecord, 'letterResults'>,
): AbComparisonRunSummary {
  const totalLetters = run.letterResults.length;
  let correctCount = 0;
  let wrongCount = 0;
  let timeoutCount = 0;
  let commitTimeSum = 0;
  let commitTimeCount = 0;

  for (const r of run.letterResults) {
    if (r.status === 'correct') {
      correctCount += 1;
    } else if (r.status === 'wrong') {
      wrongCount += 1;
    } else {
      timeoutCount += 1;
    }
    if (r.timeToCommitMs !== null && Number.isFinite(r.timeToCommitMs)) {
      commitTimeSum += r.timeToCommitMs;
      commitTimeCount += 1;
    }
  }

  return {
    totalLetters,
    correctCount,
    wrongCount,
    timeoutCount,
    correctRate: totalLetters > 0 ? correctCount / totalLetters : 0,
    wrongRate: totalLetters > 0 ? wrongCount / totalLetters : 0,
    timeoutRate: totalLetters > 0 ? timeoutCount / totalLetters : 0,
    avgTimeToCommitMs:
      commitTimeCount > 0 ? Math.round(commitTimeSum / commitTimeCount) : null,
  };
}

export function exportAbComparisonRunToJson(run: AbComparisonRunRecord): string {
  return JSON.stringify(
    {
      schemaVersion: 'signspeak-ab-run-v1',
      disclaimer: AB_COMPARISON_DISCLAIMER,
      containsVideoOrImages: false,
      run,
      summary: summarizeAbComparisonRun(run),
    },
    null,
    2,
  );
}

function escapeCsvCell(value: string | number | boolean | null | undefined): string {
  const str = value === null || value === undefined ? '' : String(value);
  if (/[",\r\n]/.test(str)) {
    return `"${str.replace(/"/g, '""')}"`;
  }
  return str;
}

function formatChipsCell(chips: ReadonlyArray<CandidateScore>): string {
  return chips
    .slice(0, 3)
    .map((c) => `${c.label}:${Math.round(c.confidence * 100)}%`)
    .join('|');
}

export function exportAbComparisonRunToCsv(run: AbComparisonRunRecord): string {
  const header = [
    'run_id',
    'config_id',
    'config_code',
    'config_label',
    'live_aspect_correction',
    'reading_speed_preset',
    'stage1_hashes_verified',
    'model_version',
    'model_hash',
    'device_os',
    'browser',
    'camera',
    'orientation',
    'hand',
    'lighting',
    'distance',
    'target_letter',
    'status',
    'committed_letter',
    'time_to_commit_ms',
    'top3_chips',
    'recorded_at',
  ];

  const rows = run.letterResults.map((r) =>
    [
      run.id,
      run.configId,
      run.configCode,
      run.configLabel,
      run.settingsUsed.liveAspectCorrection,
      run.settingsUsed.readingSpeedPreset,
      run.stage1HashesVerified,
      run.modelVersion ?? '',
      run.modelHash ?? '',
      run.device.deviceAndOs,
      run.device.browser,
      run.device.camera,
      run.device.orientation,
      run.device.hand,
      run.device.lighting,
      run.device.distance,
      r.targetLetter,
      r.status,
      r.committedLetter ?? '',
      r.timeToCommitMs ?? '',
      formatChipsCell(r.top3Chips),
      r.recordedAt,
    ]
      .map(escapeCsvCell)
      .join(','),
  );

  return [`# ${AB_COMPARISON_DISCLAIMER}`, header.join(','), ...rows].join('\n');
}

const AB_DB_NAME = 'signspeak-ab-runs-db';
const AB_DB_VERSION = 1;
const AB_STORE_NAME = 'ab_runs';

function openAbDb(): Promise<IDBDatabase> {
  return new Promise((resolve, reject) => {
    if (typeof indexedDB === 'undefined') {
      reject(new Error('IndexedDB is unavailable in this environment'));
      return;
    }
    const req = indexedDB.open(AB_DB_NAME, AB_DB_VERSION);
    req.onupgradeneeded = () => {
      const db = req.result;
      if (!db.objectStoreNames.contains(AB_STORE_NAME)) {
        db.createObjectStore(AB_STORE_NAME, { keyPath: 'id' });
      }
    };
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error ?? new Error('Failed to open A/B runs IndexedDB'));
  });
}

export async function saveAbComparisonRun(run: AbComparisonRunRecord): Promise<void> {
  const db = await openAbDb();
  await new Promise<void>((resolve, reject) => {
    const tx = db.transaction(AB_STORE_NAME, 'readwrite');
    tx.objectStore(AB_STORE_NAME).put(run);
    tx.oncomplete = () => resolve();
    tx.onerror = () => reject(tx.error ?? new Error('Failed to save A/B run'));
  });
  db.close();
}

export async function loadAbComparisonRuns(): Promise<AbComparisonRunRecord[]> {
  try {
    const db = await openAbDb();
    const runs = await new Promise<AbComparisonRunRecord[]>((resolve, reject) => {
      const tx = db.transaction(AB_STORE_NAME, 'readonly');
      const req = tx.objectStore(AB_STORE_NAME).getAll();
      req.onsuccess = () => resolve((req.result as AbComparisonRunRecord[]) ?? []);
      req.onerror = () => reject(req.error ?? new Error('Failed to read A/B runs'));
    });
    db.close();
    return runs.sort((a, b) => b.completedAt.localeCompare(a.completedAt));
  } catch {
    return [];
  }
}

export async function deleteAbComparisonRun(runId: string): Promise<void> {
  const db = await openAbDb();
  await new Promise<void>((resolve, reject) => {
    const tx = db.transaction(AB_STORE_NAME, 'readwrite');
    tx.objectStore(AB_STORE_NAME).delete(runId);
    tx.oncomplete = () => resolve();
    tx.onerror = () => reject(tx.error ?? new Error('Failed to delete A/B run'));
  });
  db.close();
}
