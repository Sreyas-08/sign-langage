import { RecognitionSource, SignLanguageCode } from './types';

export interface SelfTestPrompt {
  id: string;
  label: string;
  attemptNumber: number; // 1..attemptsPerLabel
  totalAttemptsForLabel: number;
}

export interface SelfTestAttemptRecord {
  promptId: string;
  targetLabel: string;
  attemptNumber: number;
  predictedLabel: string | null;
  confidence: number;
  source: RecognitionSource;
  matched: boolean;
  reformedBeforeAttempt: boolean;
  recordedAt: string;
}

export interface SelfTestDeviceMetadata {
  userAgent: string;
  platform: string;
  viewportWidth: number;
  viewportHeight: number;
  inputMode: 'camera' | 'simulated';
}

export interface SelfTestRun {
  id: string;
  language: SignLanguageCode;
  presetName: string;
  attemptsPerLabel: number;
  randomizedOrder: boolean;
  startedAt: string;
  completedAt: string;
  device: SelfTestDeviceMetadata;
  note: string;
  attempts: SelfTestAttemptRecord[];
}

export interface PerLabelSelfTestStat {
  label: string;
  attempts: number;
  hits: number;
  noDetection: number;
  hitRate: number; // 0..1
}

export interface SelfTestConfusion {
  trueLabel: string;
  predictedLabel: string;
  count: number;
  trueLabelTotal: number;
  rate: number;
}

export interface SelfTestRunSummary {
  totalAttempts: number;
  totalHits: number;
  totalNoDetection: number;
  overallHitRate: number;
  perLabel: PerLabelSelfTestStat[];
  confusions: SelfTestConfusion[];
}

export interface WeakLetterSelfTestRow {
  letter: string;
  attempts: number;
  hits: number;
  noDetection: number;
  hitRate: number | null;
  confusions: Array<{ predictedLabel: string; count: number }>;
}

export const ASL_WEAK_LETTER_TARGETS = [
  'A',
  'T',
  'S',
  'N',
  'M',
  'X',
  'Q',
  'P',
  'R',
  'D',
] as const;

export const SELF_TEST_WEAK_LETTERS_DISCLAIMER =
  'Personal check from one person, not an accuracy measurement.';

export const SELF_TEST_DISCLAIMER =
  'Personal check from one person — not an accuracy measurement. Results are stored only in your browser (IndexedDB); no video or images are stored or uploaded.';

/**
 * Summarizes personal hit rates and per-letter confusions specifically for the
 * 10 known weak ASL letters (A, T, S, N, M, X, Q, P, R, D).
 */
export function summarizeWeakLettersForSelfTest(
  attempts: ReadonlyArray<SelfTestAttemptRecord>,
  targetLetters: ReadonlyArray<string> = ASL_WEAK_LETTER_TARGETS,
): WeakLetterSelfTestRow[] {
  return targetLetters.map((letter) => {
    const normLetter = normalizeSelfTestLabel(letter);
    const matching = attempts.filter((a) => normalizeSelfTestLabel(a.targetLabel) === normLetter);
    let hits = 0;
    let noDetection = 0;
    const confusionMap = new Map<string, number>();

    for (const rec of matching) {
      if (rec.matched) {
        hits += 1;
      } else {
        const pred =
          rec.predictedLabel && rec.predictedLabel.trim()
            ? rec.predictedLabel.trim()
            : '(not detected)';
        if (!rec.predictedLabel || !rec.predictedLabel.trim()) {
          noDetection += 1;
        }
        confusionMap.set(pred, (confusionMap.get(pred) ?? 0) + 1);
      }
    }

    const confusions = Array.from(confusionMap.entries())
      .map(([predictedLabel, count]) => ({ predictedLabel, count }))
      .sort((a, b) => b.count - a.count || a.predictedLabel.localeCompare(b.predictedLabel));

    return {
      letter,
      attempts: matching.length,
      hits,
      noDetection,
      hitRate: matching.length > 0 ? hits / matching.length : null,
      confusions,
    };
  });
}

const DB_NAME = 'signspeak-selftest-db';
const DB_VERSION = 1;
const STORE_NAME = 'runs';

function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/**
 * Builds a self-test prompt deck with `attemptsPerLabel` attempts for every label.
 * When `shuffle` is true (default), prompts are randomized and adjacent duplicates are
 * separated where possible so each attempt requires forming the sign fresh.
 */
export function createSelfTestDeck(
  labels: ReadonlyArray<string>,
  attemptsPerLabel = 3,
  options?: { shuffle?: boolean; seed?: number },
): SelfTestPrompt[] {
  const uniqueLabels = Array.from(new Set(labels.map((l) => l.trim()).filter(Boolean)));
  const count = Math.max(1, Math.floor(attemptsPerLabel));
  const shuffle = options?.shuffle ?? true;

  if (uniqueLabels.length === 0) return [];

  const rng =
    options?.seed !== undefined ? mulberry32(options.seed) : () => Math.random();

  const rawLabels: string[] = [];
  if (shuffle) {
    // Build round-by-round shuffled passes so attempts are evenly spread and adjacent repeats are minimized
    for (let round = 0; round < count; round++) {
      const pass = [...uniqueLabels];
      for (let i = pass.length - 1; i > 0; i--) {
        const j = Math.floor(rng() * (i + 1));
        [pass[i], pass[j]] = [pass[j], pass[i]];
      }
      // Avoid boundary repeat between rounds when >= 2 labels exist
      if (
        rawLabels.length > 0 &&
        pass.length >= 2 &&
        pass[0] === rawLabels[rawLabels.length - 1]
      ) {
        const swapIdx = 1 + Math.floor(rng() * (pass.length - 1));
        [pass[0], pass[swapIdx]] = [pass[swapIdx], pass[0]];
      }
      rawLabels.push(...pass);
    }
  } else {
    for (const label of uniqueLabels) {
      for (let a = 0; a < count; a++) {
        rawLabels.push(label);
      }
    }
  }

  const seenCounts = new Map<string, number>();
  return rawLabels.map((label, idx) => {
    const attemptNumber = (seenCounts.get(label) ?? 0) + 1;
    seenCounts.set(label, attemptNumber);
    return {
      id: `p-${idx + 1}-${label}-${attemptNumber}`,
      label,
      attemptNumber,
      totalAttemptsForLabel: count,
    };
  });
}

export function normalizeSelfTestLabel(label: string | null | undefined): string {
  return (label ?? '').trim().toLowerCase();
}

export function isSelfTestMatch(
  targetLabel: string,
  predictedLabel: string | null | undefined,
): boolean {
  if (!predictedLabel) return false;
  return normalizeSelfTestLabel(targetLabel) === normalizeSelfTestLabel(predictedLabel);
}

/**
 * Summarizes a local self-test run into per-label hit rates and a sorted confusion list.
 */
export function summarizeSelfTestRun(
  attempts: ReadonlyArray<SelfTestAttemptRecord>,
): SelfTestRunSummary {
  const byLabel = new Map<string, { attempts: number; hits: number; noDetection: number }>();
  const confusionCounts = new Map<string, { trueLabel: string; predictedLabel: string; count: number }>();

  let totalHits = 0;
  let totalNoDetection = 0;

  for (const rec of attempts) {
    const entry = byLabel.get(rec.targetLabel) ?? { attempts: 0, hits: 0, noDetection: 0 };
    entry.attempts += 1;
    if (rec.matched) {
      entry.hits += 1;
      totalHits += 1;
    } else {
      const predDisplay = rec.predictedLabel && rec.predictedLabel.trim() ? rec.predictedLabel : '(not detected)';
      if (!rec.predictedLabel || !rec.predictedLabel.trim()) {
        entry.noDetection += 1;
        totalNoDetection += 1;
      }
      const key = `${rec.targetLabel}|||${predDisplay}`;
      const existing = confusionCounts.get(key) ?? {
        trueLabel: rec.targetLabel,
        predictedLabel: predDisplay,
        count: 0,
      };
      existing.count += 1;
      confusionCounts.set(key, existing);
    }
    byLabel.set(rec.targetLabel, entry);
  }

  const perLabel: PerLabelSelfTestStat[] = Array.from(byLabel.entries())
    .map(([label, st]) => ({
      label,
      attempts: st.attempts,
      hits: st.hits,
      noDetection: st.noDetection,
      hitRate: st.attempts > 0 ? st.hits / st.attempts : 0,
    }))
    .sort((a, b) => a.hitRate - b.hitRate || a.label.localeCompare(b.label));

  const confusions: SelfTestConfusion[] = Array.from(confusionCounts.values())
    .map((c) => {
      const total = byLabel.get(c.trueLabel)?.attempts ?? 1;
      return {
        trueLabel: c.trueLabel,
        predictedLabel: c.predictedLabel,
        count: c.count,
        trueLabelTotal: total,
        rate: c.count / total,
      };
    })
    .sort((a, b) => b.count - a.count || b.rate - a.rate || a.trueLabel.localeCompare(b.trueLabel));

  const totalAttempts = attempts.length;
  return {
    totalAttempts,
    totalHits,
    totalNoDetection,
    overallHitRate: totalAttempts > 0 ? totalHits / totalAttempts : 0,
    perLabel,
    confusions,
  };
}

export function exportSelfTestRunToJson(run: SelfTestRun): string {
  const summary = summarizeSelfTestRun(run.attempts);
  return JSON.stringify(
    {
      schemaVersion: 'signspeak-selftest-v1',
      disclaimer: SELF_TEST_DISCLAIMER,
      run,
      summary,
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

export function exportSelfTestRunToCsv(run: SelfTestRun): string {
  const header = [
    'run_id',
    'language',
    'preset',
    'completed_at',
    'input_mode',
    'platform',
    'target_label',
    'attempt_number',
    'predicted_label',
    'confidence',
    'matched',
    'source',
    'reformed_before_attempt',
    'recorded_at',
  ];

  const rows = run.attempts.map((a) =>
    [
      run.id,
      run.language,
      run.presetName,
      run.completedAt,
      run.device.inputMode,
      run.device.platform,
      a.targetLabel,
      a.attemptNumber,
      a.predictedLabel ?? '',
      a.confidence.toFixed(4),
      a.matched,
      a.source,
      a.reformedBeforeAttempt,
      a.recordedAt,
    ]
      .map(escapeCsvCell)
      .join(','),
  );

  return [`# ${SELF_TEST_DISCLAIMER}`, header.join(','), ...rows].join('\n');
}

export function buildDeviceMetadata(inputMode: 'camera' | 'simulated'): SelfTestDeviceMetadata {
  if (typeof window === 'undefined' || typeof navigator === 'undefined') {
    return {
      userAgent: 'unknown',
      platform: 'unknown',
      viewportWidth: 0,
      viewportHeight: 0,
      inputMode,
    };
  }
  return {
    userAgent: navigator.userAgent || 'unknown',
    platform: navigator.platform || 'unknown',
    viewportWidth: window.innerWidth,
    viewportHeight: window.innerHeight,
    inputMode,
  };
}

function openSelfTestDb(): Promise<IDBDatabase> {
  return new Promise((resolve, reject) => {
    if (typeof indexedDB === 'undefined') {
      reject(new Error('IndexedDB is unavailable in this environment'));
      return;
    }
    const req = indexedDB.open(DB_NAME, DB_VERSION);
    req.onupgradeneeded = () => {
      const db = req.result;
      if (!db.objectStoreNames.contains(STORE_NAME)) {
        db.createObjectStore(STORE_NAME, { keyPath: 'id' });
      }
    };
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error ?? new Error('Failed to open Self-Test IndexedDB'));
  });
}

export async function saveSelfTestRun(run: SelfTestRun): Promise<void> {
  const db = await openSelfTestDb();
  await new Promise<void>((resolve, reject) => {
    const tx = db.transaction(STORE_NAME, 'readwrite');
    tx.objectStore(STORE_NAME).put(run);
    tx.oncomplete = () => resolve();
    tx.onerror = () => reject(tx.error ?? new Error('Failed to save Self-Test run'));
  });
  db.close();
}

export async function loadSelfTestRuns(): Promise<SelfTestRun[]> {
  try {
    const db = await openSelfTestDb();
    const runs = await new Promise<SelfTestRun[]>((resolve, reject) => {
      const tx = db.transaction(STORE_NAME, 'readonly');
      const req = tx.objectStore(STORE_NAME).getAll();
      req.onsuccess = () => resolve((req.result as SelfTestRun[]) ?? []);
      req.onerror = () => reject(req.error ?? new Error('Failed to read Self-Test runs'));
    });
    db.close();
    return runs.sort((a, b) => b.completedAt.localeCompare(a.completedAt));
  } catch {
    return [];
  }
}

export async function deleteSelfTestRun(runId: string): Promise<void> {
  const db = await openSelfTestDb();
  await new Promise<void>((resolve, reject) => {
    const tx = db.transaction(STORE_NAME, 'readwrite');
    tx.objectStore(STORE_NAME).delete(runId);
    tx.oncomplete = () => resolve();
    tx.onerror = () => reject(tx.error ?? new Error('Failed to delete Self-Test run'));
  });
  db.close();
}
