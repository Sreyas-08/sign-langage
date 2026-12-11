import * as tf from '@tensorflow/tfjs';
import {
  AbComparisonRunRecord,
  loadAbComparisonRuns,
} from '../ml/abComparison';
import {
  CalibrationAttemptSample,
  PERSONAL_CALIBRATION_META_KEY,
  PERSONAL_CALIBRATION_MODEL_DB_URL,
  PERSONAL_CALIBRATION_SAMPLES_KEY,
} from '../ml/personalCalibration';
import { SelfTestRun, loadSelfTestRuns } from '../ml/selfTest';
import {
  LOCAL_SIGNER_ID_KEY,
  USER_DATASET_STORAGE_KEY,
  USER_DYNAMIC_META_KEY,
  USER_DYNAMIC_MODEL_DB_URL,
  USER_ISL_DATASET_STORAGE_KEY,
  USER_ISL_DYNAMIC_META_KEY,
  USER_ISL_DYNAMIC_MODEL_DB_URL,
  USER_ISL_STATIC_META_KEY,
  USER_ISL_STATIC_MODEL_DB_URL,
  USER_STATIC_META_KEY,
  USER_STATIC_MODEL_DB_URL,
  getOrCreateLocalSignerId,
  getUserStoragePaths,
} from '../ml/tfjsTrainer';
import {
  DEFAULT_WINDOW_SIZE,
  SignDataset,
  SignLanguageCode,
} from '../ml/types';

export const USER_DATA_DB_NAME = 'signspeak-user-data-v1';
export const USER_DATA_DB_VERSION = 1;
export const USER_DATA_STORE_NAME = 'records';

export const SETTINGS_STORAGE_KEY = 'signspeak_settings_v1';
export const LEGACY_STATIC_META_KEY = 'signspeak_custom_static_meta_v1';
export const LEGACY_DYNAMIC_META_KEY = 'signspeak_custom_dynamic_meta_v1';
export const LEGACY_DATASET_STORAGE_KEY = 'signspeak_custom_dataset_v1';
export const LEGACY_STATIC_MODEL_DB_URL = 'indexeddb://signspeak-custom-static';
export const LEGACY_DYNAMIC_MODEL_DB_URL = 'indexeddb://signspeak-custom-dynamic';

export const SELF_TEST_DB_NAME = 'signspeak-selftest-db';
export const AB_RUNS_DB_NAME = 'signspeak-ab-runs-db';

export const STORAGE_SAVE_ERROR_MESSAGE =
  "Couldn't save your samples on this device: storage is full or blocked";

export interface StorageSaveResult {
  ok: boolean;
  errorMessage?: string;
}

export interface KeyValueStore {
  get<T>(key: string): Promise<T | null>;
  set<T>(key: string, value: T): Promise<void>;
  delete(key: string): Promise<void>;
  clear(): Promise<void>;
}

export interface LocalStorageLike {
  getItem(key: string): string | null;
  setItem(key: string, value: string): void;
  removeItem(key: string): void;
  readonly length: number;
  key(index: number): string | null;
}

export interface StoreAdapters {
  kv?: KeyValueStore;
  storage?: LocalStorageLike | null;
}

export type DeviceDataCategoryId =
  | 'settings'
  | 'teach-samples'
  | 'calibration'
  | 'trained-models'
  | 'self-test-ab'
  | 'signer-id';

export interface DeviceDataCategorySummary {
  id: DeviceDataCategoryId;
  title: string;
  description: string;
  approxBytes: number;
  itemSummary: string;
  hasData: boolean;
  canExport: boolean;
}

export interface DeviceDataInventory {
  categories: DeviceDataCategorySummary[];
  totalApproxBytes: number;
}

export function getTeachDatasetRecordKey(language: SignLanguageCode): string {
  return `teach_dataset_${language}`;
}

export const CALIBRATION_SAMPLES_RECORD_KEY = 'personal_calibration_samples_ASL';

function getDefaultLocalStorage(): LocalStorageLike | null {
  try {
    if (typeof window !== 'undefined' && window.localStorage) {
      return window.localStorage;
    }
    if (typeof globalThis !== 'undefined' && 'localStorage' in globalThis && globalThis.localStorage) {
      return globalThis.localStorage;
    }
  } catch {
    return null;
  }
  return null;
}

function openUserDataDb(): Promise<IDBDatabase> {
  return new Promise((resolve, reject) => {
    if (typeof indexedDB === 'undefined') {
      reject(new Error('IndexedDB is unavailable in this environment'));
      return;
    }
    const req = indexedDB.open(USER_DATA_DB_NAME, USER_DATA_DB_VERSION);
    req.onupgradeneeded = () => {
      const db = req.result;
      if (!db.objectStoreNames.contains(USER_DATA_STORE_NAME)) {
        db.createObjectStore(USER_DATA_STORE_NAME);
      }
    };
    req.onsuccess = () => resolve(req.result);
    req.onerror = () =>
      reject(req.error ?? new Error('Failed to open SignSpeak user data IndexedDB'));
  });
}

export class BrowserIndexedDbStore implements KeyValueStore {
  async get<T>(key: string): Promise<T | null> {
    const db = await openUserDataDb();
    try {
      return await new Promise<T | null>((resolve, reject) => {
        const tx = db.transaction(USER_DATA_STORE_NAME, 'readonly');
        const req = tx.objectStore(USER_DATA_STORE_NAME).get(key);
        req.onsuccess = () => resolve((req.result as T | undefined) ?? null);
        req.onerror = () => reject(req.error ?? new Error(`Failed to read key ${key}`));
      });
    } finally {
      db.close();
    }
  }

  async set<T>(key: string, value: T): Promise<void> {
    const db = await openUserDataDb();
    try {
      await new Promise<void>((resolve, reject) => {
        const tx = db.transaction(USER_DATA_STORE_NAME, 'readwrite');
        tx.objectStore(USER_DATA_STORE_NAME).put(value, key);
        tx.oncomplete = () => resolve();
        tx.onerror = () => reject(tx.error ?? new Error(`Failed to save key ${key}`));
        tx.onabort = () => reject(tx.error ?? new Error(`Aborted save for key ${key}`));
      });
    } finally {
      db.close();
    }
  }

  async delete(key: string): Promise<void> {
    const db = await openUserDataDb();
    try {
      await new Promise<void>((resolve, reject) => {
        const tx = db.transaction(USER_DATA_STORE_NAME, 'readwrite');
        tx.objectStore(USER_DATA_STORE_NAME).delete(key);
        tx.oncomplete = () => resolve();
        tx.onerror = () => reject(tx.error ?? new Error(`Failed to delete key ${key}`));
      });
    } finally {
      db.close();
    }
  }

  async clear(): Promise<void> {
    const db = await openUserDataDb();
    try {
      await new Promise<void>((resolve, reject) => {
        const tx = db.transaction(USER_DATA_STORE_NAME, 'readwrite');
        tx.objectStore(USER_DATA_STORE_NAME).clear();
        tx.oncomplete = () => resolve();
        tx.onerror = () => reject(tx.error ?? new Error('Failed to clear user data store'));
      });
    } finally {
      db.close();
    }
  }
}

const defaultKvStore = new BrowserIndexedDbStore();

export function createEmptyDataset(language: SignLanguageCode): SignDataset {
  return {
    version: 1,
    language,
    windowSize: DEFAULT_WINDOW_SIZE,
    origin: 'teach-tab-single-signer',
    signerId: getOrCreateLocalSignerId(),
    sessionIds: [],
    staticSamples: [],
    dynamicSamples: [],
    exportedAt: new Date().toISOString(),
  };
}

function normalizeDataset(raw: unknown, language: SignLanguageCode): SignDataset | null {
  if (!raw || typeof raw !== 'object') return null;
  const candidate = raw as Partial<SignDataset>;
  if (candidate.version !== 1 || !Array.isArray(candidate.staticSamples)) return null;
  return {
    version: 1,
    language,
    windowSize: typeof candidate.windowSize === 'number' ? candidate.windowSize : DEFAULT_WINDOW_SIZE,
    origin: candidate.origin ?? 'teach-tab-single-signer',
    signerId: candidate.signerId ?? getOrCreateLocalSignerId(),
    sessionIds: Array.isArray(candidate.sessionIds) ? candidate.sessionIds : [],
    staticSamples: candidate.staticSamples,
    dynamicSamples: Array.isArray(candidate.dynamicSamples) ? candidate.dynamicSamples : [],
    exportedAt: typeof candidate.exportedAt === 'string' ? candidate.exportedAt : new Date().toISOString(),
  };
}

function datasetsMatch(expected: SignDataset, actual: SignDataset | null): boolean {
  if (!actual) return false;
  if (actual.version !== expected.version || actual.language !== expected.language) return false;
  if (actual.staticSamples.length !== expected.staticSamples.length) return false;
  if (actual.dynamicSamples.length !== expected.dynamicSamples.length) return false;
  for (let i = 0; i < expected.staticSamples.length; i++) {
    if (actual.staticSamples[i]?.id !== expected.staticSamples[i]?.id) return false;
  }
  for (let i = 0; i < expected.dynamicSamples.length; i++) {
    if (actual.dynamicSamples[i]?.id !== expected.dynamicSamples[i]?.id) return false;
  }
  return true;
}

function calibrationSamplesMatch(
  expected: readonly CalibrationAttemptSample[],
  actual: readonly CalibrationAttemptSample[] | null,
): boolean {
  if (!actual || actual.length !== expected.length) return false;
  for (let i = 0; i < expected.length; i++) {
    if (actual[i]?.id !== expected[i]?.id || actual[i]?.attemptId !== expected[i]?.attemptId) {
      return false;
    }
  }
  return true;
}

function safeJsonByteLength(value: unknown): number {
  if (value == null) return 0;
  try {
    const serialized = typeof value === 'string' ? value : JSON.stringify(value);
    if (!serialized) return 0;
    if (typeof TextEncoder !== 'undefined') {
      return new TextEncoder().encode(serialized).byteLength;
    }
    return serialized.length * 2;
  } catch {
    return 0;
  }
}

export function formatByteSize(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes <= 0) return '0 B';
  if (bytes < 1024) return `${Math.round(bytes)} B`;
  const kb = bytes / 1024;
  if (kb < 1024) return `${kb < 10 ? kb.toFixed(1) : Math.round(kb)} KB`;
  const mb = kb / 1024;
  return `${mb < 10 ? mb.toFixed(1) : Math.round(mb)} MB`;
}

/**
 * Loads the user's Teach dataset for `language` from IndexedDB, performing a
 * verified one-time migration from legacy localStorage keys if present.
 * Legacy localStorage keys are ONLY removed after the IndexedDB copy is read
 * back and verified to contain every sample.
 */
export async function loadTeachDatasetWithMigration(
  language: SignLanguageCode,
  adapters?: StoreAdapters,
): Promise<{ dataset: SignDataset; migrated: boolean; errorMessage?: string }> {
  const kv = adapters?.kv ?? defaultKvStore;
  const storage = adapters?.storage !== undefined ? adapters.storage : getDefaultLocalStorage();
  const recordKey = getTeachDatasetRecordKey(language);
  const paths = getUserStoragePaths(language);

  let idbDataset: SignDataset | null = null;
  let idbReadFailed = false;
  try {
    const rawIdb = await kv.get<SignDataset>(recordKey);
    idbDataset = normalizeDataset(rawIdb, language);
  } catch {
    idbReadFailed = true;
  }

  // Inspect legacy localStorage keys (v2 dataset key and ASL v1 dataset key)
  let legacyDataset: SignDataset | null = null;
  const legacyKeysToClean: string[] = [];
  if (storage) {
    const candidateKeys = [paths.datasetKey, paths.legacyDatasetKey].filter(
      (k): k is string => Boolean(k),
    );
    for (const key of candidateKeys) {
      try {
        const raw = storage.getItem(key);
        if (raw) {
          const parsed = normalizeDataset(JSON.parse(raw), language);
          if (parsed) {
            if (!legacyDataset) {
              legacyDataset = parsed;
            }
            legacyKeysToClean.push(key);
          }
        }
      } catch {
        // Ignore malformed legacy entry
      }
    }
  }

  const idbSampleCount = idbDataset
    ? idbDataset.staticSamples.length + idbDataset.dynamicSamples.length
    : 0;
  const legacySampleCount = legacyDataset
    ? legacyDataset.staticSamples.length + legacyDataset.dynamicSamples.length
    : 0;

  // Migrate legacy localStorage -> IndexedDB if IDB doesn't already hold the data
  if (legacyDataset && (!idbDataset || (idbSampleCount === 0 && legacySampleCount > 0))) {
    try {
      await kv.set(recordKey, legacyDataset);
      const readBack = normalizeDataset(await kv.get<SignDataset>(recordKey), language);
      if (datasetsMatch(legacyDataset, readBack)) {
        for (const key of legacyKeysToClean) {
          try {
            storage?.removeItem(key);
          } catch {
            // Ignore cleanup failure
          }
        }
        return { dataset: readBack!, migrated: true };
      }
      // Verification failed: keep legacy localStorage intact!
      return {
        dataset: legacyDataset,
        migrated: false,
        errorMessage: STORAGE_SAVE_ERROR_MESSAGE,
      };
    } catch {
      // IndexedDB blocked or full: keep legacy localStorage intact!
      return {
        dataset: legacyDataset,
        migrated: false,
        errorMessage: STORAGE_SAVE_ERROR_MESSAGE,
      };
    }
  }

  if (idbDataset) {
    // IDB already holds the dataset; clean up any redundant empty/older localStorage copy
    if (legacyKeysToClean.length > 0 && idbSampleCount >= legacySampleCount) {
      for (const key of legacyKeysToClean) {
        try {
          storage?.removeItem(key);
        } catch {
          // Ignore cleanup failure
        }
      }
    }
    return { dataset: idbDataset, migrated: false };
  }

  if (legacyDataset) {
    return {
      dataset: legacyDataset,
      migrated: false,
      errorMessage: idbReadFailed ? STORAGE_SAVE_ERROR_MESSAGE : undefined,
    };
  }

  return { dataset: createEmptyDataset(language), migrated: false };
}

export async function saveTeachDatasetToIdb(
  dataset: SignDataset,
  adapters?: StoreAdapters,
): Promise<StorageSaveResult> {
  const kv = adapters?.kv ?? defaultKvStore;
  const recordKey = getTeachDatasetRecordKey(dataset.language);
  try {
    await kv.set(recordKey, dataset);
    return { ok: true };
  } catch {
    return { ok: false, errorMessage: STORAGE_SAVE_ERROR_MESSAGE };
  }
}

/**
 * Loads personal calibration samples from IndexedDB with verified migration
 * from legacy localStorage (`signspeak_personal_calibration_samples_v1`).
 */
export async function loadCalibrationSamplesWithMigration(
  adapters?: StoreAdapters,
): Promise<{
  samples: CalibrationAttemptSample[];
  migrated: boolean;
  errorMessage?: string;
}> {
  const kv = adapters?.kv ?? defaultKvStore;
  const storage = adapters?.storage !== undefined ? adapters.storage : getDefaultLocalStorage();

  let idbSamples: CalibrationAttemptSample[] | null = null;
  try {
    const rawIdb = await kv.get<CalibrationAttemptSample[]>(CALIBRATION_SAMPLES_RECORD_KEY);
    if (Array.isArray(rawIdb)) {
      idbSamples = rawIdb;
    }
  } catch {
    idbSamples = null;
  }

  let legacySamples: CalibrationAttemptSample[] | null = null;
  if (storage) {
    try {
      const raw = storage.getItem(PERSONAL_CALIBRATION_SAMPLES_KEY);
      if (raw) {
        const parsed = JSON.parse(raw) as unknown;
        if (Array.isArray(parsed)) {
          legacySamples = parsed as CalibrationAttemptSample[];
        }
      }
    } catch {
      legacySamples = null;
    }
  }

  if (legacySamples && (!idbSamples || (idbSamples.length === 0 && legacySamples.length > 0))) {
    try {
      await kv.set(CALIBRATION_SAMPLES_RECORD_KEY, legacySamples);
      const readBack = await kv.get<CalibrationAttemptSample[]>(CALIBRATION_SAMPLES_RECORD_KEY);
      if (calibrationSamplesMatch(legacySamples, Array.isArray(readBack) ? readBack : null)) {
        try {
          storage?.removeItem(PERSONAL_CALIBRATION_SAMPLES_KEY);
        } catch {
          // Ignore cleanup error
        }
        return { samples: readBack!, migrated: true };
      }
      return {
        samples: legacySamples,
        migrated: false,
        errorMessage: STORAGE_SAVE_ERROR_MESSAGE,
      };
    } catch {
      return {
        samples: legacySamples,
        migrated: false,
        errorMessage: STORAGE_SAVE_ERROR_MESSAGE,
      };
    }
  }

  if (idbSamples) {
    if (legacySamples && idbSamples.length >= legacySamples.length) {
      try {
        storage?.removeItem(PERSONAL_CALIBRATION_SAMPLES_KEY);
      } catch {
        // Ignore cleanup error
      }
    }
    return { samples: idbSamples, migrated: false };
  }

  return { samples: legacySamples ?? [], migrated: false };
}

export async function saveCalibrationSamplesToIdb(
  samples: readonly CalibrationAttemptSample[],
  adapters?: StoreAdapters,
): Promise<StorageSaveResult> {
  const kv = adapters?.kv ?? defaultKvStore;
  try {
    await kv.set(CALIBRATION_SAMPLES_RECORD_KEY, [...samples]);
    return { ok: true };
  } catch {
    return { ok: false, errorMessage: STORAGE_SAVE_ERROR_MESSAGE };
  }
}

async function listTfjsModelSizes(): Promise<Map<string, number>> {
  const sizes = new Map<string, number>();
  try {
    const models = await tf.io.listModels();
    for (const [url, info] of Object.entries(models)) {
      const approx =
        (info.modelTopologyBytes ?? 0) +
        (info.weightSpecsBytes ?? 0) +
        (info.weightDataBytes ?? 0);
      sizes.set(url, approx);
    }
  } catch {
    // Ignore when IndexedDB or TF.js listModels is unavailable
  }
  return sizes;
}

const USER_TRAINED_MODEL_URLS = [
  USER_STATIC_MODEL_DB_URL,
  USER_DYNAMIC_MODEL_DB_URL,
  USER_ISL_STATIC_MODEL_DB_URL,
  USER_ISL_DYNAMIC_MODEL_DB_URL,
  LEGACY_STATIC_MODEL_DB_URL,
  LEGACY_DYNAMIC_MODEL_DB_URL,
] as const;

const USER_TRAINED_META_KEYS = [
  USER_STATIC_META_KEY,
  USER_DYNAMIC_META_KEY,
  USER_ISL_STATIC_META_KEY,
  USER_ISL_DYNAMIC_META_KEY,
  LEGACY_STATIC_META_KEY,
  LEGACY_DYNAMIC_META_KEY,
] as const;

function deleteIndexedDbByName(dbName: string): Promise<void> {
  return new Promise((resolve) => {
    if (typeof indexedDB === 'undefined') {
      resolve();
      return;
    }
    try {
      const req = indexedDB.deleteDatabase(dbName);
      req.onsuccess = () => resolve();
      req.onerror = () => resolve();
      req.onblocked = () => resolve();
    } catch {
      resolve();
    }
  });
}

export async function getDeviceDataInventory(
  adapters?: StoreAdapters,
): Promise<DeviceDataInventory> {
  const kv = adapters?.kv ?? defaultKvStore;
  const storage = adapters?.storage !== undefined ? adapters.storage : getDefaultLocalStorage();

  // 1. Settings
  const settingsRaw = storage?.getItem(SETTINGS_STORAGE_KEY) ?? null;
  const settingsBytes = safeJsonByteLength(settingsRaw);

  // 2. Teach samples (ASL & ISL in IDB + any unmigrated localStorage)
  let aslDataset: SignDataset | null = null;
  let islDataset: SignDataset | null = null;
  try {
    aslDataset = normalizeDataset(await kv.get(getTeachDatasetRecordKey('ASL')), 'ASL');
    islDataset = normalizeDataset(await kv.get(getTeachDatasetRecordKey('ISL')), 'ISL');
  } catch {
    // Ignore IDB errors
  }
  const unmigratedAsl = storage?.getItem(USER_DATASET_STORAGE_KEY) ?? storage?.getItem(LEGACY_DATASET_STORAGE_KEY) ?? null;
  const unmigratedIsl = storage?.getItem(USER_ISL_DATASET_STORAGE_KEY) ?? null;
  const teachBytes =
    safeJsonByteLength(aslDataset) +
    safeJsonByteLength(islDataset) +
    (!aslDataset ? safeJsonByteLength(unmigratedAsl) : 0) +
    (!islDataset ? safeJsonByteLength(unmigratedIsl) : 0);
  const aslCount =
    (aslDataset?.staticSamples.length ?? 0) + (aslDataset?.dynamicSamples.length ?? 0);
  const islCount =
    (islDataset?.staticSamples.length ?? 0) + (islDataset?.dynamicSamples.length ?? 0);
  const totalTeachSamples = aslCount + islCount;

  // 3. Personal calibration
  let calSamples: CalibrationAttemptSample[] = [];
  try {
    const raw = await kv.get<CalibrationAttemptSample[]>(CALIBRATION_SAMPLES_RECORD_KEY);
    if (Array.isArray(raw)) calSamples = raw;
  } catch {
    // Ignore
  }
  const calMetaRaw = storage?.getItem(PERSONAL_CALIBRATION_META_KEY) ?? null;
  const calLegacySamplesRaw = storage?.getItem(PERSONAL_CALIBRATION_SAMPLES_KEY) ?? null;
  const tfSizes = await listTfjsModelSizes();
  const calModelBytes = tfSizes.get(PERSONAL_CALIBRATION_MODEL_DB_URL) ?? 0;
  const calBytes =
    (calSamples.length > 0 ? safeJsonByteLength(calSamples) : 0) +
    safeJsonByteLength(calMetaRaw) +
    (calSamples.length === 0 ? safeJsonByteLength(calLegacySamplesRaw) : 0) +
    calModelBytes;
  const hasCal = calSamples.length > 0 || Boolean(calMetaRaw) || calModelBytes > 0;

  // 4. Trained personal models
  let trainedModelBytes = 0;
  let trainedModelCount = 0;
  for (const url of USER_TRAINED_MODEL_URLS) {
    const size = tfSizes.get(url);
    if (size && size > 0) {
      trainedModelBytes += size;
      trainedModelCount += 1;
    }
  }
  for (const key of USER_TRAINED_META_KEYS) {
    const raw = storage?.getItem(key) ?? null;
    if (raw) {
      trainedModelBytes += safeJsonByteLength(raw);
    }
  }

  // 5. Self-Test & A/B runs
  let selfTestRuns: SelfTestRun[] = [];
  let abRuns: AbComparisonRunRecord[] = [];
  try {
    selfTestRuns = await loadSelfTestRuns();
  } catch {
    selfTestRuns = [];
  }
  try {
    abRuns = await loadAbComparisonRuns();
  } catch {
    abRuns = [];
  }
  const runsBytes =
    (selfTestRuns.length > 0 ? safeJsonByteLength(selfTestRuns) : 0) +
    (abRuns.length > 0 ? safeJsonByteLength(abRuns) : 0);
  const totalRuns = selfTestRuns.length + abRuns.length;

  // 6. Signer ID
  const signerIdRaw = storage?.getItem(LOCAL_SIGNER_ID_KEY) ?? null;
  const signerIdBytes = safeJsonByteLength(signerIdRaw);

  const categories: DeviceDataCategorySummary[] = [
    {
      id: 'settings',
      title: 'App settings & preferences',
      description: 'Language, theme, reading speed, voice, and camera display preferences.',
      approxBytes: settingsBytes,
      itemSummary: settingsRaw ? 'Saved on this device' : 'Using defaults',
      hasData: Boolean(settingsRaw),
      canExport: Boolean(settingsRaw),
    },
    {
      id: 'teach-samples',
      title: 'Teach landmark samples (no video)',
      description: 'Normalized hand-point coordinates recorded in the Teach tab (ASL & ISL).',
      approxBytes: teachBytes,
      itemSummary:
        totalTeachSamples > 0
          ? `${totalTeachSamples} sample${totalTeachSamples === 1 ? '' : 's'} (ASL: ${aslCount}, ISL: ${islCount})`
          : 'No samples saved',
      hasData: totalTeachSamples > 0 || Boolean(unmigratedAsl) || Boolean(unmigratedIsl),
      canExport: totalTeachSamples > 0 || Boolean(unmigratedAsl) || Boolean(unmigratedIsl),
    },
    {
      id: 'calibration',
      title: 'Personal calibration samples & layer',
      description: 'Your ASL calibration landmark attempts and personal adjustment layer.',
      approxBytes: calBytes,
      itemSummary: hasCal
        ? `${calSamples.length} sample${calSamples.length === 1 ? '' : 's'}${calModelBytes > 0 ? ' + active layer' : ''}`
        : 'Not calibrated',
      hasData: hasCal,
      canExport: hasCal,
    },
    {
      id: 'trained-models',
      title: 'Personal trained models (Teach tab)',
      description: 'On-device TensorFlow.js models trained from your Teach samples.',
      approxBytes: trainedModelBytes,
      itemSummary:
        trainedModelCount > 0
          ? `${trainedModelCount} model${trainedModelCount === 1 ? '' : 's'} saved`
          : 'No personal models',
      hasData: trainedModelBytes > 0,
      canExport: trainedModelBytes > 0,
    },
    {
      id: 'self-test-ab',
      title: 'Self-Test & A/B comparison runs',
      description: 'Local numeric check results (labels, timings, scores; no video or images).',
      approxBytes: runsBytes,
      itemSummary:
        totalRuns > 0
          ? `${selfTestRuns.length} Self-Test, ${abRuns.length} A/B run${abRuns.length === 1 ? '' : 's'}`
          : 'No runs saved',
      hasData: totalRuns > 0,
      canExport: totalRuns > 0,
    },
    {
      id: 'signer-id',
      title: 'Anonymous local signer ID',
      description: 'Random device-local ID used to tag your exported landmark JSON.',
      approxBytes: signerIdBytes,
      itemSummary: signerIdRaw ? signerIdRaw : 'Not created yet',
      hasData: Boolean(signerIdRaw),
      canExport: Boolean(signerIdRaw),
    },
  ];

  const totalApproxBytes = categories.reduce((sum, c) => sum + c.approxBytes, 0);
  return { categories, totalApproxBytes };
}

export async function exportDeviceDataCategory(
  categoryId: DeviceDataCategoryId,
  adapters?: StoreAdapters,
): Promise<{ filename: string; json: string }> {
  const kv = adapters?.kv ?? defaultKvStore;
  const storage = adapters?.storage !== undefined ? adapters.storage : getDefaultLocalStorage();
  const stamp = new Date().toISOString().slice(0, 10);

  switch (categoryId) {
    case 'settings': {
      const raw = storage?.getItem(SETTINGS_STORAGE_KEY);
      return {
        filename: `signspeak-settings-${stamp}.json`,
        json: JSON.stringify(
          {
            exportedAt: new Date().toISOString(),
            category: 'settings',
            settings: raw ? JSON.parse(raw) : null,
          },
          null,
          2,
        ),
      };
    }
    case 'teach-samples': {
      const asl = await kv.get<SignDataset>(getTeachDatasetRecordKey('ASL')).catch(() => null);
      const isl = await kv.get<SignDataset>(getTeachDatasetRecordKey('ISL')).catch(() => null);
      return {
        filename: `signspeak-teach-samples-${stamp}.json`,
        json: JSON.stringify(
          {
            exportedAt: new Date().toISOString(),
            category: 'teach-samples',
            note: 'Normalized hand landmarks only; no video or images.',
            ASL: asl,
            ISL: isl,
          },
          null,
          2,
        ),
      };
    }
    case 'calibration': {
      const samples =
        (await kv.get<CalibrationAttemptSample[]>(CALIBRATION_SAMPLES_RECORD_KEY).catch(() => null)) ??
        [];
      const metaRaw = storage?.getItem(PERSONAL_CALIBRATION_META_KEY);
      return {
        filename: `signspeak-personal-calibration-${stamp}.json`,
        json: JSON.stringify(
          {
            exportedAt: new Date().toISOString(),
            category: 'calibration',
            note: 'Normalized calibration landmarks & metadata only; no video or images.',
            metadata: metaRaw ? JSON.parse(metaRaw) : null,
            samples,
          },
          null,
          2,
        ),
      };
    }
    case 'trained-models': {
      const metadata: Record<string, unknown> = {};
      for (const key of USER_TRAINED_META_KEYS) {
        const raw = storage?.getItem(key);
        if (raw) {
          try {
            metadata[key] = JSON.parse(raw);
          } catch {
            metadata[key] = raw;
          }
        }
      }
      const sizes = Object.fromEntries(await listTfjsModelSizes());
      return {
        filename: `signspeak-trained-models-info-${stamp}.json`,
        json: JSON.stringify(
          {
            exportedAt: new Date().toISOString(),
            category: 'trained-models',
            note: 'To export full model weights for import on another device, use Export Model in the Teach tab.',
            metadata,
            indexedDbModels: sizes,
          },
          null,
          2,
        ),
      };
    }
    case 'self-test-ab': {
      const [selfTestRuns, abRuns] = await Promise.all([
        loadSelfTestRuns().catch(() => []),
        loadAbComparisonRuns().catch(() => []),
      ]);
      return {
        filename: `signspeak-selftest-and-ab-runs-${stamp}.json`,
        json: JSON.stringify(
          {
            exportedAt: new Date().toISOString(),
            category: 'self-test-ab',
            note: 'Numeric check results only; no video or images.',
            selfTestRuns,
            abRuns,
          },
          null,
          2,
        ),
      };
    }
    case 'signer-id': {
      return {
        filename: `signspeak-signer-id-${stamp}.json`,
        json: JSON.stringify(
          {
            exportedAt: new Date().toISOString(),
            category: 'signer-id',
            signerId: storage?.getItem(LOCAL_SIGNER_ID_KEY) ?? null,
          },
          null,
          2,
        ),
      };
    }
  }
}

export async function deleteDeviceDataCategory(
  categoryId: DeviceDataCategoryId,
  adapters?: StoreAdapters,
): Promise<void> {
  const kv = adapters?.kv ?? defaultKvStore;
  const storage = adapters?.storage !== undefined ? adapters.storage : getDefaultLocalStorage();

  switch (categoryId) {
    case 'settings': {
      try {
        storage?.removeItem(SETTINGS_STORAGE_KEY);
      } catch {
        // Ignore
      }
      return;
    }
    case 'teach-samples': {
      await Promise.allSettled([
        kv.delete(getTeachDatasetRecordKey('ASL')),
        kv.delete(getTeachDatasetRecordKey('ISL')),
      ]);
      for (const key of [
        USER_DATASET_STORAGE_KEY,
        USER_ISL_DATASET_STORAGE_KEY,
        LEGACY_DATASET_STORAGE_KEY,
      ]) {
        try {
          storage?.removeItem(key);
        } catch {
          // Ignore
        }
      }
      return;
    }
    case 'calibration': {
      await kv.delete(CALIBRATION_SAMPLES_RECORD_KEY).catch(() => {});
      try {
        await tf.io.removeModel(PERSONAL_CALIBRATION_MODEL_DB_URL);
      } catch {
        // Ignore if absent
      }
      for (const key of [PERSONAL_CALIBRATION_META_KEY, PERSONAL_CALIBRATION_SAMPLES_KEY]) {
        try {
          storage?.removeItem(key);
        } catch {
          // Ignore
        }
      }
      return;
    }
    case 'trained-models': {
      for (const url of USER_TRAINED_MODEL_URLS) {
        try {
          await tf.io.removeModel(url);
        } catch {
          // Ignore if absent
        }
      }
      for (const key of USER_TRAINED_META_KEYS) {
        try {
          storage?.removeItem(key);
        } catch {
          // Ignore
        }
      }
      return;
    }
    case 'self-test-ab': {
      await Promise.allSettled([
        deleteIndexedDbByName(SELF_TEST_DB_NAME),
        deleteIndexedDbByName(AB_RUNS_DB_NAME),
      ]);
      return;
    }
    case 'signer-id': {
      try {
        storage?.removeItem(LOCAL_SIGNER_ID_KEY);
      } catch {
        // Ignore
      }
      return;
    }
  }
}

/**
 * Deletes every piece of local user data stored by SignSpeak on this device:
 * IndexedDB datasets, calibration layer, trained models, Self-Test & A/B runs,
 * settings, and anonymous local signer ID. Bundled read-only app models are unaffected.
 */
export async function deleteAllLocalDeviceData(adapters?: StoreAdapters): Promise<void> {
  const kv = adapters?.kv ?? defaultKvStore;
  const storage = adapters?.storage !== undefined ? adapters.storage : getDefaultLocalStorage();

  const categories: DeviceDataCategoryId[] = [
    'settings',
    'teach-samples',
    'calibration',
    'trained-models',
    'self-test-ab',
    'signer-id',
  ];

  for (const cat of categories) {
    await deleteDeviceDataCategory(cat, adapters);
  }

  await kv.clear().catch(() => {});
  await Promise.allSettled([
    deleteIndexedDbByName(USER_DATA_DB_NAME),
    deleteIndexedDbByName(SELF_TEST_DB_NAME),
    deleteIndexedDbByName(AB_RUNS_DB_NAME),
  ]);

  // Also clear any stray signspeak_* keys in localStorage
  if (storage) {
    const keysToRemove: string[] = [];
    for (let i = 0; i < storage.length; i++) {
      const key = storage.key(i);
      if (key && key.startsWith('signspeak_')) {
        keysToRemove.push(key);
      }
    }
    for (const key of keysToRemove) {
      try {
        storage.removeItem(key);
      } catch {
        // Ignore
      }
    }
  }
}
