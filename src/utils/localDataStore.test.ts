import test from 'node:test';
import assert from 'node:assert/strict';
import {
  CALIBRATION_SAMPLES_RECORD_KEY,
  KeyValueStore,
  LocalStorageLike,
  SETTINGS_STORAGE_KEY,
  STORAGE_SAVE_ERROR_MESSAGE,
  deleteAllLocalDeviceData,
  deleteDeviceDataCategory,
  exportDeviceDataCategory,
  formatByteSize,
  getDeviceDataInventory,
  getTeachDatasetRecordKey,
  loadCalibrationSamplesWithMigration,
  loadTeachDatasetWithMigration,
  saveCalibrationSamplesToIdb,
  saveTeachDatasetToIdb,
} from './localDataStore';
import {
  LOCAL_SIGNER_ID_KEY,
  USER_DATASET_STORAGE_KEY,
} from '../ml/tfjsTrainer';
import {
  CalibrationAttemptSample,
  PERSONAL_CALIBRATION_META_KEY,
  PERSONAL_CALIBRATION_SAMPLES_KEY,
} from '../ml/personalCalibration';
import { SignDataset } from '../ml/types';

class FakeLocalStorage implements LocalStorageLike {
  private map = new Map<string, string>();
  get length(): number {
    return this.map.size;
  }
  key(index: number): string | null {
    return Array.from(this.map.keys())[index] ?? null;
  }
  getItem(key: string): string | null {
    return this.map.get(key) ?? null;
  }
  setItem(key: string, value: string): void {
    this.map.set(key, value);
  }
  removeItem(key: string): void {
    this.map.delete(key);
  }
}

class FakeKvStore implements KeyValueStore {
  public map = new Map<string, unknown>();
  public failWrites = false;
  public corruptReadBack = false;

  async get<T>(key: string): Promise<T | null> {
    if (!this.map.has(key)) return null;
    const raw = structuredClone(this.map.get(key));
    if (this.corruptReadBack) {
      if (Array.isArray(raw)) return raw.slice(0, Math.max(0, raw.length - 1)) as unknown as T;
      if (raw && typeof raw === 'object' && 'staticSamples' in (raw as Record<string, unknown>)) {
        const ds = raw as SignDataset;
        return { ...ds, staticSamples: ds.staticSamples.slice(0, Math.max(0, ds.staticSamples.length - 1)) } as unknown as T;
      }
    }
    return raw as T;
  }

  async set<T>(key: string, value: T): Promise<void> {
    if (this.failWrites) {
      throw new Error('QuotaExceededError');
    }
    this.map.set(key, structuredClone(value));
  }

  async delete(key: string): Promise<void> {
    this.map.delete(key);
  }

  async clear(): Promise<void> {
    this.map.clear();
  }
}

function makeSampleDataset(): SignDataset {
  return {
    version: 1,
    language: 'ASL',
    windowSize: 30,
    origin: 'teach-tab-single-signer',
    signerId: 'signer-local-test',
    sessionIds: ['session-1'],
    staticSamples: [
      {
        id: 'sample-a-1',
        label: 'A',
        language: 'ASL',
        features: new Array(126).fill(0.1),
        createdAt: 1700000000000,
      },
      {
        id: 'sample-b-1',
        label: 'B',
        language: 'ASL',
        features: new Array(126).fill(0.2),
        createdAt: 1700000001000,
      },
    ],
    dynamicSamples: [],
    exportedAt: '2026-01-01T00:00:00.000Z',
  };
}

function makeCalibrationSamples(): CalibrationAttemptSample[] {
  return [
    {
      id: 'cal-1',
      label: 'A',
      attemptId: 'att-1',
      sessionId: 'sess-1',
      signerId: 'signer-local-test',
      features: new Array(126).fill(0.25),
      promptVariation: 'neutral',
      createdAt: 1700000000000,
    },
  ];
}

test('loadTeachDatasetWithMigration migrates from localStorage to IndexedDB and removes legacy key only after verified read-back', async () => {
  const storage = new FakeLocalStorage();
  const kv = new FakeKvStore();
  const legacy = makeSampleDataset();
  storage.setItem(USER_DATASET_STORAGE_KEY, JSON.stringify(legacy));

  const res = await loadTeachDatasetWithMigration('ASL', { kv, storage });
  assert.equal(res.migrated, true);
  assert.equal(res.errorMessage, undefined);
  assert.equal(res.dataset.staticSamples.length, 2);
  assert.equal(storage.getItem(USER_DATASET_STORAGE_KEY), null);
  const storedInIdb = await kv.get<SignDataset>(getTeachDatasetRecordKey('ASL'));
  assert.equal(storedInIdb?.staticSamples.length, 2);
});

test('loadTeachDatasetWithMigration keeps legacy localStorage intact when IndexedDB write or read-back verification fails', async () => {
  const storage = new FakeLocalStorage();
  const kv = new FakeKvStore();
  const legacy = makeSampleDataset();
  storage.setItem(USER_DATASET_STORAGE_KEY, JSON.stringify(legacy));

  // Case 1: write fails (quota/blocked)
  kv.failWrites = true;
  const blockedRes = await loadTeachDatasetWithMigration('ASL', { kv, storage });
  assert.equal(blockedRes.migrated, false);
  assert.equal(blockedRes.errorMessage, STORAGE_SAVE_ERROR_MESSAGE);
  assert.equal(blockedRes.dataset.staticSamples.length, 2);
  assert.ok(storage.getItem(USER_DATASET_STORAGE_KEY), 'legacy localStorage must remain intact when IDB write fails');

  // Case 2: read-back verification detects missing sample
  kv.failWrites = false;
  kv.corruptReadBack = true;
  const mismatchRes = await loadTeachDatasetWithMigration('ASL', { kv, storage });
  assert.equal(mismatchRes.migrated, false);
  assert.equal(mismatchRes.errorMessage, STORAGE_SAVE_ERROR_MESSAGE);
  assert.ok(storage.getItem(USER_DATASET_STORAGE_KEY), 'legacy localStorage must remain intact when verification fails');
});

test('loadCalibrationSamplesWithMigration verifies read-back before removing localStorage copy', async () => {
  const storage = new FakeLocalStorage();
  const kv = new FakeKvStore();
  const samples = makeCalibrationSamples();
  storage.setItem(PERSONAL_CALIBRATION_SAMPLES_KEY, JSON.stringify(samples));

  const res = await loadCalibrationSamplesWithMigration({ kv, storage });
  assert.equal(res.migrated, true);
  assert.equal(res.samples.length, 1);
  assert.equal(storage.getItem(PERSONAL_CALIBRATION_SAMPLES_KEY), null);
  const inIdb = await kv.get<CalibrationAttemptSample[]>(CALIBRATION_SAMPLES_RECORD_KEY);
  assert.equal(inIdb?.length, 1);
});

test('saveTeachDatasetToIdb and saveCalibrationSamplesToIdb return clear error message when storage is full or blocked', async () => {
  const kv = new FakeKvStore();
  kv.failWrites = true;

  const dsRes = await saveTeachDatasetToIdb(makeSampleDataset(), { kv });
  assert.equal(dsRes.ok, false);
  assert.equal(dsRes.errorMessage, STORAGE_SAVE_ERROR_MESSAGE);

  const calRes = await saveCalibrationSamplesToIdb(makeCalibrationSamples(), { kv });
  assert.equal(calRes.ok, false);
  assert.equal(calRes.errorMessage, STORAGE_SAVE_ERROR_MESSAGE);
});

test('inventory, export, per-category delete, and deleteAllLocalDeviceData manage all local categories cleanly', async () => {
  const storage = new FakeLocalStorage();
  const kv = new FakeKvStore();

  storage.setItem(SETTINGS_STORAGE_KEY, JSON.stringify({ language: 'ASL', theme: 'light' }));
  storage.setItem(LOCAL_SIGNER_ID_KEY, 'signer-abc');
  storage.setItem(PERSONAL_CALIBRATION_META_KEY, JSON.stringify({ active: true }));
  await saveTeachDatasetToIdb(makeSampleDataset(), { kv, storage });
  await saveCalibrationSamplesToIdb(makeCalibrationSamples(), { kv, storage });

  const inv = await getDeviceDataInventory({ kv, storage });
  assert.equal(inv.categories.length, 6);
  assert.ok(inv.totalApproxBytes > 0);
  const teachCat = inv.categories.find((c) => c.id === 'teach-samples');
  assert.equal(teachCat?.hasData, true);
  assert.ok(teachCat?.itemSummary.includes('2 samples'));

  const exported = await exportDeviceDataCategory('teach-samples', { kv, storage });
  assert.ok(exported.filename.startsWith('signspeak-teach-samples-'));
  const parsedExport = JSON.parse(exported.json);
  assert.equal(parsedExport.ASL.staticSamples.length, 2);

  await deleteDeviceDataCategory('teach-samples', { kv, storage });
  const afterOneDelete = await getDeviceDataInventory({ kv, storage });
  assert.equal(afterOneDelete.categories.find((c) => c.id === 'teach-samples')?.hasData, false);
  assert.equal(afterOneDelete.categories.find((c) => c.id === 'settings')?.hasData, true);

  await deleteAllLocalDeviceData({ kv, storage });
  const afterWipe = await getDeviceDataInventory({ kv, storage });
  assert.equal(afterWipe.totalApproxBytes, 0);
  assert.equal(storage.length, 0);
  assert.equal(kv.map.size, 0);
});

test('formatByteSize formats bytes, KB, and MB cleanly', () => {
  assert.equal(formatByteSize(0), '0 B');
  assert.equal(formatByteSize(512), '512 B');
  assert.equal(formatByteSize(2048), '2.0 KB');
  assert.equal(formatByteSize(15 * 1024), '15 KB');
  assert.equal(formatByteSize(3.5 * 1024 * 1024), '3.5 MB');
});
