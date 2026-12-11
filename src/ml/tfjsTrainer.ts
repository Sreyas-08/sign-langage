import * as tf from '@tensorflow/tfjs';
import { buildModelInputFeatures } from './normalization';
import {
  VerifiedModelEvaluation,
  checkDynamicModelExportEligibility,
  computeSha256Hex,
  verifyModelEvaluation,
} from './modelEvaluation';
import {
  CalibrationAttemptSample,
  CalibrationCompatibilityCheck,
  DEFAULT_DO_NO_HARM_MAX_DROP,
  PersonalCalibrationMetadata,
  PortablePersonalCalibrationBundle,
  checkPersonalCalibrationCompatibility,
  exportPersonalCalibrationBundle,
  importPersonalCalibrationBundle,
  loadPersonalCalibrationFromStorage,
  predictWithPersonalCalibration,
  resetPersonalCalibrationStorage,
  savePersonalCalibrationToStorage,
  trainPersonalCalibrationHead,
} from './personalCalibration';
import {
  BundledModelMetadata,
  DEFAULT_WINDOW_SIZE,
  DynamicSample,
  MIN_DYNAMIC_SAMPLES_PER_CLASS,
  RecognitionPrediction,
  SignDataset,
  SignLanguageCode,
  StaticSample,
  TWO_HAND_DIM,
  TrainedModelSummary,
  TrainingProgress,
} from './types';

/**
 * Isolated user-model storage namespace.
 * Bundled app models are read-only static assets under /models/<version>/, while
 * user-trained personal models live in a dedicated IndexedDB + localStorage namespace
 * so app updates never overwrite user training data or personal models.
 */
export const USER_STATIC_MODEL_DB_URL = 'indexeddb://signspeak-user-static-model';
export const USER_DYNAMIC_MODEL_DB_URL = 'indexeddb://signspeak-user-dynamic-model';
export const USER_STATIC_META_KEY = 'signspeak_user_static_meta_v2';
export const USER_DYNAMIC_META_KEY = 'signspeak_user_dynamic_meta_v2';
export const USER_DATASET_STORAGE_KEY = 'signspeak_user_dataset_v2';
export const LOCAL_SIGNER_ID_KEY = 'signspeak_local_signer_id_v1';

// Isolated ISL personal model & dataset storage (never overwrites ASL personal models or bundled assets)
export const USER_ISL_STATIC_MODEL_DB_URL = 'indexeddb://signspeak-user-static-model-isl';
export const USER_ISL_DYNAMIC_MODEL_DB_URL = 'indexeddb://signspeak-user-dynamic-model-isl';
export const USER_ISL_STATIC_META_KEY = 'signspeak_user_static_meta_isl_v2';
export const USER_ISL_DYNAMIC_META_KEY = 'signspeak_user_dynamic_meta_isl_v2';
export const USER_ISL_DATASET_STORAGE_KEY = 'signspeak_user_dataset_isl_v2';

// Legacy v1 keys preserved read-only for seamless migration without losing existing user models
const LEGACY_STATIC_MODEL_DB_URL = 'indexeddb://signspeak-custom-static';
const LEGACY_DYNAMIC_MODEL_DB_URL = 'indexeddb://signspeak-custom-dynamic';
const LEGACY_STATIC_META_KEY = 'signspeak_custom_static_meta_v1';
const LEGACY_DYNAMIC_META_KEY = 'signspeak_custom_dynamic_meta_v1';
const LEGACY_DATASET_STORAGE_KEY = 'signspeak_custom_dataset_v1';

export const BUNDLED_STATIC_MODEL_BASE = '/models/asl-static-v5';
export const BUNDLED_ISL_STATIC_MODEL_BASE = '/models/isl-static-v1';
export const BUNDLED_ISL_DYNAMIC_MODEL_BASE = '/models/isl-dynamic-v2';

export function getBundledModelBaseUrl(language: SignLanguageCode): string {
  return language === 'ISL' ? BUNDLED_ISL_STATIC_MODEL_BASE : BUNDLED_STATIC_MODEL_BASE;
}

export function getBundledDynamicModelBaseUrl(language: SignLanguageCode): string | null {
  return language === 'ISL' ? BUNDLED_ISL_DYNAMIC_MODEL_BASE : null;
}

export interface LanguageUserStoragePaths {
  staticModelUrl: string;
  dynamicModelUrl: string;
  staticMetaKey: string;
  dynamicMetaKey: string;
  datasetKey: string;
  legacyStaticModelUrl?: string;
  legacyDynamicModelUrl?: string;
  legacyStaticMetaKey?: string;
  legacyDynamicMetaKey?: string;
  legacyDatasetKey?: string;
}

export function getUserStoragePaths(language: SignLanguageCode): LanguageUserStoragePaths {
  if (language === 'ISL') {
    return {
      staticModelUrl: USER_ISL_STATIC_MODEL_DB_URL,
      dynamicModelUrl: USER_ISL_DYNAMIC_MODEL_DB_URL,
      staticMetaKey: USER_ISL_STATIC_META_KEY,
      dynamicMetaKey: USER_ISL_DYNAMIC_META_KEY,
      datasetKey: USER_ISL_DATASET_STORAGE_KEY,
    };
  }
  return {
    staticModelUrl: USER_STATIC_MODEL_DB_URL,
    dynamicModelUrl: USER_DYNAMIC_MODEL_DB_URL,
    staticMetaKey: USER_STATIC_META_KEY,
    dynamicMetaKey: USER_DYNAMIC_META_KEY,
    datasetKey: USER_DATASET_STORAGE_KEY,
    legacyStaticModelUrl: LEGACY_STATIC_MODEL_DB_URL,
    legacyDynamicModelUrl: LEGACY_DYNAMIC_MODEL_DB_URL,
    legacyStaticMetaKey: LEGACY_STATIC_META_KEY,
    legacyDynamicMetaKey: LEGACY_DYNAMIC_META_KEY,
    legacyDatasetKey: LEGACY_DATASET_STORAGE_KEY,
  };
}

export interface PortableModelBundle {
  format: 'signspeak-tfjs-bundle-v1';
  summary: TrainedModelSummary;
  windowSize: number;
  modelTopology: unknown;
  weightSpecs: tf.io.WeightsManifestEntry[];
  weightDataBase64: string;
}

export interface BundledModelLoadResult {
  metadata: BundledModelMetadata | null;
  evaluation: VerifiedModelEvaluation;
  loadedModelHash: string | null;
  loadError?: string | null;
}

function arrayBufferToBase64(buffer: ArrayBuffer): string {
  const bytes = new Uint8Array(buffer);
  let binary = '';
  const chunk = 0x8000;
  for (let i = 0; i < bytes.length; i += chunk) {
    binary += String.fromCharCode(...bytes.subarray(i, i + chunk));
  }
  return btoa(binary);
}

function base64ToArrayBuffer(b64: string): ArrayBuffer {
  const binary = atob(b64);
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i++) {
    bytes[i] = binary.charCodeAt(i);
  }
  return bytes.buffer;
}

function concatWeightData(weightData: tf.io.WeightData | undefined): ArrayBuffer {
  if (!weightData) return new ArrayBuffer(0);
  if (weightData instanceof ArrayBuffer) return weightData;
  if (Array.isArray(weightData)) {
    const total = weightData.reduce((acc, buf) => acc + buf.byteLength, 0);
    const out = new Uint8Array(total);
    let offset = 0;
    for (const buf of weightData) {
      out.set(new Uint8Array(buf), offset);
      offset += buf.byteLength;
    }
    return out.buffer;
  }
  return new ArrayBuffer(0);
}

async function ensureFastBackend(): Promise<void> {
  // For compact landmark MLPs & 1D-CNNs (126 inputs), TF.js CPU backend trains in <500ms
  // without WebGL shader compilation stalls on mobile or software-WebGL environments.
  if (tf.getBackend() !== 'cpu') {
    try {
      await tf.setBackend('cpu');
    } catch {
      // Fall back to default backend if cpu backend cannot be selected
    }
  }
  await tf.ready();
}

function generateAnonymousId(prefix: string): string {
  const rand = Math.random().toString(36).slice(2, 10);
  const ts = Date.now().toString(36);
  return `${prefix}-${ts}-${rand}`;
}

/**
 * Returns a persistent, anonymous local signer ID for Teach-tab exports so offline
 * pipelines always recognize Teach data as single-signer personal recordings.
 */
export function getOrCreateLocalSignerId(): string {
  try {
    const existing = localStorage.getItem(LOCAL_SIGNER_ID_KEY);
    if (existing && existing.trim().length > 0) {
      return existing;
    }
    const created = generateAnonymousId('local-signer');
    localStorage.setItem(LOCAL_SIGNER_ID_KEY, created);
    return created;
  } catch {
    return generateAnonymousId('local-signer');
  }
}

export function saveLocalSignerId(rawSignerId: string): string {
  const cleaned = rawSignerId
    .trim()
    .replace(/[^A-Za-z0-9_-]+/g, '_')
    .replace(/^_+|_+$/g, '')
    .slice(0, 48);
  const finalId = cleaned.length > 0 ? cleaned : getOrCreateLocalSignerId();
  try {
    localStorage.setItem(LOCAL_SIGNER_ID_KEY, finalId);
  } catch {
    // Ignore storage errors
  }
  return finalId;
}

export function createTeachSessionId(): string {
  return generateAnonymousId('session');
}

function countMinSamplesPerClass(samples: ReadonlyArray<{ label: string }>): number {
  const map = new Map<string, number>();
  for (const s of samples) {
    map.set(s.label, (map.get(s.label) ?? 0) + 1);
  }
  if (map.size === 0) return 0;
  return Math.min(...Array.from(map.values()));
}

function countDistinctSessions(samples: ReadonlyArray<{ sessionId?: string }>): number {
  const sessions = new Set<string>();
  for (const s of samples) {
    if (s.sessionId) sessions.add(s.sessionId);
  }
  return Math.max(1, sessions.size);
}

interface BundledSlot {
  model: tf.LayersModel | null;
  meta: BundledModelMetadata | null;
  hash: string | null;
  evaluation: VerifiedModelEvaluation;
  loadError: string | null;
  lastPredictError: string | null;
}

function createEmptyBundledSlot(loadError: string | null = null): BundledSlot {
  return {
    model: null,
    meta: null,
    hash: null,
    evaluation: verifyModelEvaluation({
      metadata: null,
      loadedModelHash: null,
      manifest: null,
    }),
    loadError,
    lastPredictError: null,
  };
}

export class CustomSignModelEngine {
  private bundledSlots: Record<SignLanguageCode, BundledSlot> = {
    ASL: createEmptyBundledSlot(),
    ISL: createEmptyBundledSlot(),
  };

  private bundledDynamicSlots: Record<SignLanguageCode, BundledSlot> = {
    ASL: createEmptyBundledSlot(),
    ISL: createEmptyBundledSlot(),
  };

  private staticModels: Record<SignLanguageCode, tf.LayersModel | null> = {
    ASL: null,
    ISL: null,
  };
  private staticSummaries: Record<SignLanguageCode, TrainedModelSummary | null> = {
    ASL: null,
    ISL: null,
  };

  private dynamicModels: Record<SignLanguageCode, tf.LayersModel | null> = {
    ASL: null,
    ISL: null,
  };
  private dynamicSummaries: Record<SignLanguageCode, TrainedModelSummary | null> = {
    ASL: null,
    ISL: null,
  };

  // Isolated ASL personal calibration head (stored separately from bundled & Teach models)
  private personalCalibrationHead: tf.LayersModel | null = null;
  private personalCalibrationMeta: PersonalCalibrationMetadata | null = null;
  private personalCalibrationCompatibility: CalibrationCompatibilityCheck = {
    compatible: false,
    reason: null,
  };

  private async fetchAndVerifyBundledSlot(resolvedUrl: string): Promise<{
    slot: BundledSlot;
    result: BundledModelLoadResult;
  }> {
    await ensureFastBackend();
    try {
      const metaRes = await fetch(`${resolvedUrl}/metadata.json`);
      if (!metaRes.ok) {
        const errMsg = `metadata.json could not be loaded (HTTP ${metaRes.status})`;
        const empty = createEmptyBundledSlot(errMsg);
        return {
          slot: empty,
          result: {
            metadata: null,
            evaluation: empty.evaluation,
            loadedModelHash: null,
            loadError: errMsg,
          },
        };
      }
      const rawMeta = (await metaRes.json()) as BundledModelMetadata & {
        modelVersion?: string;
        modelContentHash?: string;
        createdAt?: string;
      };
      const meta: BundledModelMetadata = {
        ...rawMeta,
        version: rawMeta.version ?? rawMeta.modelVersion ?? '1.0.0',
        contentHash: rawMeta.contentHash ?? rawMeta.modelContentHash ?? '',
        trainedOn: rawMeta.trainedOn ?? 'real-dataset',
        datasetVersion: rawMeta.datasetVersion ?? rawMeta.datasetName ?? 'unknown',
        excludedDynamicLabels: rawMeta.excludedDynamicLabels ?? [],
        trainedAt: rawMeta.trainedAt ?? rawMeta.createdAt ?? '',
      };

      const modelRes = await fetch(`${resolvedUrl}/model.json`);
      if (!modelRes.ok) {
        const errMsg = `model.json could not be loaded (HTTP ${modelRes.status})`;
        const empty = createEmptyBundledSlot(errMsg);
        return {
          slot: empty,
          result: {
            metadata: null,
            evaluation: empty.evaluation,
            loadedModelHash: null,
            loadError: errMsg,
          },
        };
      }
      const modelJsonBytes = new Uint8Array(await modelRes.arrayBuffer());
      const modelJsonText = new TextDecoder().decode(modelJsonBytes);
      const modelJson = JSON.parse(modelJsonText) as {
        modelTopology: Record<string, unknown>;
        weightsManifest?: Array<{
          paths: string[];
          weights: tf.io.WeightsManifestEntry[];
        }>;
      };

      const weightSpecs: tf.io.WeightsManifestEntry[] = [];
      const weightChunks: Uint8Array[] = [];
      for (const group of modelJson.weightsManifest ?? []) {
        weightSpecs.push(...(group.weights ?? []));
        for (const relPath of group.paths ?? []) {
          const wRes = await fetch(`${resolvedUrl}/${relPath}`);
          if (!wRes.ok) {
            throw new Error(`Failed to load model weight shard: ${relPath}`);
          }
          weightChunks.push(new Uint8Array(await wRes.arrayBuffer()));
        }
      }

      // Hash the exact loaded model.json + weight shard bytes for provenance enforcement
      const loadedModelHash = await computeSha256Hex([modelJsonBytes, ...weightChunks]);

      const totalWeightBytes = weightChunks.reduce((acc, c) => acc + c.byteLength, 0);
      const combinedWeights = new Uint8Array(totalWeightBytes);
      let offset = 0;
      for (const chunk of weightChunks) {
        combinedWeights.set(chunk, offset);
        offset += chunk.byteLength;
      }

      const model = await tf.loadLayersModel(
        tf.io.fromMemory({
          modelTopology: modelJson.modelTopology,
          weightSpecs,
          weightData: combinedWeights.buffer,
        }),
      );

      // Try loading companion evaluation.json if shipped alongside a real evaluated model
      let rawManifest: unknown | null = null;
      try {
        const evalRes = await fetch(`${resolvedUrl}/evaluation.json`);
        if (evalRes.ok) {
          rawManifest = await evalRes.json();
        }
      } catch {
        rawManifest = null;
      }

      const evaluation = verifyModelEvaluation({
        metadata: meta,
        loadedModelHash,
        manifest: rawManifest,
      });

      const slot: BundledSlot = {
        model,
        meta,
        hash: loadedModelHash,
        evaluation,
        loadError: null,
        lastPredictError: null,
      };
      return {
        slot,
        result: { metadata: meta, evaluation, loadedModelHash, loadError: null },
      };
    } catch (err) {
      const errMsg =
        err instanceof Error && err.message
          ? err.message
          : 'Unexpected error while loading bundled model files';
      const empty = createEmptyBundledSlot(errMsg);
      return {
        slot: empty,
        result: {
          metadata: null,
          evaluation: empty.evaluation,
          loadedModelHash: null,
          loadError: errMsg,
        },
      };
    }
  }

  /**
   * Loads the versioned bundled static TF.js model for a given language shipped in public/models/,
   * computes the SHA-256 content hash over the actual loaded model.json + weight shard bytes,
   * optionally loads evaluation.json, and runs strict provenance verification.
   *
   * Never reads, modifies, or overwrites user-trained IndexedDB models.
   */
  async loadBundledStaticModel(
    baseUrl?: string,
    language: SignLanguageCode = 'ASL',
  ): Promise<BundledModelLoadResult> {
    const resolvedUrl = baseUrl ?? getBundledModelBaseUrl(language);
    const { slot, result } = await this.fetchAndVerifyBundledSlot(resolvedUrl);
    this.bundledSlots[language].model?.dispose();
    this.bundledSlots[language] = slot;
    return result;
  }

  /**
   * Loads the versioned bundled dynamic (30-frame) TF.js model for a given language (e.g. ISL INCLUDE-50)
   * with identical SHA-256 content hash + evaluation.json provenance verification.
   *
   * Never reads, modifies, or overwrites user-trained IndexedDB models.
   */
  async loadBundledDynamicModel(
    baseUrl?: string,
    language: SignLanguageCode = 'ISL',
  ): Promise<BundledModelLoadResult> {
    const resolvedUrl = baseUrl ?? getBundledDynamicModelBaseUrl(language);
    if (!resolvedUrl) {
      this.bundledDynamicSlots[language].model?.dispose();
      this.bundledDynamicSlots[language] = createEmptyBundledSlot();
      return {
        metadata: null,
        evaluation: this.bundledDynamicSlots[language].evaluation,
        loadedModelHash: null,
      };
    }
    const { slot, result } = await this.fetchAndVerifyBundledSlot(resolvedUrl);
    this.bundledDynamicSlots[language].model?.dispose();
    this.bundledDynamicSlots[language] = slot;
    return result;
  }

  getBundledStaticMetadata(language: SignLanguageCode = 'ASL'): BundledModelMetadata | null {
    return this.bundledSlots[language].meta;
  }

  getBundledStaticEvaluation(language: SignLanguageCode = 'ASL'): VerifiedModelEvaluation {
    return this.bundledSlots[language].evaluation;
  }

  getBundledStaticContentHash(language: SignLanguageCode = 'ASL'): string | null {
    return this.bundledSlots[language].hash;
  }

  getBundledStaticLoadError(language: SignLanguageCode = 'ASL'): string | null {
    return this.bundledSlots[language].loadError;
  }

  getLastBundledStaticPredictError(language: SignLanguageCode = 'ASL'): string | null {
    return this.bundledSlots[language].lastPredictError;
  }

  getBundledDynamicMetadata(language: SignLanguageCode = 'ISL'): BundledModelMetadata | null {
    return this.bundledDynamicSlots[language].meta;
  }

  getBundledDynamicEvaluation(language: SignLanguageCode = 'ISL'): VerifiedModelEvaluation {
    return this.bundledDynamicSlots[language].evaluation;
  }

  getBundledDynamicContentHash(language: SignLanguageCode = 'ISL'): string | null {
    return this.bundledDynamicSlots[language].hash;
  }

  getBundledDynamicLoadError(language: SignLanguageCode = 'ISL'): string | null {
    return this.bundledDynamicSlots[language].loadError;
  }

  getLastBundledDynamicPredictError(language: SignLanguageCode = 'ISL'): string | null {
    return this.bundledDynamicSlots[language].lastPredictError;
  }

  getPersonalCalibrationMetadata(): PersonalCalibrationMetadata | null {
    return this.personalCalibrationMeta;
  }

  getPersonalCalibrationCompatibility(): CalibrationCompatibilityCheck {
    return this.personalCalibrationCompatibility;
  }

  isPersonalCalibrationActive(): boolean {
    return Boolean(
      this.personalCalibrationHead &&
        this.personalCalibrationMeta?.active &&
        this.personalCalibrationCompatibility.compatible &&
        this.bundledSlots.ASL.model &&
        this.bundledSlots.ASL.meta,
    );
  }

  async restorePersonalCalibration(): Promise<{
    metadata: PersonalCalibrationMetadata | null;
    compatibility: CalibrationCompatibilityCheck;
  }> {
    await ensureFastBackend();
    const baseMeta = this.bundledSlots.ASL.meta;
    const baseHash = this.bundledSlots.ASL.hash;
    const loaded = await loadPersonalCalibrationFromStorage(
      baseMeta?.version ?? null,
      baseHash ?? null,
    );
    this.personalCalibrationHead?.dispose();
    this.personalCalibrationHead = loaded.headModel;
    this.personalCalibrationMeta = loaded.metadata;
    this.personalCalibrationCompatibility = loaded.compatibility;
    return {
      metadata: loaded.metadata,
      compatibility: loaded.compatibility,
    };
  }

  async trainPersonalCalibration(params: {
    samples: readonly CalibrationAttemptSample[];
    signerId: string;
    sessionId: string;
    maxAllowedDrop?: number;
  }): Promise<{
    metadata: PersonalCalibrationMetadata;
    compatibility: CalibrationCompatibilityCheck;
  }> {
    await ensureFastBackend();
    const slot = this.bundledSlots.ASL;
    if (!slot.model || !slot.meta || !slot.hash) {
      throw new Error('Bundled ASL static model must be loaded before personal calibration.');
    }

    const { headModel, metadata } = await trainPersonalCalibrationHead({
      baseModel: slot.model,
      baseMetadata: slot.meta,
      baseContentHash: slot.hash,
      samples: params.samples,
      signerId: params.signerId,
      sessionId: params.sessionId,
      maxAllowedDrop: params.maxAllowedDrop ?? DEFAULT_DO_NO_HARM_MAX_DROP,
    });

    this.personalCalibrationHead?.dispose();
    this.personalCalibrationHead = headModel;
    this.personalCalibrationMeta = metadata;
    this.personalCalibrationCompatibility = checkPersonalCalibrationCompatibility(
      metadata,
      slot.meta.version,
      slot.hash,
    );

    await savePersonalCalibrationToStorage(headModel, metadata, params.samples);

    return {
      metadata,
      compatibility: this.personalCalibrationCompatibility,
    };
  }

  predictPersonalCalibration(features: number[]): RecognitionPrediction | null {
    if (!this.isPersonalCalibrationActive()) return null;
    const slot = this.bundledSlots.ASL;
    if (!slot.model || !slot.meta || !this.personalCalibrationHead) return null;
    return predictWithPersonalCalibration({
      baseModel: slot.model,
      baseMetadata: slot.meta,
      headModel: this.personalCalibrationHead,
      features,
    });
  }

  async resetPersonalCalibration(): Promise<void> {
    this.personalCalibrationHead?.dispose();
    this.personalCalibrationHead = null;
    this.personalCalibrationMeta = null;
    this.personalCalibrationCompatibility = { compatible: false, reason: null };
    await resetPersonalCalibrationStorage();
  }

  async exportPersonalCalibration(
    samples: readonly CalibrationAttemptSample[],
  ): Promise<PortablePersonalCalibrationBundle> {
    if (!this.personalCalibrationMeta) {
      throw new Error('No personal calibration available to export.');
    }
    return exportPersonalCalibrationBundle(
      this.personalCalibrationHead,
      this.personalCalibrationMeta,
      samples,
    );
  }

  async importPersonalCalibration(
    bundle: PortablePersonalCalibrationBundle,
  ): Promise<{
    metadata: PersonalCalibrationMetadata;
    samples: CalibrationAttemptSample[];
    compatibility: CalibrationCompatibilityCheck;
  }> {
    await ensureFastBackend();
    const slot = this.bundledSlots.ASL;
    const res = await importPersonalCalibrationBundle(
      bundle,
      slot.meta?.version ?? null,
      slot.hash ?? null,
    );
    this.personalCalibrationHead?.dispose();
    this.personalCalibrationHead = res.headModel;
    this.personalCalibrationMeta = res.metadata;
    this.personalCalibrationCompatibility = res.compatibility;
    return {
      metadata: res.metadata,
      samples: res.samples,
      compatibility: res.compatibility,
    };
  }

  predictBundledStatic(
    features: number[],
    language: SignLanguageCode = 'ASL',
  ): RecognitionPrediction | null {
    const slot = this.bundledSlots[language];
    if (!slot.model || !slot.meta) return null;
    slot.lastPredictError = null;
    try {
      const labels = slot.meta.labels;
      if (!Array.isArray(features) || features.length !== TWO_HAND_DIM) {
        slot.lastPredictError = `Feature vector size mismatch: got ${Array.isArray(features) ? features.length : 0}, expected ${TWO_HAND_DIM}`;
        return null;
      }
      const modelShapeDim = slot.model.inputs[0]?.shape?.[1];
      const expectedDim =
        slot.meta.inputDim ??
        (typeof modelShapeDim === 'number' && modelShapeDim > 0 ? modelShapeDim : TWO_HAND_DIM);
      const modelInput = buildModelInputFeatures(
        features,
        slot.meta.featureSetVersion,
        expectedDim,
      );
      if (modelInput.length !== expectedDim) {
        slot.lastPredictError = `Model input size mismatch: got ${modelInput.length}, expected ${expectedDim}`;
        return null;
      }
      if (typeof modelShapeDim === 'number' && modelShapeDim > 0 && modelInput.length !== modelShapeDim) {
        slot.lastPredictError = `Tensor shape mismatch: built ${modelInput.length} features, model expects ${modelShapeDim}`;
        return null;
      }
      const probs = tf.tidy(() => {
        const input = tf.tensor2d([modelInput], [1, modelInput.length]);
        const out = slot.model!.predict(input) as tf.Tensor;
        return Array.from(out.dataSync());
      });
      if (probs.length !== labels.length) {
        slot.lastPredictError = `Output class count mismatch: model returned ${probs.length} scores for ${labels.length} labels`;
        return null;
      }
      if (probs.some((p) => !Number.isFinite(p))) {
        slot.lastPredictError = 'Bundled static model produced non-finite probabilities';
        return null;
      }
      const pred = this.buildPrediction(probs, labels, 'bundled-static', false);
      if (!pred) {
        slot.lastPredictError = 'Bundled static model returned no valid class prediction';
      }
      return pred;
    } catch (err) {
      slot.lastPredictError =
        err instanceof Error && err.message
          ? `Bundled static predict error: ${err.message}`
          : 'Bundled static model inference failed';
      return null;
    }
  }

  predictBundledDynamic(
    sequence: number[][],
    language: SignLanguageCode = 'ISL',
  ): RecognitionPrediction | null {
    const slot = this.bundledDynamicSlots[language];
    if (!slot.model || !slot.meta) return null;
    slot.lastPredictError = null;
    try {
      const labels = slot.meta.labels;
      const expectedSteps = slot.meta.sequenceLength ?? DEFAULT_WINDOW_SIZE;
      if (sequence.length !== expectedSteps) {
        slot.lastPredictError = `Sequence length mismatch: got ${sequence.length} frames, expected ${expectedSteps}`;
        return null;
      }
      const probs = tf.tidy(() => {
        const input = tf.tensor3d([sequence], [1, expectedSteps, TWO_HAND_DIM]);
        const out = slot.model!.predict(input) as tf.Tensor;
        return Array.from(out.dataSync());
      });
      if (probs.length !== labels.length) {
        slot.lastPredictError = `Dynamic output class mismatch: got ${probs.length} scores for ${labels.length} labels`;
        return null;
      }
      if (probs.some((p) => !Number.isFinite(p))) {
        slot.lastPredictError = 'Bundled dynamic model produced non-finite probabilities';
        return null;
      }
      const pred = this.buildPrediction(probs, labels, 'bundled-dynamic', true);
      if (pred) {
        // Dynamic vocabulary entries (including ISL word "I") are word-level signs
        pred.isWord = true;
      } else {
        slot.lastPredictError = 'Bundled dynamic model returned no valid class prediction';
      }
      return pred;
    } catch (err) {
      slot.lastPredictError =
        err instanceof Error && err.message
          ? `Bundled dynamic predict error: ${err.message}`
          : 'Bundled dynamic model inference failed';
      return null;
    }
  }

  async restoreFromStorage(language: SignLanguageCode = 'ASL'): Promise<{
    staticSummary: TrainedModelSummary | null;
    dynamicSummary: TrainedModelSummary | null;
  }> {
    await ensureFastBackend();
    const paths = getUserStoragePaths(language);

    // Restore user static model for this language
    try {
      const sMetaRaw =
        localStorage.getItem(paths.staticMetaKey) ??
        (paths.legacyStaticMetaKey ? localStorage.getItem(paths.legacyStaticMetaKey) : null);
      if (sMetaRaw) {
        const meta = JSON.parse(sMetaRaw) as TrainedModelSummary;
        if (!meta.language || meta.language === language) {
          let loaded: tf.LayersModel | null = null;
          try {
            loaded = await tf.loadLayersModel(paths.staticModelUrl);
          } catch {
            if (paths.legacyStaticModelUrl) {
              loaded = await tf.loadLayersModel(paths.legacyStaticModelUrl);
            }
          }
          if (loaded) {
            this.staticModels[language]?.dispose();
            this.staticModels[language] = loaded;
            this.staticSummaries[language] = meta;
          }
        }
      }
    } catch {
      this.staticModels[language] = null;
      this.staticSummaries[language] = null;
    }

    // Restore user dynamic model for this language
    try {
      const dMetaRaw =
        localStorage.getItem(paths.dynamicMetaKey) ??
        (paths.legacyDynamicMetaKey ? localStorage.getItem(paths.legacyDynamicMetaKey) : null);
      if (dMetaRaw) {
        const meta = JSON.parse(dMetaRaw) as TrainedModelSummary;
        if (!meta.language || meta.language === language) {
          let loaded: tf.LayersModel | null = null;
          try {
            loaded = await tf.loadLayersModel(paths.dynamicModelUrl);
          } catch {
            if (paths.legacyDynamicModelUrl) {
              loaded = await tf.loadLayersModel(paths.legacyDynamicModelUrl);
            }
          }
          if (loaded) {
            this.dynamicModels[language]?.dispose();
            this.dynamicModels[language] = loaded;
            this.dynamicSummaries[language] = meta;
          }
        }
      }
    } catch {
      this.dynamicModels[language] = null;
      this.dynamicSummaries[language] = null;
    }

    return {
      staticSummary: this.staticSummaries[language],
      dynamicSummary: this.dynamicSummaries[language],
    };
  }

  getStaticSummary(language: SignLanguageCode = 'ASL'): TrainedModelSummary | null {
    return this.staticSummaries[language];
  }

  getDynamicSummary(language: SignLanguageCode = 'ASL'): TrainedModelSummary | null {
    return this.dynamicSummaries[language];
  }

  async clearModel(mode: 'static' | 'dynamic', language: SignLanguageCode = 'ASL'): Promise<void> {
    const paths = getUserStoragePaths(language);
    if (mode === 'static') {
      this.staticModels[language]?.dispose();
      this.staticModels[language] = null;
      this.staticSummaries[language] = null;
      localStorage.removeItem(paths.staticMetaKey);
      if (paths.legacyStaticMetaKey) localStorage.removeItem(paths.legacyStaticMetaKey);
      const urls = [paths.staticModelUrl, paths.legacyStaticModelUrl].filter((u): u is string => Boolean(u));
      for (const url of urls) {
        try {
          await tf.io.removeModel(url);
        } catch {
          // Ignore if not saved
        }
      }
    } else {
      this.dynamicModels[language]?.dispose();
      this.dynamicModels[language] = null;
      this.dynamicSummaries[language] = null;
      localStorage.removeItem(paths.dynamicMetaKey);
      if (paths.legacyDynamicMetaKey) localStorage.removeItem(paths.legacyDynamicMetaKey);
      const urls = [paths.dynamicModelUrl, paths.legacyDynamicModelUrl].filter((u): u is string => Boolean(u));
      for (const url of urls) {
        try {
          await tf.io.removeModel(url);
        } catch {
          // Ignore if not saved
        }
      }
    }
  }

  /**
   * Trains a personal static sign Dense neural classifier in the browser using TensorFlow.js.
   * Stored in isolated user IndexedDB namespace separate from bundled models.
   */
  async trainStaticModel(
    samples: StaticSample[],
    language: SignLanguageCode,
    onProgress: (p: TrainingProgress) => void,
    epochs = 24,
  ): Promise<TrainedModelSummary> {
    await ensureFastBackend();
    const labels = Array.from(new Set(samples.map((s) => s.label))).sort();
    if (labels.length < 2) {
      throw new Error('Record at least 2 distinct sign labels before training.');
    }

    const xsData: number[][] = [];
    const ysIndices: number[] = [];

    for (const s of samples) {
      const idx = labels.indexOf(s.label);
      xsData.push(s.features);
      ysIndices.push(idx);

      for (let aug = 0; aug < 2; aug++) {
        xsData.push(
          s.features.map((v) => (v === 0 ? 0 : v + (Math.random() - 0.5) * 0.04)),
        );
        ysIndices.push(idx);
      }
    }

    const xs = tf.tensor2d(xsData, [xsData.length, TWO_HAND_DIM]);
    const ys = tf.oneHot(tf.tensor1d(ysIndices, 'int32'), labels.length);

    const model = tf.sequential({
      layers: [
        tf.layers.dense({ inputShape: [TWO_HAND_DIM], units: 64, activation: 'relu' }),
        tf.layers.dropout({ rate: 0.2 }),
        tf.layers.dense({ units: 32, activation: 'relu' }),
        tf.layers.dense({ units: labels.length, activation: 'softmax' }),
      ],
    });

    model.compile({
      optimizer: tf.train.adam(0.004),
      loss: 'categoricalCrossentropy',
      metrics: ['accuracy'],
    });

    let finalLoss = 0;
    let finalAccuracy = 0;

    try {
      await model.fit(xs, ys, {
        epochs,
        batchSize: Math.min(16, xsData.length),
        shuffle: true,
        callbacks: {
          onEpochEnd: (epoch, logs) => {
            finalLoss = Number(logs?.loss ?? 0);
            finalAccuracy = Number(logs?.acc ?? logs?.accuracy ?? 0);
            onProgress({
              epoch: epoch + 1,
              totalEpochs: epochs,
              loss: finalLoss,
              accuracy: finalAccuracy,
              status: 'training',
            });
          },
        },
      });
    } finally {
      xs.dispose();
      ys.dispose();
    }

    this.staticModels[language]?.dispose();
    this.staticModels[language] = model;

    const summary: TrainedModelSummary = {
      mode: 'static',
      labels,
      language,
      sampleCount: samples.length,
      minClassSampleCount: countMinSamplesPerClass(samples),
      sessionCount: countDistinctSessions(samples),
      isPersonalSingleSigner: true,
      finalAccuracy,
      finalLoss,
      trainedAt: Date.now(),
    };
    this.staticSummaries[language] = summary;

    const paths = getUserStoragePaths(language);
    try {
      await model.save(paths.staticModelUrl);
      localStorage.setItem(paths.staticMetaKey, JSON.stringify(summary));
    } catch {
      // IndexedDB may be restricted in some private contexts; keep model in memory
    }

    onProgress({
      epoch: epochs,
      totalEpochs: epochs,
      loss: finalLoss,
      accuracy: finalAccuracy,
      status: 'done',
    });

    return summary;
  }

  /**
   * Trains a personal dynamic 30-frame sequence classifier (1D-CNN) in the browser using TensorFlow.js.
   * Stored in isolated user IndexedDB namespace separate from bundled models.
   */
  async trainDynamicModel(
    samples: DynamicSample[],
    language: SignLanguageCode,
    onProgress: (p: TrainingProgress) => void,
    epochs = 22,
    windowSize = DEFAULT_WINDOW_SIZE,
  ): Promise<TrainedModelSummary> {
    await ensureFastBackend();
    const labels = Array.from(new Set(samples.map((s) => s.label))).sort();
    if (labels.length < 2) {
      throw new Error('Record at least 2 distinct dynamic motion signs before training.');
    }

    const xsData: number[][][] = [];
    const ysIndices: number[] = [];

    for (const s of samples) {
      const idx = labels.indexOf(s.label);
      xsData.push(s.sequence);
      ysIndices.push(idx);

      xsData.push(
        s.sequence.map((frame) =>
          frame.map((v) => (v === 0 ? 0 : v + (Math.random() - 0.5) * 0.03)),
        ),
      );
      ysIndices.push(idx);
    }

    const xs = tf.tensor3d(xsData, [xsData.length, windowSize, TWO_HAND_DIM]);
    const ys = tf.oneHot(tf.tensor1d(ysIndices, 'int32'), labels.length);

    const model = tf.sequential({
      layers: [
        tf.layers.conv1d({
          inputShape: [windowSize, TWO_HAND_DIM],
          filters: 32,
          kernelSize: 3,
          activation: 'relu',
          padding: 'same',
        }),
        tf.layers.maxPooling1d({ poolSize: 2 }),
        tf.layers.conv1d({
          filters: 48,
          kernelSize: 3,
          activation: 'relu',
          padding: 'same',
        }),
        tf.layers.globalAveragePooling1d(),
        tf.layers.dense({ units: 32, activation: 'relu' }),
        tf.layers.dropout({ rate: 0.2 }),
        tf.layers.dense({ units: labels.length, activation: 'softmax' }),
      ],
    });

    model.compile({
      optimizer: tf.train.adam(0.003),
      loss: 'categoricalCrossentropy',
      metrics: ['accuracy'],
    });

    let finalLoss = 0;
    let finalAccuracy = 0;

    try {
      await model.fit(xs, ys, {
        epochs,
        batchSize: Math.min(8, xsData.length),
        shuffle: true,
        callbacks: {
          onEpochEnd: (epoch, logs) => {
            finalLoss = Number(logs?.loss ?? 0);
            finalAccuracy = Number(logs?.acc ?? logs?.accuracy ?? 0);
            onProgress({
              epoch: epoch + 1,
              totalEpochs: epochs,
              loss: finalLoss,
              accuracy: finalAccuracy,
              status: 'training',
            });
          },
        },
      });
    } finally {
      xs.dispose();
      ys.dispose();
    }

    this.dynamicModels[language]?.dispose();
    this.dynamicModels[language] = model;

    const summary: TrainedModelSummary = {
      mode: 'dynamic',
      labels,
      language,
      sampleCount: samples.length,
      minClassSampleCount: countMinSamplesPerClass(samples),
      sessionCount: countDistinctSessions(samples),
      isPersonalSingleSigner: true,
      finalAccuracy,
      finalLoss,
      trainedAt: Date.now(),
    };
    this.dynamicSummaries[language] = summary;

    const paths = getUserStoragePaths(language);
    try {
      await model.save(paths.dynamicModelUrl);
      localStorage.setItem(paths.dynamicMetaKey, JSON.stringify(summary));
    } catch {
      // Ignore IndexedDB errors
    }

    onProgress({
      epoch: epochs,
      totalEpochs: epochs,
      loss: finalLoss,
      accuracy: finalAccuracy,
      status: 'done',
    });

    return summary;
  }

  predictStatic(
    features: number[],
    language: SignLanguageCode = 'ASL',
  ): RecognitionPrediction | null {
    const model = this.staticModels[language];
    const summary = this.staticSummaries[language];
    if (!model || !summary) return null;
    try {
      const labels = summary.labels;
      const modelShapeDim = model.inputs[0]?.shape?.[1];
      const expectedDim =
        typeof modelShapeDim === 'number' && modelShapeDim > 0 ? modelShapeDim : TWO_HAND_DIM;
      const modelInput = buildModelInputFeatures(features, undefined, expectedDim);
      const probs = tf.tidy(() => {
        const input = tf.tensor2d([modelInput], [1, modelInput.length]);
        const out = model.predict(input) as tf.Tensor;
        return Array.from(out.dataSync());
      });
      return this.buildPrediction(probs, labels, 'custom-static', false);
    } catch {
      return null;
    }
  }

  predictDynamic(
    sequence: number[][],
    language: SignLanguageCode = 'ASL',
  ): RecognitionPrediction | null {
    const model = this.dynamicModels[language];
    const summary = this.dynamicSummaries[language];
    if (!model || !summary) return null;
    const labels = summary.labels;
    const windowSize = sequence.length;
    const probs = tf.tidy(() => {
      const input = tf.tensor3d([sequence], [1, windowSize, TWO_HAND_DIM]);
      const out = model.predict(input) as tf.Tensor;
      return Array.from(out.dataSync());
    });
    return this.buildPrediction(probs, labels, 'custom-dynamic', true);
  }

  private buildPrediction(
    probs: number[],
    labels: string[],
    source: 'bundled-static' | 'bundled-dynamic' | 'custom-static' | 'custom-dynamic',
    isDynamic: boolean,
  ): RecognitionPrediction | null {
    if (!probs.length || probs.length !== labels.length) return null;
    const classProbabilities: Record<string, number> = {};
    for (let i = 0; i < labels.length; i++) {
      classProbabilities[labels[i]] = probs[i];
    }
    const ranked = probs
      .map((p, i) => ({ label: labels[i], confidence: p }))
      .sort((a, b) => b.confidence - a.confidence);
    const best = ranked[0];
    return {
      label: best.label,
      confidence: best.confidence,
      source,
      isWord: best.label.length > 1,
      isDynamic,
      topCandidates: ranked.slice(0, 3),
      classProbabilities,
    };
  }

  /**
   * Exports either the personal static or dynamic TF.js model into a single portable JSON bundle.
   * For dynamic (30-frame) models, strictly enforces MIN_DYNAMIC_SAMPLES_PER_CLASS and refuses
   * to export models trained below that threshold.
   */
  async exportPortableModel(
    mode: 'static' | 'dynamic',
    dynamicSamplesForGate?: ReadonlyArray<{ label: string }>,
    language: SignLanguageCode = 'ASL',
  ): Promise<PortableModelBundle> {
    const model =
      mode === 'static' ? this.staticModels[language] : this.dynamicModels[language];
    const summary =
      mode === 'static' ? this.staticSummaries[language] : this.dynamicSummaries[language];
    if (!model || !summary) {
      throw new Error(`No trained ${language} ${mode} model available to export.`);
    }

    if (mode === 'dynamic') {
      if (dynamicSamplesForGate && dynamicSamplesForGate.length > 0) {
        const gate = checkDynamicModelExportEligibility(
          dynamicSamplesForGate,
          MIN_DYNAMIC_SAMPLES_PER_CLASS,
        );
        if (!gate.eligible) {
          throw new Error(gate.reason ?? 'Dynamic model below minimum clips-per-class threshold.');
        }
      } else if ((summary.minClassSampleCount ?? 0) < MIN_DYNAMIC_SAMPLES_PER_CLASS) {
        throw new Error(
          `Dynamic model export blocked: each class requires at least ${MIN_DYNAMIC_SAMPLES_PER_CLASS} 30-frame clips (lowest class had ${summary.minClassSampleCount ?? 0}).`,
        );
      }
    }

    let captured: tf.io.ModelArtifacts | null = null;
    await model.save(
      tf.io.withSaveHandler(async (artifacts) => {
        captured = artifacts;
        return {
          modelArtifactsInfo: {
            dateSaved: new Date(),
            modelTopologyType: 'JSON',
          },
        };
      }),
    );

    if (!captured) {
      throw new Error('Failed to serialize model artifacts.');
    }

    const artifacts = captured as tf.io.ModelArtifacts;
    const rawBuffer = concatWeightData(artifacts.weightData);
    const topologyBytes = new TextEncoder().encode(JSON.stringify(artifacts.modelTopology));
    const modelContentHash = await computeSha256Hex([topologyBytes, new Uint8Array(rawBuffer)]);

    return {
      format: 'signspeak-tfjs-bundle-v1',
      summary: {
        ...summary,
        modelContentHash,
      },
      windowSize: DEFAULT_WINDOW_SIZE,
      modelTopology: artifacts.modelTopology,
      weightSpecs: artifacts.weightSpecs ?? [],
      weightDataBase64: arrayBufferToBase64(rawBuffer),
    };
  }

  /**
   * Imports a portable TF.js model JSON bundle into the isolated per-language user model store
   * (never touches bundled app assets or other language packs).
   */
  async importPortableModel(
    bundle: PortableModelBundle,
    fallbackLanguage: SignLanguageCode = 'ASL',
  ): Promise<TrainedModelSummary> {
    if (bundle.format !== 'signspeak-tfjs-bundle-v1' || !bundle.modelTopology || !bundle.summary) {
      throw new Error('Invalid SignSpeak model file format.');
    }

    const lang: SignLanguageCode = bundle.summary.language ?? fallbackLanguage;
    const paths = getUserStoragePaths(lang);
    const weightData = base64ToArrayBuffer(bundle.weightDataBase64);
    const model = await tf.loadLayersModel(
      tf.io.fromMemory({
        modelTopology: bundle.modelTopology as Record<string, unknown>,
        weightSpecs: bundle.weightSpecs,
        weightData,
      }),
    );

    const normalizedSummary: TrainedModelSummary = {
      ...bundle.summary,
      language: lang,
    };

    if (bundle.summary.mode === 'static') {
      this.staticModels[lang]?.dispose();
      this.staticModels[lang] = model;
      this.staticSummaries[lang] = normalizedSummary;
      try {
        await model.save(paths.staticModelUrl);
        localStorage.setItem(paths.staticMetaKey, JSON.stringify(normalizedSummary));
      } catch {
        // Ignore storage errors
      }
    } else {
      this.dynamicModels[lang]?.dispose();
      this.dynamicModels[lang] = model;
      this.dynamicSummaries[lang] = normalizedSummary;
      try {
        await model.save(paths.dynamicModelUrl);
        localStorage.setItem(paths.dynamicMetaKey, JSON.stringify(normalizedSummary));
      } catch {
        // Ignore storage errors
      }
    }

    return normalizedSummary;
  }
}

export function loadStoredDataset(language: SignLanguageCode): SignDataset {
  const localSignerId = getOrCreateLocalSignerId();
  const paths = getUserStoragePaths(language);
  try {
    const raw =
      localStorage.getItem(paths.datasetKey) ??
      (paths.legacyDatasetKey ? localStorage.getItem(paths.legacyDatasetKey) : null);
    if (raw) {
      const parsed = JSON.parse(raw) as SignDataset;
      if (parsed && parsed.version === 1 && Array.isArray(parsed.staticSamples)) {
        return {
          ...parsed,
          language,
          origin: parsed.origin ?? 'teach-tab-single-signer',
          signerId: parsed.signerId ?? localSignerId,
          sessionIds: parsed.sessionIds ?? [],
        };
      }
    }
  } catch {
    // Fallback to empty dataset
  }
  return {
    version: 1,
    language,
    windowSize: DEFAULT_WINDOW_SIZE,
    origin: 'teach-tab-single-signer',
    signerId: localSignerId,
    sessionIds: [],
    staticSamples: [],
    dynamicSamples: [],
    exportedAt: new Date().toISOString(),
  };
}

export function saveStoredDataset(dataset: SignDataset): void {
  try {
    const paths = getUserStoragePaths(dataset.language);
    localStorage.setItem(paths.datasetKey, JSON.stringify(dataset));
  } catch {
    // Ignore localStorage quota exceeded; user can export JSON
  }
}
