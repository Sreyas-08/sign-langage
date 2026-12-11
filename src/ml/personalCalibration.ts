import * as tf from '@tensorflow/tfjs';
import { buildModelInputFeatures } from './normalization';
import {
  BundledModelMetadata,
  RecognitionPrediction,
  SINGLE_HAND_DIM,
  TWO_HAND_DIM,
} from './types';

/**
 * Isolated on-device storage namespaces for Personal Calibration.
 * Strictly separate from bundled /models/* assets AND separate from Teach-tab user models.
 */
export const PERSONAL_CALIBRATION_MODEL_DB_URL = 'indexeddb://signspeak-personal-calibration-asl';
export const PERSONAL_CALIBRATION_META_KEY = 'signspeak_personal_calibration_meta_v1';
export const PERSONAL_CALIBRATION_SAMPLES_KEY = 'signspeak_personal_calibration_samples_v1';

export const MIN_CALIBRATION_ATTEMPTS_PER_LETTER = 10;
export const DEFAULT_NEAR_DUPLICATE_MIN_DISTANCE = 0.08;
export const DEFAULT_DO_NO_HARM_MAX_DROP = 0.05;
export const DEFAULT_MAX_CALIBRATION_TRAINING_MS = 2500;
export const DEFAULT_CALIBRATION_EPOCHS = 18;

export const PERSONAL_CALIBRATION_PRIVACY_COPY =
  "This tunes SignSpeak to your hands on this device. It doesn't change the shared model. Everything stays on your device.";

export const PERSONAL_CHECK_LABEL =
  'your personal check, from your own samples, not a general accuracy.';

export interface CalibrationAttemptSample {
  id: string;
  label: string;
  /** Unique ID per separate hand-forming attempt (never split within the same attemptId) */
  attemptId: string;
  sessionId: string;
  signerId: string;
  /** 126-dim normalized two-hand landmarks (no video or image bytes ever stored) */
  features: number[];
  promptVariation: string;
  createdAt: number;
}

export interface CalibrationAttemptGuidance {
  attemptNumber: number;
  totalAttempts: number;
  requiresHandDrop: boolean;
  variationKey: string;
  instruction: string;
}

export interface NearDuplicateCheckResult {
  rejected: boolean;
  minDistanceFound: number;
  threshold: number;
  reason: string | null;
}

export interface AttemptLevelSplitResult {
  trainSamples: CalibrationAttemptSample[];
  heldOutSamples: CalibrationAttemptSample[];
  trainAttemptIds: string[];
  heldOutAttemptIds: string[];
}

export interface PerClassGateComparison {
  label: string;
  heldOutCount: number;
  baseHits: number;
  calibratedHits: number;
  baseHitRate: number;
  calibratedHitRate: number;
  delta: number;
  regressedBeyondMargin: boolean;
}

export interface DoNoHarmGateResult {
  activated: boolean;
  reason: string;
  maxAllowedDrop: number;
  heldOutCount: number;
  baseHitRate: number;
  calibratedHitRate: number;
  worstRegression: {
    label: string;
    delta: number;
  } | null;
  perClassComparison: PerClassGateComparison[];
  personalCheckDisclaimer: string;
}

export interface PersonalCalibrationMetadata {
  format: 'signspeak-personal-calibration-meta-v1';
  language: 'ASL';
  baseModelVersion: string;
  baseModelContentHash: string;
  labels: string[];
  calibratedLetters: string[];
  signerId: string;
  sessionId: string;
  totalSamples: number;
  trainingDurationMs: number;
  epochsTrained: number;
  active: boolean;
  gateResult: DoNoHarmGateResult;
  createdAt: string;
}

export interface CalibrationCompatibilityCheck {
  compatible: boolean;
  reason: string | null;
}

export interface PortablePersonalCalibrationBundle {
  format: 'signspeak-personal-calibration-v1';
  metadata: PersonalCalibrationMetadata;
  /** Landmarks only (126-dim normalized coordinates) — never video or images */
  samples: CalibrationAttemptSample[];
  headModelTopology: unknown | null;
  headWeightSpecs: tf.io.WeightsManifestEntry[];
  headWeightDataBase64: string | null;
  exportedAt: string;
}

const VARIATION_PROMPTS: ReadonlyArray<{ key: string; text: string }> = [
  { key: 'center-normal', text: 'Hold the sign naturally at normal distance.' },
  { key: 'drop-reform-center', text: 'Drop your hand, relax, then re-form the sign at normal distance.' },
  { key: 'slightly-farther', text: 'Drop your hand, move slightly farther from the camera, and re-form.' },
  { key: 'tilt-left', text: 'Drop your hand, tilt your wrist slightly left, and re-form.' },
  { key: 'tilt-right', text: 'Drop your hand, tilt your wrist slightly right, and re-form.' },
  { key: 'slightly-closer', text: 'Drop your hand, move slightly closer (keep full wrist visible), and re-form.' },
  { key: 'angle-slight-up', text: 'Drop your hand, angle your hand slightly upward, and re-form.' },
  { key: 'angle-slight-down', text: 'Drop your hand, angle your hand slightly downward, and re-form.' },
  { key: 'slightly-left-frame', text: 'Drop your hand, shift slightly left in the frame, and re-form.' },
  { key: 'slightly-right-frame', text: 'Drop your hand, shift slightly right in the frame, and re-form.' },
  { key: 'natural-relaxed', text: 'Drop your hand, shake it out, and re-form comfortably.' },
];

/**
 * Returns guided attempt instructions enforcing hand drop & re-form plus varied
 * distance and angle across attempts.
 */
export function getCalibrationAttemptGuidance(
  attemptIndex: number,
  totalAttempts: number = MIN_CALIBRATION_ATTEMPTS_PER_LETTER,
): CalibrationAttemptGuidance {
  const safeIdx = Math.max(0, Math.floor(attemptIndex));
  const prompt = VARIATION_PROMPTS[safeIdx % VARIATION_PROMPTS.length];
  return {
    attemptNumber: safeIdx + 1,
    totalAttempts: Math.max(1, totalAttempts),
    requiresHandDrop: safeIdx > 0,
    variationKey: prompt.key,
    instruction: prompt.text,
  };
}

/**
 * Euclidean L2 distance across active hand landmark coordinates.
 */
export function computeLandmarkFeatureDistance(a: readonly number[], b: readonly number[]): number {
  const len = Math.min(a.length, b.length, TWO_HAND_DIM);
  if (len === 0) return 0;
  let sumSq = 0;
  for (let i = 0; i < len; i++) {
    const d = a[i] - b[i];
    sumSq += d * d;
  }
  return Math.sqrt(sumSq);
}

/**
 * Rejects near-duplicate burst frames by checking L2 landmark distance against
 * previously recorded attempts for the same letter.
 */
export function checkNearDuplicateCalibrationAttempt(
  candidateFeatures: readonly number[],
  existingSameLabelSamples: ReadonlyArray<Pick<CalibrationAttemptSample, 'features'>>,
  minDistanceThreshold: number = DEFAULT_NEAR_DUPLICATE_MIN_DISTANCE,
): NearDuplicateCheckResult {
  if (candidateFeatures.length < SINGLE_HAND_DIM) {
    return {
      rejected: true,
      minDistanceFound: 0,
      threshold: minDistanceThreshold,
      reason: 'No valid hand landmarks detected. Hold your hand clearly inside the frame.',
    };
  }

  if (existingSameLabelSamples.length === 0) {
    return {
      rejected: false,
      minDistanceFound: Infinity,
      threshold: minDistanceThreshold,
      reason: null,
    };
  }

  let minDist = Infinity;
  for (const prev of existingSameLabelSamples) {
    const dist = computeLandmarkFeatureDistance(candidateFeatures, prev.features);
    if (dist < minDist) {
      minDist = dist;
    }
  }

  if (minDist < minDistanceThreshold) {
    return {
      rejected: true,
      minDistanceFound: minDist,
      threshold: minDistanceThreshold,
      reason:
        'Too similar to a previous attempt (burst frame rejected). Drop your hand, re-form the sign, and slightly vary your distance or angle.',
    };
  }

  return {
    rejected: false,
    minDistanceFound: minDist,
    threshold: minDistanceThreshold,
    reason: null,
  };
}

/**
 * Splits calibration samples strictly by attemptId (never by raw frame) so every
 * frame belonging to the same attempt stays together in either train or held-out.
 * Guarantees at least 2 held-out attempts per letter when >= 4 unique attempts exist.
 */
export function splitCalibrationSamplesByAttempt(
  samples: readonly CalibrationAttemptSample[],
  holdoutFraction = 0.25,
): AttemptLevelSplitResult {
  const byLabel = new Map<string, Map<string, CalibrationAttemptSample[]>>();
  for (const sample of samples) {
    const label = sample.label.toUpperCase();
    const attemptKey = sample.attemptId || `${sample.sessionId}:${sample.id}`;
    if (!byLabel.has(label)) {
      byLabel.set(label, new Map());
    }
    const labelAttempts = byLabel.get(label)!;
    if (!labelAttempts.has(attemptKey)) {
      labelAttempts.set(attemptKey, []);
    }
    labelAttempts.get(attemptKey)!.push(sample);
  }

  const trainSamples: CalibrationAttemptSample[] = [];
  const heldOutSamples: CalibrationAttemptSample[] = [];
  const trainAttemptIds = new Set<string>();
  const heldOutAttemptIds = new Set<string>();

  for (const [, attemptMap] of byLabel.entries()) {
    // Deterministic ordering by earliest timestamp in each attempt
    const orderedAttempts = Array.from(attemptMap.entries()).sort((a, b) => {
      const ta = Math.min(...a[1].map((s) => s.createdAt));
      const tb = Math.min(...b[1].map((s) => s.createdAt));
      return ta - tb || a[0].localeCompare(b[0]);
    });

    const n = orderedAttempts.length;
    if (n <= 1) {
      for (const [attId, attSamples] of orderedAttempts) {
        trainSamples.push(...attSamples);
        trainAttemptIds.add(attId);
      }
      continue;
    }

    const desiredHoldout =
      n >= 4
        ? Math.max(2, Math.min(n - 2, Math.round(n * holdoutFraction)))
        : 1;

    // Pick evenly spaced attempts across the recording sequence so early/mid/late variations are checked
    const holdoutIndices = new Set<number>();
    for (let k = 0; k < desiredHoldout; k++) {
      const idx = Math.min(
        n - 1,
        Math.floor(((k + 1) * n) / (desiredHoldout + 1)),
      );
      holdoutIndices.add(idx);
    }
    // Fill from the end if rounding caused collisions
    for (let idx = n - 1; idx >= 0 && holdoutIndices.size < desiredHoldout; idx--) {
      holdoutIndices.add(idx);
    }

    orderedAttempts.forEach(([attId, attSamples], idx) => {
      if (holdoutIndices.has(idx)) {
        heldOutSamples.push(...attSamples);
        heldOutAttemptIds.add(attId);
      } else {
        trainSamples.push(...attSamples);
        trainAttemptIds.add(attId);
      }
    });
  }

  return {
    trainSamples,
    heldOutSamples,
    trainAttemptIds: Array.from(trainAttemptIds),
    heldOutAttemptIds: Array.from(heldOutAttemptIds),
  };
}

/**
 * Evaluates the strict do-no-harm gate on held-out personal samples.
 * Activates the personal calibration layer ONLY if:
 *  1. There are held-out personal samples to check.
 *  2. No letter drops by more than `maxAllowedDrop` (default 5%) compared to the frozen base model.
 *  3. Overall held-out personal hit rate does not drop below the base model beyond floating-point tolerance.
 */
export function evaluateDoNoHarmGate(params: {
  heldOutLabels: readonly string[];
  basePredictions: readonly string[];
  calibratedPredictions: readonly string[];
  maxAllowedDrop?: number;
}): DoNoHarmGateResult {
  const {
    heldOutLabels,
    basePredictions,
    calibratedPredictions,
    maxAllowedDrop = DEFAULT_DO_NO_HARM_MAX_DROP,
  } = params;

  const n = Math.min(heldOutLabels.length, basePredictions.length, calibratedPredictions.length);
  if (n === 0) {
    return {
      activated: false,
      reason:
        'Not enough separate attempts to form a held-out personal check. Keeping the base model.',
      maxAllowedDrop,
      heldOutCount: 0,
      baseHitRate: 0,
      calibratedHitRate: 0,
      worstRegression: null,
      perClassComparison: [],
      personalCheckDisclaimer: PERSONAL_CHECK_LABEL,
    };
  }

  const byClass = new Map<string, { count: number; baseHits: number; calHits: number }>();
  let totalBaseHits = 0;
  let totalCalHits = 0;

  for (let i = 0; i < n; i++) {
    const truth = heldOutLabels[i].toUpperCase();
    const basePred = basePredictions[i].toUpperCase();
    const calPred = calibratedPredictions[i].toUpperCase();
    const entry = byClass.get(truth) ?? { count: 0, baseHits: 0, calHits: 0 };
    entry.count += 1;
    if (basePred === truth) {
      entry.baseHits += 1;
      totalBaseHits += 1;
    }
    if (calPred === truth) {
      entry.calHits += 1;
      totalCalHits += 1;
    }
    byClass.set(truth, entry);
  }

  const perClassComparison: PerClassGateComparison[] = [];
  let worstRegression: { label: string; delta: number } | null = null;
  const regressedLetters: string[] = [];

  for (const [label, stats] of Array.from(byClass.entries()).sort((a, b) =>
    a[0].localeCompare(b[0]),
  )) {
    const baseRate = stats.baseHits / stats.count;
    const calRate = stats.calHits / stats.count;
    const delta = calRate - baseRate;
    const regressed = delta < -(maxAllowedDrop + 1e-9);
    perClassComparison.push({
      label,
      heldOutCount: stats.count,
      baseHits: stats.baseHits,
      calibratedHits: stats.calHits,
      baseHitRate: baseRate,
      calibratedHitRate: calRate,
      delta,
      regressedBeyondMargin: regressed,
    });
    if (delta < 0 && (!worstRegression || delta < worstRegression.delta)) {
      worstRegression = { label, delta };
    }
    if (regressed) {
      regressedLetters.push(
        `${label} (${Math.round(baseRate * 100)}% → ${Math.round(calRate * 100)}%)`,
      );
    }
  }

  const baseHitRate = totalBaseHits / n;
  const calibratedHitRate = totalCalHits / n;

  if (regressedLetters.length > 0) {
    return {
      activated: false,
      reason: `Kept base model because personal calibration regressed beyond the ${Math.round(maxAllowedDrop * 100)}% do-no-harm margin on: ${regressedLetters.join(', ')}.`,
      maxAllowedDrop,
      heldOutCount: n,
      baseHitRate,
      calibratedHitRate,
      worstRegression,
      perClassComparison,
      personalCheckDisclaimer: PERSONAL_CHECK_LABEL,
    };
  }

  if (calibratedHitRate < baseHitRate - 1e-9) {
    return {
      activated: false,
      reason: `Kept base model because overall held-out personal hit rate dropped (${Math.round(baseHitRate * 100)}% → ${Math.round(calibratedHitRate * 100)}%).`,
      maxAllowedDrop,
      heldOutCount: n,
      baseHitRate,
      calibratedHitRate,
      worstRegression,
      perClassComparison,
      personalCheckDisclaimer: PERSONAL_CHECK_LABEL,
    };
  }

  return {
    activated: true,
    reason: `Personal calibration active: passed do-no-harm check on ${n} held-out attempts (${Math.round(baseHitRate * 100)}% → ${Math.round(calibratedHitRate * 100)}%, max allowed drop ${Math.round(maxAllowedDrop * 100)}%).`,
    maxAllowedDrop,
    heldOutCount: n,
    baseHitRate,
    calibratedHitRate,
    worstRegression,
    perClassComparison,
    personalCheckDisclaimer: PERSONAL_CHECK_LABEL,
  };
}

/**
 * Verifies that a stored personal calibration layer matches the currently loaded bundled
 * ASL static model version AND SHA-256 content hash. Disables calibration cleanly on mismatch.
 */
export function checkPersonalCalibrationCompatibility(
  meta: PersonalCalibrationMetadata | null,
  activeBaseVersion: string | null,
  activeBaseHash: string | null,
): CalibrationCompatibilityCheck {
  if (!meta) {
    return { compatible: false, reason: null };
  }
  if (!activeBaseVersion || !activeBaseHash) {
    return {
      compatible: false,
      reason: 'Personal calibration is paused because the bundled ASL static model is not loaded.',
    };
  }
  if (
    meta.baseModelVersion !== activeBaseVersion ||
    meta.baseModelContentHash.toLowerCase() !== activeBaseHash.toLowerCase()
  ) {
    return {
      compatible: false,
      reason: `Personal calibration was built for ASL model v${meta.baseModelVersion} (${meta.baseModelContentHash.slice(0, 8)}) and is disabled because v${activeBaseVersion} (${activeBaseHash.slice(0, 8)}) is now active. Re-run calibration or reset.`,
    };
  }
  return { compatible: true, reason: null };
}

/**
 * Extracts the frozen penultimate representation model (all layers up to but excluding
 * the final softmax Dense layer) from the bundled sequential ASL static model.
 * Never mutates the base model's weights or trainable state.
 */
export function buildFrozenPenultimateExtractor(baseModel: tf.LayersModel): {
  extractor: tf.LayersModel;
  embeddingDim: number;
  lastKernel: tf.Tensor2D;
  lastBias: tf.Tensor1D;
} {
  const layers = baseModel.layers;
  if (layers.length < 2) {
    throw new Error('Bundled base model must have at least 2 layers for head calibration.');
  }
  const penultimateLayer = layers[layers.length - 2];
  const lastLayer = layers[layers.length - 1];
  const lastWeights = lastLayer.getWeights();
  if (lastWeights.length < 2) {
    throw new Error('Bundled base model output layer is missing kernel/bias weights.');
  }

  const extractor = tf.model({
    inputs: baseModel.inputs,
    outputs: penultimateLayer.output as tf.SymbolicTensor,
  });

  const lastKernel = lastWeights[0].clone() as tf.Tensor2D;
  const lastBias = lastWeights[1].clone() as tf.Tensor1D;
  const embeddingDim = lastKernel.shape[0];

  return { extractor, embeddingDim, lastKernel, lastBias };
}

/**
 * Fine-tunes ONLY a tiny softmax head (`embeddingDim -> numClasses`, ~2K params) initialized
 * from the bundled model's final Dense layer while keeping the entire bundled base model frozen.
 * Enforces an attempt-level held-out split, wall-clock time cap, and the do-no-harm gate.
 */
export async function trainPersonalCalibrationHead(params: {
  baseModel: tf.LayersModel;
  baseMetadata: BundledModelMetadata;
  baseContentHash: string;
  samples: readonly CalibrationAttemptSample[];
  signerId: string;
  sessionId: string;
  maxAllowedDrop?: number;
  maxTrainingMs?: number;
  epochs?: number;
}): Promise<{
  headModel: tf.LayersModel | null;
  metadata: PersonalCalibrationMetadata;
}> {
  const {
    baseModel,
    baseMetadata,
    baseContentHash,
    samples,
    signerId,
    sessionId,
    maxAllowedDrop = DEFAULT_DO_NO_HARM_MAX_DROP,
    maxTrainingMs = DEFAULT_MAX_CALIBRATION_TRAINING_MS,
    epochs = DEFAULT_CALIBRATION_EPOCHS,
  } = params;

  if (tf.getBackend() !== 'cpu') {
    try {
      await tf.setBackend('cpu');
    } catch {
      // Keep current backend
    }
  }
  await tf.ready();

  const labels = baseMetadata.labels.map((l) => l.toUpperCase());
  const labelToIdx = new Map<string, number>();
  labels.forEach((lbl, idx) => labelToIdx.set(lbl, idx));

  const validSamples = samples.filter((s) => labelToIdx.has(s.label.toUpperCase()));
  if (validSamples.length < 4) {
    throw new Error('Record more calibration attempts before training a personal calibration layer.');
  }

  const calibratedLetters = Array.from(
    new Set(validSamples.map((s) => s.label.toUpperCase())),
  ).sort();

  const split = splitCalibrationSamplesByAttempt(validSamples, 0.25);
  if (split.trainSamples.length === 0 || split.heldOutSamples.length === 0) {
    throw new Error(
      'Unable to create an attempt-level held-out check. Record separate attempts for each selected letter.',
    );
  }

  const expectedDim =
    baseMetadata.inputDim ??
    (typeof baseModel.inputs[0]?.shape?.[1] === 'number'
      ? (baseModel.inputs[0].shape[1] as number)
      : TWO_HAND_DIM);

  const encodeInput = (sample: CalibrationAttemptSample): number[] =>
    buildModelInputFeatures(sample.features, baseMetadata.featureSetVersion, expectedDim);

  const trainInputs = split.trainSamples.map(encodeInput);
  const heldOutInputs = split.heldOutSamples.map(encodeInput);

  const { extractor, embeddingDim, lastKernel, lastBias } =
    buildFrozenPenultimateExtractor(baseModel);

  const tStart = performance.now();
  let epochsTrained = 0;

  let headModel: tf.LayersModel | null = null;
  let trainEmbeddings: tf.Tensor2D | null = null;
  let heldOutEmbeddings: tf.Tensor2D | null = null;
  let trainTargets: tf.Tensor2D | null = null;

  try {
    // 1. Extract frozen penultimate embeddings + frozen base predictions (zero mutation of baseModel)
    const trainInputTensor = tf.tensor2d(trainInputs, [trainInputs.length, expectedDim]);
    const heldOutInputTensor = tf.tensor2d(heldOutInputs, [heldOutInputs.length, expectedDim]);

    const baseTrainProbsTensor = baseModel.predict(trainInputTensor) as tf.Tensor2D;
    const baseHeldOutProbsTensor = baseModel.predict(heldOutInputTensor) as tf.Tensor2D;

    trainEmbeddings = extractor.predict(trainInputTensor) as tf.Tensor2D;
    heldOutEmbeddings = extractor.predict(heldOutInputTensor) as tf.Tensor2D;

    const baseTrainProbsArr = (await baseTrainProbsTensor.array()) as number[][];
    const baseHeldOutProbsArr = (await baseHeldOutProbsTensor.array()) as number[][];

    trainInputTensor.dispose();
    heldOutInputTensor.dispose();
    baseTrainProbsTensor.dispose();
    baseHeldOutProbsTensor.dispose();

    const baseHeldOutPreds = baseHeldOutProbsArr.map((row) => {
      let bestIdx = 0;
      for (let i = 1; i < row.length; i++) {
        if (row[i] > row[bestIdx]) bestIdx = i;
      }
      return labels[bestIdx];
    });

    // 2. Build small trainable head initialized from frozen base output layer weights
    const candidateHead = tf.sequential({
      layers: [
        tf.layers.dense({
          inputShape: [embeddingDim],
          units: labels.length,
          activation: 'softmax',
          name: 'personal_calibration_head',
          kernelRegularizer: tf.regularizers.l2({ l2: 0.0015 }),
        }),
      ],
    });
    candidateHead.layers[0].setWeights([lastKernel, lastBias]);

    // 3. Soft anchor targets: 0.92 true one-hot + 0.08 frozen base probs to prevent forgetting
    const targetRows: number[][] = split.trainSamples.map((sample, rowIdx) => {
      const trueIdx = labelToIdx.get(sample.label.toUpperCase())!;
      const baseRow = baseTrainProbsArr[rowIdx];
      return baseRow.map((bp, cIdx) => (cIdx === trueIdx ? 0.92 : 0) + 0.08 * bp);
    });
    trainTargets = tf.tensor2d(targetRows, [targetRows.length, labels.length]);

    candidateHead.compile({
      optimizer: tf.train.adam(0.012),
      loss: 'categoricalCrossentropy',
      metrics: ['accuracy'],
    });

    await candidateHead.fit(trainEmbeddings, trainTargets, {
      epochs,
      batchSize: Math.min(16, split.trainSamples.length),
      shuffle: true,
      callbacks: {
        onEpochEnd: (epoch) => {
          epochsTrained = epoch + 1;
          if (performance.now() - tStart >= maxTrainingMs) {
            candidateHead.stopTraining = true;
          }
        },
      },
    });

    // 4. Evaluate candidate head on held-out personal attempts
    const calHeldOutProbsTensor = candidateHead.predict(heldOutEmbeddings) as tf.Tensor2D;
    const calHeldOutProbsArr = (await calHeldOutProbsTensor.array()) as number[][];
    calHeldOutProbsTensor.dispose();

    const calHeldOutPreds = calHeldOutProbsArr.map((row) => {
      let bestIdx = 0;
      for (let i = 1; i < row.length; i++) {
        if (row[i] > row[bestIdx]) bestIdx = i;
      }
      return labels[bestIdx];
    });

    const gateResult = evaluateDoNoHarmGate({
      heldOutLabels: split.heldOutSamples.map((s) => s.label),
      basePredictions: baseHeldOutPreds,
      calibratedPredictions: calHeldOutPreds,
      maxAllowedDrop,
    });

    const trainingDurationMs = Math.round(performance.now() - tStart);

    const metadata: PersonalCalibrationMetadata = {
      format: 'signspeak-personal-calibration-meta-v1',
      language: 'ASL',
      baseModelVersion: baseMetadata.version,
      baseModelContentHash: baseContentHash,
      labels,
      calibratedLetters,
      signerId,
      sessionId,
      totalSamples: validSamples.length,
      trainingDurationMs,
      epochsTrained,
      active: gateResult.activated,
      gateResult,
      createdAt: new Date().toISOString(),
    };

    if (gateResult.activated) {
      headModel = candidateHead;
    } else {
      candidateHead.dispose();
      headModel = null;
    }

    return { headModel, metadata };
  } finally {
    lastKernel.dispose();
    lastBias.dispose();
    trainEmbeddings?.dispose();
    heldOutEmbeddings?.dispose();
    trainTargets?.dispose();
    // Note: do not dispose extractor's shared layers because they belong to baseModel!
  }
}

/**
 * Runs inference using the frozen base penultimate extractor + active personal calibration head.
 */
export function predictWithPersonalCalibration(params: {
  baseModel: tf.LayersModel;
  baseMetadata: BundledModelMetadata;
  headModel: tf.LayersModel;
  features: number[];
}): RecognitionPrediction | null {
  const { baseModel, baseMetadata, headModel, features } = params;
  try {
    const labels = baseMetadata.labels;
    const expectedDim =
      baseMetadata.inputDim ??
      (typeof baseModel.inputs[0]?.shape?.[1] === 'number'
        ? (baseModel.inputs[0].shape[1] as number)
        : TWO_HAND_DIM);
    const modelInput = buildModelInputFeatures(
      features,
      baseMetadata.featureSetVersion,
      expectedDim,
    );

    const probs = tf.tidy(() => {
      const penultimateLayer = baseModel.layers[baseModel.layers.length - 2];
      const extractor = tf.model({
        inputs: baseModel.inputs,
        outputs: penultimateLayer.output as tf.SymbolicTensor,
      });
      const input = tf.tensor2d([modelInput], [1, modelInput.length]);
      const emb = extractor.predict(input) as tf.Tensor;
      const out = headModel.predict(emb) as tf.Tensor;
      return Array.from(out.dataSync());
    });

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
      source: 'personal-calibration',
      isWord: best.label.length > 1,
      isDynamic: false,
      topCandidates: ranked.slice(0, 3),
      classProbabilities,
    };
  } catch {
    return null;
  }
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

export async function savePersonalCalibrationToStorage(
  headModel: tf.LayersModel | null,
  metadata: PersonalCalibrationMetadata,
  _samples: readonly CalibrationAttemptSample[],
): Promise<{ ok: boolean; errorMessage?: string }> {
  try {
    if (headModel && metadata.active) {
      await headModel.save(PERSONAL_CALIBRATION_MODEL_DB_URL);
    } else {
      try {
        await tf.io.removeModel(PERSONAL_CALIBRATION_MODEL_DB_URL);
      } catch {
        // Ignore if absent
      }
    }
    localStorage.setItem(PERSONAL_CALIBRATION_META_KEY, JSON.stringify(metadata));
    // Calibration sample arrays are persisted in IndexedDB (signspeak-user-data-v1), not localStorage.
    try {
      localStorage.removeItem(PERSONAL_CALIBRATION_SAMPLES_KEY);
    } catch {
      // Ignore cleanup error
    }
    return { ok: true };
  } catch {
    return {
      ok: false,
      errorMessage: "Couldn't save your samples on this device: storage is full or blocked",
    };
  }
}

export function loadStoredPersonalCalibrationSamples(): CalibrationAttemptSample[] {
  try {
    const raw = localStorage.getItem(PERSONAL_CALIBRATION_SAMPLES_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw) as CalibrationAttemptSample[];
    return Array.isArray(parsed) ? parsed : [];
  } catch {
    return [];
  }
}

export function saveStoredPersonalCalibrationSamples(
  samples: readonly CalibrationAttemptSample[],
): void {
  try {
    localStorage.setItem(PERSONAL_CALIBRATION_SAMPLES_KEY, JSON.stringify(samples));
  } catch {
    // Ignore storage quota errors
  }
}

export async function loadPersonalCalibrationFromStorage(
  activeBaseVersion: string | null,
  activeBaseHash: string | null,
): Promise<{
  headModel: tf.LayersModel | null;
  metadata: PersonalCalibrationMetadata | null;
  compatibility: CalibrationCompatibilityCheck;
}> {
  try {
    const rawMeta = localStorage.getItem(PERSONAL_CALIBRATION_META_KEY);
    if (!rawMeta) {
      return {
        headModel: null,
        metadata: null,
        compatibility: { compatible: false, reason: null },
      };
    }
    const metadata = JSON.parse(rawMeta) as PersonalCalibrationMetadata;
    const compatibility = checkPersonalCalibrationCompatibility(
      metadata,
      activeBaseVersion,
      activeBaseHash,
    );
    if (!compatibility.compatible || !metadata.active) {
      return {
        headModel: null,
        metadata: compatibility.compatible ? metadata : { ...metadata, active: false },
        compatibility,
      };
    }
    const headModel = await tf.loadLayersModel(PERSONAL_CALIBRATION_MODEL_DB_URL);
    return { headModel, metadata, compatibility };
  } catch {
    return {
      headModel: null,
      metadata: null,
      compatibility: { compatible: false, reason: null },
    };
  }
}

export async function resetPersonalCalibrationStorage(): Promise<void> {
  try {
    await tf.io.removeModel(PERSONAL_CALIBRATION_MODEL_DB_URL);
  } catch {
    // Ignore if not stored
  }
  try {
    localStorage.removeItem(PERSONAL_CALIBRATION_META_KEY);
    localStorage.removeItem(PERSONAL_CALIBRATION_SAMPLES_KEY);
  } catch {
    // Ignore storage errors
  }
}

/**
 * Exports personal calibration landmarks & head weights (no video/images) with signer & session IDs.
 */
export async function exportPersonalCalibrationBundle(
  headModel: tf.LayersModel | null,
  metadata: PersonalCalibrationMetadata,
  samples: readonly CalibrationAttemptSample[],
): Promise<PortablePersonalCalibrationBundle> {
  let headModelTopology: unknown | null = null;
  let headWeightSpecs: tf.io.WeightsManifestEntry[] = [];
  let headWeightDataBase64: string | null = null;

  if (headModel) {
    let captured: tf.io.ModelArtifacts | null = null;
    await headModel.save(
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
    if (captured) {
      const artifacts = captured as tf.io.ModelArtifacts;
      headModelTopology = artifacts.modelTopology ?? null;
      headWeightSpecs = artifacts.weightSpecs ?? [];
      headWeightDataBase64 = arrayBufferToBase64(concatWeightData(artifacts.weightData));
    }
  }

  return {
    format: 'signspeak-personal-calibration-v1',
    metadata,
    samples: [...samples],
    headModelTopology,
    headWeightSpecs,
    headWeightDataBase64,
    exportedAt: new Date().toISOString(),
  };
}

/**
 * Imports a portable personal calibration JSON bundle (landmarks + head weights only),
 * verifies base model version/hash compatibility, and stores it in isolated IndexedDB.
 */
export async function importPersonalCalibrationBundle(
  bundle: PortablePersonalCalibrationBundle,
  activeBaseVersion: string | null,
  activeBaseHash: string | null,
): Promise<{
  headModel: tf.LayersModel | null;
  metadata: PersonalCalibrationMetadata;
  samples: CalibrationAttemptSample[];
  compatibility: CalibrationCompatibilityCheck;
}> {
  if (
    !bundle ||
    bundle.format !== 'signspeak-personal-calibration-v1' ||
    !bundle.metadata ||
    !Array.isArray(bundle.samples)
  ) {
    throw new Error('Invalid SignSpeak personal calibration JSON file.');
  }

  const compatibility = checkPersonalCalibrationCompatibility(
    bundle.metadata,
    activeBaseVersion,
    activeBaseHash,
  );

  let headModel: tf.LayersModel | null = null;
  if (
    compatibility.compatible &&
    bundle.metadata.active &&
    bundle.headModelTopology &&
    bundle.headWeightDataBase64
  ) {
    const weightData = base64ToArrayBuffer(bundle.headWeightDataBase64);
    headModel = await tf.loadLayersModel(
      tf.io.fromMemory({
        modelTopology: bundle.headModelTopology as Record<string, unknown>,
        weightSpecs: bundle.headWeightSpecs ?? [],
        weightData,
      }),
    );
  }

  const finalMeta: PersonalCalibrationMetadata = {
    ...bundle.metadata,
    active: compatibility.compatible && bundle.metadata.active && headModel !== null,
  };

  await savePersonalCalibrationToStorage(headModel, finalMeta, bundle.samples);

  return {
    headModel,
    metadata: finalMeta,
    samples: bundle.samples,
    compatibility,
  };
}
