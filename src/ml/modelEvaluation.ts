import {
  BundledModelMetadata,
  ClassDetectionRate,
  EvaluationManifest,
  MIN_DYNAMIC_SAMPLES_PER_CLASS,
} from './types';

export type UnverifiedReason =
  | 'no-bundled-model'
  | 'synthetic-experimental'
  | 'missing-evaluation-manifest'
  | 'invalid-evaluation-manifest'
  | 'hash-mismatch'
  | 'not-signer-held-out'
  | 'single-signer-only';

export interface WorstConfusionEntry {
  trueLabel: string;
  predictedLabel: string;
  count: number;
  trueClassTotal: number;
  rate: number;
}

/**
 * Non-numeric provenance metadata surfaced for unverified / non-held-out models
 * (never contains accuracy numbers).
 */
export interface UnverifiedManifestMeta {
  datasetName: string;
  datasetVersion: string;
  datasetLicense: string;
  documentedSigners?: number;
  heldOutBySigner: boolean;
  splitMethod: string;
  dataLimitationLabel?: string;
  testSamples: number;
  trainSamples: number;
}

export type VerifiedModelEvaluation =
  | {
      verified: true;
      displayStatus: 'verified';
      /** Held-out test headline ALWAYS paired with unseen test signer count, e.g. "91% on 6 unseen signers" */
      headline: string;
      /** Conservative badge headline (leads with CV mean + unseen signer count when available, else test headline) */
      badgeHeadline: string;
      /** Optional unseen-signer CV headline, e.g. "89% mean across 4 unseen signers (cross-validation)" */
      crossValidationHeadline: string | null;
      manifest: EvaluationManifest;
      loadedModelHash: string;
      isExperimentalSynthetic: false;
      /** True when a real verified model has weak accuracy (<80%), <6 unseen test signers, or metadata.experimental=true */
      isExperimentalReal: boolean;
      /** True when targets/features were designed after prior inspection of the test split */
      testSetPreviouslyInspected: boolean;
    }
  | {
      verified: false;
      displayStatus: 'not-independently-evaluated';
      displayLabel: 'Not independently evaluated';
      reason: UnverifiedReason;
      reasonDetail: string;
      isExperimentalSynthetic: boolean;
      isExperimentalReal: false;
      testSetPreviouslyInspected: false;
      loadedModelHash: string | null;
      warnings: string[];
      /** Read-only dataset provenance (no accuracy numbers) when evaluation.json parsed validly */
      manifestMeta?: UnverifiedManifestMeta;
    };

export interface DynamicExportEligibility {
  eligible: boolean;
  minRequiredPerClass: number;
  minClassCount: number;
  classCounts: Record<string, number>;
  classesBelowThreshold: Array<{ label: string; count: number; needed: number }>;
  reason: string | null;
}

/**
 * Returns true strictly when the bundled model weights, metadata.json, and evaluation.json
 * are present AND evaluation.json.modelContentHash matches the SHA-256 of the actual loaded
 * model bytes (even if heldOutBySigner is false, as for INCLUDE-50 or Mendeley ISL).
 */
export function isModelHashVerified(evaluation: VerifiedModelEvaluation): boolean {
  if (evaluation.verified) return true;
  return (
    Boolean(evaluation.loadedModelHash) &&
    (evaluation.reason === 'not-signer-held-out' || evaluation.reason === 'single-signer-only')
  );
}

const SHA256_HEX_RE = /^[a-f0-9]{64}$/i;

/**
 * Computes a lowercase hex SHA-256 digest over concatenated byte buffers.
 * Works identically in browser (Web Crypto) and Node 20+ (globalThis.crypto.subtle).
 */
export async function computeSha256Hex(chunks: ReadonlyArray<Uint8Array>): Promise<string> {
  const totalBytes = chunks.reduce((acc, c) => acc + c.byteLength, 0);
  const combined = new Uint8Array(totalBytes);
  let offset = 0;
  for (const chunk of chunks) {
    combined.set(chunk, offset);
    offset += chunk.byteLength;
  }
  const digest = await globalThis.crypto.subtle.digest('SHA-256', combined);
  return Array.from(new Uint8Array(digest))
    .map((b) => b.toString(16).padStart(2, '0'))
    .join('');
}

function isNonEmptyString(v: unknown): v is string {
  return typeof v === 'string' && v.trim().length > 0;
}

function isNonNegativeInt(v: unknown): v is number {
  return typeof v === 'number' && Number.isInteger(v) && v >= 0;
}

function isUnitRatio(v: unknown): v is number {
  return typeof v === 'number' && Number.isFinite(v) && v >= 0 && v <= 1;
}

function isValidDetectionEntry(v: unknown): v is ClassDetectionRate {
  if (!v || typeof v !== 'object') return false;
  const e = v as Record<string, unknown>;
  return (
    isNonNegativeInt(e.totalImages) &&
    isNonNegativeInt(e.detected) &&
    isNonNegativeInt(e.failed) &&
    isUnitRatio(e.rate)
  );
}

/**
 * Runtime provenance validator for evaluation.json.
 * Requires every provenance field mandated by Stage 3 before any accuracy can be trusted.
 */
export function validateEvaluationManifestShape(raw: unknown): raw is EvaluationManifest {
  if (!raw || typeof raw !== 'object') return false;
  const obj = raw as Record<string, unknown>;

  if (obj.schemaVersion !== 'signspeak-evaluation-v1') return false;
  if (!isNonEmptyString(obj.modelVersion)) return false;
  if (typeof obj.modelContentHash !== 'string' || !SHA256_HEX_RE.test(obj.modelContentHash)) {
    return false;
  }
  if (
    obj.featureSetVersion !== undefined &&
    obj.featureSetVersion !== 'landmarks-v1' &&
    obj.featureSetVersion !== 'geom-v1'
  ) {
    return false;
  }
  if (
    obj.testSetPreviouslyInspected !== undefined &&
    typeof obj.testSetPreviouslyInspected !== 'boolean'
  ) {
    return false;
  }
  if (typeof obj.heldOutBySigner !== 'boolean') return false;
  if (typeof obj.randomSeed !== 'number' || !Number.isFinite(obj.randomSeed)) return false;
  if (!isNonEmptyString(obj.evaluatedAt)) return false;
  if (!isUnitRatio(obj.overallTestAccuracy)) return false;

  // Dataset provenance
  if (!obj.dataset || typeof obj.dataset !== 'object') return false;
  const ds = obj.dataset as Record<string, unknown>;
  if (
    !isNonEmptyString(ds.name) ||
    !isNonEmptyString(ds.version) ||
    !isNonEmptyString(ds.license) ||
    !isNonEmptyString(ds.source) ||
    typeof ds.isSynthetic !== 'boolean'
  ) {
    return false;
  }

  // Three-way split signer & sample counts
  if (!obj.splits || typeof obj.splits !== 'object') return false;
  const sp = obj.splits as Record<string, unknown>;
  if (
    !isNonNegativeInt(sp.trainSigners) ||
    !isNonNegativeInt(sp.valSigners) ||
    !isNonNegativeInt(sp.testSigners) ||
    !isNonNegativeInt(sp.trainSamples) ||
    !isNonNegativeInt(sp.valSamples) ||
    !isNonNegativeInt(sp.testSamples)
  ) {
    return false;
  }

  // Optional dev cross-validation summary
  if (obj.crossValidation !== undefined) {
    if (!obj.crossValidation || typeof obj.crossValidation !== 'object') return false;
    const cv = obj.crossValidation as Record<string, unknown>;
    if (
      !isNonEmptyString(cv.method) ||
      !isNonNegativeInt(cv.folds) ||
      cv.folds < 2 ||
      !isNonNegativeInt(cv.unseenSigners) ||
      cv.unseenSigners < 2 ||
      !isUnitRatio(cv.meanAccuracy) ||
      !isUnitRatio(cv.stdAccuracy)
    ) {
      return false;
    }
  }

  // Labels, per-class accuracy, confusion matrix, per-class detection rate
  if (!Array.isArray(obj.labels) || obj.labels.length === 0) return false;
  const labels = obj.labels as unknown[];
  if (!labels.every(isNonEmptyString)) return false;

  if (!obj.perClassAccuracy || typeof obj.perClassAccuracy !== 'object') return false;
  const pca = obj.perClassAccuracy as Record<string, unknown>;
  for (const lbl of labels) {
    if (!isUnitRatio(pca[lbl])) return false;
  }

  if (!Array.isArray(obj.confusionMatrix) || obj.confusionMatrix.length !== labels.length) {
    return false;
  }
  for (const row of obj.confusionMatrix) {
    if (!Array.isArray(row) || row.length !== labels.length) return false;
    if (!row.every(isNonNegativeInt)) return false;
  }

  if (!obj.perClassDetectionRate || typeof obj.perClassDetectionRate !== 'object') return false;
  const pcd = obj.perClassDetectionRate as Record<string, unknown>;
  for (const lbl of labels) {
    if (!isValidDetectionEntry(pcd[lbl])) return false;
  }

  if (!Array.isArray(obj.warnings) || !obj.warnings.every((w) => typeof w === 'string')) {
    return false;
  }

  return true;
}

/**
 * Formats a verified headline test accuracy ALWAYS paired with the unseen test signer count,
 * e.g. "91% on 6 unseen signers".
 */
export function formatVerifiedHeadlineAccuracy(manifest: EvaluationManifest): string {
  const pct = Math.round(manifest.overallTestAccuracy * 100);
  const signers = manifest.splits.testSigners;
  const signerWord = signers === 1 ? 'unseen signer' : 'unseen signers';
  return `${pct}% on ${signers} ${signerWord}`;
}

/**
 * Formats the conservative cross-validation headline ALWAYS paired with unseen signer count,
 * e.g. "89% mean across 4 unseen signers (cross-validation)".
 */
export function formatCrossValidationHeadline(manifest: EvaluationManifest): string | null {
  const cv = manifest.crossValidation;
  if (!cv) return null;
  const pct = Math.round(cv.meanAccuracy * 100);
  const signerWord = cv.unseenSigners === 1 ? 'unseen signer' : 'unseen signers';
  return `${pct}% mean across ${cv.unseenSigners} ${signerWord} (cross-validation)`;
}

export interface ModelStatusBadgeInfo {
  /** Formatted top-bar badge text derived directly from evaluation.json when verified */
  badgeText: string;
  /** Compact pack subtitle for SettingsModal derived directly from evaluation.json */
  packSubtitle: string;
  /** Model version from evaluation.json (or metadata fallback when unverified) */
  version: string | null;
  /** Full SHA-256 hash from evaluation.json / loaded weights */
  contentHash: string | null;
  /** Short 8-char SHA-256 prefix */
  shortHash: string | null;
  /** Unseen signer count tied to the displayed accuracy figure (null when unverified) */
  signerCount: number | null;
  /** Evaluation test type tied to the displayed accuracy figure */
  testType: string;
  /** Headline accuracy string (never shown without signer count and test type) */
  accuracyHeadline: string;
}

/**
 * Formats the in-app ASL/model accuracy & status badge directly from the verified
 * evaluation.json manifest (version, content hash, unseen signer count, and test type).
 * Never relies on hardcoded version or accuracy strings.
 */
export function formatModelStatusBadge(params: {
  evaluation: VerifiedModelEvaluation;
  metadata: BundledModelMetadata | null;
}): ModelStatusBadgeInfo {
  const { evaluation, metadata } = params;

  if (evaluation.verified) {
    const { manifest } = evaluation;
    const version = manifest.modelVersion;
    const contentHash = manifest.modelContentHash;
    const shortHash = contentHash.slice(0, 8);
    const usesCv = Boolean(manifest.crossValidation);
    const signerCount = usesCv
      ? manifest.crossValidation!.unseenSigners
      : manifest.splits.testSigners;
    const testType = usesCv ? 'cross-validation' : manifest.splitMethod;
    const accuracyHeadline = evaluation.badgeHeadline;
    const experimentalSegment = evaluation.isExperimentalReal ? ' · Experimental' : '';
    const badgeText = `TF.js Model v${version}${experimentalSegment} · ${accuracyHeadline}`;
    const packSubtitle = `v${version} · ${manifest.labels.length} static letters · ${accuracyHeadline}`;

    return {
      badgeText,
      packSubtitle,
      version,
      contentHash,
      shortHash,
      signerCount,
      testType,
      accuracyHeadline,
    };
  }

  const version = metadata?.version ?? null;
  const contentHash = evaluation.loadedModelHash ?? null;
  const shortHash = contentHash ? contentHash.slice(0, 8) : null;
  const testType = evaluation.manifestMeta?.splitMethod ?? evaluation.reason;

  if (!metadata) {
    return {
      badgeText: 'Model could not be loaded — letters will be unreliable',
      packSubtitle: 'Model missing (geometric fallback only — letters will be unreliable)',
      version: null,
      contentHash: null,
      shortHash: null,
      signerCount: null,
      testType,
      accuracyHeadline: evaluation.displayLabel,
    };
  }

  if (evaluation.isExperimentalSynthetic) {
    return {
      badgeText: `Experimental: trained on synthetic data (v${version}) · ${evaluation.displayLabel}`,
      packSubtitle: `v${version} · Experimental synthetic · ${evaluation.displayLabel}`,
      version,
      contentHash,
      shortHash,
      signerCount: null,
      testType,
      accuracyHeadline: evaluation.displayLabel,
    };
  }

  return {
    badgeText: `TF.js Model v${version} · ${evaluation.displayLabel}`,
    packSubtitle: `v${version} · ${metadata.labels.length} classes · ${evaluation.displayLabel}`,
    version,
    contentHash,
    shortHash,
    signerCount: null,
    testType,
    accuracyHeadline: evaluation.displayLabel,
  };
}

export function getWorstConfusions(
  manifest: EvaluationManifest,
  topK = 5,
): WorstConfusionEntry[] {
  const entries: WorstConfusionEntry[] = [];
  const { labels, confusionMatrix } = manifest;
  for (let i = 0; i < labels.length; i++) {
    const row = confusionMatrix[i] ?? [];
    const rowTotal = row.reduce((acc, v) => acc + v, 0);
    if (rowTotal <= 0) continue;
    for (let j = 0; j < labels.length; j++) {
      if (i === j) continue;
      const count = row[j] ?? 0;
      if (count > 0) {
        entries.push({
          trueLabel: labels[i],
          predictedLabel: labels[j],
          count,
          trueClassTotal: rowTotal,
          rate: count / rowTotal,
        });
      }
    }
  }
  entries.sort((a, b) => b.count - a.count || b.rate - a.rate || a.trueLabel.localeCompare(b.trueLabel));
  return entries.slice(0, topK);
}

/**
 * Strict provenance enforcement gate for displaying model accuracy in the UI.
 *
 * Accuracy is ONLY surfaced when ALL of the following hold:
 *   1. Loaded model is NOT trained on synthetic data.
 *   2. evaluation.json exists and passes full schema validation.
 *   3. evaluation.json is not synthetic and not single-signer Teach data.
 *   4. evaluation.json.modelContentHash matches the SHA-256 of the ACTUAL loaded model bytes.
 *   5. evaluation.json.heldOutBySigner === true with >= 1 unseen test signer.
 *
 * Keeps `isExperimentalReal = true` until at least 6 unseen test signers exist (and accuracy >= 80%).
 * Otherwise returns `verified: false` with displayLabel "Not independently evaluated"
 * and omits all accuracy numbers.
 */
export function verifyModelEvaluation(params: {
  metadata: BundledModelMetadata | null;
  loadedModelHash: string | null;
  manifest: unknown | null;
}): VerifiedModelEvaluation {
  const { metadata, loadedModelHash, manifest } = params;

  if (!metadata) {
    return {
      verified: false,
      displayStatus: 'not-independently-evaluated',
      displayLabel: 'Not independently evaluated',
      reason: 'no-bundled-model',
      reasonDetail:
        'The recognition model could not be loaded. Letters will be unreliable. Running geometric fallback rules only until verified model files are restored.',
      isExperimentalSynthetic: false,
      isExperimentalReal: false,
      testSetPreviouslyInspected: false,
      loadedModelHash,
      warnings: ['The recognition model could not be loaded. Letters will be unreliable.'],
    };
  }

  const isSyntheticMeta = metadata.trainedOn === 'synthetic';

  if (isSyntheticMeta) {
    return {
      verified: false,
      displayStatus: 'not-independently-evaluated',
      displayLabel: 'Not independently evaluated',
      reason: 'synthetic-experimental',
      reasonDetail:
        'Experimental model trained on synthetic landmark templates. Replace with a real multi-signer model trained via python_pipeline/ to see verified accuracy.',
      isExperimentalSynthetic: true,
      isExperimentalReal: false,
      testSetPreviouslyInspected: false,
      loadedModelHash,
      warnings: ['Bundled weights are experimental and trained on synthetic data.'],
    };
  }

  if (manifest === null || manifest === undefined) {
    return {
      verified: false,
      displayStatus: 'not-independently-evaluated',
      displayLabel: 'Not independently evaluated',
      reason: 'missing-evaluation-manifest',
      reasonDetail: 'No evaluation.json provenance manifest was found alongside this model.',
      isExperimentalSynthetic: false,
      isExperimentalReal: false,
      testSetPreviouslyInspected: false,
      loadedModelHash,
      warnings: [],
    };
  }

  if (!validateEvaluationManifestShape(manifest)) {
    return {
      verified: false,
      displayStatus: 'not-independently-evaluated',
      displayLabel: 'Not independently evaluated',
      reason: 'invalid-evaluation-manifest',
      reasonDetail:
        'evaluation.json is missing required provenance fields (model hash, dataset license, signer splits, confusion matrix, or detection rates).',
      isExperimentalSynthetic: false,
      isExperimentalReal: false,
      testSetPreviouslyInspected: false,
      loadedModelHash,
      warnings: [],
    };
  }

  const manifestMeta: UnverifiedManifestMeta = {
    datasetName: manifest.dataset.name,
    datasetVersion: manifest.dataset.version,
    datasetLicense: manifest.dataset.license,
    documentedSigners: manifest.dataset.documentedSigners ?? metadata.documentedSigners,
    heldOutBySigner: manifest.heldOutBySigner,
    splitMethod: manifest.splitMethod,
    dataLimitationLabel: manifest.dataLimitationLabel ?? metadata.dataLimitationLabel ?? undefined,
    testSamples: manifest.splits.testSamples,
    trainSamples: manifest.splits.trainSamples,
  };

  if (manifest.dataset.isSynthetic) {
    return {
      verified: false,
      displayStatus: 'not-independently-evaluated',
      displayLabel: 'Not independently evaluated',
      reason: 'synthetic-experimental',
      reasonDetail: 'Evaluation manifest marks the dataset as synthetic.',
      isExperimentalSynthetic: true,
      isExperimentalReal: false,
      testSetPreviouslyInspected: false,
      loadedModelHash,
      warnings: manifest.warnings,
      manifestMeta,
    };
  }

  if (
    !loadedModelHash ||
    manifest.modelContentHash.toLowerCase() !== loadedModelHash.toLowerCase()
  ) {
    return {
      verified: false,
      displayStatus: 'not-independently-evaluated',
      displayLabel: 'Not independently evaluated',
      reason: 'hash-mismatch',
      reasonDetail:
        'evaluation.json content hash does not match the loaded model weights. Accuracy numbers are hidden until re-evaluated.',
      isExperimentalSynthetic: false,
      isExperimentalReal: false,
      testSetPreviouslyInspected: false,
      loadedModelHash,
      warnings: manifest.warnings,
      manifestMeta,
    };
  }

  if (manifest.dataset.source === 'teach-tab-single-signer') {
    return {
      verified: false,
      displayStatus: 'not-independently-evaluated',
      displayLabel: 'Not independently evaluated',
      reason: 'single-signer-only',
      reasonDetail:
        'Teach-tab exports are single-signer personal data and cannot be counted as multi-signer evaluation evidence.',
      isExperimentalSynthetic: false,
      isExperimentalReal: false,
      testSetPreviouslyInspected: false,
      loadedModelHash,
      warnings: manifest.warnings,
      manifestMeta,
    };
  }

  if (!manifest.heldOutBySigner || manifest.splits.testSigners < 1) {
    return {
      verified: false,
      displayStatus: 'not-independently-evaluated',
      displayLabel: 'Not independently evaluated',
      reason: 'not-signer-held-out',
      reasonDetail:
        'Dataset was not evaluated with signer-held-out train/val/test splits. Accuracy numbers are hidden to avoid overstating generalization.',
      isExperimentalSynthetic: false,
      isExperimentalReal: false,
      testSetPreviouslyInspected: false,
      loadedModelHash,
      warnings: manifest.warnings,
      manifestMeta,
    };
  }

  const isExperimentalReal =
    Boolean(metadata.experimental) ||
    manifest.overallTestAccuracy < 0.8 ||
    manifest.splits.testSigners < 6;

  const headline = formatVerifiedHeadlineAccuracy(manifest);
  const crossValidationHeadline = formatCrossValidationHeadline(manifest);
  const badgeHeadline = crossValidationHeadline ?? headline;

  return {
    verified: true,
    displayStatus: 'verified',
    headline,
    badgeHeadline,
    crossValidationHeadline,
    manifest,
    loadedModelHash,
    isExperimentalSynthetic: false,
    isExperimentalReal,
    testSetPreviouslyInspected: Boolean(manifest.testSetPreviouslyInspected),
  };
}

/**
 * Checks whether a dynamic (30-frame) dataset meets the minimum samples-per-class threshold
 * required before exporting a dynamic sequence model.
 */
export function checkDynamicModelExportEligibility(
  samples: ReadonlyArray<{ label: string }>,
  minRequiredPerClass = MIN_DYNAMIC_SAMPLES_PER_CLASS,
): DynamicExportEligibility {
  const counts: Record<string, number> = {};
  for (const s of samples) {
    counts[s.label] = (counts[s.label] ?? 0) + 1;
  }

  const labels = Object.keys(counts).sort();
  if (labels.length < 2) {
    return {
      eligible: false,
      minRequiredPerClass,
      minClassCount: labels.length === 1 ? counts[labels[0]] : 0,
      classCounts: counts,
      classesBelowThreshold: labels.map((label) => ({
        label,
        count: counts[label],
        needed: Math.max(0, minRequiredPerClass - counts[label]),
      })),
      reason: `Record at least 2 distinct dynamic classes with at least ${minRequiredPerClass} clips each before exporting a dynamic model.`,
    };
  }

  const classesBelowThreshold = labels
    .filter((label) => counts[label] < minRequiredPerClass)
    .map((label) => ({
      label,
      count: counts[label],
      needed: minRequiredPerClass - counts[label],
    }));

  const minClassCount = Math.min(...labels.map((l) => counts[l]));

  if (classesBelowThreshold.length > 0) {
    const summary = classesBelowThreshold
      .map((c) => `"${c.label}" (${c.count}/${minRequiredPerClass})`)
      .join(', ');
    return {
      eligible: false,
      minRequiredPerClass,
      minClassCount,
      classCounts: counts,
      classesBelowThreshold,
      reason: `Dynamic model export blocked: each class needs at least ${minRequiredPerClass} 30-frame clips. Below threshold: ${summary}.`,
    };
  }

  return {
    eligible: true,
    minRequiredPerClass,
    minClassCount,
    classCounts: counts,
    classesBelowThreshold: [],
    reason: null,
  };
}
