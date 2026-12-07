import rawAspectConfig from '../config/modelInputAspect.json';

export type ModelAspectStrategy =
  | 'reproject-to-training-aspect'
  | 'user-toggle'
  | 'isotropic-1-to-1';

export interface ModelInputAspectEntry {
  modelId: string;
  version: string;
  hash: string | null;
  /** Numeric W/H ratio when training aspect ratio is single & known (e.g. 16/9 or 1), else 'mixed-or-unknown' */
  trainingFrameAspectRatio: number | 'mixed-or-unknown';
  aspectRatioLabel: string;
  strategy: ModelAspectStrategy;
  provenance: string;
}

export interface ModelInputAspectConfigFile {
  schemaVersion: 'signspeak-model-input-aspect-v1';
  note: string;
  models: ModelInputAspectEntry[];
}

export const MODEL_INPUT_ASPECT_CONFIG: ModelInputAspectConfigFile =
  rawAspectConfig as ModelInputAspectConfigFile;

/**
 * Looks up a model's training input aspect-ratio provenance entry without modifying model metadata.
 * Matches by exact SHA-256 hash first (when provided), then by (modelId + version), then by modelId.
 */
export function lookupModelInputAspect(query: {
  modelId?: string | null;
  version?: string | null;
  hash?: string | null;
}): ModelInputAspectEntry | null {
  const normHash = query.hash?.trim().toLowerCase() || null;
  if (normHash) {
    const byHash = MODEL_INPUT_ASPECT_CONFIG.models.find(
      (m) => m.hash && m.hash.toLowerCase() === normHash,
    );
    if (byHash) return byHash;
  }

  const normId = query.modelId?.trim().toLowerCase() || null;
  const normVersion = query.version?.trim() || null;
  if (normId && normVersion) {
    const byIdAndVersion = MODEL_INPUT_ASPECT_CONFIG.models.find(
      (m) => m.modelId.toLowerCase() === normId && m.version === normVersion,
    );
    if (byIdAndVersion) return byIdAndVersion;
  }

  if (normId) {
    const byId = MODEL_INPUT_ASPECT_CONFIG.models.find(
      (m) => m.modelId.toLowerCase() === normId,
    );
    if (byId) return byId;
  }

  return null;
}

/**
 * Returns the numeric training frame aspect ratio (W/H) ONLY when the model has a single known
 * trainingFrameAspectRatio (e.g. 16/9 for isl-dynamic-v1 or 1 for isl-static-v1).
 * Returns null when training aspect ratio is 'mixed-or-unknown' (e.g. asl-static-v4).
 */
export function getKnownTrainingAspectRatio(query: {
  modelId?: string | null;
  version?: string | null;
  hash?: string | null;
}): number | null {
  const entry = lookupModelInputAspect(query);
  if (!entry) return null;
  if (
    typeof entry.trainingFrameAspectRatio === 'number' &&
    Number.isFinite(entry.trainingFrameAspectRatio) &&
    entry.trainingFrameAspectRatio > 0
  ) {
    return entry.trainingFrameAspectRatio;
  }
  return null;
}
