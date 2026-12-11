import { BundledModelMetadata, RecognitionSource, SignLanguageCode } from './types';

export const ISL_UNAVAILABLE_MESSAGE =
  'ISL word recognition is unavailable: model files are missing';

export interface ActiveClassifierStateInput {
  language: SignLanguageCode;
  bundledStaticMeta: Pick<BundledModelMetadata, 'version'> | null;
  bundledStaticLoadAttempted: boolean;
  bundledStaticLoadError?: string | null;
  bundledStaticHashMismatch?: boolean;
  bundledDynamicMeta: Pick<BundledModelMetadata, 'version'> | null;
  bundledDynamicHashVerified: boolean;
  useCustomModels: boolean;
  hasCustomStatic: boolean;
  hasCustomDynamic: boolean;
  personalCalibrationActive: boolean;
  lastPredictionSource: RecognitionSource;
  lastPredictError?: string | null;
}

export interface ActiveClassifierUiState {
  /** Classifier expected to handle static signs based on current settings and loaded models */
  configuredStaticSource: RecognitionSource;
  /** Plain-language label for the classifier currently producing letters (or configured to run) */
  activeSourceLabel: string;
  /** Plain-language label specifically for the active live prediction source */
  liveSourceLabel: string;
  /** True when ASL geometric fallback rules are currently producing letters */
  isFallbackProducingLetters: boolean;
  /** True when the ASL missing/unreliable warning banner must be shown */
  showMissingModelBanner: boolean;
  /** Plain explanation for the missing-model or fallback warning banner */
  missingModelBannerDetail: string | null;
  /** Non-error notice shown when Teach model or personal calibration overrides the bundled model */
  overrideNotice: string | null;
  /** True in ISL mode when bundled ISL word model files are missing or fail hash verification */
  islWordRecognitionUnavailable: boolean;
  /** Exact user-facing notice when ISL word recognition is unavailable */
  islUnavailableMessage: string | null;
  /** Predict-time failure reason from bundled model inference, if any */
  predictError: string | null;
}

/**
 * Maps an internal RecognitionSource to the exact plain-language label shown in
 * the status bar and next to live letters.
 */
export function formatClassifierSourceLabel(
  source: RecognitionSource,
  bundledVersion?: string | null,
): string {
  switch (source) {
    case 'custom-static':
    case 'custom-dynamic':
      return 'Your Teach model';
    case 'personal-calibration':
      return 'Your calibration';
    case 'bundled-static':
    case 'bundled-dynamic':
      return `Bundled model v${bundledVersion ?? '5.0.0'}`;
    case 'builtin-static':
    case 'builtin-dynamic':
      return 'Geometric fallback (unreliable)';
    case 'none':
    default:
      return 'No active classifier';
  }
}

/**
 * Resolves the active classifier label, missing-model/fallback warning state,
 * override notice, and ISL unavailability state from runtime state.
 */
export function resolveActiveClassifierState(
  input: ActiveClassifierStateInput,
): ActiveClassifierUiState {
  const {
    language,
    bundledStaticMeta,
    bundledStaticLoadAttempted,
    bundledStaticLoadError = null,
    bundledStaticHashMismatch = false,
    bundledDynamicMeta,
    bundledDynamicHashVerified,
    useCustomModels,
    hasCustomStatic,
    hasCustomDynamic,
    personalCalibrationActive,
    lastPredictionSource,
    lastPredictError = null,
  } = input;

  const hasTeachStatic = useCustomModels && hasCustomStatic;
  const hasTeachAny = useCustomModels && (hasCustomStatic || hasCustomDynamic);
  const bundledVersion =
    language === 'ISL'
      ? (bundledDynamicMeta?.version ?? bundledStaticMeta?.version ?? null)
      : (bundledStaticMeta?.version ?? null);

  // ISL mode: if bundled dynamic word model is missing or fails hash verification (and no Teach ISL model),
  // disable ISL recognition rather than falling back to geometric guesses.
  const islWordRecognitionUnavailable =
    language === 'ISL' && (!bundledDynamicMeta || !bundledDynamicHashVerified) && !hasTeachAny;

  // Determine configured static priority order:
  // 1. User Teach model (if "use custom models" is on)
  // 2. Personal calibration head (ASL only)
  // 3. Bundled TF.js model
  // 4. Geometric fallback (ASL only; ISL disables recognition instead)
  let configuredStaticSource: RecognitionSource;
  if (hasTeachStatic) {
    configuredStaticSource = 'custom-static';
  } else if (language === 'ASL' && personalCalibrationActive) {
    configuredStaticSource = 'personal-calibration';
  } else if (language === 'ISL') {
    if (bundledDynamicMeta && bundledDynamicHashVerified) {
      configuredStaticSource = 'bundled-dynamic';
    } else if (useCustomModels && hasCustomDynamic) {
      configuredStaticSource = 'custom-dynamic';
    } else {
      configuredStaticSource = 'none';
    }
  } else if (bundledStaticMeta) {
    configuredStaticSource = 'bundled-static';
  } else if (bundledStaticLoadAttempted) {
    configuredStaticSource = 'builtin-static';
  } else {
    configuredStaticSource = 'bundled-static';
  }

  const effectiveSource: RecognitionSource =
    lastPredictionSource !== 'none' ? lastPredictionSource : configuredStaticSource;

  const isFallbackProducingLetters =
    language === 'ASL' && lastPredictionSource === 'builtin-static';

  const bundledLoadFailed =
    language === 'ASL' && bundledStaticLoadAttempted && !bundledStaticMeta;

  // Show the unreliable/missing banner on load failure, hash mismatch, predict failure,
  // OR whenever geometric fallback actually produces letters.
  const showMissingModelBanner =
    language === 'ASL' &&
    (bundledLoadFailed ||
      bundledStaticHashMismatch ||
      Boolean(lastPredictError) ||
      isFallbackProducingLetters);

  let missingModelBannerDetail: string | null = null;
  if (showMissingModelBanner) {
    if (lastPredictError) {
      missingModelBannerDetail = `Bundled model error (${lastPredictError}), so basic geometric fallback rules are running instead.`;
    } else if (bundledStaticHashMismatch) {
      missingModelBannerDetail =
        'The bundled ASL model failed its integrity check (SHA-256 hash mismatch), so basic geometric fallback rules are running instead.';
    } else if (bundledLoadFailed) {
      missingModelBannerDetail = bundledStaticLoadError
        ? `The bundled ASL model could not be loaded (${bundledStaticLoadError}), so basic geometric fallback rules are running instead.`
        : 'The bundled ASL TF.js model (asl-static-v5) could not be loaded, so basic geometric fallback rules are running instead.';
    } else if (isFallbackProducingLetters) {
      missingModelBannerDetail =
        'Basic geometric fallback rules are currently producing letters instead of the trained model.';
    }
  }

  // Gentle notice when a Teach model or personal calibration is overriding a loaded bundled ASL model
  let overrideNotice: string | null = null;
  if (language === 'ASL' && bundledStaticMeta && !isFallbackProducingLetters) {
    const bundledLabel = formatClassifierSourceLabel('bundled-static', bundledStaticMeta.version);
    if (hasTeachStatic) {
      overrideNotice = `Your Teach model is overriding ${bundledLabel}.`;
    } else if (personalCalibrationActive) {
      overrideNotice = `Your calibration is overriding ${bundledLabel}.`;
    }
  }

  const activeSourceLabel = islWordRecognitionUnavailable
    ? 'Unavailable'
    : formatClassifierSourceLabel(effectiveSource, bundledVersion);

  const liveSourceLabel = islWordRecognitionUnavailable
    ? 'Unavailable'
    : formatClassifierSourceLabel(
        lastPredictionSource !== 'none' ? lastPredictionSource : configuredStaticSource,
        bundledVersion,
      );

  return {
    configuredStaticSource,
    activeSourceLabel,
    liveSourceLabel,
    isFallbackProducingLetters,
    showMissingModelBanner,
    missingModelBannerDetail,
    overrideNotice,
    islWordRecognitionUnavailable,
    islUnavailableMessage: islWordRecognitionUnavailable ? ISL_UNAVAILABLE_MESSAGE : null,
    predictError: lastPredictError,
  };
}
