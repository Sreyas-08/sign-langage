export interface Landmark3D {
  x: number;
  y: number;
  z: number;
  visibility?: number;
  presence?: number;
}

export type HandednessLabel = 'Left' | 'Right' | 'Unknown';

export interface TrackedHand {
  landmarks: Landmark3D[];
  worldLandmarks?: Landmark3D[];
  handedness: HandednessLabel;
  score: number;
}

export type SignLanguageCode = 'ASL' | 'ISL';

export interface SignLanguagePack {
  code: SignLanguageCode;
  name: string;
  shortName: string;
  description: string;
  handsRequired: '1-hand' | '2-hand';
  builtInLetters: string[];
  builtInWords: string[];
  status: 'active' | 'trainable';
}

export type RecognitionSource =
  | 'bundled-static'
  | 'bundled-dynamic'
  | 'personal-calibration'
  | 'builtin-static'
  | 'builtin-dynamic'
  | 'custom-static'
  | 'custom-dynamic'
  | 'none';

export type PerformanceMode = 'full' | 'frame-skip' | 'low-res-and-skip';

export type AcceptSuggestionGesture = 'off' | 'thumbs-up' | 'open-palm';

export type RecognitionMode = 'letters' | 'words';

export type ReadingSpeedPresetId = 'fast' | 'balanced' | 'careful' | 'custom';

export interface CandidateScore {
  label: string;
  confidence: number;
}

export interface RecognitionPrediction {
  label: string;
  confidence: number;
  source: RecognitionSource;
  isWord: boolean;
  isDynamic: boolean;
  topCandidates?: CandidateScore[];
  /** Full softmax/class probability distribution for multi-frame probability averaging */
  classProbabilities?: Record<string, number>;
}

export interface StaticSample {
  id: string;
  label: string;
  features: number[]; // length 126 (2 hands * 21 landmarks * 3)
  language: SignLanguageCode;
  createdAt: number;
  signerId?: string;
  sessionId?: string;
}

export interface DynamicSample {
  id: string;
  label: string;
  sequence: number[][]; // [windowSize][126]
  language: SignLanguageCode;
  createdAt: number;
  signerId?: string;
  sessionId?: string;
}

export type DatasetOrigin =
  | 'teach-tab-single-signer'
  | 'offline-webcam-collector'
  | 'external';

export interface SignDataset {
  version: 1;
  language: SignLanguageCode;
  windowSize: number;
  origin?: DatasetOrigin;
  signerId?: string;
  sessionId?: string;
  sessionIds?: string[];
  staticSamples: StaticSample[];
  dynamicSamples: DynamicSample[];
  exportedAt: string;
}

export interface TrainedModelSummary {
  mode: 'static' | 'dynamic';
  labels: string[];
  language: SignLanguageCode;
  sampleCount: number;
  minClassSampleCount?: number;
  sessionCount?: number;
  isPersonalSingleSigner?: boolean;
  finalAccuracy: number;
  finalLoss: number;
  trainedAt: number;
  version?: string;
  modelContentHash?: string;
}

export type FeatureSetVersion = 'landmarks-v1' | 'geom-v1';

export interface BundledModelMetadata {
  version: string;
  language: SignLanguageCode;
  mode: 'static' | 'dynamic';
  labels: string[];
  excludedDynamicLabels: string[];
  featureSetVersion?: FeatureSetVersion;
  inputDim?: number;
  sequenceLength?: number;
  datasetName?: string;
  datasetVersion: string;
  datasetLicense?: string;
  experimental: boolean;
  trainedOn: 'synthetic' | 'real-dataset';
  contentHash: string;
  randomSeed?: number;
  trainedAt: string;
  dataLimitationLabel?: 'very-limited' | 'small-public-dataset' | null;
  documentedSigners?: number;
  heldOutBySigner?: boolean;
  notes?: string;
}

export interface ClassDetectionRate {
  totalImages: number;
  detected: number;
  failed: number;
  rate: number; // 0..1
  twoHandDetected?: number;
  twoHandRate?: number;
}

export interface EvaluationSplitCounts {
  trainSigners: number;
  valSigners: number;
  testSigners: number;
  trainSamples: number;
  valSamples: number;
  testSamples: number;
}

export interface EvaluationDatasetProvenance {
  name: string;
  version: string;
  license: string;
  source: string;
  isSynthetic: boolean;
  documentedSigners?: number;
}

export type EvaluationSplitMethod =
  | 'signer-held-out-3way'
  | 'session-held-out-single-signer'
  | 'random-not-signer-held-out'
  | 'include50-published-split-not-signer-held-out'
  | 'synthetic-unverified';

export interface CrossValidationSummary {
  method: string;
  folds: number;
  unseenSigners: number;
  meanAccuracy: number;
  stdAccuracy: number;
}

export interface CrossDatasetEvaluationEntry {
  label: string;
  testSetPreviouslyInspected: boolean;
  heldOutBySigner: boolean;
  documentedSigners: number | null;
  dataset: EvaluationDatasetProvenance;
  samples: number;
  overallAccuracy: number;
  baselineV3Accuracy?: number;
  perClassAccuracy: Record<string, number>;
  perClassDetectionRate?: Record<string, ClassDetectionRate>;
  worstConfusions?: Array<{
    true: string;
    pred: string;
    count: number;
    total: number;
    rate: number;
  }>;
  notes?: string;
}

export interface EvaluationManifest {
  schemaVersion: 'signspeak-evaluation-v1';
  modelVersion: string;
  modelContentHash: string;
  featureSetVersion?: FeatureSetVersion;
  mode?: 'static' | 'dynamic';
  language?: SignLanguageCode;
  sequenceLength?: number;
  dataLimitationLabel?: string;
  /** True when the test split was previously inspected before designing features/weights */
  testSetPreviouslyInspected?: boolean;
  dataset: EvaluationDatasetProvenance;
  splits: EvaluationSplitCounts;
  /** Conservative unseen-signer cross-validation summary on dev signers */
  crossValidation?: CrossValidationSummary;
  /** Optional untouched cross-dataset benchmark results */
  crossDatasetEvaluations?: CrossDatasetEvaluationEntry[];
  heldOutBySigner: boolean;
  splitMethod: EvaluationSplitMethod;
  randomSeed: number;
  evaluatedAt: string;
  labels: string[];
  overallTestAccuracy: number;
  overallTestTop3Accuracy?: number;
  perClassAccuracy: Record<string, number>;
  confusionMatrix: number[][];
  perClassDetectionRate: Record<string, ClassDetectionRate>;
  warnings: string[];
}

export interface TrainingProgress {
  epoch: number;
  totalEpochs: number;
  loss: number;
  accuracy: number;
  status: 'idle' | 'training' | 'done' | 'error';
  errorMessage?: string;
}

export interface DebugMetrics {
  fps: number;
  inferenceMs: number;
  handsDetected: number;
  rawLabel: string;
  rawConfidence: number;
  /** Raw per-frame classifier top-3 BEFORE temporal smoothing or gating */
  rawTopCandidates: CandidateScore[];
  /** Gated smoother averaged top-3 (or raw fallback when hold window empty) */
  topCandidates: CandidateScore[];
  /** Plain reason describing what the gated pipeline is currently doing/blocking on */
  gatedStatusReason: string;
  /** Most recent label emitted by the gated pipeline */
  gatedLastCommitted: string | null;
  stableProgress: number; // 0..1
  holdMs: number;
  requiredHoldMs: number;
  top1Agreement: number; // 0..1
  motionEnergy: number;
  handVelocity: number; // palm-widths/sec
  handedness: HandednessLabel;
  awaitingPoseExit: boolean;
  velocityBlocked: boolean;
  adjustingDuringHold: boolean;
  windowFill: number; // 0..30
  windowCapacity: number;
  windowReady: boolean;
  source: RecognitionSource;
  predictError?: string | null;
  performanceMode: PerformanceMode;
  bundledModelVersion: string | null;
}

export interface SpeechSettings {
  autoSpeak: boolean;
  voiceURI: string;
  lang: string;
  rate: number;
  volume: number;
}

export interface AppSettings {
  language: SignLanguageCode;
  recognitionMode: RecognitionMode;
  readingSpeedPreset: ReadingSpeedPresetId;
  confidenceThreshold: number;
  stabilityFrames: number;
  holdDurationMs: number;
  topOneAgreementFraction: number;
  holdVelocityThreshold: number;
  velocitySpikeToleranceMs: number;
  velocitySpikeMinFrames: number;
  velocityMedianWindowSize: number;
  confusableHoldMultiplier: number;
  confusableMarginThreshold: number;
  repeatExitVelocityThreshold: number;
  repeatExitHandLostMs: number;
  cooldownFrames: number;
  liveAspectCorrection: boolean;
  enableThumbSmoothing: boolean;
  thumbSmoothingAlpha: number;
  enableLowVisibilityThumbGating: boolean;
  thumbVisibilityThreshold: number;
  yOverAMargin: number;
  showSkeleton: boolean;
  showThumbDebugOverlay: boolean;
  enableDebugTrace: boolean;
  /** Debug raw mode (off by default): displays raw per-frame top-3 next to gated pipeline output */
  showRawMode: boolean;
  /** 1-tap toggle to disable personal calibration without deleting saved calibration samples */
  personalCalibrationEnabled: boolean;
  mirrorVideo: boolean;
  enableDynamicSigns: boolean;
  confirmExperimentalDynamicLetters: boolean;
  useCustomModels: boolean;
  enableAutocomplete: boolean;
  acceptSuggestionGesture: AcceptSuggestionGesture;
  showUnreviewedIslGuidance: boolean;
  enableExperimentalIslFingerspelling: boolean;
  showDebug: boolean;
  theme: 'light' | 'dark';
  highContrast: boolean;
  speech: SpeechSettings;
}

export const LANDMARK_COUNT = 21;
export const SINGLE_HAND_DIM = LANDMARK_COUNT * 3; // 63
export const TWO_HAND_DIM = SINGLE_HAND_DIM * 2; // 126
export const HAND_GEOM_DIM = 19;
export const TWO_HAND_GEOM_DIM = HAND_GEOM_DIM * 2; // 38
export const TWO_HAND_ENGINEERED_DIM = TWO_HAND_DIM + TWO_HAND_GEOM_DIM; // 164
export const FEATURE_SET_LANDMARKS_V1: FeatureSetVersion = 'landmarks-v1';
export const FEATURE_SET_GEOM_V1: FeatureSetVersion = 'geom-v1';
export const SIGNED_LATERAL_GEOM_INDICES: ReadonlyArray<number> = [1, 2, 9];
export const DEFAULT_WINDOW_SIZE = 30;
/** Minimum 30-frame clips per class required before exporting a dynamic sequence model */
export const MIN_DYNAMIC_SAMPLES_PER_CLASS = 10;

export const HAND_CONNECTIONS: ReadonlyArray<[number, number]> = [
  [0, 1], [1, 2], [2, 3], [3, 4], // Thumb
  [0, 5], [5, 6], [6, 7], [7, 8], // Index
  [5, 9], [9, 10], [10, 11], [11, 12], // Middle
  [9, 13], [13, 14], [14, 15], [15, 16], // Ring
  [13, 17], [0, 17], [17, 18], [18, 19], [19, 20], // Pinky & Palm
];

export const BASIC_WORDS = ['Hello', 'Thank you', 'Yes', 'No', 'Please', 'Help'] as const;

export const ASL_LETTERS = [
  'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'M',
  'N', 'O', 'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X', 'Y', 'Z',
] as const;

/** Static ASL fingerspelling letters (24 classes — J and Z are motion-based dynamic signs) */
export const ASL_STATIC_LETTERS = [
  'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'K', 'L', 'M',
  'N', 'O', 'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X', 'Y',
] as const;

export const ASL_DYNAMIC_LETTERS = ['J', 'Z'] as const;

export const ISL_PRIORITY_WORDS = [
  'Hello',
  'Thank you',
  'Good Morning',
  'Good',
  'Happy',
  'Teacher',
  'House',
  'Time',
  'Cell phone',
  'Train Ticket',
] as const;

export const SIGN_LANGUAGE_PACKS: Record<SignLanguageCode, SignLanguagePack> = {
  ASL: {
    code: 'ASL',
    name: 'American Sign Language (ASL)',
    shortName: 'ASL',
    description:
      'Experimental real-data static TF.js model (v5.0.0, isotropic 1:1, geom-v1 164 features, 24 static letters) + experimental motion rules for J, Z, and basic words.',
    handsRequired: '1-hand',
    builtInLetters: [...ASL_LETTERS],
    builtInWords: [...BASIC_WORDS],
    status: 'active',
  },
  ISL: {
    code: 'ISL',
    name: 'Indian Sign Language (ISL)',
    shortName: 'ISL',
    description:
      'Experimental word-first ISL pack: bundled 50-word INCLUDE-50 30-frame dynamic model + reference vocabulary drawn from the Ramakrishna Mission ISL dictionary portal (names only, not yet reviewed by an ISL signer) + opt-in experimental 25-letter static alphabet model & isolated Teach storage.',
    handsRequired: '2-hand',
    builtInLetters: [...ASL_LETTERS],
    builtInWords: [...ISL_PRIORITY_WORDS],
    status: 'active',
  },
};

export const DEFAULT_APP_SETTINGS: AppSettings = {
  language: 'ASL',
  recognitionMode: 'letters',
  readingSpeedPreset: 'balanced',
  confidenceThreshold: 0.68,
  stabilityFrames: 10,
  holdDurationMs: 700,
  topOneAgreementFraction: 0.75,
  holdVelocityThreshold: 0.9,
  velocitySpikeToleranceMs: 200,
  velocitySpikeMinFrames: 3,
  velocityMedianWindowSize: 5,
  confusableHoldMultiplier: 1.5,
  confusableMarginThreshold: 0.18,
  repeatExitVelocityThreshold: 1.15,
  repeatExitHandLostMs: 350,
  cooldownFrames: 36,
  liveAspectCorrection: true,
  enableThumbSmoothing: true,
  thumbSmoothingAlpha: 0.6,
  enableLowVisibilityThumbGating: false,
  thumbVisibilityThreshold: 0.5,
  yOverAMargin: 0.15,
  showSkeleton: true,
  showThumbDebugOverlay: false,
  enableDebugTrace: false,
  showRawMode: false,
  personalCalibrationEnabled: true,
  mirrorVideo: true,
  enableDynamicSigns: true,
  confirmExperimentalDynamicLetters: true,
  useCustomModels: true,
  enableAutocomplete: true,
  acceptSuggestionGesture: 'thumbs-up',
  showUnreviewedIslGuidance: false,
  enableExperimentalIslFingerspelling: false,
  showDebug: false,
  theme: 'light',
  highContrast: false,
  speech: {
    autoSpeak: true,
    voiceURI: '',
    lang: 'en-US',
    rate: 1.0,
    volume: 1.0,
  },
};
