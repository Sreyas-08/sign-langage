import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  AlertTriangle,
  BookOpen,
  Camera,
  CameraOff,
  ClipboardCheck,
  GraduationCap,
  MessageSquare,
  Settings,
} from 'lucide-react';
import { CameraStage } from './components/CameraStage';
import { CaptionTranscript } from './components/CaptionTranscript';
import { CreditsModal } from './components/CreditsModal';
import { FullscreenCaptionModal } from './components/FullscreenCaptionModal';
import { OfflineIndicator } from './components/OfflineIndicator';
import { PWAInstallButton } from './components/PWAInstallButton';
import { PrivacyModal } from './components/PrivacyModal';
import { SelfTestMode } from './components/SelfTestMode';
import { LiveSmootherSnapshot } from './components/AbComparisonPanel';
import { SettingsModal } from './components/SettingsModal';
import { SignGuide } from './components/SignGuide';
import { TeachMode } from './components/TeachMode';
import { ConversationEntry, TwoWayMode } from './components/TwoWayMode';
import { useSignCamera } from './hooks/useSignCamera';
import { Stage1VerificationStatus } from './ml/abComparison';
import {
  classifyDynamicWindow,
  classifyStaticSign,
  detectAcceptSuggestionGesture,
  generateSimulatedHandPose,
} from './ml/aslClassifier';
import {
  CandidateChipWithWordHint,
  WordSuggestion,
  getWordSuggestionsWithCandidates,
  loadWordList,
  rankCandidateChipsByVocabulary,
} from './ml/autocomplete';
import {
  formatClassifierSourceLabel,
  resolveActiveClassifierState,
} from './ml/classifierSource';
import {
  CandidateChipReason,
  applyYOverAMarginRule,
  evaluateCandidateChips,
  formatWeakLettersDisclosure,
  getConfusableGroupsConfig,
  isExperimentalDynamicLetter,
  requiresConfirmationTapForSign,
  shouldAllowAutoSpeakForSign,
} from './ml/confusableGroups';
import {
  DebugTraceEmission,
  DebugTraceRecorder,
  ReplayInputFrame,
  describeGatedPipelineStatus,
  mapSourceToDebugComponent,
  replayLandmarkSequence,
} from './ml/diagnostics';
import {
  HandFramingGuidance,
  evaluateHandFraming,
} from './ml/framingGuidance';
import {
  BrowserHandTracker,
  TrackerStatus,
  drawHandSkeletonOverlay,
} from './ml/handTracker';
import {
  SmoothedHandVelocityTracker,
  ThumbLandmarkSmoother,
  applyLowVisibilityThumbGating,
  normalizeTwoHandFrame,
} from './ml/normalization';
import { isIslOutputUnreviewed } from './ml/islVocabulary';
import { AdaptivePerformanceMonitor } from './ml/performanceMonitor';
import {
  CalibrationAttemptSample,
  CalibrationCompatibilityCheck,
  PersonalCalibrationMetadata,
  PortablePersonalCalibrationBundle,
} from './ml/personalCalibration';
import {
  SlidingWindowBuffer,
  TemporalSmoother,
  TranscriptBuilder,
} from './ml/smoother';
import {
  VerifiedModelEvaluation,
  formatModelStatusBadge,
  isModelHashVerified,
  verifyModelEvaluation,
} from './ml/modelEvaluation';
import { getKnownTrainingAspectRatio } from './ml/modelInputAspect';
import { applyReadingSpeedPreset } from './ml/readingSpeed';
import {
  CustomSignModelEngine,
  PortableModelBundle,
  createTeachSessionId,
  getOrCreateLocalSignerId,
  saveLocalSignerId,
} from './ml/tfjsTrainer';
import {
  DeviceDataCategoryId,
  createEmptyDataset,
  loadCalibrationSamplesWithMigration,
  loadTeachDatasetWithMigration,
  saveCalibrationSamplesToIdb,
  saveTeachDatasetToIdb,
} from './utils/localDataStore';
import {
  AppSettings,
  BundledModelMetadata,
  CandidateScore,
  DEFAULT_APP_SETTINGS,
  DEFAULT_WINDOW_SIZE,
  DebugMetrics,
  DynamicSample,
  HandednessLabel,
  Landmark3D,
  PerformanceMode,
  RecognitionMode,
  RecognitionPrediction,
  SIGN_LANGUAGE_PACKS,
  SignDataset,
  SignLanguageCode,
  StaticSample,
  TrainedModelSummary,
  TrainingProgress,
} from './ml/types';
import {
  VoiceOption,
  getAvailableVoices,
  isSpeechSupported,
  isSpeechUnlocked,
  speakText,
  stopSpeaking,
  unlockSpeechSynthesis,
} from './utils/speech';
import { getNavigationA11yConfig, getNavItemAriaCurrent } from './utils/uiHelpers';

type ActiveTab = 'interpret' | 'two-way' | 'teach' | 'guide' | 'self-test';

const SETTINGS_STORAGE_KEY = 'signspeak_settings_v1';

function getPreferredSystemTheme(): 'light' | 'dark' {
  try {
    if (typeof window !== 'undefined' && typeof window.matchMedia === 'function') {
      return window.matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light';
    }
  } catch {
    // Fallback to light
  }
  return 'light';
}

function hasStoredThemePreference(): boolean {
  try {
    const raw = localStorage.getItem(SETTINGS_STORAGE_KEY);
    if (!raw) return false;
    const parsed = JSON.parse(raw) as Partial<AppSettings>;
    return parsed.theme === 'light' || parsed.theme === 'dark';
  } catch {
    return false;
  }
}

function loadSettings(): AppSettings {
  try {
    const raw = localStorage.getItem(SETTINGS_STORAGE_KEY);
    if (raw) {
      const parsed = JSON.parse(raw) as Partial<AppSettings>;
      return {
        ...DEFAULT_APP_SETTINGS,
        theme:
          parsed.theme === 'light' || parsed.theme === 'dark'
            ? parsed.theme
            : getPreferredSystemTheme(),
        ...parsed,
        speech: {
          ...DEFAULT_APP_SETTINGS.speech,
          ...(parsed.speech ?? {}),
        },
      };
    }
  } catch {
    // Fallback to defaults
  }
  return {
    ...DEFAULT_APP_SETTINGS,
    theme: getPreferredSystemTheme(),
  };
}

function downloadJsonFile(filename: string, data: unknown): void {
  const blob = new Blob([JSON.stringify(data, null, 2)], { type: 'application/json' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  URL.revokeObjectURL(url);
}

const INITIAL_DEBUG: DebugMetrics = {
  fps: 0,
  inferenceMs: 0,
  handsDetected: 0,
  rawLabel: '',
  rawConfidence: 0,
  rawTopCandidates: [],
  topCandidates: [],
  gatedStatusReason: 'no-hand',
  gatedLastCommitted: null,
  stableProgress: 0,
  holdMs: 0,
  requiredHoldMs: DEFAULT_APP_SETTINGS.holdDurationMs,
  top1Agreement: 0,
  motionEnergy: 0,
  handVelocity: 0,
  handedness: 'Unknown',
  awaitingPoseExit: false,
  velocityBlocked: false,
  adjustingDuringHold: false,
  windowFill: 0,
  windowCapacity: DEFAULT_WINDOW_SIZE,
  windowReady: false,
  source: 'none',
  performanceMode: 'full',
  bundledModelVersion: null,
};

export default function App() {
  const [activeTab, setActiveTab] = useState<ActiveTab>('interpret');
  const [settings, setSettings] = useState<AppSettings>(() => loadSettings());
  const [showSettings, setShowSettings] = useState(false);
  const [showCredits, setShowCredits] = useState(false);
  const [fullscreenText, setFullscreenText] = useState<string | null>(null);

  // Camera hook
  const {
    videoRef,
    mediaStream,
    cameraState,
    hasLiveStream,
    isDetectionPaused,
    streamSessionId,
    facingMode,
    errorInfo,
    startCamera,
    stopCamera,
    cancelPendingStart,
    switchCamera,
    startSimulatedMode,
    setResolution,
  } = useSignCamera();
  const isDetectionPausedRef = useRef(isDetectionPaused);
  isDetectionPausedRef.current = isDetectionPaused;

  // Hand tracker, adaptive performance & ML refs
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const trackerRef = useRef<BrowserHandTracker | null>(null);
  const customEngineRef = useRef<CustomSignModelEngine | null>(null);
  const perfMonitorRef = useRef<AdaptivePerformanceMonitor>(
    new AdaptivePerformanceMonitor({ lowFpsThreshold: 15, sustainMs: 3000, warmupMs: 2500 }),
  );
  const smootherRef = useRef<TemporalSmoother>(
    new TemporalSmoother({
      confidenceThreshold: settings.confidenceThreshold,
      stabilityFrames: settings.stabilityFrames,
      holdDurationMs: settings.holdDurationMs,
      topOneAgreementFraction: settings.topOneAgreementFraction,
      holdVelocityThreshold: settings.holdVelocityThreshold,
      velocitySpikeToleranceMs: settings.velocitySpikeToleranceMs,
      velocitySpikeMinFrames: settings.velocitySpikeMinFrames,
      velocityMedianWindowSize: settings.velocityMedianWindowSize,
      confusableHoldMultiplier: settings.confusableHoldMultiplier,
      confusableMarginThreshold: settings.confusableMarginThreshold,
      requirePoseExitForRepeat: true,
      repeatExitVelocityThreshold: settings.repeatExitVelocityThreshold,
      repeatExitHandLostMs: settings.repeatExitHandLostMs,
      cooldownFrames: settings.cooldownFrames,
    }),
  );
  const thumbSmootherRef = useRef<ThumbLandmarkSmoother>(
    new ThumbLandmarkSmoother(settings.thumbSmoothingAlpha),
  );
  const velocityTrackerRef = useRef<SmoothedHandVelocityTracker>(
    new SmoothedHandVelocityTracker(0.45),
  );
  const gatedLastCommittedRef = useRef<string | null>(null);
  const debugTraceRecorderRef = useRef<DebugTraceRecorder>(new DebugTraceRecorder(1800));
  const windowBufferRef = useRef<SlidingWindowBuffer>(
    new SlidingWindowBuffer(DEFAULT_WINDOW_SIZE),
  );
  const bundledDynamicWindowBufferRef = useRef<SlidingWindowBuffer>(
    new SlidingWindowBuffer(DEFAULT_WINDOW_SIZE),
  );
  const abRunActiveRef = useRef<boolean>(false);
  const abCommitSeqRef = useRef<number>(0);
  const abLastCommittedLabelRef = useRef<string | null>(null);
  const islStaticAvailableRef = useRef<boolean>(false);
  const islDynamicAvailableRef = useRef<boolean>(false);
  const lastPredictErrorRef = useRef<string | null>(null);
  const transcriptRef = useRef<TranscriptBuilder>(new TranscriptBuilder());
  const latestHandsRef = useRef<Landmark3D[][]>([]);
  const latestRawHandsRef = useRef<Landmark3D[][]>([]);
  const latestHandednessRef = useRef<HandednessLabel>('Unknown');
  const latestHandConfidenceRef = useRef<number>(0);
  const latestFeaturesRef = useRef<number[] | null>(null);
  const prevFrameTsRef = useRef<number | null>(null);
  const stableStaticStreakRef = useRef<{ label: string | null; count: number }>({
    label: null,
    count: 0,
  });
  const motionEnergyRef = useRef<number>(0);
  const activeTabRef = useRef<ActiveTab>(activeTab);
  const settingsRef = useRef<AppSettings>(settings);
  const simulatedSignRef = useRef<string>('A');
  const simulatedHandRef = useRef<'Right' | 'Left'>('Right');
  const simulatedCameraFacingRef = useRef<'user' | 'environment'>('user');
  const longPressTimerRef = useRef<number | null>(null);
  const gestureAcceptStreakRef = useRef<number>(0);
  const topSuggestionRef = useRef<string | null>(null);

  activeTabRef.current = activeTab;

  // Dynamic clip recording state inside rAF
  const dynamicRecordingRef = useRef<{
    active: boolean;
    label: string;
    frames: number[][];
  }>({ active: false, label: '', frames: [] });

  // UI state
  const [trackerStatus, setTrackerStatus] = useState<TrackerStatus>('idle');
  const [bundledMetaByLang, setBundledMetaByLang] = useState<
    Record<SignLanguageCode, BundledModelMetadata | null>
  >({ ASL: null, ISL: null });
  const [bundledEvalByLang, setBundledEvalByLang] = useState<
    Record<SignLanguageCode, VerifiedModelEvaluation>
  >(() => ({
    ASL: verifyModelEvaluation({ metadata: null, loadedModelHash: null, manifest: null }),
    ISL: verifyModelEvaluation({ metadata: null, loadedModelHash: null, manifest: null }),
  }));
  const [bundledDynMetaByLang, setBundledDynMetaByLang] = useState<
    Record<SignLanguageCode, BundledModelMetadata | null>
  >({ ASL: null, ISL: null });
  const [bundledDynEvalByLang, setBundledDynEvalByLang] = useState<
    Record<SignLanguageCode, VerifiedModelEvaluation>
  >(() => ({
    ASL: verifyModelEvaluation({ metadata: null, loadedModelHash: null, manifest: null }),
    ISL: verifyModelEvaluation({ metadata: null, loadedModelHash: null, manifest: null }),
  }));
  const [bundledStaticLoadAttemptedByLang, setBundledStaticLoadAttemptedByLang] = useState<
    Record<SignLanguageCode, boolean>
  >({ ASL: false, ISL: false });
  const [bundledDynamicLoadAttempted, setBundledDynamicLoadAttempted] = useState<boolean>(false);
  const [bundledStaticLoadErrorByLang, setBundledStaticLoadErrorByLang] = useState<
    Record<SignLanguageCode, string | null>
  >({ ASL: null, ISL: null });
  const [bundledPredictError, setBundledPredictError] = useState<string | null>(null);
  const [localSignerId, setLocalSignerId] = useState<string>(() => getOrCreateLocalSignerId());
  const localSignerIdRef = useRef<string>(localSignerId);
  localSignerIdRef.current = localSignerId;
  const [teachSessionId, setTeachSessionId] = useState<string>(() => createTeachSessionId());
  const teachSessionIdRef = useRef<string>(teachSessionId);
  teachSessionIdRef.current = teachSessionId;
  const [transcript, setTranscript] = useState('');
  const [hasUnreviewedIslOutput, setHasUnreviewedIslOutput] = useState(false);
  const [hasExperimentalDynamicOutput, setHasExperimentalDynamicOutput] = useState(false);
  const [pendingExperimentalLetter, setPendingExperimentalLetter] = useState<{
    label: string;
    confidence: number;
  } | null>(null);
  const [teachInitialSubTab, setTeachInitialSubTab] = useState<'static' | 'dynamic' | 'calibrate'>(
    'static',
  );
  const [showPrivacy, setShowPrivacy] = useState(false);
  const [storageWarning, setStorageWarning] = useState<string | null>(null);
  const [calibrationSamples, setCalibrationSamples] = useState<CalibrationAttemptSample[]>([]);
  const calibrationHydratedRef = useRef(false);
  const [personalCalibrationMeta, setPersonalCalibrationMeta] =
    useState<PersonalCalibrationMetadata | null>(null);
  const [personalCalibrationCompatibility, setPersonalCalibrationCompatibility] =
    useState<CalibrationCompatibilityCheck>({ compatible: false, reason: null });
  const [currentWord, setCurrentWord] = useState('');
  const [candidateLabel, setCandidateLabel] = useState<string | null>(null);
  const [candidateConfidence, setCandidateConfidence] = useState(0);
  const [latestPrediction, setLatestPrediction] = useState<RecognitionPrediction | null>(null);
  const [lowConfidenceCandidates, setLowConfidenceCandidates] = useState<CandidateScore[]>([]);
  const [candidateChipReason, setCandidateChipReason] = useState<CandidateChipReason>('none');
  const [candidateGroupName, setCandidateGroupName] = useState<string | null>(null);
  const [isConfusableCandidate, setIsConfusableCandidate] = useState(false);
  const [noHandSeconds, setNoHandSeconds] = useState(0);
  const [framingGuidance, setFramingGuidance] = useState<HandFramingGuidance>(() =>
    evaluateHandFraming({ hands: [], noHandSeconds: 0 }),
  );
  const noHandSinceRef = useRef<number | null>(null);
  const [stabilityProgress, setStabilityProgress] = useState(0);
  const [gestureAcceptProgress, setGestureAcceptProgress] = useState(0);
  const [handsDetected, setHandsDetected] = useState(0);
  const [performanceMode, setPerformanceMode] = useState<PerformanceMode>('full');
  const [performanceNoticeDismissed, setPerformanceNoticeDismissed] = useState(false);
  const [debugMetrics, setDebugMetrics] = useState<DebugMetrics>(INITIAL_DEBUG);
  const [simulatedSign, setSimulatedSign] = useState<string>('A');
  const [simulatedHand, setSimulatedHand] = useState<'Right' | 'Left'>('Right');
  const [simulatedCameraFacing, setSimulatedCameraFacing] = useState<'user' | 'environment'>('user');
  const [debugTraceCount, setDebugTraceCount] = useState(0);
  const [replaySummary, setReplaySummary] = useState<string | null>(null);
  const [conversationHistory, setConversationHistory] = useState<ConversationEntry[]>([]);

  // Stage 3: Lazy-loaded offline word dictionary
  const [wordList, setWordList] = useState<readonly string[]>([]);

  // Speech state
  const speechSupported = isSpeechSupported();
  const [voices, setVoices] = useState<VoiceOption[]>([]);
  const [speechUnlocked, setSpeechUnlocked] = useState<boolean>(() => isSpeechUnlocked());
  const [isSpeaking, setIsSpeaking] = useState(false);

  // Teach mode state (isolated per language pack, persisted in IndexedDB)
  const [dataset, setDataset] = useState<SignDataset>(() => createEmptyDataset(settings.language));
  const datasetHydratedLangRef = useRef<SignLanguageCode | null>(null);
  const [staticSummaryByLang, setStaticSummaryByLang] = useState<
    Record<SignLanguageCode, TrainedModelSummary | null>
  >({ ASL: null, ISL: null });
  const [dynamicSummaryByLang, setDynamicSummaryByLang] = useState<
    Record<SignLanguageCode, TrainedModelSummary | null>
  >({ ASL: null, ISL: null });
  const [trainingProgress, setTrainingProgress] = useState<TrainingProgress>({
    epoch: 0,
    totalEpochs: 0,
    loss: 0,
    accuracy: 0,
    status: 'idle',
  });
  const [isRecordingDynamic, setIsRecordingDynamic] = useState(false);
  const [dynamicRecordProgress, setDynamicRecordProgress] = useState(0);

  const [liveSmootherSnapshot, setLiveSmootherSnapshot] = useState<LiveSmootherSnapshot>({
    commitSeq: 0,
    lastCommittedLabel: null,
    stabilityProgress: 0,
    holdMs: 0,
    requiredHoldMs: DEFAULT_APP_SETTINGS.holdDurationMs,
    top1Agreement: 0,
    adjustingDuringHold: false,
    top3Chips: [],
  });

  const bundledModelMeta = bundledMetaByLang[settings.language];
  const bundledModelEval = bundledEvalByLang[settings.language];
  const bundledDynamicMeta = bundledDynMetaByLang[settings.language];
  const bundledDynamicEval = bundledDynEvalByLang[settings.language];
  const staticModelSummary = staticSummaryByLang[settings.language];
  const dynamicModelSummary = dynamicSummaryByLang[settings.language];
  const islStaticModelAvailable = useMemo(
    () => Boolean(bundledMetaByLang.ISL && isModelHashVerified(bundledEvalByLang.ISL)),
    [bundledEvalByLang.ISL, bundledMetaByLang.ISL],
  );
  islStaticAvailableRef.current = islStaticModelAvailable;
  const islDynamicModelAvailable = useMemo(
    () => Boolean(bundledDynMetaByLang.ISL && isModelHashVerified(bundledDynEvalByLang.ISL)),
    [bundledDynEvalByLang.ISL, bundledDynMetaByLang.ISL],
  );
  islDynamicAvailableRef.current = islDynamicModelAvailable;
  const aslStage1Status: Stage1VerificationStatus = useMemo(
    () => ({
      aslStaticHashVerified: Boolean(
        bundledMetaByLang.ASL && isModelHashVerified(bundledEvalByLang.ASL),
      ),
      aslModelVersion: bundledMetaByLang.ASL?.version ?? null,
      aslModelHash:
        bundledEvalByLang.ASL.loadedModelHash ?? bundledMetaByLang.ASL?.contentHash ?? null,
      reason: bundledEvalByLang.ASL.verified ? null : bundledEvalByLang.ASL.reason,
    }),
    [bundledEvalByLang.ASL, bundledMetaByLang.ASL],
  );
  const activeConfusableConfig = useMemo(
    () => getConfusableGroupsConfig(settings.language),
    [settings.language],
  );

  // Custom vocabulary labels learned in Teach tab feed into candidate-chip & autocomplete ranking
  const customVocabWords = useMemo(() => {
    const labels = new Set<string>();
    for (const s of dataset.staticSamples) {
      if (s.label.trim().length >= 2) labels.add(s.label.trim());
    }
    for (const s of dataset.dynamicSamples) {
      if (s.label.trim().length >= 2) labels.add(s.label.trim());
    }
    return Array.from(labels);
  }, [dataset.dynamicSamples, dataset.staticSamples]);

  // Rank candidate chips (e.g. E, M, N) with known dictionary + custom vocabulary preference
  const rankedCandidateChips: CandidateChipWithWordHint[] = useMemo(() => {
    if (lowConfidenceCandidates.length === 0) return [];
    return rankCandidateChipsByVocabulary(
      currentWord,
      lowConfidenceCandidates,
      wordList,
      customVocabWords,
    );
  }, [currentWord, customVocabWords, lowConfidenceCandidates, wordList]);

  // Compute prefix + edit-distance word suggestions incorporating active candidate chips & custom vocab
  const wordSuggestions: WordSuggestion[] = useMemo(() => {
    if (!settings.enableAutocomplete || !currentWord || wordList.length === 0) {
      return [];
    }
    return getWordSuggestionsWithCandidates(
      currentWord,
      wordList,
      lowConfidenceCandidates,
      customVocabWords,
      4,
    );
  }, [currentWord, customVocabWords, lowConfidenceCandidates, settings.enableAutocomplete, wordList]);

  useEffect(() => {
    topSuggestionRef.current = wordSuggestions[0]?.word ?? null;
  }, [wordSuggestions]);

  // Lazy-load offline word list when autocomplete is enabled
  useEffect(() => {
    if (!settings.enableAutocomplete) return;
    let cancelled = false;
    void loadWordList(settings.speech.lang).then((list) => {
      if (!cancelled) setWordList(list);
    });
    return () => {
      cancelled = true;
    };
  }, [settings.enableAutocomplete, settings.speech.lang]);

  // Keep refs synced with latest settings
  useEffect(() => {
    settingsRef.current = settings;
    smootherRef.current.updateConfig({
      confidenceThreshold: settings.confidenceThreshold,
      stabilityFrames: settings.stabilityFrames,
      holdDurationMs: settings.holdDurationMs,
      topOneAgreementFraction: settings.topOneAgreementFraction,
      holdVelocityThreshold: settings.holdVelocityThreshold,
      velocitySpikeToleranceMs: settings.velocitySpikeToleranceMs,
      velocitySpikeMinFrames: settings.velocitySpikeMinFrames,
      velocityMedianWindowSize: settings.velocityMedianWindowSize,
      confusableHoldMultiplier: settings.confusableHoldMultiplier,
      confusableMarginThreshold: settings.confusableMarginThreshold,
      requirePoseExitForRepeat: true,
      repeatExitVelocityThreshold: settings.repeatExitVelocityThreshold,
      repeatExitHandLostMs: settings.repeatExitHandLostMs,
      cooldownFrames: settings.cooldownFrames,
      confusableConfig: getConfusableGroupsConfig(settings.language),
    });
    thumbSmootherRef.current.setAlpha(settings.thumbSmoothingAlpha);
    if (debugTraceRecorderRef.current.isEnabled() !== settings.enableDebugTrace) {
      debugTraceRecorderRef.current.setEnabled(settings.enableDebugTrace);
      if (!settings.enableDebugTrace) {
        setDebugTraceCount(0);
      }
    }
    try {
      localStorage.setItem(SETTINGS_STORAGE_KEY, JSON.stringify(settings));
    } catch {
      // Ignore
    }
  }, [settings]);

  // Follow OS prefers-color-scheme when the user has not explicitly saved a theme preference
  useEffect(() => {
    if (hasStoredThemePreference()) return;
    if (typeof window === 'undefined' || typeof window.matchMedia !== 'function') return;
    const mq = window.matchMedia('(prefers-color-scheme: dark)');
    const handleChange = (e: MediaQueryListEvent) => {
      setSettings((prev) => ({ ...prev, theme: e.matches ? 'dark' : 'light' }));
    };
    mq.addEventListener('change', handleChange);
    return () => mq.removeEventListener('change', handleChange);
  }, []);

  // Apply light/dark theme + high-contrast classes to <html> and sync browser theme-color
  useEffect(() => {
    const root = document.documentElement;
    if (settings.theme === 'dark') {
      root.classList.add('dark');
    } else {
      root.classList.remove('dark');
    }
    if (settings.highContrast) {
      root.classList.add('high-contrast');
    } else {
      root.classList.remove('high-contrast');
    }
    const activeThemeColor = settings.theme === 'dark' ? '#0B1F3A' : '#F7F4EE';
    const metaTags = document.querySelectorAll('meta[name="theme-color"]');
    metaTags.forEach((tag) => {
      if (!tag.hasAttribute('media')) {
        tag.setAttribute('content', activeThemeColor);
      }
    });
  }, [settings.theme, settings.highContrast]);

  // Keep simulated sign / hand / camera refs synced
  useEffect(() => {
    simulatedSignRef.current = simulatedSign;
    simulatedHandRef.current = simulatedHand;
    simulatedCameraFacingRef.current = simulatedCameraFacing;
    smootherRef.current.reset();
    thumbSmootherRef.current.reset();
    velocityTrackerRef.current.reset();
    windowBufferRef.current.clear();
    bundledDynamicWindowBufferRef.current.clear();
    prevFrameTsRef.current = null;
    stableStaticStreakRef.current = { label: null, count: 0 };
  }, [simulatedSign, simulatedHand, simulatedCameraFacing]);

  // Reload isolated Teach dataset from IndexedDB (with verified migration from localStorage)
  // and reset temporal smoothing when switching ASL <-> ISL
  useEffect(() => {
    cancelPendingStart();
    let cancelled = false;
    datasetHydratedLangRef.current = null;
    void loadTeachDatasetWithMigration(settings.language).then((res) => {
      if (cancelled) return;
      setDataset(res.dataset);
      datasetHydratedLangRef.current = settings.language;
      if (res.errorMessage) {
        setStorageWarning(res.errorMessage);
      }
    });
    setHasUnreviewedIslOutput(false);
    setHasExperimentalDynamicOutput(false);
    setPendingExperimentalLetter(null);
    smootherRef.current.reset();
    thumbSmootherRef.current.reset();
    velocityTrackerRef.current.reset();
    windowBufferRef.current.clear();
    bundledDynamicWindowBufferRef.current.clear();
    prevFrameTsRef.current = null;
    stableStaticStreakRef.current = { label: null, count: 0 };
    return () => {
      cancelled = true;
    };
  }, [settings.language, cancelPendingStart]);

  // Load personal calibration samples from IndexedDB (with verified migration from localStorage)
  useEffect(() => {
    let cancelled = false;
    void loadCalibrationSamplesWithMigration().then((res) => {
      if (cancelled) return;
      setCalibrationSamples(res.samples);
      calibrationHydratedRef.current = true;
      if (res.errorMessage) {
        setStorageWarning(res.errorMessage);
      }
    });
    return () => {
      cancelled = true;
    };
  }, []);

  // Cancel any in-flight camera startup if the user switches tabs while getUserMedia is pending
  useEffect(() => {
    cancelPendingStart();
  }, [activeTab, cancelPendingStart]);

  // Reset MediaPipe video-time deduplication whenever the camera stream restarts, switches, or resumes
  useEffect(() => {
    trackerRef.current?.resetTiming();
  }, [streamSessionId]);

  // Persist custom dataset to IndexedDB (debounced) and surface quota/blocked errors visibly
  useEffect(() => {
    if (datasetHydratedLangRef.current !== dataset.language) return;
    const timer = window.setTimeout(() => {
      void saveTeachDatasetToIdb(dataset).then((res) => {
        if (!res.ok && res.errorMessage) {
          setStorageWarning(res.errorMessage);
        }
      });
    }, 200);
    return () => window.clearTimeout(timer);
  }, [dataset]);

  // Persist personal calibration attempt landmarks to IndexedDB (debounced) and surface errors
  useEffect(() => {
    if (!calibrationHydratedRef.current) return;
    const timer = window.setTimeout(() => {
      void saveCalibrationSamplesToIdb(calibrationSamples).then((res) => {
        if (!res.ok && res.errorMessage) {
          setStorageWarning(res.errorMessage);
        }
      });
    }, 200);
    return () => window.clearTimeout(timer);
  }, [calibrationSamples]);

  // Initialize TensorFlow.js engine: load bundled static + dynamic models & restore isolated user IndexedDB models
  useEffect(() => {
    const engine = new CustomSignModelEngine();
    customEngineRef.current = engine;

    for (const lang of ['ASL', 'ISL'] as const) {
      if (lang === 'ASL' || settingsRef.current.enableExperimentalIslFingerspelling) {
        void engine
          .loadBundledStaticModel(undefined, lang)
          .then(({ metadata, evaluation, loadError }) => {
            setBundledMetaByLang((prev) => ({ ...prev, [lang]: metadata }));
            setBundledEvalByLang((prev) => ({ ...prev, [lang]: evaluation }));
            setBundledStaticLoadAttemptedByLang((prev) => ({ ...prev, [lang]: true }));
            setBundledStaticLoadErrorByLang((prev) => ({ ...prev, [lang]: loadError ?? null }));
            if (lang === 'ASL') {
              void engine
                .restorePersonalCalibration()
                .then(({ metadata: calMeta, compatibility }) => {
                  setPersonalCalibrationMeta(calMeta);
                  setPersonalCalibrationCompatibility(compatibility);
                });
            }
          });
      } else {
        setBundledStaticLoadAttemptedByLang((prev) => ({ ...prev, ISL: true }));
      }

      if (lang === 'ISL') {
        void engine.loadBundledDynamicModel(undefined, lang).then(({ metadata, evaluation }) => {
          setBundledDynMetaByLang((prev) => ({ ...prev, [lang]: metadata }));
          setBundledDynEvalByLang((prev) => ({ ...prev, [lang]: evaluation }));
          setBundledDynamicLoadAttempted(true);
        });
      }

      void engine.restoreFromStorage(lang).then(({ staticSummary, dynamicSummary }) => {
        setStaticSummaryByLang((prev) => ({ ...prev, [lang]: staticSummary }));
        setDynamicSummaryByLang((prev) => ({ ...prev, [lang]: dynamicSummary }));
      });
    }

    const tracker = new BrowserHandTracker();
    trackerRef.current = tracker;

    return () => {
      tracker.dispose();
    };
  }, []);

  // Load Web Speech API voices
  useEffect(() => {
    if (!speechSupported) return;
    const load = () => setVoices(getAvailableVoices());
    load();
    window.speechSynthesis.addEventListener?.('voiceschanged', load);
    return () => {
      window.speechSynthesis.removeEventListener?.('voiceschanged', load);
    };
  }, [speechSupported]);

  // Support ?autostart=1 to launch directly into Interactive Demo mode
  useEffect(() => {
    const params = new URLSearchParams(window.location.search);
    if (params.get('autostart') === '1') {
      startSimulatedMode();
    }
  }, [startSimulatedMode]);

  // Global keyboard shortcuts (Escape closes modals; 'd' toggles debug panel outside inputs)
  useEffect(() => {
    const handleKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        setShowSettings(false);
        setShowCredits(false);
        setShowPrivacy(false);
        setFullscreenText(null);
        return;
      }
      const tag = (e.target as HTMLElement | null)?.tagName;
      if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') return;
      if (e.key === 'd' || e.key === 'D') {
        setSettings((prev) => ({ ...prev, showDebug: !prev.showDebug }));
      }
    };
    window.addEventListener('keydown', handleKey);
    return () => window.removeEventListener('keydown', handleKey);
  }, []);

  const handleEnableVoice = useCallback(() => {
    const ok = unlockSpeechSynthesis();
    if (ok) {
      setSpeechUnlocked(true);
    }
    setVoices(getAvailableVoices());
  }, []);

  const handleSpeak = useCallback((textToSpeak: string) => {
    if (!textToSpeak.trim()) return;
    setSpeechUnlocked(true);
    speakText(
      textToSpeak,
      settingsRef.current.speech,
      () => setIsSpeaking(true),
      () => setIsSpeaking(false),
    );
  }, []);

  const handleStopSpeak = useCallback(() => {
    stopSpeaking();
    setIsSpeaking(false);
  }, []);

  const commitRecognizedSign = useCallback(
    (
      label: string,
      isWord: boolean,
      options?: {
        topCandidates?: CandidateScore[];
        stabilityMet?: boolean;
        explicitlyConfirmed?: boolean;
        fromQuickTts?: boolean;
      },
    ) => {
      const update = transcriptRef.current.addSign(label, isWord);
      setTranscript(update.text);
      if (
        settingsRef.current.language === 'ISL' &&
        !options?.fromQuickTts &&
        isIslOutputUnreviewed(label)
      ) {
        setHasUnreviewedIslOutput(true);
      }
      if (
        settingsRef.current.language === 'ASL' &&
        isExperimentalDynamicLetter(label, 'ASL')
      ) {
        setHasExperimentalDynamicOutput(true);
      }
      setCurrentWord(transcriptRef.current.getCurrentWord());
      setLowConfidenceCandidates([]);
      setCandidateChipReason('none');
      setCandidateGroupName(null);

      if (update.spokenSegment) {
        setConversationHistory((prev) => [
          {
            id: `signer-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
            sender: 'signer',
            text: update.spokenSegment!,
            timestamp: Date.now(),
          },
          ...prev.slice(0, 39),
        ]);
        const allowAutoSpeak = shouldAllowAutoSpeakForSign({
          label,
          language: settingsRef.current.language,
          topCandidates: options?.topCandidates,
          stabilityMet: options?.stabilityMet ?? true,
          explicitlyConfirmed: options?.explicitlyConfirmed ?? false,
          config: getConfusableGroupsConfig(settingsRef.current.language),
        });
        if (settingsRef.current.speech.autoSpeak && allowAutoSpeak) {
          handleSpeak(update.spokenSegment);
        }
      }
    },
    [handleSpeak],
  );

  const handleAcceptSuggestion = useCallback(
    (word: string) => {
      const update = transcriptRef.current.replaceCurrentWord(word);
      setTranscript(update.text);
      setCurrentWord(transcriptRef.current.getCurrentWord());
      setLowConfidenceCandidates([]);
      setCandidateChipReason('none');
      setCandidateGroupName(null);
      gestureAcceptStreakRef.current = 0;
      setGestureAcceptProgress(0);
      smootherRef.current.reset();

      if (update.spokenSegment) {
        setConversationHistory((prev) => [
          {
            id: `signer-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
            sender: 'signer',
            text: update.spokenSegment!,
            timestamp: Date.now(),
          },
          ...prev.slice(0, 39),
        ]);
        if (settingsRef.current.speech.autoSpeak) {
          handleSpeak(update.spokenSegment);
        }
      }
    },
    [handleSpeak],
  );

  const handlePickCandidate = useCallback(
    (label: string) => {
      commitRecognizedSign(label, label.length > 1, { explicitlyConfirmed: true });
      setPendingExperimentalLetter(null);
      smootherRef.current.reset();
    },
    [commitRecognizedSign],
  );

  const handleConfirmExperimentalLetter = useCallback(
    (label: string) => {
      commitRecognizedSign(label, false, { explicitlyConfirmed: true });
      setPendingExperimentalLetter(null);
      smootherRef.current.reset();
    },
    [commitRecognizedSign],
  );

  const handleDismissExperimentalLetter = useCallback(() => {
    setPendingExperimentalLetter(null);
    smootherRef.current.reset();
  }, []);

  const handleRestoreFullPerformance = useCallback(() => {
    perfMonitorRef.current.reset();
    setPerformanceMode('full');
    setPerformanceNoticeDismissed(false);
    if (cameraState === 'active') {
      void setResolution(640, 480);
    }
  }, [cameraState, setResolution]);

  // Stage 1.3: Long-press (600ms) on brand wordmark toggles hidden debug panel
  const handleBrandPointerDown = () => {
    if (longPressTimerRef.current !== null) {
      window.clearTimeout(longPressTimerRef.current);
    }
    longPressTimerRef.current = window.setTimeout(() => {
      setSettings((prev) => ({ ...prev, showDebug: !prev.showDebug }));
      longPressTimerRef.current = null;
    }, 600);
  };

  const handleBrandPointerEnd = () => {
    if (longPressTimerRef.current !== null) {
      window.clearTimeout(longPressTimerRef.current);
      longPressTimerRef.current = null;
    }
  };

  // Start self-hosted MediaPipe WASM HandLandmarker whenever real camera turns active
  useEffect(() => {
    if (cameraState !== 'active') {
      return;
    }
    const tracker = trackerRef.current;
    if (!tracker) return;

    let cancelled = false;
    setTrackerStatus('loading');
    tracker
      .initialize()
      .then(() => {
        if (!cancelled) setTrackerStatus('ready');
      })
      .catch(() => {
        if (!cancelled) setTrackerStatus('error');
      });

    return () => {
      cancelled = true;
    };
  }, [cameraState]);

  // Keep tracker video element bound to the live MediaStream across tab switches (Interpret <-> Guide/Teach)
  useEffect(() => {
    const el = videoRef.current;
    if (!el) return;
    if (cameraState === 'active' && mediaStream) {
      if (el.srcObject !== mediaStream) {
        el.srcObject = mediaStream;
      }
      void el.play().catch(() => {
        // Ignore play interruption during tab transitions
      });
    }
  }, [activeTab, cameraState, mediaStream, videoRef]);

  // Core Real-Time Tracking, Adaptive Performance, Normalization, Classification & Smoothing Loop
  useEffect(() => {
    if (cameraState !== 'active' && cameraState !== 'simulated') {
      latestHandsRef.current = [];
      latestRawHandsRef.current = [];
      latestHandednessRef.current = 'Unknown';
      latestHandConfidenceRef.current = 0;
      latestFeaturesRef.current = null;
      velocityTrackerRef.current.reset();
      prevFrameTsRef.current = null;
      stableStaticStreakRef.current = { label: null, count: 0 };
      smootherRef.current.reset();
      thumbSmootherRef.current.reset();
      windowBufferRef.current.clear();
      bundledDynamicWindowBufferRef.current.clear();
      perfMonitorRef.current.reset();
      gestureAcceptStreakRef.current = 0;
      setCandidateLabel(null);
      setCandidateConfidence(0);
      setLatestPrediction(null);
      setLowConfidenceCandidates([]);
      setCandidateChipReason('none');
      setCandidateGroupName(null);
      setIsConfusableCandidate(false);
      noHandSinceRef.current = null;
      setNoHandSeconds(0);
      setStabilityProgress(0);
      setGestureAcceptProgress(0);
      setHandsDetected(0);
      setPerformanceMode('full');
      return;
    }

    let rafId = 0;
    let simFrameCounter = 0;
    let lastSimTick = 0;
    let lastUiSync = 0;
    let latestFps = 0;

    const tick = (now: number) => {
      if (cameraState === 'active' && isDetectionPausedRef.current) {
        rafId = requestAnimationFrame(tick);
        return;
      }
      const s = settingsRef.current;
      const t0 = performance.now();
      let rawHands: Landmark3D[][] = [];
      let handedness: HandednessLabel = latestHandednessRef.current;
      let handConfidence = 0;
      let shouldStepMl = true;

      const video = videoRef.current;
      const frameAspectRatio =
        cameraState === 'active' && video && video.videoWidth > 0 && video.videoHeight > 0
          ? video.videoWidth / video.videoHeight
          : 1;

      if (cameraState === 'active') {
        const { fps, action } = perfMonitorRef.current.recordFrame(now);
        latestFps = fps;
        if (action.changed) {
          setPerformanceMode(action.mode);
          setPerformanceNoticeDismissed(false);
          if (action.mode === 'low-res-and-skip') {
            void setResolution(action.targetResolution.width, action.targetResolution.height);
          }
        }
        // In frame-skip mode, run MediaPipe/TF.js inference on every 2nd frame
        if (!perfMonitorRef.current.shouldRunInference()) {
          shouldStepMl = false;
        }
        if (shouldStepMl) {
          const tracker = trackerRef.current;
          if (video && tracker && tracker.getStatus() === 'ready') {
            const tracked = tracker.detectFrame(video, now);
            rawHands = tracked.map((h) => h.landmarks);
            handedness = tracked[0]?.handedness ?? 'Unknown';
            handConfidence =
              tracked.length > 0 ? Math.min(...tracked.map((h) => h.score)) : 0;
          }
        } else {
          rawHands = latestRawHandsRef.current;
          handConfidence = latestHandConfidenceRef.current;
        }
      } else if (cameraState === 'simulated') {
        if (now - lastSimTick >= 40) {
          simFrameCounter += 1;
          lastSimTick = now;
          latestFps = perfMonitorRef.current.recordFrame(now).fps;
        } else {
          shouldStepMl = false;
        }
        rawHands = generateSimulatedHandPose(simulatedSignRef.current, simFrameCounter, s.language, {
          hand: simulatedHandRef.current,
          cameraFacing: simulatedCameraFacingRef.current,
        });
        handedness = rawHands.length > 0 ? simulatedHandRef.current : 'Unknown';
        handConfidence = rawHands.length > 0 ? 0.96 : 0;
      }

      // Apply light thumb-only EMA smoothing and optional off-by-default low-visibility thumb gating
      let processedHands = latestHandsRef.current;
      let thumbGated = false;
      if (shouldStepMl) {
        const smoothedHands = thumbSmootherRef.current.smoothHands(rawHands, s.enableThumbSmoothing);
        processedHands = smoothedHands.map((h) => {
          const gate = applyLowVisibilityThumbGating(
            h,
            s.thumbVisibilityThreshold,
            s.enableLowVisibilityThumbGating,
          );
          if (gate.gated) thumbGated = true;
          return gate.landmarks;
        });
      }

      // Sync overlay canvas intrinsic buffer size with live video stream dimensions to eliminate
      // object-cover aspect-ratio mismatch (53-76px thumb drift on portrait phones and 16:9 webcams)
      const canvas = canvasRef.current;
      const shouldMirror = cameraState === 'active' && facingMode === 'user' && s.mirrorVideo;
      if (canvas) {
        if (cameraState === 'active' && video && video.videoWidth > 0 && video.videoHeight > 0) {
          if (canvas.width !== video.videoWidth || canvas.height !== video.videoHeight) {
            canvas.width = video.videoWidth;
            canvas.height = video.videoHeight;
          }
        } else if (cameraState === 'simulated' && (canvas.width !== 640 || canvas.height !== 480)) {
          canvas.width = 640;
          canvas.height = 480;
        }
        const ctx = canvas.getContext('2d');
        if (ctx) {
          if (s.showSkeleton) {
            drawHandSkeletonOverlay(
              ctx,
              canvas.width,
              canvas.height,
              processedHands,
              shouldMirror,
              s.highContrast,
              {
                enabled: s.showThumbDebugOverlay,
                rawHands,
                smoothedHands: processedHands,
              },
            );
          } else {
            ctx.clearRect(0, 0, canvas.width, canvas.height);
          }
        }
      }

      if (!shouldStepMl) {
        rafId = requestAnimationFrame(tick);
        return;
      }

      const dtMs = prevFrameTsRef.current !== null ? Math.max(1, now - prevFrameTsRef.current) : 33;
      const handVelocity = velocityTrackerRef.current.update(
        processedHands,
        dtMs,
        frameAspectRatio,
      );
      prevFrameTsRef.current = now;

      latestRawHandsRef.current = rawHands;
      latestHandsRef.current = processedHands;
      latestHandednessRef.current = handedness;
      latestHandConfidenceRef.current = handConfidence;

      let rawPrediction: RecognitionPrediction | null = null;
      let marginRuleApplied = false;
      let motionEnergy = 0;
      let acceptProgress = 0;

      if (processedHands.length > 0 && processedHands[0].length === 21) {
        // Stage 2.3: For ASL static, respect the user's Live aspect correction toggle (On = live frame aspect ratio; Off = 1:1).
        const staticFeatureAspectRatio =
          s.language === 'ASL' && !s.liveAspectCorrection ? 1 : frameAspectRatio;
        const features = normalizeTwoHandFrame(processedHands, staticFeatureAspectRatio);
        latestFeaturesRef.current = features;

        windowBufferRef.current.push({
          features,
          wristPos: processedHands[0][0],
          handCount: processedHands.length,
          timestamp: now,
        });
        // Stage 2.2 (Option B): For bundled ISL dynamic (isl-dynamic-v2), adapt live landmarks
        // through isotropic 1:1 into the model's known 16:9 training frame aspect ratio.
        const islDynMeta = customEngineRef.current?.getBundledDynamicMetadata('ISL');
        const islDynTargetAspect =
          getKnownTrainingAspectRatio({
            modelId: 'isl-dynamic-v2',
            version: islDynMeta?.version,
            hash:
              customEngineRef.current?.getBundledDynamicContentHash('ISL') ??
              islDynMeta?.contentHash,
          }) ?? 16 / 9;
        const bundledDynFeatures = normalizeTwoHandFrame(
          processedHands,
          frameAspectRatio,
          islDynTargetAspect,
        );
        bundledDynamicWindowBufferRef.current.push({
          features: bundledDynFeatures,
          wristPos: processedHands[0][0],
          handCount: processedHands.length,
          timestamp: now,
        });
        motionEnergy = windowBufferRef.current.computeMotionEnergy();
        motionEnergyRef.current = motionEnergy;

        // Capture 30-frame dynamic clip when Teach Mode is recording
        if (dynamicRecordingRef.current.active) {
          dynamicRecordingRef.current.frames.push([...features]);
          const count = dynamicRecordingRef.current.frames.length;
          setDynamicRecordProgress(count);
          if (count >= DEFAULT_WINDOW_SIZE) {
            const recordedLabel = dynamicRecordingRef.current.label;
            const recordedSeq = dynamicRecordingRef.current.frames.slice(0, DEFAULT_WINDOW_SIZE);
            dynamicRecordingRef.current = { active: false, label: '', frames: [] };
            setIsRecordingDynamic(false);
            setDynamicRecordProgress(0);

            const currentSession = teachSessionIdRef.current;
            const currentSigner = localSignerIdRef.current;
            const sample: DynamicSample = {
              id: `dyn-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
              label: recordedLabel,
              sequence: recordedSeq,
              language: s.language,
              createdAt: Date.now(),
              signerId: currentSigner,
              sessionId: currentSession,
            };
            setDataset((prev) => {
              const nextSessionIds = prev.sessionIds?.includes(currentSession)
                ? prev.sessionIds
                : [...(prev.sessionIds ?? []), currentSession];
              return {
                ...prev,
                language: s.language,
                origin: 'teach-tab-single-signer',
                signerId: currentSigner,
                sessionId: currentSession,
                sessionIds: nextSessionIds,
                dynamicSamples: [...prev.dynamicSamples, sample],
                exportedAt: new Date().toISOString(),
              };
            });
          }
        }

        // Stage 3: Optional hands-free gesture to accept top autocomplete suggestion
        const topSug = topSuggestionRef.current;
        if (
          s.enableAutocomplete &&
          s.acceptSuggestionGesture !== 'off' &&
          topSug &&
          transcriptRef.current.getCurrentWord().length >= 2 &&
          detectAcceptSuggestionGesture(
            processedHands,
            s.acceptSuggestionGesture,
            staticFeatureAspectRatio,
          )
        ) {
          gestureAcceptStreakRef.current += 1;
          const needed = Math.max(6, s.stabilityFrames);
          acceptProgress = Math.min(1, gestureAcceptStreakRef.current / needed);
          if (gestureAcceptStreakRef.current >= needed) {
            handleAcceptSuggestion(topSug);
          }
        } else {
          gestureAcceptStreakRef.current = 0;
        }

        // Inference Priority — skip when in Guide or Teach to dedicate frame budget to preview/capture
        if (activeTabRef.current !== 'guide' && activeTabRef.current !== 'teach') {
          const engine = customEngineRef.current;
          let framePredictError: string | null = null;

          const effectiveIslFingerspelling =
            islStaticAvailableRef.current && s.enableExperimentalIslFingerspelling;
          const hasCustomIslStatic =
            s.language === 'ISL' && s.useCustomModels && Boolean(engine?.getStaticSummary('ISL'));
          const hasCustomIslDynamic =
            s.language === 'ISL' && s.useCustomModels && Boolean(engine?.getDynamicSummary('ISL'));
          const islRecognitionDisabled =
            s.language === 'ISL' &&
            !islDynamicAvailableRef.current &&
            !hasCustomIslStatic &&
            !hasCustomIslDynamic;

          if (islRecognitionDisabled) {
            // Bundled ISL word model files are missing or failed SHA-256 verification:
            // disable ISL recognition instead of emitting geometric ISL guesses.
            rawPrediction = null;
            stableStaticStreakRef.current = { label: null, count: 0 };
            lastPredictErrorRef.current = null;
          } else {
            // 1. Evaluate static candidate first so we know when the user is holding a stable letter
            let staticPred: RecognitionPrediction | null = null;
            if (s.useCustomModels && engine?.getStaticSummary(s.language)) {
              staticPred = engine.predictStatic(features, s.language);
            }
            if (
              !staticPred &&
              s.language === 'ASL' &&
              s.personalCalibrationEnabled &&
              engine?.isPersonalCalibrationActive()
            ) {
              staticPred = engine.predictPersonalCalibration(features);
            }
            if (
              !staticPred &&
              (s.language === 'ASL' || (cameraState === 'active' && effectiveIslFingerspelling)) &&
              engine?.getBundledStaticMetadata(s.language)
            ) {
              staticPred = engine.predictBundledStatic(features, s.language);
              const staticErr = engine.getLastBundledStaticPredictError(s.language);
              if (staticErr) {
                framePredictError = staticErr;
              }
            }
            // Geometric fallback runs for ASL only; ISL never falls back to geometric guesses when missing models
            if (!staticPred && s.language === 'ASL') {
              const fallbackPred = classifyStaticSign(processedHands, s.language, {
                recognitionMode: s.recognitionMode,
                frameAspectRatio: staticFeatureAspectRatio,
              });
              if (fallbackPred) {
                staticPred = fallbackPred;
              }
            }

            // Apply Y-over-A margin rule for ASL static predictions
            if (s.language === 'ASL' && staticPred) {
              const marg = applyYOverAMarginRule(staticPred, s.yOverAMargin);
              staticPred = marg.prediction;
              marginRuleApplied = marg.applied;
            }

            if (
              staticPred &&
              !staticPred.isWord &&
              staticPred.confidence >= s.confidenceThreshold &&
              handVelocity <= s.holdVelocityThreshold
            ) {
              stableStaticStreakRef.current =
                stableStaticStreakRef.current.label === staticPred.label
                  ? { label: staticPred.label, count: stableStaticStreakRef.current.count + 1 }
                  : { label: staticPred.label, count: 1 };
            } else {
              stableStaticStreakRef.current = { label: null, count: 0 };
            }

            // 2. Trained custom dynamic model (if user trained one)
            if (
              s.useCustomModels &&
              s.enableDynamicSigns &&
              engine?.getDynamicSummary(s.language) &&
              windowBufferRef.current.hasEnoughDuration(600, 9) &&
              motionEnergy > 0.008
            ) {
              const pred = engine.predictDynamic(
                windowBufferRef.current.toTimeNormalizedFeatureMatrix(1000, DEFAULT_WINDOW_SIZE),
                s.language,
              );
              if (pred && pred.confidence >= s.confidenceThreshold) {
                rawPrediction = pred;
              }
            }

            // 3. In ISL live camera mode, prioritize bundled 30-frame ISL word model ahead of static letters
            //    (only when files loaded AND SHA-256 verified against evaluation.json)
            if (
              !rawPrediction &&
              cameraState === 'active' &&
              s.language === 'ISL' &&
              s.enableDynamicSigns &&
              islDynamicAvailableRef.current &&
              engine?.getBundledDynamicMetadata('ISL') &&
              bundledDynamicWindowBufferRef.current.hasEnoughDuration(600, 9)
            ) {
              const pred = engine.predictBundledDynamic(
                bundledDynamicWindowBufferRef.current.toTimeNormalizedFeatureMatrix(
                  1000,
                  DEFAULT_WINDOW_SIZE,
                ),
                'ISL',
              );
              const dynErr = engine.getLastBundledDynamicPredictError('ISL');
              if (dynErr) {
                framePredictError = framePredictError ?? dynErr;
              }
              if (
                pred &&
                (motionEnergy > 0.004
                  ? pred.confidence >= s.confidenceThreshold
                  : pred.confidence >= Math.max(0.8, s.confidenceThreshold))
              ) {
                rawPrediction = pred;
              }
            }

            // 4. Dynamic motion heuristics (ASL only — ISL never uses geometric heuristics when model files are missing):
            //    - In ASL 'letters' mode (default), word heuristics emit NOTHING; only J/Z motion heuristics run.
            //    - In 'words' mode, stricter word heuristics run ONLY when static classifier is not holding a stable letter.
            if (
              !rawPrediction &&
              s.language === 'ASL' &&
              s.enableDynamicSigns &&
              windowBufferRef.current.size() >= 18
            ) {
              const suppressWords = stableStaticStreakRef.current.count >= 4;
              rawPrediction = classifyDynamicWindow(
                windowBufferRef.current.getFrames(),
                processedHands,
                s.language,
                {
                  recognitionMode: s.recognitionMode,
                  suppressWords,
                  frameAspectRatio: staticFeatureAspectRatio,
                },
              );
            }

            // 5. Two-hand static Help check (ASL Words mode only)
            if (
              !rawPrediction &&
              s.language === 'ASL' &&
              s.recognitionMode === 'words' &&
              processedHands.length >= 2
            ) {
              const twoHandPred = classifyStaticSign(processedHands, s.language, {
                recognitionMode: 'words',
                frameAspectRatio,
              });
              if (twoHandPred && twoHandPred.label === 'Help') {
                rawPrediction = twoHandPred;
              }
            }

            // 6. Default to static classifier output
            if (!rawPrediction) {
              rawPrediction = staticPred;
            }

            lastPredictErrorRef.current = framePredictError;
          }
        }
      } else {
        latestFeaturesRef.current = null;
        motionEnergyRef.current = 0;
        gestureAcceptStreakRef.current = 0;
        stableStaticStreakRef.current = { label: null, count: 0 };
      }

      const shouldStepSmoother =
        activeTabRef.current === 'interpret' ||
        (activeTabRef.current === 'self-test' && abRunActiveRef.current);

      const smoothed = shouldStepSmoother
        ? smootherRef.current.push(rawPrediction, {
            timestampMs: now,
            handVelocity,
            handsDetected: processedHands.length,
          })
        : {
            committed: null,
            candidateLabel: rawPrediction?.label ?? null,
            stabilityProgress: 0,
            inCooldown: false,
            awaitingPoseExit: false,
            velocityBlocked: false,
            adjustingDuringHold: false,
            holdMs: 0,
            requiredHoldMs: s.holdDurationMs,
            requiredFrames: s.stabilityFrames,
            isConfusableGroup: false,
            top1Agreement: 0,
            averagedTopCandidates: [],
            showAveragedChips: false,
            averagedChipReason: 'none' as CandidateChipReason,
            averagedGroupName: null,
          };

      let traceEmission: DebugTraceEmission | null = null;
      let commitNeedsConfirmTap = false;
      if (smoothed.committed) {
        const comm = smoothed.committed;
        commitNeedsConfirmTap = requiresConfirmationTapForSign({
          label: comm.label,
          language: s.language,
          confirmExperimentalDynamicLetters: s.confirmExperimentalDynamicLetters,
        });
        gatedLastCommittedRef.current = commitNeedsConfirmTap ? `${comm.label} (tap)` : comm.label;
        const reasonParts = [
          `hold=${Math.round(smoothed.holdMs)}ms`,
          `vel=${handVelocity.toFixed(2)}/s`,
          `conf=${Math.round(comm.confidence * 100)}%`,
        ];
        if (marginRuleApplied) reasonParts.push('y-over-a-margin');
        if (commitNeedsConfirmTap) reasonParts.push('awaiting-confirm-tap');
        traceEmission = {
          label: comm.label,
          confidence: comm.confidence,
          component: mapSourceToDebugComponent(comm, s.language),
          reason: reasonParts.join(', '),
        };

        if (activeTabRef.current === 'interpret') {
          if (commitNeedsConfirmTap) {
            setPendingExperimentalLetter({
              label: comm.label,
              confidence: comm.confidence,
            });
          } else {
            commitRecognizedSign(comm.label, comm.isWord, {
              topCandidates: comm.topCandidates,
              stabilityMet: true,
              explicitlyConfirmed: false,
            });
          }
        } else if (activeTabRef.current === 'self-test' && abRunActiveRef.current) {
          abCommitSeqRef.current += 1;
          abLastCommittedLabelRef.current = comm.label;
          const commitTop3 =
            smoothed.averagedTopCandidates.length > 0
              ? smoothed.averagedTopCandidates.slice(0, 3)
              : comm.topCandidates?.slice(0, 3) ?? [
                  { label: comm.label, confidence: comm.confidence },
                ];
          setLiveSmootherSnapshot({
            commitSeq: abCommitSeqRef.current,
            lastCommittedLabel: comm.label,
            stabilityProgress: 1,
            holdMs: smoothed.holdMs,
            requiredHoldMs: smoothed.requiredHoldMs,
            top1Agreement: smoothed.top1Agreement,
            adjustingDuringHold: false,
            top3Chips: commitTop3,
          });
        }
      }

      // Off-by-default on-device per-frame debug trace (zero video/images)
      if (s.enableDebugTrace && debugTraceRecorderRef.current.isEnabled()) {
        const traceTop3 = rawPrediction?.topCandidates?.slice(0, 3) ?? (
          rawPrediction ? [{ label: rawPrediction.label, confidence: rawPrediction.confidence }] : []
        );
        const traceBundledVer =
          customEngineRef.current?.getBundledStaticMetadata(s.language)?.version ??
          customEngineRef.current?.getBundledDynamicMetadata(s.language)?.version ??
          null;
        const traceSource = rawPrediction?.source ?? 'none';
        debugTraceRecorderRef.current.record({
          timestamp: now,
          handVelocity,
          handedness,
          cameraFacing: cameraState === 'simulated' ? simulatedCameraFacingRef.current : facingMode,
          mirrored: shouldMirror,
          frameAspectRatio,
          liveAspectCorrection: s.liveAspectCorrection,
          rawHands,
          smoothedHands: processedHands,
          thumbGated,
          top3: traceTop3,
          classifierSource: traceSource,
          classifierSourceLabel: formatClassifierSourceLabel(traceSource, traceBundledVer),
          predictError: lastPredictErrorRef.current,
          smootherOut: smoothed,
          emitted: traceEmission,
        });
      }

      const inferenceMs = performance.now() - t0;

      // Track continuous no-hand duration during live camera mode for helpful framing guidance
      const trackerReady =
        cameraState === 'active' && trackerRef.current?.getStatus() === 'ready';
      if (trackerReady && processedHands.length === 0) {
        if (noHandSinceRef.current === null) {
          noHandSinceRef.current = now;
        }
      } else {
        noHandSinceRef.current = null;
      }

      // Sync HUD & debug metrics at ~10Hz
      if (now - lastUiSync >= 95) {
        lastUiSync = now;
        const rawConf = rawPrediction?.confidence ?? 0;
        const top3 = rawPrediction?.topCandidates?.slice(0, 3) ?? (
          rawPrediction ? [{ label: rawPrediction.label, confidence: rawPrediction.confidence }] : []
        );

        // Stage 3: Prefer hold-averaged candidate chips when hold completed without meeting
        // agreement/confidence/margin; otherwise use frame-level confusable-margin & low-confidence chips.
        const langConfusable = {
          ...getConfusableGroupsConfig(s.language),
          stabilityMultiplier: s.confusableHoldMultiplier,
          topTwoMarginThreshold: s.confusableMarginThreshold,
        };
        const baseChipDecision =
          smoothed.showAveragedChips && smoothed.averagedTopCandidates.length > 0
            ? {
                showChips: true,
                reason: smoothed.averagedChipReason,
                groupName: smoothed.averagedGroupName,
                candidates: smoothed.averagedTopCandidates,
                isConfusablePair: smoothed.averagedChipReason === 'confusable-margin',
              }
            : evaluateCandidateChips({
                prediction: rawPrediction,
                handsDetected: processedHands.length,
                confidenceThreshold: s.confidenceThreshold,
                config: langConfusable,
              });

        // Adaptive tentative-letter chip path: if full commit has not fired yet but top-1
        // stayed steady for >= 5 frames above 45%, always show top-3 tap-to-accept chips.
        const chipDecision =
          baseChipDecision.showChips
            ? baseChipDecision
            : smoothed.showTentativeChips &&
                smoothed.tentativeTopCandidates &&
                smoothed.tentativeTopCandidates.length > 0
              ? {
                  showChips: true,
                  reason: 'none' as CandidateChipReason,
                  groupName: null,
                  candidates: smoothed.tentativeTopCandidates,
                  isConfusablePair: false,
                }
              : baseChipDecision;

        const elapsedNoHandSec =
          noHandSinceRef.current !== null ? Math.max(0, (now - noHandSinceRef.current) / 1000) : 0;

        setHandsDetected(processedHands.length);
        setCandidateLabel(smoothed.candidateLabel ?? rawPrediction?.label ?? null);
        setCandidateConfidence(smoothed.averagedTopCandidates[0]?.confidence ?? rawConf);
        setLatestPrediction(rawPrediction);
        setLowConfidenceCandidates(chipDecision.showChips ? chipDecision.candidates : []);
        setCandidateChipReason(chipDecision.reason);
        setCandidateGroupName(chipDecision.groupName);
        setIsConfusableCandidate(smoothed.isConfusableGroup);
        setNoHandSeconds(elapsedNoHandSec);
        setFramingGuidance(
          evaluateHandFraming({
            hands: processedHands,
            noHandSeconds: elapsedNoHandSec,
            noHandGuidanceDelaySeconds: langConfusable.noHandGuidanceDelaySeconds,
          }),
        );
        setStabilityProgress(smoothed.stabilityProgress);
        setGestureAcceptProgress(acceptProgress);
        if (activeTabRef.current === 'self-test' && abRunActiveRef.current) {
          const liveTop3 =
            smoothed.averagedTopCandidates.length > 0
              ? smoothed.averagedTopCandidates.slice(0, 3)
              : top3;
          setLiveSmootherSnapshot({
            commitSeq: abCommitSeqRef.current,
            lastCommittedLabel: abLastCommittedLabelRef.current,
            stabilityProgress: smoothed.stabilityProgress,
            holdMs: smoothed.holdMs,
            requiredHoldMs: smoothed.requiredHoldMs,
            top1Agreement: smoothed.top1Agreement,
            adjustingDuringHold: smoothed.adjustingDuringHold,
            top3Chips: liveTop3,
          });
        }
        if (s.enableDebugTrace) {
          setDebugTraceCount(debugTraceRecorderRef.current.size());
        }

        const perfSnap = perfMonitorRef.current;
        const measuredFps =
          latestFps > 0
            ? latestFps
            : cameraState === 'simulated'
              ? 25.0
              : Math.min(60, 1000 / Math.max(16, inferenceMs + 16));

        setBundledPredictError(lastPredictErrorRef.current);
        setDebugMetrics({
          fps: measuredFps,
          inferenceMs,
          handsDetected: processedHands.length,
          rawLabel: rawPrediction?.label ?? '',
          rawConfidence: rawConf,
          rawTopCandidates: top3,
          topCandidates:
            smoothed.averagedTopCandidates.length > 0 ? smoothed.averagedTopCandidates : top3,
          gatedStatusReason: describeGatedPipelineStatus({
            handsDetected: processedHands.length,
            rawPrediction,
            smootherOut: smoothed,
            needsConfirmTap: commitNeedsConfirmTap,
          }),
          gatedLastCommitted: gatedLastCommittedRef.current,
          stableProgress: smoothed.stabilityProgress,
          holdMs: smoothed.holdMs,
          requiredHoldMs: smoothed.requiredHoldMs,
          top1Agreement: smoothed.top1Agreement,
          motionEnergy,
          handVelocity,
          handedness,
          awaitingPoseExit: smoothed.awaitingPoseExit,
          velocityBlocked: smoothed.velocityBlocked,
          adjustingDuringHold: smoothed.adjustingDuringHold,
          windowFill: windowBufferRef.current.size(),
          windowCapacity: windowBufferRef.current.getCapacity(),
          windowReady: windowBufferRef.current.size() >= 18,
          source: rawPrediction?.source ?? 'none',
          predictError: lastPredictErrorRef.current,
          performanceMode: perfSnap.getMode(),
          bundledModelVersion:
            customEngineRef.current?.getBundledStaticMetadata(s.language)?.version ?? null,
        });
      }

      rafId = requestAnimationFrame(tick);
    };

    rafId = requestAnimationFrame(tick);
    return () => {
      cancelAnimationFrame(rafId);
    };
  }, [cameraState, commitRecognizedSign, facingMode, handleAcceptSuggestion, setResolution, videoRef]);

  // Transcript controls
  const handleAddSpace = () => {
    const update = transcriptRef.current.addSpace();
    setTranscript(update.text);
    setCurrentWord(transcriptRef.current.getCurrentWord());
    if (update.spokenSegment) {
      setConversationHistory((prev) => [
        {
          id: `signer-${Date.now()}`,
          sender: 'signer',
          text: update.spokenSegment!,
          timestamp: Date.now(),
        },
        ...prev.slice(0, 39),
      ]);
      if (settings.speech.autoSpeak) {
        handleSpeak(update.spokenSegment);
      }
    }
  };

  const handleDelete = () => {
    const update = transcriptRef.current.backspace();
    setTranscript(update.text);
    setCurrentWord(transcriptRef.current.getCurrentWord());
  };

  const handleClear = () => {
    const update = transcriptRef.current.clear();
    setTranscript(update.text);
    setHasUnreviewedIslOutput(false);
    setHasExperimentalDynamicOutput(false);
    setPendingExperimentalLetter(null);
    setCurrentWord('');
    setLowConfidenceCandidates([]);
    setCandidateChipReason('none');
    setCandidateGroupName(null);
    handleStopSpeak();
  };

  const handleQuickWord = (word: string) => {
    commitRecognizedSign(word, true, {
      explicitlyConfirmed: true,
      fromQuickTts: settingsRef.current.language === 'ISL',
    });
  };

  // Two-Way Reply handler
  const handleSendReply = (text: string) => {
    setConversationHistory((prev) => [
      {
        id: `reply-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
        sender: 'reply',
        text,
        timestamp: Date.now(),
      },
      ...prev.slice(0, 39),
    ]);
  };

  const handleNewTeachSession = useCallback(() => {
    setTeachSessionId(createTeachSessionId());
  }, []);

  const handleChangeSignerId = useCallback((nextRaw: string) => {
    setLocalSignerId(nextRaw);
    const cleaned = nextRaw.trim();
    if (cleaned.length > 0) {
      saveLocalSignerId(cleaned);
    }
  }, []);

  // Teach Mode handlers — captures real live normalized landmark frames tagged with single-signer ID + session ID
  const handleCaptureStaticSample = useCallback(
    (label: string, burstCount: number): boolean => {
      const baseFeatures = latestFeaturesRef.current;
      if (!baseFeatures || latestHandsRef.current.length === 0) return false;

      const currentSession = teachSessionIdRef.current;
      const currentSigner = saveLocalSignerId(localSignerIdRef.current);
      const newSamples: StaticSample[] = [];
      for (let i = 0; i < burstCount; i++) {
        const features =
          i === 0
            ? [...baseFeatures]
            : baseFeatures.map((v) => (v === 0 ? 0 : v + (Math.random() - 0.5) * 0.02));
        newSamples.push({
          id: `st-${Date.now()}-${i}-${Math.random().toString(36).slice(2, 6)}`,
          label,
          features,
          language: settingsRef.current.language,
          createdAt: Date.now(),
          signerId: currentSigner,
          sessionId: currentSession,
        });
      }

      setDataset((prev) => {
        const nextSessionIds = prev.sessionIds?.includes(currentSession)
          ? prev.sessionIds
          : [...(prev.sessionIds ?? []), currentSession];
        return {
          ...prev,
          language: settingsRef.current.language,
          origin: 'teach-tab-single-signer',
          signerId: currentSigner,
          sessionId: currentSession,
          sessionIds: nextSessionIds,
          staticSamples: [...prev.staticSamples, ...newSamples],
          exportedAt: new Date().toISOString(),
        };
      });
      return true;
    },
    [],
  );

  const handleStartDynamicRecording = useCallback((label: string): boolean => {
    if (latestHandsRef.current.length === 0) return false;
    dynamicRecordingRef.current = {
      active: true,
      label,
      frames: [],
    };
    setIsRecordingDynamic(true);
    setDynamicRecordProgress(0);
    return true;
  }, []);

  const handleCancelDynamicRecording = useCallback(() => {
    dynamicRecordingRef.current = { active: false, label: '', frames: [] };
    setIsRecordingDynamic(false);
    setDynamicRecordProgress(0);
  }, []);

  const handleDeleteLabelSamples = (mode: 'static' | 'dynamic', label: string) => {
    setDataset((prev) => ({
      ...prev,
      staticSamples:
        mode === 'static' ? prev.staticSamples.filter((s) => s.label !== label) : prev.staticSamples,
      dynamicSamples:
        mode === 'dynamic'
          ? prev.dynamicSamples.filter((s) => s.label !== label)
          : prev.dynamicSamples,
      exportedAt: new Date().toISOString(),
    }));
  };

  const handleClearDataset = () => {
    const freshSession = createTeachSessionId();
    setTeachSessionId(freshSession);
    setDataset({
      version: 1,
      language: settings.language,
      windowSize: DEFAULT_WINDOW_SIZE,
      origin: 'teach-tab-single-signer',
      signerId: localSignerId,
      sessionIds: [],
      staticSamples: [],
      dynamicSamples: [],
      exportedAt: new Date().toISOString(),
    });
  };

  const handleTrainModel = async (mode: 'static' | 'dynamic') => {
    const engine = customEngineRef.current;
    if (!engine) return;
    setTrainingProgress({
      epoch: 0,
      totalEpochs: mode === 'static' ? 24 : 22,
      loss: 0,
      accuracy: 0,
      status: 'training',
    });

    try {
      const targetLang = settings.language;
      if (mode === 'static') {
        const summary = await engine.trainStaticModel(
          dataset.staticSamples,
          targetLang,
          (p) => setTrainingProgress(p),
        );
        setStaticSummaryByLang((prev) => ({ ...prev, [targetLang]: summary }));
      } else {
        const summary = await engine.trainDynamicModel(
          dataset.dynamicSamples,
          targetLang,
          (p) => setTrainingProgress(p),
        );
        setDynamicSummaryByLang((prev) => ({ ...prev, [targetLang]: summary }));
      }
    } catch (err) {
      setTrainingProgress((prev) => ({
        ...prev,
        status: 'error',
        errorMessage: err instanceof Error ? err.message : 'Model training failed.',
      }));
    }
  };

  const handleClearModel = async (mode: 'static' | 'dynamic') => {
    const targetLang = settings.language;
    await customEngineRef.current?.clearModel(mode, targetLang);
    if (mode === 'static') {
      setStaticSummaryByLang((prev) => ({ ...prev, [targetLang]: null }));
    } else {
      setDynamicSummaryByLang((prev) => ({ ...prev, [targetLang]: null }));
    }
  };

  const handleExportDataset = () => {
    const resolvedSigner = saveLocalSignerId(localSignerIdRef.current);
    const distinctSessions = Array.from(
      new Set([
        teachSessionId,
        ...(dataset.sessionIds ?? []),
        ...dataset.staticSamples.map((s) => s.sessionId).filter((id): id is string => Boolean(id)),
        ...dataset.dynamicSamples.map((s) => s.sessionId).filter((id): id is string => Boolean(id)),
      ]),
    );
    downloadJsonFile(`signspeak-dataset-${settings.language.toLowerCase()}-${resolvedSigner}.json`, {
      ...dataset,
      origin: 'teach-tab-single-signer',
      signerId: resolvedSigner,
      sessionId: teachSessionId,
      sessionIds: distinctSessions,
      staticSamples: dataset.staticSamples.map((s) => ({
        ...s,
        signerId: s.signerId || resolvedSigner,
        sessionId: s.sessionId || teachSessionId,
      })),
      dynamicSamples: dataset.dynamicSamples.map((s) => ({
        ...s,
        signerId: s.signerId || resolvedSigner,
        sessionId: s.sessionId || teachSessionId,
      })),
      exportedAt: new Date().toISOString(),
    });
  };

  const handleImportDataset = (imported: SignDataset) => {
    setDataset({
      version: 1,
      language: settings.language,
      windowSize: imported.windowSize ?? DEFAULT_WINDOW_SIZE,
      origin: imported.origin ?? 'teach-tab-single-signer',
      signerId: imported.signerId ?? localSignerId,
      sessionIds: imported.sessionIds ?? [],
      staticSamples: imported.staticSamples ?? [],
      dynamicSamples: imported.dynamicSamples ?? [],
      exportedAt: new Date().toISOString(),
    });
  };

  const handleExportModel = async (mode: 'static' | 'dynamic') => {
    const engine = customEngineRef.current;
    if (!engine) return;
    const bundle = await engine.exportPortableModel(
      mode,
      mode === 'dynamic' ? dataset.dynamicSamples : undefined,
      settings.language,
    );
    downloadJsonFile(`signspeak-${mode}-model-${settings.language.toLowerCase()}.json`, bundle);
  };

  const handleImportModel = async (bundle: PortableModelBundle) => {
    const engine = customEngineRef.current;
    if (!engine) return;
    const summary = await engine.importPortableModel(bundle, settings.language);
    if (summary.mode === 'static') {
      setStaticSummaryByLang((prev) => ({ ...prev, [summary.language]: summary }));
    } else {
      setDynamicSummaryByLang((prev) => ({ ...prev, [summary.language]: summary }));
    }
  };

  const handleAddCalibrationSample = useCallback((sample: CalibrationAttemptSample) => {
    setCalibrationSamples((prev) => [...prev, sample]);
  }, []);

  const handleClearCalibrationLetter = useCallback((label: string) => {
    const target = label.toUpperCase();
    setCalibrationSamples((prev) => prev.filter((s) => s.label.toUpperCase() !== target));
  }, []);

  const handleTrainCalibration = useCallback(
    async (maxAllowedDrop: number) => {
      const engine = customEngineRef.current;
      if (!engine) throw new Error('Model engine not initialized.');
      const resolvedSigner = saveLocalSignerId(localSignerIdRef.current);
      const { metadata, compatibility } = await engine.trainPersonalCalibration({
        samples: calibrationSamples,
        signerId: resolvedSigner,
        sessionId: teachSessionIdRef.current,
        maxAllowedDrop,
      });
      setPersonalCalibrationMeta(metadata);
      setPersonalCalibrationCompatibility(compatibility);
    },
    [calibrationSamples],
  );

  const handleResetCalibration = useCallback(async () => {
    await customEngineRef.current?.resetPersonalCalibration();
    setPersonalCalibrationMeta(null);
    setPersonalCalibrationCompatibility({ compatible: false, reason: null });
    setCalibrationSamples([]);
  }, []);

  const handleExportCalibration = useCallback(async () => {
    const engine = customEngineRef.current;
    if (!engine) return;
    const bundle = await engine.exportPersonalCalibration(calibrationSamples);
    const resolvedSigner = saveLocalSignerId(localSignerIdRef.current);
    downloadJsonFile(`signspeak-personal-calibration-asl-${resolvedSigner}.json`, bundle);
  }, [calibrationSamples]);

  const handleImportCalibration = useCallback(
    async (bundle: PortablePersonalCalibrationBundle) => {
      const engine = customEngineRef.current;
      if (!engine) return;
      const res = await engine.importPersonalCalibration(bundle);
      setPersonalCalibrationMeta(res.metadata);
      setPersonalCalibrationCompatibility(res.compatibility);
      setCalibrationSamples(res.samples);
    },
    [],
  );

  const handlePracticeInSimulator = (label: string) => {
    setSimulatedSign(label);
    startSimulatedMode();
    setActiveTab('interpret');
  };

  const handleOpenCalibrate = useCallback(() => {
    setTeachInitialSubTab('calibrate');
    setActiveTab('teach');
  }, []);

  const handleChangeRecognitionMode = useCallback((mode: RecognitionMode) => {
    setSettings((prev) => ({ ...prev, recognitionMode: mode }));
    smootherRef.current.reset();
    windowBufferRef.current.clear();
    bundledDynamicWindowBufferRef.current.clear();
  }, []);

  const handleApplyAbRunSettings = useCallback(
    (params: { liveAspectCorrection: boolean; readingSpeedPreset: 'balanced' | 'careful' }) => {
      setSettings((prev) =>
        applyReadingSpeedPreset(
          {
            ...prev,
            language: 'ASL',
            recognitionMode: 'letters',
            liveAspectCorrection: params.liveAspectCorrection,
          },
          params.readingSpeedPreset,
        ),
      );
      smootherRef.current.reset();
      windowBufferRef.current.clear();
      bundledDynamicWindowBufferRef.current.clear();
    },
    [],
  );

  const handleAbRunActiveChange = useCallback((active: boolean) => {
    abRunActiveRef.current = active;
    smootherRef.current.reset();
    if (!active) {
      setLiveSmootherSnapshot((prev) => ({
        ...prev,
        stabilityProgress: 0,
        holdMs: 0,
        top1Agreement: 0,
        adjustingDuringHold: false,
      }));
    }
  }, []);

  const handleExportDebugTrace = useCallback(() => {
    const payload = debugTraceRecorderRef.current.exportJson(
      settingsRef.current.language,
      settingsRef.current.recognitionMode,
      settingsRef.current.liveAspectCorrection,
    );
    downloadJsonFile(
      `signspeak-debug-trace-${settingsRef.current.language.toLowerCase()}-${Date.now()}.json`,
      payload,
    );
  }, []);

  const handleClearDebugTrace = useCallback(() => {
    debugTraceRecorderRef.current.clear();
    setDebugTraceCount(0);
    setReplaySummary(null);
  }, []);

  const handleLocalDataChanged = useCallback(
    (category: DeviceDataCategoryId | 'all') => {
      if (category === 'all' || category === 'settings') {
        setSettings(DEFAULT_APP_SETTINGS);
      }
      if (category === 'all' || category === 'teach-samples') {
        datasetHydratedLangRef.current = settingsRef.current.language;
        setDataset(createEmptyDataset(settingsRef.current.language));
      }
      if (category === 'all' || category === 'calibration') {
        calibrationHydratedRef.current = true;
        setCalibrationSamples([]);
        setPersonalCalibrationMeta(null);
        setPersonalCalibrationCompatibility({ compatible: false, reason: null });
        void customEngineRef.current?.resetPersonalCalibration();
      }
      if (category === 'all' || category === 'trained-models') {
        setStaticSummaryByLang({ ASL: null, ISL: null });
        setDynamicSummaryByLang({ ASL: null, ISL: null });
        void customEngineRef.current?.clearModel('static', 'ASL');
        void customEngineRef.current?.clearModel('dynamic', 'ASL');
        void customEngineRef.current?.clearModel('static', 'ISL');
        void customEngineRef.current?.clearModel('dynamic', 'ISL');
      }
      if (category === 'all' || category === 'signer-id') {
        const nextId = getOrCreateLocalSignerId();
        setLocalSignerId(nextId);
      }
    },
    [],
  );

  const handleReplaySequenceFile = useCallback(async (file: File) => {
    try {
      const text = await file.text();
      const parsed = JSON.parse(text) as
        | ReplayInputFrame[]
        | { frames?: ReplayInputFrame[]; frameWidth?: number; frameHeight?: number };
      const frames = Array.isArray(parsed) ? parsed : parsed.frames;
      if (!Array.isArray(frames) || frames.length === 0 || !Array.isArray(frames[0]?.hands)) {
        setReplaySummary('Invalid replay file: expected JSON array or { frames: [{ timestampMs, hands }] }.');
        return;
      }
      const s = settingsRef.current;
      const engine = customEngineRef.current;
      const hasBundled = Boolean(engine?.getBundledStaticMetadata(s.language));
      const res = replayLandmarkSequence(frames, {
        language: s.language,
        recognitionMode: s.recognitionMode,
        frameWidth: !Array.isArray(parsed) && parsed.frameWidth ? parsed.frameWidth : 640,
        frameHeight: !Array.isArray(parsed) && parsed.frameHeight ? parsed.frameHeight : 480,
        applyAspectRatioCorrection: s.liveAspectCorrection,
        confidenceThreshold: s.confidenceThreshold,
        stabilityFrames: s.stabilityFrames,
        holdDurationMs: s.holdDurationMs,
        topOneAgreementFraction: s.topOneAgreementFraction,
        holdVelocityThreshold: s.holdVelocityThreshold,
        velocitySpikeToleranceMs: s.velocitySpikeToleranceMs,
        velocitySpikeMinFrames: s.velocitySpikeMinFrames,
        velocityMedianWindowSize: s.velocityMedianWindowSize,
        confusableHoldMultiplier: s.confusableHoldMultiplier,
        confusableMarginThreshold: s.confusableMarginThreshold,
        repeatExitVelocityThreshold: s.repeatExitVelocityThreshold,
        repeatExitHandLostMs: s.repeatExitHandLostMs,
        cooldownFrames: s.cooldownFrames,
        enableThumbSmoothing: s.enableThumbSmoothing,
        thumbSmoothingAlpha: s.thumbSmoothingAlpha,
        enableLowVisibilityThumbGating: s.enableLowVisibilityThumbGating,
        thumbVisibilityThreshold: s.thumbVisibilityThreshold,
        yOverAMargin: s.yOverAMargin,
        confusableConfig: getConfusableGroupsConfig(s.language),
        staticClassifier: hasBundled
          ? (vec126) => engine?.predictBundledStatic(vec126, s.language) ?? null
          : undefined,
      });
      setReplaySummary(
        `${frames.length} frames -> ${res.events.length} commits: ${res.transcript.join(' ') || '(none)'}`,
      );
    } catch {
      setReplaySummary('Could not parse replay JSON file.');
    }
  }, []);

  const navItems: Array<{ id: ActiveTab; label: string; icon: React.FC<{ className?: string }> }> = [
    { id: 'interpret', label: 'Interpret', icon: Camera },
    { id: 'two-way', label: 'Two-Way', icon: MessageSquare },
    { id: 'teach', label: 'Teach', icon: GraduationCap },
    { id: 'guide', label: 'Guide', icon: BookOpen },
    { id: 'self-test', label: 'Self-Test', icon: ClipboardCheck },
  ];

  const desktopNavA11y = getNavigationA11yConfig('desktop');
  const mobileNavA11y = getNavigationA11yConfig('mobile');
  const activePack = SIGN_LANGUAGE_PACKS[settings.language];
  const activeStatusBadge = useMemo(
    () =>
      formatModelStatusBadge({
        evaluation: bundledModelEval,
        metadata: bundledModelMeta,
      }),
    [bundledModelEval, bundledModelMeta],
  );
  const aslWeakLettersDisclosure = useMemo(() => formatWeakLettersDisclosure('ASL'), []);
  const isCalibrationCompatibleOnDevice = Boolean(
    settings.language === 'ASL' &&
      personalCalibrationMeta?.active &&
      personalCalibrationCompatibility.compatible,
  );
  const isCalibrationActiveOnDevice =
    isCalibrationCompatibleOnDevice && settings.personalCalibrationEnabled;
  const classifierUiState = useMemo(
    () =>
      resolveActiveClassifierState({
        language: settings.language,
        bundledStaticMeta: bundledModelMeta,
        bundledStaticLoadAttempted: bundledStaticLoadAttemptedByLang[settings.language],
        bundledStaticLoadError: bundledStaticLoadErrorByLang[settings.language],
        bundledStaticHashMismatch:
          !bundledModelEval.verified && bundledModelEval.reason === 'hash-mismatch',
        bundledDynamicMeta,
        bundledDynamicHashVerified: islDynamicModelAvailable,
        useCustomModels: settings.useCustomModels,
        hasCustomStatic: Boolean(staticModelSummary),
        hasCustomDynamic: Boolean(dynamicModelSummary),
        personalCalibrationActive: isCalibrationActiveOnDevice,
        lastPredictionSource: latestPrediction?.source ?? debugMetrics.source,
        lastPredictError: bundledPredictError,
      }),
    [
      bundledDynamicMeta,
      bundledModelEval,
      bundledModelMeta,
      bundledPredictError,
      bundledStaticLoadAttemptedByLang,
      bundledStaticLoadErrorByLang,
      debugMetrics.source,
      dynamicModelSummary,
      isCalibrationActiveOnDevice,
      islDynamicModelAvailable,
      latestPrediction?.source,
      settings.language,
      settings.useCustomModels,
      staticModelSummary,
    ],
  );
  const isAslModelMissing = classifierUiState.showMissingModelBanner;

  return (
    <div className="min-h-screen flex flex-col bg-ss-bg text-ss-ink">
      {/* Top Bar Contract: 3 clean zones (Wordmark — concise single-line nav links — Settings action) */}
      <header className="sticky top-0 z-30 h-[52px] md:h-16 border-b border-ss-border bg-ss-header backdrop-blur-sm">
        <div className="max-w-7xl mx-auto h-full px-4 sm:px-6 flex items-center justify-between gap-8">
          {/* Zone 1: Single-line Brand Wordmark (long-press 600ms toggles Debug Panel) */}
          <button
            type="button"
            onClick={() => setActiveTab('interpret')}
            onPointerDown={handleBrandPointerDown}
            onPointerUp={handleBrandPointerEnd}
            onPointerLeave={handleBrandPointerEnd}
            onPointerCancel={handleBrandPointerEnd}
            title="Tap to return to Interpret · Long-press to toggle debug panel"
            className="min-h-[44px] px-2 -ml-2 inline-flex items-center text-lg font-extrabold tracking-tight text-ss-ink whitespace-nowrap shrink-0 select-none"
          >
            SignSpeak
          </button>

          {/* Zone 2: Concise single-line navigation links (desktop only; display:none below md) */}
          <nav
            aria-label={desktopNavA11y.ariaLabel}
            className={`${desktopNavA11y.visibilityClass} items-center gap-7`}
          >
            {navItems.map((item) => {
              const active = activeTab === item.id;
              return (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => setActiveTab(item.id)}
                  aria-current={getNavItemAriaCurrent(activeTab, item.id)}
                  className={`py-2 text-sm font-semibold transition-colors whitespace-nowrap shrink-0 border-b-2 ${
                    active
                      ? 'border-ss-accent text-ss-accent-text'
                      : 'border-transparent text-ss-ink-muted hover:text-ss-ink'
                  }`}
                >
                  {item.label}
                </button>
              );
            })}
          </nav>

          {/* Zone 3: Settings button */}
          <button
            type="button"
            onClick={() => setShowSettings(true)}
            aria-label="Open settings and accessibility options"
            className="min-h-[44px] px-4 rounded-xl border border-ss-control bg-ss-raised hover:bg-ss-hover text-ss-ink text-xs font-semibold inline-flex items-center gap-2 transition-colors whitespace-nowrap shrink-0"
          >
            <Settings className="w-4 h-4 text-ss-accent-text" aria-hidden="true" />
            <span>Settings</span>
          </button>
        </div>
      </header>

      {/* Persistent Active-Camera Safety Indicator when camera is running while viewing a tab without a visible camera */}
      {cameraState === 'active' &&
        hasLiveStream &&
        activeTab !== 'interpret' &&
        activeTab !== 'guide' &&
        activeTab !== 'teach' &&
        activeTab !== 'self-test' && (
        <div
          role="status"
          aria-live="polite"
          data-testid="persistent-camera-on-banner"
          className="bg-ss-error-solid text-ss-on-error px-4 py-2"
        >
          <div className="max-w-7xl mx-auto flex items-center justify-between gap-3">
            <div className="flex items-center gap-2 text-xs sm:text-sm font-semibold">
              <span className="h-2.5 w-2.5 rounded-full bg-ss-on-error shrink-0" aria-hidden="true" />
              <span>Camera On · Video stays on your device (never uploaded)</span>
            </div>
            <button
              type="button"
              onClick={stopCamera}
              className="min-h-[36px] px-3 rounded-lg bg-ss-on-error text-ss-error-solid text-xs font-bold inline-flex items-center gap-1.5 hover:opacity-90 whitespace-nowrap shrink-0"
            >
              <CameraOff className="w-3.5 h-3.5" aria-hidden="true" />
              <span>Stop Camera</span>
            </button>
          </div>
        </div>
      )}

      {/* Storage Full / Blocked Warning Banner */}
      {storageWarning && (
        <div
          role="alert"
          data-testid="storage-error-banner"
          className="bg-ss-warning-bg border-b border-ss-warning-border text-ss-warning-text px-4 py-2.5"
        >
          <div className="max-w-7xl mx-auto flex flex-wrap items-center justify-between gap-2 text-xs sm:text-sm">
            <div className="flex items-center gap-2 font-semibold">
              <AlertTriangle className="w-4 h-4 shrink-0" aria-hidden="true" />
              <span>
                {storageWarning} Your in-memory session is still active — you can export your
                samples as JSON in the Teach tab.
              </span>
            </div>
            <button
              type="button"
              onClick={() => setStorageWarning(null)}
              className="min-h-[36px] px-3 rounded-lg border border-ss-warning-border bg-ss-surface text-ss-ink text-xs font-semibold hover:bg-ss-hover shrink-0"
            >
              Dismiss
            </button>
          </div>
        </div>
      )}

      {/* Main Content Container */}
      <main className="flex-1 w-full max-w-7xl mx-auto px-4 sm:px-6 pt-2.5 sm:pt-5 pb-24 md:pb-10">
        {/* Clean unboxed workspace metadata line (Zero-Pill discipline, no orphaned middots on wrap) */}
        <div
          data-testid="workspace-model-status"
          className="mb-2 sm:mb-4 flex flex-wrap items-center justify-between gap-2 text-[11px] sm:text-xs font-medium text-ss-ink-muted"
        >
          <div className="flex flex-wrap items-center gap-x-3 gap-y-1.5">
            {/* Compact 1-click ASL / ISL language switcher (>= 44px tap targets) */}
            <div
              data-testid="workspace-lang-switcher"
              role="group"
              aria-label="Sign language pack"
              className="inline-flex p-0.5 rounded-lg border border-ss-border bg-ss-subtle"
            >
              {(['ASL', 'ISL'] as const).map((code) => {
                const islReviewOnly =
                  code === 'ISL' && bundledDynamicLoadAttempted && !islDynamicModelAvailable;
                return (
                  <button
                    key={code}
                    type="button"
                    onClick={() => setSettings((prev) => ({ ...prev, language: code }))}
                    aria-pressed={settings.language === code}
                    title={
                      islReviewOnly
                        ? 'ISL: vocabulary and review only (recognition unavailable)'
                        : undefined
                    }
                    className={`min-h-[44px] min-w-[44px] px-3 rounded-md text-xs font-bold transition-colors whitespace-nowrap ${
                      settings.language === code
                        ? 'bg-ss-accent text-ss-on-accent'
                        : 'text-ss-ink-muted hover:text-ss-ink'
                    }`}
                  >
                    {islReviewOnly ? 'ISL (review only)' : code}
                  </button>
                );
              })}
            </div>
            <span className="font-semibold text-ss-ink">
              {activePack.shortName} Pack
            </span>
            {settings.language === 'ISL' ? (
              <span
                data-testid="isl-model-status-badge"
                className={
                  classifierUiState.islWordRecognitionUnavailable
                    ? 'inline-flex items-center gap-1 text-ss-error-text font-semibold'
                    : 'text-ss-warning-text font-semibold'
                }
              >
                {classifierUiState.islWordRecognitionUnavailable ? (
                  <>
                    <AlertTriangle className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
                    <span>{classifierUiState.islUnavailableMessage}</span>
                  </>
                ) : (
                  <>
                    Experimental ·{' '}
                    {bundledDynamicMeta && islDynamicModelAvailable
                      ? `${bundledDynamicMeta.labels.length} ISL words (INCLUDE-50, 7 signers)`
                      : 'Personal ISL model'}
                    {!islStaticModelAvailable
                      ? ' · Fingerspelling unavailable'
                      : settings.enableExperimentalIslFingerspelling && bundledModelMeta
                        ? ` + ${bundledModelMeta.labels.length} letters (experimental, very low accuracy)`
                        : ' · Fingerspelling off by default'}{' '}
                    · Not independently evaluated
                  </>
                )}
              </span>
            ) : (
              <span
                data-testid="asl-model-status-badge"
                className={
                  isAslModelMissing
                    ? 'inline-flex items-center gap-1 text-ss-error-text font-semibold'
                    : bundledModelEval.verified
                      ? bundledModelEval.isExperimentalReal
                        ? 'text-ss-warning-text font-semibold'
                        : 'text-ss-success-text font-semibold'
                      : bundledModelEval.isExperimentalSynthetic
                        ? 'text-ss-warning-text font-semibold'
                        : ''
                }
              >
                {isAslModelMissing && (
                  <AlertTriangle className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
                )}
                <span>
                  {!bundledStaticLoadAttemptedByLang[settings.language] && !bundledModelMeta
                    ? 'Loading bundled model...'
                    : activeStatusBadge.badgeText}
                </span>
              </span>
            )}
            <span
              data-testid="active-classifier-source"
              className={
                classifierUiState.isFallbackProducingLetters ||
                classifierUiState.islWordRecognitionUnavailable
                  ? 'text-ss-error-text font-semibold'
                  : 'text-ss-ink font-semibold'
              }
            >
              Classifier: {classifierUiState.activeSourceLabel}
            </span>
            {classifierUiState.predictError && (
              <span
                data-testid="bundled-predict-error"
                className="inline-flex items-center gap-1 text-ss-error-text font-semibold"
              >
                <AlertTriangle className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
                <span>Model error: {classifierUiState.predictError}</span>
              </span>
            )}
            <span>
              {dynamicModelSummary && settings.useCustomModels
                ? `Personal ${settings.language} dynamic model`
                : settings.language === 'ISL' && bundledDynamicMeta && islDynamicModelAvailable
                  ? 'Words prioritized (30-frame)'
                  : settings.language === 'ISL'
                    ? 'Guide & Teach available'
                    : 'J, Z and words: experimental'}
            </span>
            {isCalibrationCompatibleOnDevice && (
              <span className="inline-flex items-center gap-1.5">
                <span
                  data-testid="personal-calibration-active-badge"
                  className={
                    isCalibrationActiveOnDevice
                      ? 'text-ss-accent-text font-semibold'
                      : 'text-ss-ink-muted font-semibold'
                  }
                >
                  {isCalibrationActiveOnDevice
                    ? 'Personal calibration active'
                    : 'Personal calibration off'}
                </span>
                <button
                  type="button"
                  data-testid="toggle-personal-calibration-quick-btn"
                  onClick={() =>
                    setSettings((prev) => ({
                      ...prev,
                      personalCalibrationEnabled: !prev.personalCalibrationEnabled,
                    }))
                  }
                  className="underline font-semibold text-ss-accent-text hover:opacity-80 whitespace-nowrap"
                >
                  {isCalibrationActiveOnDevice ? 'Turn off' : 'Turn on'}
                </button>
              </span>
            )}
            {(staticModelSummary || dynamicModelSummary) && settings.useCustomModels && (
              <span className="text-ss-accent-text font-semibold">
                Personal {settings.language} model active
              </span>
            )}
          </div>
          <div className="hidden sm:block">
            <PWAInstallButton variant="compact" />
          </div>
        </div>

        {/* Stage 0 / Classifier Honesty: Plain Missing-Model or Geometric Fallback Warning Banner */}
        {activeTab === 'interpret' && isAslModelMissing && (
          <section
            role="alert"
            data-testid="missing-model-warning-banner"
            aria-label="Recognition model missing or fallback active warning"
            className="mb-3 sm:mb-4 rounded-xl border border-ss-error-border bg-ss-error-bg px-3.5 sm:px-4 py-2.5 sm:py-3 text-xs text-ss-error-text flex flex-wrap items-center justify-between gap-2"
          >
            <div className="flex items-start gap-2.5 min-w-0">
              <AlertTriangle className="w-4 h-4 shrink-0 mt-0.5" aria-hidden="true" />
              <div className="space-y-0.5">
                <p className="font-bold">
                  {classifierUiState.isFallbackProducingLetters
                    ? 'Geometric fallback (unreliable) is currently producing letters.'
                    : 'The recognition model could not be loaded. Letters will be unreliable.'}
                </p>
                <p className="text-[11px] leading-snug opacity-90">
                  {classifierUiState.missingModelBannerDetail ??
                    'The bundled ASL TF.js model (asl-static-v5) is missing from this build, so basic geometric fallback rules are running instead.'}
                </p>
              </div>
            </div>
            <button
              type="button"
              onClick={() => setShowSettings(true)}
              className="min-h-[36px] px-3 rounded-lg border border-ss-error-border bg-ss-raised text-ss-error-text font-semibold hover:bg-ss-hover whitespace-nowrap shrink-0"
            >
              Model status
            </button>
          </section>
        )}

        {/* Gentle Override Notice when Teach model or Personal calibration overrides Bundled v5 */}
        {activeTab === 'interpret' &&
          !isAslModelMissing &&
          classifierUiState.overrideNotice && (
            <section
              role="status"
              data-testid="classifier-override-notice"
              aria-label="Custom classifier override notice"
              className="mb-3 sm:mb-4 rounded-xl border border-ss-accent-border bg-ss-accent-subtle px-3.5 sm:px-4 py-2 text-xs text-ss-ink flex flex-wrap items-center justify-between gap-2"
            >
              <span className="font-medium">{classifierUiState.overrideNotice}</span>
              <div className="flex flex-wrap items-center gap-3">
                <button
                  type="button"
                  data-testid="use-bundled-model-btn"
                  onClick={() =>
                    setSettings((prev) => ({
                      ...prev,
                      useCustomModels: false,
                      personalCalibrationEnabled: false,
                    }))
                  }
                  className="min-h-[36px] px-3 rounded-lg bg-ss-accent text-ss-on-accent font-semibold hover:bg-ss-accent-hover whitespace-nowrap transition-colors"
                >
                  Use the bundled model
                </button>
                <button
                  type="button"
                  onClick={() => setShowSettings(true)}
                  className="underline font-semibold text-ss-accent-text hover:opacity-80 whitespace-nowrap"
                >
                  Manage in Settings
                </button>
              </div>
            </section>
          )}

        {/* ISL Missing-Model Notice (recognition disabled; Guide & vocabulary views still work) */}
        {activeTab === 'interpret' &&
          settings.language === 'ISL' &&
          classifierUiState.islWordRecognitionUnavailable && (
            <section
              role="alert"
              data-testid="isl-unavailable-banner"
              aria-label="ISL word recognition unavailable"
              className="mb-4 rounded-xl border border-ss-error-border bg-ss-error-bg px-4 py-3 text-xs text-ss-error-text space-y-1"
            >
              <div className="flex items-center gap-2 font-bold">
                <AlertTriangle className="w-4 h-4 shrink-0" aria-hidden="true" />
                <span>{classifierUiState.islUnavailableMessage}</span>
              </div>
              <p className="text-[11px] leading-relaxed opacity-90">
                Live ISL recognition is disabled so the app does not show geometric guesses. You can
                still browse the ISL vocabulary list and review views in Guide, or train a personal
                ISL model in Teach.
              </p>
            </section>
          )}

        {/* ISL Experimental Notice & Limitations Banner (Interpret Workspace) */}
        {activeTab === 'interpret' && settings.language === 'ISL' && (
          <section
            data-testid="isl-experimental-banner"
            aria-label="Indian Sign Language experimental status and limitations"
            className="mb-4 rounded-xl border border-ss-warning-border bg-ss-warning-bg px-4 py-3 text-xs text-ss-warning-text space-y-1.5"
          >
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="font-bold">
                Experimental ISL Pack · Not independently evaluated
              </div>
              <div className="font-medium">
                Words:{' '}
                {islDynamicModelAvailable
                  ? 'INCLUDE-50 (7 signers, not signer-held-out)'
                  : 'Model files missing (disabled)'}{' '}
                · Static fingerspelling:{' '}
                {!islStaticModelAvailable
                  ? 'Model unavailable'
                  : settings.enableExperimentalIslFingerspelling
                    ? 'Experimental ON (very low accuracy)'
                    : 'Off by default (enable in Settings)'}
              </div>
            </div>
            <p className="font-medium">
              Trained on a small public dataset; accuracy on other people and phones is unverified.
            </p>
            <p className="leading-relaxed">
              <strong>ISL Limitations:</strong> Regional sign variation across India · Hand-only
              tracking (no facial expressions or body grammar) · Small training data · Not a
              substitute for a qualified human interpreter.
            </p>
          </section>
        )}

        {/* ASL Honest Weak-Letter Limitations Strip (Config-driven, zero accuracy numbers) */}
        {activeTab === 'interpret' && settings.language === 'ASL' && (
          <div
            data-testid="asl-known-weak-letters-note"
            className="mb-2 sm:mb-4 rounded-xl border border-ss-border bg-ss-surface px-3 sm:px-4 py-1.5 sm:py-2.5 text-[11px] sm:text-xs leading-snug text-ss-ink-muted flex flex-wrap items-center justify-between gap-x-2 gap-y-0.5"
          >
            <span>{aslWeakLettersDisclosure}</span>
            <button
              type="button"
              data-testid="open-calibrate-from-interpret"
              onClick={() => {
                setTeachInitialSubTab('calibrate');
                setActiveTab('teach');
              }}
              className="min-h-[44px] px-2.5 -my-2 -mr-2 inline-flex items-center rounded-lg font-semibold text-ss-accent-text hover:bg-ss-accent-subtle hover:underline whitespace-nowrap"
            >
              Calibrate for me
            </button>
          </div>
        )}

        {/* Interpret Workspace (Primary View) */}
        {activeTab === 'interpret' && (
          <>
            <h1 className="sr-only">
              SignSpeak — Experimental {settings.language === 'ISL' ? 'ISL Word' : 'ASL Fingerspelling'} Recognizer
            </h1>
            <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-stretch">
            <div className="lg:col-span-7 flex flex-col">
              <CameraStage
                language={settings.language}
                recognitionMode={settings.recognitionMode}
                readingSpeedPreset={settings.readingSpeedPreset}
                onChangeRecognitionMode={handleChangeRecognitionMode}
                videoRef={videoRef}
                canvasRef={canvasRef}
                cameraState={cameraState}
                trackerStatus={trackerStatus}
                facingMode={facingMode}
                mirrorVideo={settings.mirrorVideo}
                showSkeleton={settings.showSkeleton}
                errorInfo={errorInfo}
                candidateLabel={candidateLabel}
                candidateConfidence={candidateConfidence}
                activeClassifierLabel={classifierUiState.liveSourceLabel}
                isFallbackClassifier={classifierUiState.isFallbackProducingLetters}
                islUnavailableMessage={classifierUiState.islUnavailableMessage}
                rankedCandidateChips={rankedCandidateChips}
                candidateChipReason={candidateChipReason}
                candidateGroupName={candidateGroupName}
                isConfusableCandidate={isConfusableCandidate}
                noHandSeconds={noHandSeconds}
                noHandGuidanceDelaySeconds={activeConfusableConfig.noHandGuidanceDelaySeconds}
                framingGuidance={framingGuidance}
                stabilityProgress={stabilityProgress}
                handsDetected={handsDetected}
                simulatedSign={simulatedSign}
                simulatedHand={simulatedHand}
                simulatedCameraFacing={simulatedCameraFacing}
                performanceMode={performanceMode}
                performanceNoticeDismissed={performanceNoticeDismissed}
                onDismissPerformanceNotice={() => setPerformanceNoticeDismissed(true)}
                onRestoreFullPerformance={handleRestoreFullPerformance}
                onPickCandidate={handlePickCandidate}
                onOpenCalibrate={handleOpenCalibrate}
                onChangeSimulatedSign={setSimulatedSign}
                onChangeSimulatedHand={setSimulatedHand}
                onChangeSimulatedCameraFacing={setSimulatedCameraFacing}
                onStartCamera={() => void startCamera(facingMode)}
                onStopCamera={stopCamera}
                onSwitchCamera={switchCamera}
                onToggleSkeleton={() =>
                  setSettings((prev) => ({ ...prev, showSkeleton: !prev.showSkeleton }))
                }
                onStartSimulator={startSimulatedMode}
                pendingExperimentalLetter={pendingExperimentalLetter}
                onConfirmExperimentalLetter={handleConfirmExperimentalLetter}
                onDismissExperimentalLetter={handleDismissExperimentalLetter}
                showDebug={settings.showDebug}
                showRawMode={settings.showRawMode}
                onToggleRawMode={() =>
                  setSettings((prev) => ({ ...prev, showRawMode: !prev.showRawMode }))
                }
                debugMetrics={debugMetrics}
                enableDebugTrace={settings.enableDebugTrace}
                debugTraceCount={debugTraceCount}
                onToggleDebugTrace={() =>
                  setSettings((prev) => ({ ...prev, enableDebugTrace: !prev.enableDebugTrace }))
                }
                onExportDebugTrace={handleExportDebugTrace}
                onClearDebugTrace={handleClearDebugTrace}
                showThumbDebugOverlay={settings.showThumbDebugOverlay}
                onToggleThumbDebugOverlay={() =>
                  setSettings((prev) => ({
                    ...prev,
                    showThumbDebugOverlay: !prev.showThumbDebugOverlay,
                  }))
                }
                replaySummary={replaySummary}
                onReplaySequenceFile={handleReplaySequenceFile}
              />
            </div>

            <div className="lg:col-span-5 flex flex-col">
              <CaptionTranscript
                language={settings.language}
                hasUnreviewedIslOutput={hasUnreviewedIslOutput}
                hasExperimentalDynamicOutput={hasExperimentalDynamicOutput}
                transcript={transcript}
                currentWord={currentWord}
                suggestions={wordSuggestions}
                acceptGesture={settings.acceptSuggestionGesture}
                gestureAcceptProgress={gestureAcceptProgress}
                autoSpeak={settings.speech.autoSpeak}
                isSpeaking={isSpeaking}
                speechSupported={speechSupported}
                speechUnlocked={speechUnlocked}
                voicesAvailable={voices.length > 0}
                onAcceptSuggestion={handleAcceptSuggestion}
                onAddSpace={handleAddSpace}
                onDelete={handleDelete}
                onClear={handleClear}
                onSpeak={() => handleSpeak(transcript)}
                onStopSpeak={handleStopSpeak}
                onEnableVoice={handleEnableVoice}
                onToggleAutoSpeak={() => {
                  handleEnableVoice();
                  setSettings((prev) => ({
                    ...prev,
                    speech: { ...prev.speech, autoSpeak: !prev.speech.autoSpeak },
                  }));
                }}
                onOpenFullscreen={() => setFullscreenText(transcript)}
                onQuickWord={handleQuickWord}
              />
            </div>
            </div>
          </>
        )}

        {/* Two-Way Conversation View */}
        {activeTab === 'two-way' && (
          <TwoWayMode
            signerTranscript={transcript}
            history={conversationHistory}
            onSendReply={handleSendReply}
            onClearHistory={() => setConversationHistory([])}
            onSpeakText={handleSpeak}
            onOpenFullscreen={(text) => setFullscreenText(text)}
          />
        )}

        {/* Teach Mode View (In-Browser TF.js Training with Shared Live Camera Preview) */}
        {activeTab === 'teach' && (
          <TeachMode
            language={settings.language}
            highContrast={settings.highContrast}
            cameraState={cameraState}
            mediaStream={mediaStream}
            facingMode={facingMode}
            mirrorVideo={settings.mirrorVideo}
            showSkeleton={settings.showSkeleton}
            handsDetected={handsDetected}
            latestHandsRef={latestHandsRef}
            latestHandConfidenceRef={latestHandConfidenceRef}
            dataset={dataset}
            staticModelSummary={staticModelSummary}
            dynamicModelSummary={dynamicModelSummary}
            trainingProgress={trainingProgress}
            isRecordingDynamic={isRecordingDynamic}
            dynamicRecordProgress={dynamicRecordProgress}
            onStartCamera={() => void startCamera(facingMode)}
            onStopCamera={stopCamera}
            onSwitchCamera={switchCamera}
            onToggleSkeleton={() =>
              setSettings((prev) => ({ ...prev, showSkeleton: !prev.showSkeleton }))
            }
            onStartSimulator={startSimulatedMode}
            onCaptureStaticSample={handleCaptureStaticSample}
            onStartDynamicRecording={handleStartDynamicRecording}
            onCancelDynamicRecording={handleCancelDynamicRecording}
            onDeleteLabelSamples={handleDeleteLabelSamples}
            onClearDataset={handleClearDataset}
            onTrainModel={handleTrainModel}
            onClearModel={handleClearModel}
            onExportDataset={handleExportDataset}
            onImportDataset={handleImportDataset}
            onExportModel={handleExportModel}
            onImportModel={handleImportModel}
            signerId={localSignerId}
            onChangeSignerId={handleChangeSignerId}
            teachSessionId={teachSessionId}
            onNewTeachSession={handleNewTeachSession}
            initialSubTab={teachInitialSubTab}
            latestFeaturesRef={latestFeaturesRef}
            bundledModelMeta={bundledMetaByLang.ASL}
            calibrationSamples={calibrationSamples}
            calibrationMeta={personalCalibrationMeta}
            calibrationCompatibility={personalCalibrationCompatibility}
            onAddCalibrationSample={handleAddCalibrationSample}
            onClearCalibrationLetter={handleClearCalibrationLetter}
            onTrainCalibration={handleTrainCalibration}
            onResetCalibration={handleResetCalibration}
            onExportCalibration={handleExportCalibration}
            onImportCalibration={handleImportCalibration}
            onSelectSimulatedSign={setSimulatedSign}
          />
        )}

        {/* Reference Guide & Interactive Walkthrough View */}
        {activeTab === 'guide' && (
          <SignGuide
            language={settings.language}
            islDynamicWords={bundledDynMetaByLang.ISL?.labels ?? []}
            showUnreviewedIslGuidance={settings.showUnreviewedIslGuidance}
            onToggleUnreviewedIslGuidance={(show) =>
              setSettings((prev) => ({ ...prev, showUnreviewedIslGuidance: show }))
            }
            highContrast={settings.highContrast}
            cameraState={cameraState}
            mediaStream={mediaStream}
            facingMode={facingMode}
            mirrorVideo={settings.mirrorVideo}
            latestHandsRef={latestHandsRef}
            motionEnergyRef={motionEnergyRef}
            onChangeLanguage={(lang) =>
              setSettings((prev) => ({ ...prev, language: lang }))
            }
            onStartCamera={() => void startCamera(facingMode)}
            onStopCamera={stopCamera}
            onSwitchCamera={switchCamera}
            onStartSimulator={startSimulatedMode}
            onPracticeInSimulator={handlePracticeInSimulator}
          />
        )}

        {/* Local Self-Test Mode */}
        {activeTab === 'self-test' && (
          <SelfTestMode
            language={settings.language}
            islDynamicWords={bundledDynMetaByLang.ISL?.labels ?? []}
            highContrast={settings.highContrast}
            cameraState={cameraState}
            mediaStream={mediaStream}
            facingMode={facingMode}
            mirrorVideo={settings.mirrorVideo}
            showSkeleton={settings.showSkeleton}
            handsDetected={handsDetected}
            latestHandsRef={latestHandsRef}
            latestPrediction={latestPrediction}
            simulatedSign={simulatedSign}
            stage1Status={aslStage1Status}
            liveSmoother={liveSmootherSnapshot}
            onApplyAbRunSettings={handleApplyAbRunSettings}
            onAbRunActiveChange={handleAbRunActiveChange}
            onChangeSimulatedSign={setSimulatedSign}
            onChangeLanguage={(lang) =>
              setSettings((prev) => ({ ...prev, language: lang }))
            }
            onStartCamera={() => void startCamera(facingMode)}
            onStopCamera={stopCamera}
            onSwitchCamera={switchCamera}
            onStartSimulator={startSimulatedMode}
          />
        )}

        {/* Keep video element mounted silently if user switches tabs while camera is active */}
        {activeTab !== 'interpret' && cameraState === 'active' && (
          <video ref={videoRef} playsInline muted autoPlay className="sr-only" aria-hidden="true" />
        )}
        {/* Mobile Privacy & Data Sources Notice (visible on phones; desktop uses footer below) */}
        <section
          data-testid="mobile-privacy-footer"
          aria-label="Privacy and data sources"
          className="mt-6 md:hidden rounded-2xl border border-ss-border bg-ss-surface px-4 py-3 text-xs text-ss-ink-muted space-y-1"
        >
          <p className="leading-relaxed">
            Privacy: All camera processing and model training stay on your device. No video or
            images are uploaded or stored.
          </p>
          <div className="flex flex-wrap items-center gap-3">
            <button
              type="button"
              data-testid="mobile-privacy-btn"
              onClick={() => setShowPrivacy(true)}
              className="min-h-[44px] px-2 -ml-2 -mb-1.5 inline-flex items-center font-semibold text-ss-accent-text hover:underline"
            >
              Privacy &amp; On-Device Data
            </button>
            <button
              type="button"
              data-testid="mobile-credits-btn"
              onClick={() => setShowCredits(true)}
              className="min-h-[44px] px-2 -mb-1.5 inline-flex items-center font-semibold text-ss-accent-text hover:underline"
            >
              Credits &amp; Data Sources
            </button>
          </div>
        </section>
      </main>

      {/* Quiet Privacy Footer (Desktop) */}
      <footer className="hidden md:block border-t border-ss-border py-3 px-6">
        <div className="max-w-7xl mx-auto flex flex-wrap items-center justify-between gap-4 text-xs text-ss-ink-muted">
          <span>
            Privacy: All camera processing and model training stay on your device. No video or images are uploaded or stored.
          </span>
          <div className="flex items-center gap-4">
            <button
              type="button"
              data-testid="footer-privacy-btn"
              onClick={() => setShowPrivacy(true)}
              className="min-h-[44px] px-2 -my-2 inline-flex items-center font-semibold text-ss-accent-text hover:underline"
            >
              Privacy
            </button>
            <button
              type="button"
              data-testid="footer-credits-btn"
              onClick={() => setShowCredits(true)}
              className="min-h-[44px] px-2 -my-2 inline-flex items-center font-semibold text-ss-accent-text hover:underline"
            >
              Credits &amp; Data Sources
            </button>
            <span>Long-press “SignSpeak” or press D to toggle FPS debug metrics</span>
          </div>
        </div>
      </footer>

      {/* Mobile Fixed Bottom Tab Bar (mobile only; display:none from md upward) */}
      <nav
        aria-label={mobileNavA11y.ariaLabel}
        className={`${mobileNavA11y.visibilityClass} fixed bottom-0 inset-x-0 z-30 border-t border-ss-border bg-ss-header backdrop-blur-sm pb-safe`}
      >
        <div className="grid grid-cols-5 h-14 items-center">
          {navItems.map((item) => {
            const Icon = item.icon;
            const active = activeTab === item.id;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => setActiveTab(item.id)}
                aria-current={getNavItemAriaCurrent(activeTab, item.id)}
                className={`flex flex-col items-center justify-center min-h-[48px] transition-colors ${
                  active
                    ? 'text-ss-accent-text font-bold'
                    : 'text-ss-ink-muted font-medium hover:text-ss-ink'
                }`}
              >
                <Icon className="w-5 h-5" aria-hidden="true" />
                <span className="text-[11px] leading-tight mt-0.5">{item.label}</span>
              </button>
            );
          })}
        </div>
      </nav>

      {/* Fullscreen High-Contrast Caption Modal */}
      {fullscreenText !== null && (
        <FullscreenCaptionModal
          text={fullscreenText}
          onSpeak={() => handleSpeak(fullscreenText)}
          onClose={() => setFullscreenText(null)}
        />
      )}

      {/* Settings & Accessibility Modal */}
      {showSettings && (
        <SettingsModal
          settings={settings}
          voices={voices}
          speechSupported={speechSupported}
          speechUnlocked={speechUnlocked}
          bundledModelMeta={bundledModelMeta}
          bundledModelEval={bundledModelEval}
          aslBundledModelMeta={bundledMetaByLang.ASL}
          aslBundledModelEval={bundledEvalByLang.ASL}
          bundledDynamicMeta={bundledDynamicMeta}
          bundledDynamicEval={bundledDynamicEval}
          staticModelSummary={staticModelSummary}
          dynamicModelSummary={dynamicModelSummary}
          personalCalibrationMeta={personalCalibrationMeta}
          personalCalibrationCompatibility={personalCalibrationCompatibility}
          islStaticModelAvailable={islStaticModelAvailable}
          islDynamicModelAvailable={islDynamicModelAvailable}
          onUpdate={setSettings}
          onTestVoice={() => handleSpeak('Hello, SignSpeak audio is ready.')}
          onEnableVoice={handleEnableVoice}
          onOpenCredits={() => setShowCredits(true)}
          onOpenPrivacy={() => setShowPrivacy(true)}
          onLocalDataChanged={handleLocalDataChanged}
          onClose={() => setShowSettings(false)}
        />
      )}

      {/* Credits & Data Sources Modal */}
      {showCredits && <CreditsModal onClose={() => setShowCredits(false)} />}

      {/* Plain-Language Privacy Modal */}
      {showPrivacy && (
        <PrivacyModal
          onClose={() => setShowPrivacy(false)}
          onOpenManageData={() => setShowSettings(true)}
        />
      )}

      <OfflineIndicator />
    </div>
  );
}
