import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  AlertTriangle,
  Brain,
  Camera,
  CameraOff,
  CheckCircle2,
  Download,
  Eye,
  EyeOff,
  Film,
  Hand,
  Plus,
  Sliders,
  Sparkles,
  SwitchCamera,
  Trash2,
  Upload,
  X,
} from 'lucide-react';
import { CameraState } from '../hooks/useSignCamera';
import { drawHandSkeletonOverlay } from '../ml/handTracker';
import {
  TEACH_BURST_TARGET,
  TEACH_COUNTDOWN_SECONDS,
  TeachQualityAssessment,
  assessHandCaptureQuality,
  evaluateTeachCaptureGate,
} from '../ml/teachQuality';
import { ISL_SINGLE_HAND_LABELS } from '../ml/islClassifier';
import { checkDynamicModelExportEligibility } from '../ml/modelEvaluation';
import {
  CalibrationAttemptSample,
  CalibrationCompatibilityCheck,
  PersonalCalibrationMetadata,
  PortablePersonalCalibrationBundle,
} from '../ml/personalCalibration';
import { PortableModelBundle } from '../ml/tfjsTrainer';
import {
  BundledModelMetadata,
  DEFAULT_WINDOW_SIZE,
  Landmark3D,
  MIN_DYNAMIC_SAMPLES_PER_CLASS,
  SignDataset,
  SignLanguageCode,
  TrainedModelSummary,
  TrainingProgress,
} from '../ml/types';
import { PersonalCalibrationPanel } from './PersonalCalibrationPanel';

interface TeachModeProps {
  language: SignLanguageCode;
  highContrast: boolean;
  cameraState: CameraState;
  mediaStream: MediaStream | null;
  facingMode: 'user' | 'environment';
  mirrorVideo: boolean;
  showSkeleton: boolean;
  handsDetected: number;
  latestHandsRef: React.RefObject<Landmark3D[][]>;
  latestHandConfidenceRef: React.RefObject<number>;
  dataset: SignDataset;
  staticModelSummary: TrainedModelSummary | null;
  dynamicModelSummary: TrainedModelSummary | null;
  trainingProgress: TrainingProgress;
  isRecordingDynamic: boolean;
  dynamicRecordProgress: number; // 0..30
  onStartCamera: () => void;
  onStopCamera: () => void;
  onSwitchCamera: () => void;
  onToggleSkeleton: () => void;
  onStartSimulator: () => void;
  onCaptureStaticSample: (label: string, burstCount: number) => boolean;
  onStartDynamicRecording: (label: string) => boolean;
  onCancelDynamicRecording: () => void;
  onDeleteLabelSamples: (mode: 'static' | 'dynamic', label: string) => void;
  onClearDataset: () => void;
  onTrainModel: (mode: 'static' | 'dynamic') => void;
  onClearModel: (mode: 'static' | 'dynamic') => void;
  onExportDataset: () => void;
  onImportDataset: (dataset: SignDataset) => void;
  onExportModel: (mode: 'static' | 'dynamic') => Promise<void>;
  onImportModel: (bundle: PortableModelBundle) => Promise<void>;
  signerId: string;
  onChangeSignerId: (nextSignerId: string) => void;
  teachSessionId: string;
  onNewTeachSession: () => void;
  initialSubTab?: 'static' | 'dynamic' | 'calibrate';
  latestFeaturesRef?: React.RefObject<number[] | null>;
  bundledModelMeta?: BundledModelMetadata | null;
  calibrationSamples?: CalibrationAttemptSample[];
  calibrationMeta?: PersonalCalibrationMetadata | null;
  calibrationCompatibility?: CalibrationCompatibilityCheck;
  onAddCalibrationSample?: (sample: CalibrationAttemptSample) => void;
  onClearCalibrationLetter?: (label: string) => void;
  onTrainCalibration?: (maxAllowedDrop: number) => Promise<void>;
  onResetCalibration?: () => Promise<void>;
  onExportCalibration?: () => Promise<void>;
  onImportCalibration?: (bundle: PortablePersonalCalibrationBundle) => Promise<void>;
  onSelectSimulatedSign?: (label: string) => void;
}

interface PendingCapture {
  mode: 'static' | 'dynamic';
  label: string;
  targetCount: number;
}

interface BurstState {
  active: boolean;
  label: string;
  captured: number;
  total: number;
}

const SUGGESTED_LABELS: Record<SignLanguageCode, string[]> = {
  ASL: ['Coffee', 'Water', 'Friend', 'Sorry', 'Good', 'Home'],
  ISL: ['Hello', 'Help', 'A', 'B', 'E', 'I', 'O', 'U'],
};

export const TeachMode: React.FC<TeachModeProps> = ({
  language,
  highContrast,
  cameraState,
  mediaStream,
  facingMode,
  mirrorVideo,
  showSkeleton,
  handsDetected,
  latestHandsRef,
  latestHandConfidenceRef,
  dataset,
  staticModelSummary,
  dynamicModelSummary,
  trainingProgress,
  isRecordingDynamic,
  dynamicRecordProgress,
  onStartCamera,
  onStopCamera,
  onSwitchCamera,
  onToggleSkeleton,
  onStartSimulator,
  onCaptureStaticSample,
  onStartDynamicRecording,
  onCancelDynamicRecording,
  onDeleteLabelSamples,
  onClearDataset,
  onTrainModel,
  onClearModel,
  onExportDataset,
  onImportDataset,
  onExportModel,
  onImportModel,
  signerId,
  onChangeSignerId,
  teachSessionId,
  onNewTeachSession,
  initialSubTab,
  latestFeaturesRef,
  bundledModelMeta = null,
  calibrationSamples = [],
  calibrationMeta = null,
  calibrationCompatibility = { compatible: false, reason: null },
  onAddCalibrationSample,
  onClearCalibrationLetter,
  onTrainCalibration,
  onResetCalibration,
  onExportCalibration,
  onImportCalibration,
  onSelectSimulatedSign,
}) => {
  const [activeTeachMode, setActiveTeachMode] = useState<'static' | 'dynamic' | 'calibrate'>(() =>
    initialSubTab === 'calibrate' && language === 'ASL' ? 'calibrate' : 'static',
  );
  const recordMode: 'static' | 'dynamic' = activeTeachMode === 'dynamic' ? 'dynamic' : 'static';
  const [labelInput, setLabelInput] = useState('');
  const [statusMessage, setStatusMessage] = useState<string | null>(null);
  const [errorBanner, setErrorBanner] = useState<string | null>(null);

  // Countdown & sequential Burst Capture state
  const [countdown, setCountdown] = useState<number | null>(null);
  const [pendingCapture, setPendingCapture] = useState<PendingCapture | null>(null);
  const [burstState, setBurstState] = useState<BurstState>({
    active: false,
    label: '',
    captured: 0,
    total: 0,
  });

  // Live hand framing & confidence quality hint
  const [quality, setQuality] = useState<TeachQualityAssessment>(() =>
    assessHandCaptureQuality([], 0),
  );

  const previewVideoRef = useRef<HTMLVideoElement | null>(null);
  const previewCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const datasetFileRef = useRef<HTMLInputElement | null>(null);
  const modelFileRef = useRef<HTMLInputElement | null>(null);

  const countdownTimerRef = useRef<number | null>(null);
  const burstTimerRef = useRef<number | null>(null);
  const burstRunRef = useRef<{ cancelled: boolean }>({ cancelled: false });

  const isFeedReady = cameraState === 'active' || cameraState === 'simulated';
  const shouldMirror = cameraState === 'active' && facingMode === 'user' && mirrorVideo;
  const isBusy = countdown !== null || burstState.active || isRecordingDynamic;
  const requireTwoHandsForLabel =
    language === 'ISL' && !ISL_SINGLE_HAND_LABELS.has(labelInput.trim());
  const requireTwoHandsRef = useRef<boolean>(requireTwoHandsForLabel);
  requireTwoHandsRef.current = requireTwoHandsForLabel;

  const cancelAllCaptures = useCallback(
    (reason?: string) => {
      if (countdownTimerRef.current !== null) {
        window.clearTimeout(countdownTimerRef.current);
        countdownTimerRef.current = null;
      }
      if (burstTimerRef.current !== null) {
        window.clearTimeout(burstTimerRef.current);
        burstTimerRef.current = null;
      }
      burstRunRef.current.cancelled = true;
      setCountdown(null);
      setPendingCapture(null);
      setBurstState({ active: false, label: '', captured: 0, total: 0 });
      if (isRecordingDynamic) {
        onCancelDynamicRecording();
      }
      if (reason) {
        setStatusMessage(reason);
      }
    },
    [isRecordingDynamic, onCancelDynamicRecording],
  );

  // Clean up timers on unmount
  useEffect(() => {
    return () => {
      if (countdownTimerRef.current !== null) {
        window.clearTimeout(countdownTimerRef.current);
      }
      if (burstTimerRef.current !== null) {
        window.clearTimeout(burstTimerRef.current);
      }
      burstRunRef.current.cancelled = true;
    };
  }, []);

  // Sync sub-tab when switched programmatically or when language changes away from ASL
  useEffect(() => {
    if (language !== 'ASL' && activeTeachMode === 'calibrate') {
      setActiveTeachMode('static');
    }
  }, [activeTeachMode, language]);

  useEffect(() => {
    if (initialSubTab === 'calibrate' && language === 'ASL') {
      setActiveTeachMode('calibrate');
    }
  }, [initialSubTab, language]);

  // Cancel active capture cleanly if user stops camera
  useEffect(() => {
    if (!isFeedReady && (countdown !== null || burstState.active)) {
      cancelAllCaptures();
    }
  }, [burstState.active, cancelAllCaptures, countdown, isFeedReady]);

  // Attach shared MediaStream from App/useSignCamera (single stream across tabs, no second getUserMedia)
  useEffect(() => {
    const videoEl = previewVideoRef.current;
    if (!videoEl) return;
    if (cameraState === 'active' && mediaStream) {
      if (videoEl.srcObject !== mediaStream) {
        videoEl.srcObject = mediaStream;
      }
      void videoEl.play().catch(() => {
        // Ignore autoplay interruption during tab transitions
      });
    } else {
      videoEl.srcObject = null;
    }
  }, [cameraState, mediaStream]);

  // Render live landmark skeleton overlay & update hand quality hints at ~30fps / 8Hz UI sync
  useEffect(() => {
    let rafId = 0;
    let lastDraw = 0;
    let lastQualitySync = 0;

    const renderLoop = (now: number) => {
      if (now - lastDraw < 32) {
        rafId = requestAnimationFrame(renderLoop);
        return;
      }
      lastDraw = now;

      const hands = isFeedReady ? (latestHandsRef.current ?? []) : [];
      const conf = isFeedReady ? (latestHandConfidenceRef.current ?? 0) : 0;

      const canvas = previewCanvasRef.current;
      if (canvas) {
        const ctx = canvas.getContext('2d');
        if (ctx) {
          if (isFeedReady && showSkeleton) {
            drawHandSkeletonOverlay(
              ctx,
              canvas.width,
              canvas.height,
              hands,
              shouldMirror,
              highContrast,
            );
          } else {
            ctx.clearRect(0, 0, canvas.width, canvas.height);
          }
        }
      }

      if (now - lastQualitySync >= 140) {
        lastQualitySync = now;
        setQuality(
          assessHandCaptureQuality(hands, conf, {
            requireTwoHands: requireTwoHandsRef.current,
          }),
        );
      }

      rafId = requestAnimationFrame(renderLoop);
    };

    rafId = requestAnimationFrame(renderLoop);
    return () => cancelAnimationFrame(rafId);
  }, [
    highContrast,
    isFeedReady,
    latestHandConfidenceRef,
    latestHandsRef,
    shouldMirror,
    showSkeleton,
  ]);

  const labelCounts = useMemo(() => {
    const map = new Map<string, number>();
    const list = recordMode === 'static' ? dataset.staticSamples : dataset.dynamicSamples;
    for (const s of list) {
      map.set(s.label, (map.get(s.label) ?? 0) + 1);
    }
    return Array.from(map.entries()).sort((a, b) => a[0].localeCompare(b[0]));
  }, [dataset.dynamicSamples, dataset.staticSamples, recordMode]);

  const activeSummary = recordMode === 'static' ? staticModelSummary : dynamicModelSummary;
  const canTrain = labelCounts.length >= 2 && trainingProgress.status !== 'training';

  const dynamicExportGate = useMemo(
    () => checkDynamicModelExportEligibility(dataset.dynamicSamples, MIN_DYNAMIC_SAMPLES_PER_CLASS),
    [dataset.dynamicSamples],
  );

  const recordedSessionCount = useMemo(() => {
    const ids = new Set<string>(dataset.sessionIds ?? []);
    for (const s of dataset.staticSamples) {
      if (s.sessionId) ids.add(s.sessionId);
    }
    for (const s of dataset.dynamicSamples) {
      if (s.sessionId) ids.add(s.sessionId);
    }
    return ids.size;
  }, [dataset.dynamicSamples, dataset.sessionIds, dataset.staticSamples]);

  const handleExportModelClick = async () => {
    setErrorBanner(null);
    try {
      await onExportModel(recordMode);
      setStatusMessage(`Exported personal ${recordMode} model bundle.`);
    } catch (err) {
      setErrorBanner(err instanceof Error ? err.message : 'Unable to export model.');
    }
  };

  // Execute capture once countdown reaches 0
  const executeCaptureNow = useCallback(
    (plan: PendingCapture) => {
      const liveHandCount = latestHandsRef.current?.length ?? 0;
      if (liveHandCount === 0) {
        setErrorBanner(
          'Capture blocked: no hand detected when countdown finished. Hold your hand in view and try again.',
        );
        setStatusMessage(null);
        return;
      }

      if (plan.mode === 'dynamic') {
        const started = onStartDynamicRecording(plan.label);
        if (!started) {
          setErrorBanner('No hand detected in frame. Hold your hand clearly in view and try again.');
          return;
        }
        setStatusMessage(
          `Recording ${DEFAULT_WINDOW_SIZE}-frame motion sequence for "${plan.label}"...`,
        );
        return;
      }

      if (plan.targetCount <= 1) {
        const ok = onCaptureStaticSample(plan.label, 1);
        if (!ok) {
          setErrorBanner('No hand detected in frame. Hold your hand clearly in view and try again.');
          return;
        }
        setStatusMessage(`Captured 1 normalized landmark sample for "${plan.label}".`);
        return;
      }

      // Sequential multi-frame Burst Capture with real-time progress bar
      const runToken = { cancelled: false };
      burstRunRef.current = runToken;
      setBurstState({
        active: true,
        label: plan.label,
        captured: 0,
        total: plan.targetCount,
      });

      let captured = 0;
      let missedConsecutive = 0;

      const stepBurst = () => {
        if (runToken.cancelled) return;

        const hasHand = (latestHandsRef.current?.length ?? 0) > 0;
        if (!hasHand) {
          missedConsecutive += 1;
          if (missedConsecutive >= 6) {
            setBurstState({ active: false, label: '', captured: 0, total: 0 });
            setErrorBanner(
              `Burst capture stopped after ${captured}/${plan.targetCount} samples because no hand was detected.`,
            );
            return;
          }
          burstTimerRef.current = window.setTimeout(stepBurst, 150);
          return;
        }

        missedConsecutive = 0;
        const ok = onCaptureStaticSample(plan.label, 1);
        if (ok) {
          captured += 1;
          setBurstState({
            active: true,
            label: plan.label,
            captured,
            total: plan.targetCount,
          });
        }

        if (captured >= plan.targetCount) {
          setBurstState({ active: false, label: '', captured: 0, total: 0 });
          setStatusMessage(
            `Burst complete: captured ${captured} normalized landmark samples for "${plan.label}".`,
          );
          return;
        }

        burstTimerRef.current = window.setTimeout(stepBurst, 130);
      };

      stepBurst();
    },
    [latestHandsRef, onCaptureStaticSample, onStartDynamicRecording],
  );

  // Triggered when user clicks Capture 1, Burst Capture (10), or Record Motion Clip
  const handleStartCaptureFlow = (targetCount: number) => {
    setErrorBanner(null);
    const liveHands = Math.max(handsDetected, latestHandsRef.current?.length ?? 0);
    const gate = evaluateTeachCaptureGate({
      label: labelInput,
      cameraState,
      handsDetected: liveHands,
      isBusy,
    });

    if (!gate.allowed) {
      setErrorBanner(gate.reason);
      return;
    }

    const cleanLabel = labelInput.trim();
    const plan: PendingCapture = {
      mode: recordMode,
      label: cleanLabel,
      targetCount,
    };

    setPendingCapture(plan);
    setStatusMessage(null);
    setCountdown(TEACH_COUNTDOWN_SECONDS);

    let remaining = TEACH_COUNTDOWN_SECONDS;
    const tickCountdown = () => {
      remaining -= 1;
      if (remaining > 0) {
        setCountdown(remaining);
        countdownTimerRef.current = window.setTimeout(tickCountdown, 800);
      } else {
        countdownTimerRef.current = null;
        setCountdown(null);
        setPendingCapture(null);
        executeCaptureNow(plan);
      }
    };

    countdownTimerRef.current = window.setTimeout(tickCountdown, 800);
  };

  const handleDatasetFileChange = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setErrorBanner(null);
    try {
      const text = await file.text();
      const parsed = JSON.parse(text) as SignDataset;
      if (!parsed || parsed.version !== 1 || !Array.isArray(parsed.staticSamples)) {
        throw new Error('Selected file is not a valid SignSpeak dataset JSON.');
      }
      onImportDataset(parsed);
      setStatusMessage(
        `Imported dataset (${parsed.staticSamples.length} static, ${parsed.dynamicSamples?.length ?? 0} dynamic samples).`,
      );
    } catch (err) {
      setErrorBanner(err instanceof Error ? err.message : 'Failed to import dataset JSON.');
    } finally {
      e.target.value = '';
    }
  };

  const handleModelFileChange = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setErrorBanner(null);
    try {
      const text = await file.text();
      const bundle = JSON.parse(text) as PortableModelBundle;
      await onImportModel(bundle);
      setStatusMessage(
        `Imported trained ${bundle.summary.mode} model with ${bundle.summary.labels.length} classes.`,
      );
    } catch (err) {
      setErrorBanner(err instanceof Error ? err.message : 'Failed to import TF.js model bundle.');
    } finally {
      e.target.value = '';
    }
  };

  const effectiveHands = isFeedReady ? Math.max(handsDetected, quality.handCount) : 0;

  return (
    <div className="space-y-5">
      {/* Header card & mode switch */}
      <section
        data-surface="card"
        className="rounded-2xl border border-ss-border bg-ss-raised p-4 sm:p-5"
      >
        <div className="flex flex-col md:flex-row md:items-center justify-between gap-4">
          <div>
            <h1 className="text-xl sm:text-2xl font-bold text-ss-ink">
              Teach SignSpeak ({language})
            </h1>
            <p className="mt-1 text-sm text-ss-ink-muted">
              Record normalized hand landmarks, train a custom TensorFlow.js model on-device, and export/import offline.
            </p>
          </div>

          <div
            role="tablist"
            aria-label="Sign recording type"
            className="flex flex-wrap w-full sm:w-auto p-1 rounded-xl border border-ss-border bg-ss-subtle self-start gap-0.5"
          >
            <button
              type="button"
              role="tab"
              aria-selected={activeTeachMode === 'static'}
              onClick={() => setActiveTeachMode('static')}
              className={`flex-1 sm:flex-none min-h-[40px] px-2.5 sm:px-3.5 rounded-lg text-xs font-semibold inline-flex items-center justify-center gap-1.5 transition-colors whitespace-nowrap ${
                activeTeachMode === 'static'
                  ? 'bg-ss-accent text-ss-on-accent'
                  : 'text-ss-ink-secondary hover:text-ss-ink hover:bg-ss-hover'
              }`}
            >
              <Hand className="w-4 h-4 shrink-0" aria-hidden="true" />
              <span>
                Static<span className="hidden sm:inline"> Signs</span>
              </span>
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={activeTeachMode === 'dynamic'}
              onClick={() => setActiveTeachMode('dynamic')}
              className={`flex-1 sm:flex-none min-h-[40px] px-2.5 sm:px-3.5 rounded-lg text-xs font-semibold inline-flex items-center justify-center gap-1.5 transition-colors whitespace-nowrap ${
                activeTeachMode === 'dynamic'
                  ? 'bg-ss-accent text-ss-on-accent'
                  : 'text-ss-ink-secondary hover:text-ss-ink hover:bg-ss-hover'
              }`}
            >
              <Film className="w-4 h-4 shrink-0" aria-hidden="true" />
              <span>
                Dynamic<span className="hidden sm:inline"> Signs</span>
              </span>
            </button>
            {language === 'ASL' && (
              <button
                type="button"
                role="tab"
                data-testid="teach-tab-calibrate"
                aria-selected={activeTeachMode === 'calibrate'}
                onClick={() => setActiveTeachMode('calibrate')}
                className={`flex-1 sm:flex-none min-h-[40px] px-2.5 sm:px-3.5 rounded-lg text-xs font-semibold inline-flex items-center justify-center gap-1.5 transition-colors whitespace-nowrap ${
                  activeTeachMode === 'calibrate'
                    ? 'bg-ss-accent text-ss-on-accent'
                    : 'text-ss-ink-secondary hover:text-ss-ink hover:bg-ss-hover'
                }`}
              >
                <Sliders className="w-4 h-4 shrink-0" aria-hidden="true" />
                <span>Calibrate for me</span>
              </button>
            )}
          </div>
        </div>

        {/* Screen-reader live region for countdown & burst progress */}
        <div aria-live="polite" aria-atomic="true" className="sr-only">
          {countdown !== null
            ? `Capturing ${pendingCapture?.label ?? 'sign'} in ${countdown}`
            : burstState.active
              ? `Burst capture ${burstState.captured} of ${burstState.total}`
              : ''}
        </div>

        {errorBanner && (
          <div
            role="alert"
            data-testid="teach-error-banner"
            className="mt-4 rounded-xl border border-ss-error-border bg-ss-error-bg px-4 py-3 text-sm font-medium text-ss-error-text flex items-start justify-between gap-2"
          >
            <span>{errorBanner}</span>
            <button
              type="button"
              onClick={() => setErrorBanner(null)}
              aria-label="Dismiss error message"
              className="p-0.5 rounded hover:bg-ss-hover shrink-0 transition-colors"
            >
              <X className="w-4 h-4" aria-hidden="true" />
            </button>
          </div>
        )}

        {statusMessage && !errorBanner && (
          <div
            role="status"
            data-testid="teach-status-banner"
            className="mt-4 rounded-xl border border-ss-success-border bg-ss-success-bg px-4 py-3 text-sm font-medium text-ss-success-text flex items-center gap-2"
          >
            <CheckCircle2 className="w-4 h-4 shrink-0" aria-hidden="true" />
            <span>{statusMessage}</span>
          </div>
        )}
      </section>

      {/* Main two-column Teach layout: Sticky Live Preview (top on mobile, left on desktop) + Recording & Training */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-5 lg:gap-6 items-start">
        {/* Compact Sticky Live Camera + Landmark Skeleton Preview */}
        <section
          data-surface="card"
          data-testid="teach-preview-card"
          aria-label="Teach mode live hand preview"
          className="lg:col-span-5 sticky top-[56px] z-20 lg:top-20 rounded-2xl border border-ss-border bg-ss-raised overflow-hidden"
        >
          {/* Preview Toolbar: Camera On indicator + Hand count + Stop / Skeleton / Flip */}
          <div className="px-3.5 py-2.5 border-b border-ss-border flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2 min-w-0 text-xs font-semibold">
              {cameraState === 'active' ? (
                <span
                  role="status"
                  className="inline-flex items-center gap-1.5 text-ss-error-text whitespace-nowrap"
                >
                  <span
                    className="h-2.5 w-2.5 rounded-full bg-ss-error-solid shrink-0"
                    aria-hidden="true"
                  />
                  <span>Camera On · On-device</span>
                </span>
              ) : cameraState === 'paused' ? (
                <span className="inline-flex items-center gap-1.5 text-ss-warning-text whitespace-nowrap">
                  <CameraOff className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
                  <span>Camera Paused</span>
                </span>
              ) : cameraState === 'simulated' ? (
                <span className="inline-flex items-center gap-1.5 text-ss-accent-text whitespace-nowrap">
                  <Sparkles className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
                  <span>Demo Feed</span>
                </span>
              ) : (
                <span className="inline-flex items-center gap-1.5 text-ss-ink-muted whitespace-nowrap">
                  <Camera className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
                  <span>Camera Off</span>
                </span>
              )}

              <span aria-hidden="true" className="text-ss-border">
                ·
              </span>

              {/* Dual-coded hand-detected indicator (0 / 1 / 2 hands) */}
              <span
                data-testid="teach-hand-status"
                className={`inline-flex items-center gap-1 whitespace-nowrap ${
                  !isFeedReady
                    ? 'text-ss-ink-muted'
                    : effectiveHands > 0
                      ? 'text-ss-success-text'
                      : 'text-ss-warning-text'
                }`}
              >
                <Hand className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
                <span>
                  {!isFeedReady
                    ? 'Paused'
                    : effectiveHands === 0
                      ? 'No hand'
                      : effectiveHands === 1
                        ? '1 hand'
                        : '2 hands'}
                </span>
              </span>
            </div>

            <div className="flex items-center gap-1.5">
              {isFeedReady && (
                <button
                  type="button"
                  onClick={onToggleSkeleton}
                  aria-pressed={showSkeleton}
                  aria-label={showSkeleton ? 'Hide landmark skeleton' : 'Show landmark skeleton'}
                  className="min-h-[34px] px-2.5 rounded-lg border border-ss-control bg-ss-surface text-xs font-semibold text-ss-ink hover:bg-ss-hover inline-flex items-center gap-1 whitespace-nowrap transition-colors"
                >
                  {showSkeleton ? (
                    <Eye className="w-3.5 h-3.5" aria-hidden="true" />
                  ) : (
                    <EyeOff className="w-3.5 h-3.5" aria-hidden="true" />
                  )}
                  <span className="hidden sm:inline">Skeleton</span>
                </button>
              )}

              {cameraState === 'active' && (
                <button
                  type="button"
                  onClick={onSwitchCamera}
                  aria-label="Switch between front and back camera"
                  className="min-h-[34px] px-2.5 rounded-lg border border-ss-control bg-ss-surface text-xs font-semibold text-ss-ink hover:bg-ss-hover inline-flex items-center gap-1 whitespace-nowrap transition-colors"
                >
                  <SwitchCamera className="w-3.5 h-3.5" aria-hidden="true" />
                </button>
              )}

              {isFeedReady || cameraState === 'starting' ? (
                <button
                  type="button"
                  onClick={() => {
                    cancelAllCaptures();
                    onStopCamera();
                  }}
                  className="min-h-[34px] px-2.5 rounded-lg bg-ss-error-solid hover:bg-ss-error-solid-hover text-ss-on-error text-xs font-semibold inline-flex items-center gap-1 whitespace-nowrap transition-colors"
                >
                  <CameraOff className="w-3.5 h-3.5" aria-hidden="true" />
                  <span>
                    {cameraState === 'active'
                      ? 'Stop'
                      : cameraState === 'starting'
                        ? 'Cancel'
                        : 'Stop Demo'}
                  </span>
                </button>
              ) : (
                <button
                  type="button"
                  onClick={onStartCamera}
                  className="min-h-[34px] px-3 rounded-lg bg-ss-accent hover:bg-ss-accent-hover active:bg-ss-accent-pressed text-ss-on-accent text-xs font-semibold inline-flex items-center gap-1.5 whitespace-nowrap transition-colors"
                >
                  <Camera className="w-3.5 h-3.5" aria-hidden="true" />
                  <span>{cameraState === 'paused' ? 'Resume' : 'Start'}</span>
                </button>
              )}
            </div>
          </div>

          {/* Compact Video + Landmark Skeleton Canvas */}
          <div className="relative w-full aspect-[16/10] sm:aspect-[4/3] max-h-[210px] sm:max-h-[260px] lg:max-h-none bg-ss-camera overflow-hidden flex items-center justify-center">
            <video
              ref={previewVideoRef}
              playsInline
              muted
              autoPlay
              className={`absolute inset-0 w-full h-full object-cover ${
                cameraState === 'active' ? 'opacity-100' : 'opacity-0 pointer-events-none'
              } ${shouldMirror ? '-scale-x-100' : ''}`}
            />

            <canvas
              ref={previewCanvasRef}
              data-testid="teach-preview-canvas"
              width={640}
              height={480}
              className={`absolute inset-0 w-full h-full object-cover pointer-events-none ${
                isFeedReady && showSkeleton ? 'opacity-100' : 'opacity-0'
              }`}
            />

            {/* Idle / paused prompt when camera/demo not yet active */}
            {!isFeedReady && (
              <div className="relative z-10 px-4 py-4 text-center max-w-xs">
                <p className="text-xs sm:text-sm font-semibold text-ss-camera-ink">
                  {cameraState === 'paused'
                    ? 'Camera paused, tap to resume'
                    : cameraState === 'starting'
                      ? 'Requesting camera access...'
                      : 'Live Hand Preview'}
                </p>
                <p className="mt-1 text-[11px] sm:text-xs text-ss-camera-muted leading-snug">
                  {cameraState === 'paused'
                    ? 'Camera released while backgrounded. Video stays on your device.'
                    : 'Start your camera (stays on-device) or Demo Feed to frame your hand before capturing.'}
                </p>
                <div className="mt-3 flex flex-wrap items-center justify-center gap-2">
                  <button
                    type="button"
                    onClick={onStartCamera}
                    className="min-h-[38px] px-3.5 rounded-xl bg-ss-camera-accent hover:opacity-90 text-ss-camera text-xs font-bold inline-flex items-center gap-1.5 whitespace-nowrap transition-opacity"
                  >
                    <Camera className="w-3.5 h-3.5" aria-hidden="true" />
                    <span>{cameraState === 'paused' ? 'Resume Camera' : 'Start Camera'}</span>
                  </button>
                  <button
                    type="button"
                    onClick={onStartSimulator}
                    className="min-h-[38px] px-3.5 rounded-xl border border-ss-camera-border bg-ss-camera-panel hover:bg-ss-camera text-ss-camera-ink text-xs font-semibold inline-flex items-center gap-1.5 whitespace-nowrap transition-colors"
                  >
                    <Sparkles className="w-3.5 h-3.5 text-ss-camera-accent" aria-hidden="true" />
                    <span>Use Demo Feed</span>
                  </button>
                </div>
              </div>
            )}

            {/* Pre-capture Countdown Overlay (3 -> 2 -> 1) */}
            {countdown !== null && (
              <div
                data-testid="teach-countdown-overlay"
                className="absolute inset-0 z-20 bg-ss-camera-scrim flex flex-col items-center justify-center px-4 text-center"
              >
                <span className="text-xs font-semibold uppercase tracking-wider text-ss-camera-accent">
                  Hold “{pendingCapture?.label}” steady
                </span>
                <span className="mt-1 text-5xl sm:text-6xl font-black text-ss-camera-ink font-mono tabular-nums leading-none">
                  {countdown}
                </span>
                <button
                  type="button"
                  onClick={() => cancelAllCaptures('Capture cancelled.')}
                  className="mt-3 min-h-[34px] px-3 rounded-lg border border-ss-camera-border bg-ss-camera-panel hover:bg-ss-camera text-ss-camera-ink text-xs font-semibold transition-colors"
                >
                  Cancel
                </button>
              </div>
            )}

            {/* Live Recording Badge + Progress Bar Overlay (Burst or Dynamic) */}
            {(burstState.active || isRecordingDynamic) && (
              <div className="absolute inset-x-0 bottom-0 z-20 bg-ss-camera-scrim border-t border-ss-camera-border px-3.5 py-2.5">
                <div className="flex items-center justify-between gap-2 text-xs font-semibold text-ss-camera-ink mb-1.5">
                  <span className="inline-flex items-center gap-1.5">
                    <span
                      className="h-2 w-2 rounded-full bg-ss-error-solid animate-pulse"
                      aria-hidden="true"
                    />
                    <span>
                      {burstState.active
                        ? `Burst capturing “${burstState.label}”`
                        : 'Recording motion clip'}
                    </span>
                  </span>
                  <span className="font-mono tabular-nums text-ss-camera-accent">
                    {burstState.active
                      ? `${burstState.captured}/${burstState.total}`
                      : `${dynamicRecordProgress}/${DEFAULT_WINDOW_SIZE}`}
                  </span>
                </div>
                <div className="h-2 w-full rounded-full bg-ss-camera-panel overflow-hidden">
                  <div
                    className="h-full bg-ss-camera-accent transition-[width] duration-75"
                    style={{
                      width: `${Math.round(
                        burstState.active
                          ? (burstState.captured / Math.max(1, burstState.total)) * 100
                          : (dynamicRecordProgress / DEFAULT_WINDOW_SIZE) * 100,
                      )}%`,
                    }}
                  />
                </div>
              </div>
            )}
          </div>

          {/* Live Framing & Confidence Quality Hint Strip */}
          <div
            data-testid="teach-quality-hint"
            className={`px-3.5 py-2.5 border-t text-xs font-medium flex items-center gap-2 ${
              !isFeedReady
                ? 'border-ss-border bg-ss-subtle text-ss-ink-muted'
                : quality.status === 'warn'
                  ? 'border-ss-warning-border bg-ss-warning-bg text-ss-warning-text'
                  : quality.status === 'good'
                    ? 'border-ss-success-border bg-ss-success-bg text-ss-success-text'
                    : 'border-ss-warning-border bg-ss-warning-bg text-ss-warning-text'
            }`}
          >
            {!isFeedReady ? (
              <Hand className="w-4 h-4 shrink-0 text-ss-ink-muted" aria-hidden="true" />
            ) : quality.status === 'good' ? (
              <CheckCircle2
                className="w-4 h-4 shrink-0 text-ss-success"
                aria-hidden="true"
              />
            ) : (
              <AlertTriangle
                className="w-4 h-4 shrink-0 text-ss-warning"
                aria-hidden="true"
              />
            )}
            <span className="leading-snug">
              {!isFeedReady
                ? 'Preview stays pinned at the top on phones while you record.'
                : quality.message}
            </span>
          </div>
        </section>

        {/* Right Column: Personal Calibration OR Step 1 Record + Step 2 Train & Export/Import */}
        <div className="lg:col-span-7 space-y-5">
          {activeTeachMode === 'calibrate' &&
          language === 'ASL' &&
          latestFeaturesRef &&
          onAddCalibrationSample &&
          onClearCalibrationLetter &&
          onTrainCalibration &&
          onResetCalibration &&
          onExportCalibration &&
          onImportCalibration ? (
            <PersonalCalibrationPanel
              cameraState={cameraState}
              handsDetected={effectiveHands}
              latestFeaturesRef={latestFeaturesRef}
              bundledModelMeta={bundledModelMeta}
              signerId={signerId}
              sessionId={teachSessionId}
              samples={calibrationSamples}
              calibrationMeta={calibrationMeta}
              calibrationCompatibility={calibrationCompatibility}
              onAddSample={onAddCalibrationSample}
              onClearLetterSamples={onClearCalibrationLetter}
              onTrainCalibration={onTrainCalibration}
              onResetCalibration={onResetCalibration}
              onExportCalibration={onExportCalibration}
              onImportCalibration={onImportCalibration}
              onStartCamera={onStartCamera}
              onStartSimulator={onStartSimulator}
              onSelectSimulatedSign={onSelectSimulatedSign}
            />
          ) : (
            <>
          {/* Step 1: Record Samples */}
          <section
            data-surface="card"
            className="rounded-2xl border border-ss-border bg-ss-raised p-5 sm:p-6 space-y-5"
          >
            <div className="space-y-2.5">
              <div>
                <h2 className="text-base font-bold text-ss-ink">
                  1. Record Sign Samples
                </h2>
                <p className="mt-1 text-xs text-ss-ink-muted">
                  {recordMode === 'static'
                    ? `Hold a handshape steady — each capture starts with a ${TEACH_COUNTDOWN_SECONDS}-second countdown.`
                    : `Starts a ${TEACH_COUNTDOWN_SECONDS}-second countdown, then records a ${DEFAULT_WINDOW_SIZE}-frame motion clip. Record at least ${MIN_DYNAMIC_SAMPLES_PER_CLASS} clips per class to export a dynamic model.`}
                </p>
              </div>

              {/* Single-signer & volunteer session provenance strip */}
              <div
                data-testid="teach-session-strip"
                className="space-y-2 rounded-xl border border-ss-border bg-ss-subtle px-3 py-2.5 text-xs text-ss-ink-muted"
              >
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="min-w-0">
                    <span className="font-semibold text-ss-ink">
                      Single-signer export tag
                    </span>
                    <span aria-hidden="true"> · </span>
                    <span className="font-mono text-[11px]" data-testid="teach-session-id">
                      {teachSessionId.slice(0, 16)}
                    </span>
                    {recordedSessionCount > 0 && (
                      <span>
                        {' '}
                        ({recordedSessionCount} {recordedSessionCount === 1 ? 'session' : 'sessions'}{' '}
                        recorded)
                      </span>
                    )}
                  </div>
                  <button
                    type="button"
                    onClick={() => {
                      onNewTeachSession();
                      setStatusMessage(
                        'Started a new recording session (keeps burst captures grouped by session during offline splits).',
                      );
                    }}
                    className="text-xs font-semibold text-ss-accent-text hover:underline whitespace-nowrap"
                  >
                    New Session
                  </button>
                </div>

                <div className="flex flex-wrap items-center gap-2 pt-1 border-t border-ss-border">
                  <label
                    htmlFor="teach-signer-id-input"
                    className="font-semibold text-ss-ink-secondary whitespace-nowrap"
                  >
                    Signer ID:
                  </label>
                  <input
                    id="teach-signer-id-input"
                    data-testid="teach-signer-id-input"
                    type="text"
                    value={signerId}
                    onChange={(e) => onChangeSignerId(e.target.value)}
                    placeholder="e.g. volunteer_01"
                    className="flex-1 min-w-[140px] min-h-[32px] px-2.5 rounded-lg border border-ss-control bg-ss-raised font-mono text-xs text-ss-ink placeholder:text-ss-ink-muted"
                  />
                  <span className="text-[11px] text-ss-ink-muted">
                    Included in exported JSON for volunteer evaluation
                  </span>
                </div>
              </div>

              {language === 'ISL' && (
                <div
                  data-testid="teach-isl-two-hand-note"
                  className="rounded-xl border border-ss-accent-border bg-ss-accent-subtle px-3 py-2 text-xs text-ss-ink leading-relaxed"
                >
                  <strong>ISL Two-Hand Mode:</strong> Captures all 126 normalized landmarks (both
                  hands) in isolated ISL storage so your ASL models are untouched. Horizontal
                  mirroring is disabled by default for ISL to preserve asymmetric hand roles.
                </div>
              )}
            </div>

            <div className="space-y-2">
              <label
                htmlFor="teach-label-input"
                className="block text-sm font-semibold text-ss-ink"
              >
                Sign label
              </label>
              <input
                id="teach-label-input"
                type="text"
                value={labelInput}
                onChange={(e) => setLabelInput(e.target.value)}
                placeholder={
                  recordMode === 'static' ? 'e.g. Coffee, Water, ISL-A' : 'e.g. Thank you, Goodbye'
                }
                className="w-full min-h-[46px] px-3.5 rounded-xl border border-ss-control bg-ss-surface text-sm text-ss-ink placeholder:text-ss-ink-muted"
              />
              <div className="flex flex-wrap gap-1.5 pt-1">
                {SUGGESTED_LABELS[language].map((preset) => (
                  <button
                    key={preset}
                    type="button"
                    onClick={() => setLabelInput(preset)}
                    className="min-h-[32px] px-2.5 rounded-lg border border-ss-control bg-ss-surface text-xs font-medium text-ss-ink-secondary hover:text-ss-ink hover:bg-ss-hover transition-colors"
                  >
                    {preset}
                  </button>
                ))}
              </div>
            </div>

            {recordMode === 'static' ? (
              <div className="space-y-3">
                <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5">
                  <button
                    type="button"
                    disabled={isBusy}
                    onClick={() => handleStartCaptureFlow(1)}
                    className="min-h-[48px] px-4 rounded-xl border border-ss-control bg-ss-surface hover:bg-ss-hover disabled:bg-ss-disabled-bg disabled:text-ss-disabled-text disabled:border-ss-border disabled:cursor-not-allowed text-ss-ink font-semibold text-sm inline-flex items-center justify-center gap-2 transition-colors whitespace-nowrap"
                  >
                    <Plus className="w-4 h-4" aria-hidden="true" />
                    <span>Capture 1 Sample</span>
                  </button>
                  <button
                    type="button"
                    disabled={isBusy}
                    onClick={() => handleStartCaptureFlow(TEACH_BURST_TARGET)}
                    className="min-h-[48px] px-4 rounded-xl bg-ss-accent hover:bg-ss-accent-hover active:bg-ss-accent-pressed disabled:bg-ss-disabled-bg disabled:text-ss-disabled-text disabled:cursor-not-allowed text-ss-on-accent font-semibold text-sm inline-flex items-center justify-center gap-2 transition-colors whitespace-nowrap"
                  >
                    <Camera className="w-4 h-4" aria-hidden="true" />
                    <span>Burst Capture ({TEACH_BURST_TARGET})</span>
                  </button>
                </div>

                {/* Live Burst Capture Progress Bar inside Controls Card */}
                {burstState.active && (
                  <div
                    data-testid="teach-burst-progress"
                    className="rounded-xl border border-ss-accent-border bg-ss-accent-subtle p-3.5 space-y-2"
                  >
                    <div className="flex items-center justify-between gap-2 text-xs font-semibold text-ss-ink">
                      <span>
                        Capturing burst for “{burstState.label}” ({burstState.captured}/
                        {burstState.total})
                      </span>
                      <button
                        type="button"
                        onClick={() => cancelAllCaptures('Burst capture cancelled.')}
                        className="text-xs font-semibold text-ss-error-text hover:underline"
                      >
                        Cancel
                      </button>
                    </div>
                    <div className="h-2.5 w-full rounded-full bg-ss-hover overflow-hidden">
                      <div
                        className="h-full bg-ss-accent transition-[width] duration-75"
                        style={{
                          width: `${Math.round(
                            (burstState.captured / Math.max(1, burstState.total)) * 100,
                          )}%`,
                        }}
                      />
                    </div>
                  </div>
                )}

                {isFeedReady && effectiveHands === 0 && !isBusy && (
                  <p className="text-xs font-medium text-ss-warning-text">
                    Capture is blocked until at least 1 hand is visible in the preview above.
                  </p>
                )}
              </div>
            ) : (
              <div className="space-y-3">
                <button
                  type="button"
                  disabled={isBusy}
                  onClick={() => handleStartCaptureFlow(1)}
                  className="w-full min-h-[48px] px-4 rounded-xl bg-ss-accent hover:bg-ss-accent-hover active:bg-ss-accent-pressed disabled:bg-ss-disabled-bg disabled:text-ss-disabled-text disabled:cursor-not-allowed text-ss-on-accent font-semibold text-sm inline-flex items-center justify-center gap-2 transition-colors"
                >
                  <Film className="w-4 h-4" aria-hidden="true" />
                  <span>
                    {countdown !== null
                      ? `Starting clip in ${countdown}...`
                      : isRecordingDynamic
                        ? `Recording sequence (${dynamicRecordProgress}/${DEFAULT_WINDOW_SIZE} frames)...`
                        : `Record ${DEFAULT_WINDOW_SIZE}-Frame Motion Clip`}
                  </span>
                </button>
                {isRecordingDynamic && (
                  <div className="space-y-2">
                    <div className="h-2.5 w-full rounded-full bg-ss-hover overflow-hidden">
                      <div
                        className="h-full bg-ss-accent transition-[width] duration-75"
                        style={{
                          width: `${Math.round(
                            (dynamicRecordProgress / DEFAULT_WINDOW_SIZE) * 100,
                          )}%`,
                        }}
                      />
                    </div>
                    <button
                      type="button"
                      onClick={() => cancelAllCaptures('Motion clip recording cancelled.')}
                      className="text-xs font-semibold text-ss-error-text hover:underline"
                    >
                      Cancel recording
                    </button>
                  </div>
                )}
              </div>
            )}

            {/* Recorded classes list */}
            <div className="pt-4 border-t border-ss-border">
              <div className="flex items-center justify-between mb-3">
                <h3 className="text-sm font-semibold text-ss-ink">
                  Recorded {recordMode === 'static' ? 'Static' : 'Dynamic'} Classes (
                  {labelCounts.length})
                </h3>
                {(dataset.staticSamples.length > 0 || dataset.dynamicSamples.length > 0) && (
                  <button
                    type="button"
                    onClick={onClearDataset}
                    className="text-xs font-semibold text-ss-error-text hover:underline"
                  >
                    Clear all data
                  </button>
                )}
              </div>

              {labelCounts.length === 0 ? (
                <p className="rounded-xl border border-dashed border-ss-control p-4 text-center text-xs text-ss-ink-muted">
                  No {recordMode} samples recorded yet. Add at least 2 distinct sign labels to train a custom model.
                </p>
              ) : (
                <ul className="divide-y divide-ss-border rounded-xl border border-ss-border overflow-hidden">
                  {labelCounts.map(([lbl, count]) => (
                    <li
                      key={lbl}
                      className="flex items-center justify-between gap-3 px-4 py-3 bg-ss-subtle"
                    >
                      <div>
                        <span className="text-sm font-bold text-ss-ink">
                          {lbl}
                        </span>
                        <span className="ml-2 text-xs text-ss-ink-muted tabular-nums">
                          · {count} {count === 1 ? 'sample' : 'samples'}
                          {recordMode === 'dynamic' && count < MIN_DYNAMIC_SAMPLES_PER_CLASS
                            ? ` (need ${MIN_DYNAMIC_SAMPLES_PER_CLASS} to export)`
                            : ''}
                        </span>
                      </div>
                      <button
                        type="button"
                        onClick={() => onDeleteLabelSamples(recordMode, lbl)}
                        aria-label={`Delete samples for ${lbl}`}
                        className="min-h-[36px] min-w-[36px] flex items-center justify-center rounded-lg text-ss-ink-muted hover:text-ss-error-text hover:bg-ss-error-bg transition-colors"
                      >
                        <Trash2 className="w-4 h-4" aria-hidden="true" />
                      </button>
                    </li>
                  ))}
                </ul>
              )}
            </div>
          </section>

          {/* Step 2: Train & Export/Import */}
          <section
            data-surface="card"
            className="rounded-2xl border border-ss-border bg-ss-raised p-5 sm:p-6 space-y-5"
          >
            <div>
              <h2 className="text-base font-bold text-ss-ink">
                2. Train in Browser (TensorFlow.js)
              </h2>
              <p className="mt-1 text-xs text-ss-ink-muted">
                {recordMode === 'static'
                  ? 'Trains a 3-layer Dense neural network on 126-dim normalized two-hand landmarks.'
                  : 'Trains a 1D-CNN sequence model over 30-frame normalized landmark windows.'}
              </p>
            </div>

            <button
              type="button"
              disabled={!canTrain}
              onClick={() => onTrainModel(recordMode)}
              className="w-full min-h-[48px] px-5 rounded-xl bg-ss-accent hover:bg-ss-accent-hover active:bg-ss-accent-pressed disabled:bg-ss-disabled-bg disabled:text-ss-disabled-text disabled:cursor-not-allowed text-ss-on-accent font-semibold text-sm inline-flex items-center justify-center gap-2 transition-colors"
            >
              <Brain className="w-4 h-4" aria-hidden="true" />
              <span>
                {trainingProgress.status === 'training'
                  ? `Training epoch ${trainingProgress.epoch}/${trainingProgress.totalEpochs}...`
                  : `Train Custom ${recordMode === 'static' ? 'Static' : 'Dynamic'} Model`}
              </span>
            </button>

            {/* Training progress readout */}
            {trainingProgress.status !== 'idle' && (
              <div className="rounded-xl bg-ss-subtle border border-ss-border p-4 space-y-2.5">
                <div className="flex items-center justify-between text-xs font-semibold text-ss-ink-secondary">
                  <span>
                    {trainingProgress.status === 'training'
                      ? 'Training in progress'
                      : trainingProgress.status === 'done'
                        ? 'Training complete'
                        : 'Training failed'}
                  </span>
                  <span className="font-mono tabular-nums">
                    Epoch {trainingProgress.epoch}/{trainingProgress.totalEpochs}
                  </span>
                </div>
                <div className="h-2 w-full rounded-full bg-ss-hover overflow-hidden">
                  <div
                    className="h-full bg-ss-accent transition-[width] duration-150"
                    style={{
                      width: `${Math.round(
                        (trainingProgress.epoch / Math.max(1, trainingProgress.totalEpochs)) * 100,
                      )}%`,
                    }}
                  />
                </div>
                <div className="flex flex-wrap items-center justify-between gap-2 text-xs font-mono text-ss-ink-muted tabular-nums">
                  <span>
                    In-session fit: {(trainingProgress.accuracy * 100).toFixed(1)}% (single-signer)
                  </span>
                  <span>Loss: {trainingProgress.loss.toFixed(4)}</span>
                </div>
                {trainingProgress.errorMessage && (
                  <p className="text-xs font-medium text-ss-error-text">
                    {trainingProgress.errorMessage}
                  </p>
                )}
              </div>
            )}

            {/* Active trained personal model summary */}
            <div className="rounded-xl border border-ss-border bg-ss-subtle p-4 space-y-2">
              <div className="flex items-center justify-between gap-2">
                <span className="text-sm font-bold text-ss-ink">
                  Active Personal {recordMode === 'static' ? 'Static' : 'Dynamic'} Model
                </span>
                {activeSummary && (
                  <button
                    type="button"
                    onClick={() => onClearModel(recordMode)}
                    className="text-xs font-semibold text-ss-error-text hover:underline"
                  >
                    Remove model
                  </button>
                )}
              </div>
              {activeSummary ? (
                <div className="text-xs text-ss-ink-muted space-y-1">
                  <div>
                    Classes ({activeSummary.labels.length}):{' '}
                    <strong className="text-ss-ink">
                      {activeSummary.labels.join(', ')}
                    </strong>
                  </div>
                  <div>
                    Personal single-signer model (not independently evaluated) · Saved in isolated
                    IndexedDB separate from bundled weights.
                  </div>
                </div>
              ) : (
                <p className="text-xs text-ss-ink-muted">
                  {recordMode === 'dynamic'
                    ? `No personal dynamic model loaded. Experimental motion rules remain active for J, Z & basic words until a dynamic model passes ≥${MIN_DYNAMIC_SAMPLES_PER_CLASS} clips/class.`
                    : 'No personal static model loaded. Bundled experimental ASL model remains active.'}
                </p>
              )}
              {recordMode === 'dynamic' && activeSummary && !dynamicExportGate.eligible && (
                <p className="text-xs font-medium text-ss-warning-text">
                  {dynamicExportGate.reason}
                </p>
              )}
            </div>

            {/* Export / Import Dataset & Model */}
            <div className="pt-4 border-t border-ss-border space-y-3">
              <div>
                <h3 className="text-sm font-semibold text-ss-ink">
                  3. Export &amp; Import Dataset / Model
                </h3>
                <p className="mt-0.5 text-xs text-ss-ink-muted">
                  Exported datasets are tagged with your local signer &amp; session IDs (single-signer
                  personal data).
                </p>
              </div>
              <div className="grid grid-cols-2 gap-2.5">
                <button
                  type="button"
                  onClick={onExportDataset}
                  className="min-h-[44px] px-3.5 rounded-xl border border-ss-control bg-ss-surface hover:bg-ss-hover text-xs font-semibold text-ss-ink inline-flex items-center justify-center gap-1.5 whitespace-nowrap transition-colors"
                >
                  <Download className="w-4 h-4" aria-hidden="true" />
                  <span>Export Dataset</span>
                </button>
                <button
                  type="button"
                  onClick={() => datasetFileRef.current?.click()}
                  className="min-h-[44px] px-3.5 rounded-xl border border-ss-control bg-ss-surface hover:bg-ss-hover text-xs font-semibold text-ss-ink inline-flex items-center justify-center gap-1.5 whitespace-nowrap transition-colors"
                >
                  <Upload className="w-4 h-4" aria-hidden="true" />
                  <span>Import Dataset</span>
                </button>

                <button
                  type="button"
                  disabled={!activeSummary}
                  onClick={() => void handleExportModelClick()}
                  className="min-h-[44px] px-3.5 rounded-xl border border-ss-control bg-ss-surface hover:bg-ss-hover disabled:bg-ss-disabled-bg disabled:text-ss-disabled-text disabled:border-ss-border disabled:cursor-not-allowed text-xs font-semibold text-ss-ink inline-flex items-center justify-center gap-1.5 whitespace-nowrap transition-colors"
                >
                  <Download className="w-4 h-4" aria-hidden="true" />
                  <span>Export Model</span>
                </button>
                <button
                  type="button"
                  onClick={() => modelFileRef.current?.click()}
                  className="min-h-[44px] px-3.5 rounded-xl border border-ss-control bg-ss-surface hover:bg-ss-hover text-xs font-semibold text-ss-ink inline-flex items-center justify-center gap-1.5 whitespace-nowrap transition-colors"
                >
                  <Upload className="w-4 h-4" aria-hidden="true" />
                  <span>Import Model</span>
                </button>
              </div>

              <input
                ref={datasetFileRef}
                type="file"
                accept="application/json,.json"
                onChange={handleDatasetFileChange}
                className="hidden"
                aria-label="Import dataset JSON file"
              />
              <input
                ref={modelFileRef}
                type="file"
                accept="application/json,.json"
                onChange={handleModelFileChange}
                className="hidden"
                aria-label="Import TensorFlow.js model JSON bundle"
              />
            </div>
          </section>
            </>
          )}
        </div>
      </div>
    </div>
  );
};
