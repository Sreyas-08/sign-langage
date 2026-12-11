import React, { useRef } from 'react';
import {
  AlertCircle,
  Camera,
  CameraOff,
  Download,
  Eye,
  EyeOff,
  Gauge,
  Hand,
  RefreshCw,
  ShieldCheck,
  Sparkles,
  SwitchCamera,
  Upload,
  X,
} from 'lucide-react';
import { CameraErrorInfo, CameraState } from '../hooks/useSignCamera';
import { CandidateChipWithWordHint } from '../ml/autocomplete';
import {
  CandidateChipReason,
  EXPERIMENTAL_DYNAMIC_TAG,
  isAYCalibrationSuggested,
  isExperimentalDynamicLetter,
} from '../ml/confusableGroups';
import { TrackerStatus } from '../ml/handTracker';
import {
  ASL_LETTERS,
  BASIC_WORDS,
  DebugMetrics,
  PerformanceMode,
  ReadingSpeedPresetId,
  RecognitionMode,
  SignLanguageCode,
} from '../ml/types';
import { HandFramingGuidance } from '../ml/framingGuidance';
import { ISL_UNREVIEWED_TAG, isIslOutputUnreviewed } from '../ml/islVocabulary';
import { getCameraViewportClassName } from '../utils/uiHelpers';

interface CameraStageProps {
  language?: SignLanguageCode;
  recognitionMode?: RecognitionMode;
  readingSpeedPreset?: ReadingSpeedPresetId;
  onChangeRecognitionMode?: (mode: RecognitionMode) => void;
  videoRef: React.RefObject<HTMLVideoElement | null>;
  canvasRef: React.RefObject<HTMLCanvasElement | null>;
  cameraState: CameraState;
  trackerStatus: TrackerStatus;
  facingMode: 'user' | 'environment';
  mirrorVideo: boolean;
  showSkeleton: boolean;
  errorInfo: CameraErrorInfo | null;
  candidateLabel: string | null;
  candidateConfidence: number;
  activeClassifierLabel?: string;
  isFallbackClassifier?: boolean;
  islUnavailableMessage?: string | null;
  rankedCandidateChips: CandidateChipWithWordHint[];
  candidateChipReason: CandidateChipReason;
  candidateGroupName: string | null;
  isConfusableCandidate: boolean;
  noHandSeconds: number;
  noHandGuidanceDelaySeconds: number;
  framingGuidance?: HandFramingGuidance;
  stabilityProgress: number;
  handsDetected: number;
  simulatedSign: string;
  simulatedHand?: 'Right' | 'Left';
  simulatedCameraFacing?: 'user' | 'environment';
  performanceMode: PerformanceMode;
  performanceNoticeDismissed: boolean;
  onDismissPerformanceNotice: () => void;
  onRestoreFullPerformance: () => void;
  onPickCandidate: (label: string) => void;
  onOpenCalibrate?: () => void;
  onChangeSimulatedSign: (label: string) => void;
  onChangeSimulatedHand?: (hand: 'Right' | 'Left') => void;
  onChangeSimulatedCameraFacing?: (facing: 'user' | 'environment') => void;
  onStartCamera: () => void;
  onStopCamera: () => void;
  onSwitchCamera: () => void;
  onToggleSkeleton: () => void;
  onStartSimulator: () => void;
  pendingExperimentalLetter?: { label: string; confidence: number } | null;
  onConfirmExperimentalLetter?: (label: string) => void;
  onDismissExperimentalLetter?: () => void;
  showDebug: boolean;
  showRawMode?: boolean;
  onToggleRawMode?: () => void;
  debugMetrics: DebugMetrics;
  enableDebugTrace?: boolean;
  debugTraceCount?: number;
  onToggleDebugTrace?: () => void;
  onExportDebugTrace?: () => void;
  onClearDebugTrace?: () => void;
  showThumbDebugOverlay?: boolean;
  onToggleThumbDebugOverlay?: () => void;
  replaySummary?: string | null;
  onReplaySequenceFile?: (file: File) => void;
}

export const CameraStage: React.FC<CameraStageProps> = ({
  language = 'ASL',
  recognitionMode = 'letters',
  readingSpeedPreset = 'careful',
  onChangeRecognitionMode,
  videoRef,
  canvasRef,
  cameraState,
  trackerStatus,
  facingMode,
  mirrorVideo,
  showSkeleton,
  errorInfo,
  candidateLabel,
  candidateConfidence,
  activeClassifierLabel,
  isFallbackClassifier = false,
  islUnavailableMessage = null,
  rankedCandidateChips,
  candidateChipReason,
  candidateGroupName,
  isConfusableCandidate,
  noHandSeconds,
  noHandGuidanceDelaySeconds,
  framingGuidance,
  stabilityProgress,
  handsDetected,
  simulatedSign,
  simulatedHand = 'Right',
  simulatedCameraFacing = 'user',
  performanceMode,
  performanceNoticeDismissed,
  onDismissPerformanceNotice,
  onRestoreFullPerformance,
  onPickCandidate,
  onOpenCalibrate,
  onChangeSimulatedSign,
  onChangeSimulatedHand,
  onChangeSimulatedCameraFacing,
  onStartCamera,
  onStopCamera,
  onSwitchCamera,
  onToggleSkeleton,
  onStartSimulator,
  pendingExperimentalLetter = null,
  onConfirmExperimentalLetter,
  onDismissExperimentalLetter,
  showDebug,
  showRawMode = false,
  onToggleRawMode,
  debugMetrics,
  enableDebugTrace = false,
  debugTraceCount = 0,
  onToggleDebugTrace,
  onExportDebugTrace,
  onClearDebugTrace,
  showThumbDebugOverlay = false,
  onToggleThumbDebugOverlay,
  replaySummary = null,
  onReplaySequenceFile,
}) => {
  const replayFileInputRef = useRef<HTMLInputElement | null>(null);
  const isLive = cameraState === 'active' || cameraState === 'simulated';
  const shouldMirror = cameraState === 'active' && facingMode === 'user' && mirrorVideo;
  const showIslUnreviewedCandidate =
    language === 'ISL' && Boolean(candidateLabel) && isIslOutputUnreviewed(candidateLabel);
  const showExperimentalDynamicCandidate =
    language === 'ASL' && Boolean(candidateLabel) && isExperimentalDynamicLetter(candidateLabel, 'ASL');
  const showAYCalibrateTip =
    language === 'ASL' && Boolean(onOpenCalibrate) && isAYCalibrationSuggested(rankedCandidateChips);

  const perfLabel =
    performanceMode === 'low-res-and-skip'
      ? '320×240 · 2nd frame'
      : performanceMode === 'frame-skip'
      ? 'Every 2nd frame'
      : 'Full quality';

  return (
    <section
      data-surface="card"
      aria-label="Sign language camera view"
      className="h-full flex flex-col rounded-2xl border border-ss-border bg-ss-surface overflow-hidden"
    >
      {/* Top status & quick camera controls bar */}
      <div className="flex flex-wrap items-center justify-between gap-3 px-3 sm:px-4 py-2 sm:py-3 border-b border-ss-border">
        <div className="flex items-center gap-2.5 min-w-0">
          {cameraState === 'active' ? (
            <div
              role="status"
              aria-live="polite"
              data-testid="camera-on-indicator"
              className="flex flex-wrap items-center gap-2 text-sm font-semibold text-ss-error-text"
            >
              <span className="h-2.5 w-2.5 rounded-full bg-ss-error-solid shrink-0" aria-hidden="true" />
              <span className="whitespace-nowrap">Camera On</span>
              <span className="text-ss-ink-muted font-normal" aria-hidden="true">·</span>
              <span className="text-xs font-medium text-ss-ink-muted truncate">
                {trackerStatus === 'loading'
                  ? 'Loading local hand tracker...'
                  : `${handsDetected} ${handsDetected === 1 ? 'hand' : 'hands'} tracked`}
              </span>
              <span className="text-ss-ink-muted font-normal hidden sm:inline" aria-hidden="true">·</span>
              <span
                data-testid="camera-active-privacy-note"
                className="text-xs font-medium text-ss-ink-muted whitespace-nowrap"
              >
                On-device only
              </span>
            </div>
          ) : cameraState === 'paused' ? (
            <div
              role="status"
              aria-live="polite"
              data-testid="camera-paused-indicator"
              className="flex items-center gap-2 text-sm font-semibold text-ss-warning-text"
            >
              <CameraOff className="w-4 h-4 shrink-0" aria-hidden="true" />
              <span className="whitespace-nowrap">Camera Paused</span>
            </div>
          ) : cameraState === 'simulated' ? (
            <div className="flex items-center gap-2 text-sm font-semibold text-ss-accent-text">
              <Hand className="w-4 h-4 shrink-0" aria-hidden="true" />
              <span className="whitespace-nowrap">Demo Hand Simulator</span>
              <span className="text-ss-ink-muted font-normal" aria-hidden="true">·</span>
              <span className="text-xs font-medium text-ss-ink-muted">
                Synthetic 21-point feed
              </span>
            </div>
          ) : (
            <div className="flex items-center gap-2 text-sm font-semibold text-ss-ink">
              <ShieldCheck className="w-4 h-4 text-ss-accent-text shrink-0" aria-hidden="true" />
              <span>On-Device Camera</span>
            </div>
          )}
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {language === 'ASL' && onChangeRecognitionMode && (
            <div
              data-testid="recognition-mode-toggle"
              role="group"
              aria-label="ASL recognition mode"
              className="inline-flex p-0.5 rounded-xl bg-ss-subtle border border-ss-border"
            >
              {(['letters', 'words'] as const).map((mode) => {
                const active = recognitionMode === mode;
                return (
                  <button
                    key={mode}
                    type="button"
                    data-testid={`recognition-mode-${mode}`}
                    aria-pressed={active}
                    onClick={() => onChangeRecognitionMode(mode)}
                    className={`min-h-[36px] px-2.5 rounded-lg text-xs font-semibold transition-colors whitespace-nowrap ${
                      active
                        ? 'bg-ss-accent text-ss-on-accent'
                        : 'text-ss-ink-muted hover:text-ss-ink'
                    }`}
                  >
                    {mode === 'letters' ? 'Letters' : 'Words'}
                  </button>
                );
              })}
            </div>
          )}

          {isLive && (
            <button
              type="button"
              onClick={onToggleSkeleton}
              aria-pressed={showSkeleton}
              aria-label={showSkeleton ? 'Hide hand skeleton overlay' : 'Show hand skeleton overlay'}
              className="inline-flex items-center gap-1.5 min-h-[40px] px-3 rounded-xl border border-ss-control bg-ss-raised text-xs font-semibold text-ss-ink hover:bg-ss-hover transition-colors whitespace-nowrap shrink-0"
            >
              {showSkeleton ? <Eye className="w-4 h-4" /> : <EyeOff className="w-4 h-4" />}
              <span>Skeleton</span>
            </button>
          )}

          {cameraState === 'active' && (
            <button
              type="button"
              onClick={onSwitchCamera}
              aria-label="Switch between front and back camera"
              className="inline-flex items-center gap-1.5 min-h-[40px] px-3 rounded-xl border border-ss-control bg-ss-raised text-xs font-semibold text-ss-ink hover:bg-ss-hover transition-colors whitespace-nowrap shrink-0"
            >
              <SwitchCamera className="w-4 h-4" />
              <span className="hidden sm:inline">{facingMode === 'user' ? 'Back Cam' : 'Front Cam'}</span>
            </button>
          )}

          {(isLive || cameraState === 'starting') && (
            <button
              type="button"
              onClick={onStopCamera}
              className="inline-flex items-center gap-1.5 min-h-[40px] px-3.5 rounded-xl bg-ss-error-solid hover:bg-ss-error-solid-hover text-ss-on-error text-xs font-semibold transition-colors whitespace-nowrap shrink-0"
            >
              <CameraOff className="w-4 h-4" />
              <span>
                {cameraState === 'active'
                  ? 'Stop Camera'
                  : cameraState === 'starting'
                    ? 'Cancel'
                    : 'Stop Demo'}
              </span>
            </button>
          )}
        </div>
      </div>

      {/* Non-intrusive Performance Fallback Notice (Stage 1.2) */}
      {isLive && performanceMode !== 'full' && !performanceNoticeDismissed && (
        <div
          role="status"
          data-testid="performance-fallback-notice"
          className="px-4 py-2 border-b border-ss-warning-border bg-ss-warning-bg flex flex-wrap items-center justify-between gap-2 text-xs text-ss-warning-text"
        >
          <div className="flex items-center gap-2 min-w-0">
            <Gauge className="w-4 h-4 text-ss-warning shrink-0" aria-hidden="true" />
            <span>
              Performance mode active ({perfLabel}) to keep tracking smooth.
            </span>
          </div>
          <div className="flex items-center gap-2 shrink-0">
            <button
              type="button"
              onClick={onRestoreFullPerformance}
              className="font-semibold text-ss-warning-text underline hover:opacity-80 whitespace-nowrap"
            >
              Restore Full
            </button>
            <button
              type="button"
              onClick={onDismissPerformanceNotice}
              aria-label="Dismiss performance notice"
              className="p-1 rounded hover:bg-ss-hover"
            >
              <X className="w-3.5 h-3.5" />
            </button>
          </div>
        </div>
      )}

      {/* Stage 3: Live No-Hand Detection Guidance after N seconds without a tracked hand */}
      {cameraState === 'active' &&
        trackerStatus === 'ready' &&
        handsDetected === 0 &&
        noHandSeconds >= noHandGuidanceDelaySeconds && (
          <div
            role="status"
            aria-live="polite"
            data-testid="no-hand-guidance"
            className="px-4 py-2.5 border-b border-ss-warning-border bg-ss-warning-bg flex items-center gap-2 text-xs font-medium text-ss-warning-text"
          >
            <Hand className="w-4 h-4 text-ss-warning shrink-0" aria-hidden="true" />
            <span>
              No hand detected for {Math.floor(noHandSeconds)}s — move your hand into frame, add
              light, or move the phone further away so your whole hand and wrist are visible.
            </span>
          </div>
        )}

      {/* Main viewport container */}
      <div
        data-testid="camera-viewport"
        className={getCameraViewportClassName(isLive)}
      >
        <video
          ref={videoRef}
          playsInline
          muted
          autoPlay
          className={`absolute inset-0 w-full h-full object-cover transition-opacity duration-200 ${
            cameraState === 'active' ? 'opacity-100' : 'opacity-0 pointer-events-none'
          } ${shouldMirror ? '-scale-x-100' : ''}`}
        />

        {cameraState === 'simulated' && (
          <div
            aria-hidden="true"
            className="absolute inset-0 bg-ss-camera"
          />
        )}

        <canvas
          ref={canvasRef}
          data-testid="landmark-canvas"
          width={640}
          height={480}
          className={`absolute inset-0 w-full h-full object-cover pointer-events-none ${
            isLive && showSkeleton ? 'opacity-100' : 'opacity-0'
          }`}
        />

        {/* Stage 3.4: On-screen target framing box & live distance/edge/lighting cues (no video stored) */}
        {cameraState === 'active' && trackerStatus === 'ready' && framingGuidance?.showTargetBox && (
          <div
            data-testid="framing-target-overlay"
            aria-hidden="true"
            className="pointer-events-none absolute inset-0 z-10 flex flex-col items-center justify-center p-6 pb-20"
          >
            <div
              data-testid="framing-target-box"
              className="w-[62%] max-w-[260px] aspect-square rounded-2xl border-2 border-dashed border-ss-camera-accent/80 bg-ss-camera/15"
            />
          </div>
        )}
        {cameraState === 'active' && trackerStatus === 'ready' && framingGuidance?.message && (
          <div
            role="status"
            aria-live="polite"
            data-testid="framing-guidance-cue"
            className="pointer-events-none absolute top-3 inset-x-3 z-10 flex justify-center"
          >
            <div className="max-w-sm rounded-xl border border-ss-camera-border bg-ss-camera-scrim px-3 py-1.5 text-center text-xs font-semibold text-ss-camera-ink">
              <div>{framingGuidance.message}</div>
              {framingGuidance.secondaryTip && (
                <div className="mt-0.5 text-[11px] font-normal text-ss-camera-muted">
                  {framingGuidance.secondaryTip}
                </div>
              )}
            </div>
          </div>
        )}

        {/* Pre-permission privacy consent screen */}
        {cameraState === 'consent' && (
          <div
            data-testid="camera-consent-card"
            className="relative z-10 w-full max-w-md mx-auto sm:my-auto px-4 py-3 sm:px-6 sm:py-8 text-center"
          >
            <div
              data-testid="camera-consent-icon"
              className="hidden min-[380px]:flex mx-auto mb-2.5 sm:mb-4 h-10 w-10 sm:h-14 sm:w-14 items-center justify-center rounded-2xl border border-ss-camera-border bg-ss-camera-panel text-ss-camera-accent shrink-0"
            >
              <Camera className="w-5 h-5 sm:w-7 sm:h-7" aria-hidden="true" />
            </div>
            <h2
              data-testid="camera-consent-heading"
              className="text-base sm:text-2xl font-bold text-ss-camera-ink text-balance"
            >
              Ready to read your hand signs
            </h2>
            <p
              data-testid="camera-consent-description"
              className="mt-1 sm:mt-2.5 text-xs sm:text-base leading-snug sm:leading-relaxed text-ss-camera-muted"
            >
              SignSpeak needs your camera to read your hand signs. Video never leaves your device.
            </p>
            <div className="mt-3 sm:mt-6 flex flex-col sm:flex-row items-center justify-center gap-2 sm:gap-3">
              <button
                type="button"
                onClick={onStartCamera}
                className="w-full sm:w-auto min-h-[46px] sm:min-h-[48px] px-5 sm:px-6 py-2.5 sm:py-3 rounded-xl bg-ss-camera-accent hover:bg-ss-camera-accent-hover active:bg-ss-camera-accent-pressed text-ss-camera-on-accent font-semibold text-sm inline-flex items-center justify-center gap-2 transition-colors whitespace-nowrap"
              >
                <Camera className="w-4 h-4 shrink-0" aria-hidden="true" />
                <span>Start Camera</span>
              </button>
              <button
                type="button"
                onClick={onStartSimulator}
                className="w-full sm:w-auto min-h-[46px] sm:min-h-[48px] px-5 py-2.5 sm:py-3 rounded-xl border border-ss-camera-border bg-ss-camera-panel hover:bg-ss-camera-panel-hover text-ss-camera-ink font-semibold text-sm inline-flex items-center justify-center gap-2 transition-colors whitespace-nowrap"
              >
                <Sparkles className="w-4 h-4 text-ss-camera-accent shrink-0" aria-hidden="true" />
                <span>Try Interactive Demo</span>
              </button>
            </div>
            <p
              data-testid="camera-consent-privacy"
              className="mt-2.5 sm:mt-4 text-[11px] sm:text-xs leading-relaxed text-ss-camera-muted"
            >
              Self-hosted MediaPipe WebAssembly, TensorFlow.js &amp; fonts · Works offline after install
            </p>
          </div>
        )}

        {/* Starting camera spinner */}
        {cameraState === 'starting' && (
          <div className="relative z-10 w-full max-w-md mx-auto my-auto text-center px-6 py-8">
            <RefreshCw className="w-8 h-8 text-ss-camera-accent animate-spin mx-auto mb-3" aria-hidden="true" />
            <p className="text-base font-semibold text-ss-camera-ink">Requesting camera access...</p>
            <p className="mt-1 text-xs text-ss-camera-muted">
              Approve the browser camera prompt to begin tracking. Video stays on your device.
            </p>
            <div className="mt-4">
              <button
                type="button"
                onClick={onStopCamera}
                className="min-h-[44px] px-5 py-2.5 rounded-xl border border-ss-camera-border bg-ss-camera-panel hover:bg-ss-camera-panel-hover text-ss-camera-ink font-semibold text-sm inline-flex items-center justify-center gap-2 transition-colors whitespace-nowrap"
              >
                <CameraOff className="w-4 h-4" aria-hidden="true" />
                <span>Cancel</span>
              </button>
            </div>
          </div>
        )}

        {/* Camera paused after backgrounding / tab hidden */}
        {cameraState === 'paused' && (
          <div
            role="status"
            data-testid="camera-paused-card"
            className="relative z-10 w-full max-w-md mx-auto my-auto px-5 py-6 sm:px-6 sm:py-8 text-center"
          >
            <div className="mx-auto mb-3.5 flex h-12 w-12 items-center justify-center rounded-2xl border border-ss-camera-border bg-ss-camera-panel text-ss-camera-accent">
              <CameraOff className="w-6 h-6" aria-hidden="true" />
            </div>
            <h2 className="text-lg sm:text-xl font-bold text-ss-camera-ink">
              Camera paused, tap to resume
            </h2>
            <p className="mt-2 text-sm text-ss-camera-muted leading-relaxed">
              Your camera was released while this tab was in the background to protect battery and privacy. Video never leaves your device.
            </p>
            <div className="mt-5 flex flex-col sm:flex-row items-center justify-center gap-2.5 sm:gap-3">
              <button
                type="button"
                data-testid="resume-camera-btn"
                onClick={onStartCamera}
                className="w-full sm:w-auto min-h-[44px] px-5 py-2.5 rounded-xl bg-ss-camera-accent hover:bg-ss-camera-accent-hover active:bg-ss-camera-accent-pressed text-ss-camera-on-accent font-semibold text-sm inline-flex items-center justify-center gap-2 transition-colors whitespace-nowrap"
              >
                <Camera className="w-4 h-4" aria-hidden="true" />
                <span>Resume Camera</span>
              </button>
              <button
                type="button"
                onClick={onStartSimulator}
                className="w-full sm:w-auto min-h-[44px] px-5 py-2.5 rounded-xl border border-ss-camera-border bg-ss-camera-panel hover:bg-ss-camera-panel-hover text-ss-camera-ink font-semibold text-sm inline-flex items-center justify-center gap-2 transition-colors whitespace-nowrap"
              >
                <Hand className="w-4 h-4" aria-hidden="true" />
                <span>Use Demo Simulator</span>
              </button>
            </div>
          </div>
        )}

        {/* Friendly error state */}
        {cameraState === 'error' && errorInfo && (
          <div
            role="alert"
            className="relative z-10 w-full max-w-md mx-auto my-auto px-5 py-6 sm:px-6 sm:py-8 text-center"
          >
            <div className="mx-auto mb-3.5 flex h-12 w-12 items-center justify-center rounded-2xl border border-ss-camera-error/60 bg-ss-camera-error-bg text-ss-camera-error">
              <AlertCircle className="w-6 h-6" aria-hidden="true" />
            </div>
            <h2 className="text-lg sm:text-xl font-bold text-ss-camera-ink">{errorInfo.title}</h2>
            <p className="mt-2 text-sm text-ss-camera-muted leading-relaxed">{errorInfo.message}</p>
            <p className="mt-2 text-xs text-ss-camera-muted leading-relaxed">{errorInfo.actionHint}</p>
            <div className="mt-5 flex flex-col sm:flex-row items-center justify-center gap-2.5 sm:gap-3">
              <button
                type="button"
                onClick={onStartCamera}
                className="w-full sm:w-auto min-h-[44px] px-5 py-2.5 rounded-xl bg-ss-camera-accent hover:bg-ss-camera-accent-hover active:bg-ss-camera-accent-pressed text-ss-camera-on-accent font-semibold text-sm inline-flex items-center justify-center gap-2 transition-colors whitespace-nowrap"
              >
                <RefreshCw className="w-4 h-4" aria-hidden="true" />
                <span>Retry Camera</span>
              </button>
              <button
                type="button"
                onClick={onStartSimulator}
                className="w-full sm:w-auto min-h-[44px] px-5 py-2.5 rounded-xl border border-ss-camera-border bg-ss-camera-panel hover:bg-ss-camera-panel-hover text-ss-camera-ink font-semibold text-sm inline-flex items-center justify-center gap-2 transition-colors whitespace-nowrap"
              >
                <Hand className="w-4 h-4" aria-hidden="true" />
                <span>Use Demo Simulator</span>
              </button>
            </div>
          </div>
        )}

        {/* Solid translucent navy bottom scrim showing live recognition candidate + hold-progress ring & bar */}
        {isLive && (() => {
          const isAdjusting = debugMetrics.adjustingDuringHold || debugMetrics.velocityBlocked;
          const clampedProgress = Math.max(0, Math.min(1, stabilityProgress));
          const ringRadius = 18;
          const ringCircumference = 2 * Math.PI * ringRadius;
          const ringOffset = ringCircumference * (1 - clampedProgress);
          const presetLabel =
            readingSpeedPreset === 'careful'
              ? 'Careful'
              : readingSpeedPreset === 'balanced'
                ? 'Balanced'
                : readingSpeedPreset === 'fast'
                  ? 'Fast'
                  : 'Custom';
          const holdSecondsText =
            debugMetrics.requiredHoldMs > 0
              ? `${(debugMetrics.holdMs / 1000).toFixed(1)}s / ${(debugMetrics.requiredHoldMs / 1000).toFixed(1)}s`
              : `${Math.round(clampedProgress * 100)}%`;

          return (
            <div className="absolute inset-x-0 bottom-0 z-10 bg-ss-camera-scrim border-t border-ss-camera-border px-4 py-3">
              <div className="flex items-end justify-between gap-4">
                <div className="min-w-0">
                  <p className="text-xs font-medium text-ss-camera-muted">
                    {islUnavailableMessage
                      ? islUnavailableMessage
                      : isAdjusting
                        ? 'Adjusting, hold steady'
                        : candidateLabel
                          ? candidateChipReason === 'confusable-margin'
                            ? 'Close handshape — hold steady or tap below'
                            : candidateChipReason === 'low-agreement'
                              ? 'Mixed frames — hold steady or tap below'
                              : rankedCandidateChips.length > 0
                                ? 'Uncertain — tap a candidate below'
                                : 'Detected Sign'
                          : 'Show hand in frame'}
                  </p>
                  <div className="flex flex-wrap items-baseline gap-2 mt-0.5">
                    <span
                      data-testid="live-candidate-label"
                      className="text-2xl sm:text-3xl font-extrabold text-ss-camera-ink tracking-tight"
                    >
                      {islUnavailableMessage ? '—' : (candidateLabel ?? '—')}
                    </span>
                    {!islUnavailableMessage && candidateLabel && (
                      <span className="font-mono text-sm font-medium text-ss-camera-accent tabular-nums">
                        {Math.round(candidateConfidence * 100)}%
                      </span>
                    )}
                    {activeClassifierLabel && !islUnavailableMessage && (
                      <span
                        data-testid="live-classifier-source"
                        className={`text-[11px] font-semibold px-1.5 py-0.5 rounded border ${
                          isFallbackClassifier
                            ? 'text-ss-camera-error border-ss-camera-error/70 bg-ss-camera-error-bg'
                            : 'text-ss-camera-muted border-ss-camera-border bg-ss-camera-panel'
                        }`}
                      >
                        {activeClassifierLabel}
                      </span>
                    )}
                    {showIslUnreviewedCandidate && (
                      <span
                        data-testid="live-candidate-unreviewed-tag"
                        className="text-[11px] font-semibold uppercase tracking-wide text-ss-camera-warning border border-ss-camera-warning/70 bg-ss-camera-warning-bg px-1.5 py-0.5 rounded"
                      >
                        {ISL_UNREVIEWED_TAG}
                      </span>
                    )}
                    {showExperimentalDynamicCandidate && (
                      <span
                        data-testid="live-candidate-experimental-tag"
                        className="text-[11px] font-semibold uppercase tracking-wide text-ss-camera-warning border border-ss-camera-warning/70 bg-ss-camera-warning-bg px-1.5 py-0.5 rounded"
                      >
                        {EXPERIMENTAL_DYNAMIC_TAG}
                      </span>
                    )}
                  </div>
                </div>

                <div className="flex items-center gap-3 shrink-0">
                  {/* Visible circular hold-progress ring (brand Teal, Amber when adjusting) */}
                  <div
                    data-testid="hold-progress-ring"
                    aria-label={`Hold progress ${Math.round(clampedProgress * 100)} percent`}
                    className="relative h-11 w-11 shrink-0 flex items-center justify-center"
                  >
                    <svg className="h-11 w-11 -rotate-90" viewBox="0 0 44 44" aria-hidden="true">
                      <circle
                        cx="22"
                        cy="22"
                        r={ringRadius}
                        fill="none"
                        stroke="rgba(194, 208, 224, 0.28)"
                        strokeWidth="4"
                      />
                      <circle
                        cx="22"
                        cy="22"
                        r={ringRadius}
                        fill="none"
                        stroke="currentColor"
                        strokeWidth="4"
                        strokeLinecap="round"
                        strokeDasharray={ringCircumference}
                        strokeDashoffset={ringOffset}
                        className={`transition-[stroke-dashoffset] duration-75 ${
                          isAdjusting ? 'text-ss-camera-warning' : 'text-ss-camera-accent'
                        }`}
                      />
                    </svg>
                    <span className="absolute font-mono text-[10px] font-bold text-ss-camera-ink tabular-nums">
                      {Math.round(clampedProgress * 100)}%
                    </span>
                  </div>

                  {/* Hold status text + horizontal bar */}
                  <div className="w-36 sm:w-48">
                    <div className="flex items-center justify-between gap-2 text-[11px] font-semibold mb-1">
                      <span
                        data-testid="stability-hold-label"
                        className={isAdjusting ? 'text-ss-camera-warning' : 'text-ss-camera-ink'}
                      >
                        {isAdjusting
                          ? 'Adjusting, hold steady'
                          : debugMetrics.awaitingPoseExit
                            ? 'Move hand to repeat'
                            : isConfusableCandidate
                              ? `Hold steady (1.5×)`
                              : `Hold steady · ${presetLabel}`}
                      </span>
                    </div>
                    <div
                      data-testid="hold-progress-bar"
                      className="h-2 w-full rounded-full bg-ss-camera-panel border border-ss-camera-border overflow-hidden"
                    >
                      <div
                        className={`h-full transition-[width] duration-75 ${
                          isAdjusting ? 'bg-ss-camera-warning' : 'bg-ss-camera-accent'
                        }`}
                        style={{ width: `${Math.round(clampedProgress * 100)}%` }}
                      />
                    </div>
                    <div className="mt-1 flex items-center justify-between text-[10px] font-mono text-ss-camera-muted tabular-nums">
                      <span>{holdSecondsText}</span>
                      {debugMetrics.top1Agreement > 0 && (
                        <span>{Math.round(debugMetrics.top1Agreement * 100)}% agree</span>
                      )}
                    </div>
                  </div>
                </div>
              </div>
            </div>
          );
        })()}
      </div>

      {/* Stage 3 (J/Z): Experimental Dynamic Letter Confirmation Tap Bar (never auto-spoken) */}
      {isLive && language === 'ASL' && pendingExperimentalLetter && onConfirmExperimentalLetter && (
        <div
          role="status"
          aria-live="polite"
          data-testid="experimental-letter-confirm-bar"
          className="px-4 py-2.5 border-t border-ss-warning-border bg-ss-warning-bg flex flex-wrap items-center justify-between gap-2.5"
        >
          <div className="flex flex-wrap items-center gap-2 text-xs text-ss-warning-text">
            <span className="font-bold">
              Motion heuristic detected “{pendingExperimentalLetter.label}”
            </span>
            <span className="text-[10px] font-semibold uppercase tracking-wide text-ss-warning-text border border-ss-warning-border bg-ss-raised px-1.5 py-0.5 rounded">
              {EXPERIMENTAL_DYNAMIC_TAG}
            </span>
            <span>
              Tap to add (never auto-spoken)
            </span>
          </div>
          <div className="flex items-center gap-2">
            <button
              type="button"
              data-testid="confirm-experimental-letter-btn"
              onClick={() => onConfirmExperimentalLetter(pendingExperimentalLetter.label)}
              className="min-h-[38px] px-3.5 rounded-xl bg-ss-warning hover:bg-ss-warning-hover text-ss-on-warning text-xs font-bold whitespace-nowrap transition-colors"
            >
              Add {pendingExperimentalLetter.label} ({EXPERIMENTAL_DYNAMIC_TAG})
            </button>
            {onDismissExperimentalLetter && (
              <button
                type="button"
                data-testid="dismiss-experimental-letter-btn"
                onClick={onDismissExperimentalLetter}
                className="min-h-[38px] px-3 rounded-xl border border-ss-warning-border bg-ss-raised text-ss-warning-text hover:bg-ss-hover text-xs font-semibold whitespace-nowrap"
              >
                Dismiss
              </button>
            )}
          </div>
        </div>
      )}

      {/* Stage 3: Confusable-Pair & Low-Confidence Top-3 Candidate Disambiguation Chips */}
      {isLive && rankedCandidateChips.length > 0 && (
        <div
          data-testid="low-confidence-candidates"
          data-reason={candidateChipReason}
          className="px-4 py-2.5 border-t border-ss-accent-border bg-ss-accent-subtle flex flex-wrap items-center justify-between gap-2"
        >
          <span className="text-xs font-semibold text-ss-ink">
            {candidateChipReason === 'confusable-margin'
              ? `Similar handshapes${candidateGroupName ? ` (${candidateGroupName})` : ''} — tap to confirm:`
              : candidateChipReason === 'low-agreement'
                ? 'Frames did not agree — tap the right sign:'
                : candidateChipReason === 'low-confidence'
                  ? 'Low confidence — tap if correct:'
                  : 'Tap to insert, or keep holding:'}
          </span>
          <div className="flex flex-wrap items-center gap-2">
            {rankedCandidateChips.slice(0, 3).map((cand) => (
              <button
                key={cand.label}
                type="button"
                onClick={() => onPickCandidate(cand.label)}
                aria-label={`Insert candidate ${cand.label} (${Math.round(cand.confidence * 100)} percent)${cand.suggestedWord ? `, completes ${cand.suggestedWord}` : ''}`}
                className="min-h-[40px] px-3.5 rounded-xl bg-ss-raised border border-ss-accent-border hover:bg-ss-accent hover:text-ss-on-accent text-sm font-bold text-ss-ink inline-flex items-center gap-2 transition-colors whitespace-nowrap group"
              >
                <span>{cand.label}</span>
                <span className="font-mono text-xs font-medium opacity-80 tabular-nums">
                  {Math.round(cand.confidence * 100)}%
                </span>
                {language === 'ISL' && isIslOutputUnreviewed(cand.label) && (
                  <span className="text-[10px] font-semibold uppercase tracking-wide text-ss-warning-text group-hover:text-current">
                    {ISL_UNREVIEWED_TAG}
                  </span>
                )}
                {language === 'ASL' && isExperimentalDynamicLetter(cand.label, 'ASL') && (
                  <span className="text-[10px] font-semibold uppercase tracking-wide text-ss-warning-text group-hover:text-current">
                    {EXPERIMENTAL_DYNAMIC_TAG}
                  </span>
                )}
                {cand.suggestedWord && (
                  <span className="text-[11px] font-semibold text-ss-accent-text group-hover:text-current">
                    → {cand.suggestedWord}
                  </span>
                )}
              </button>
            ))}
            {showAYCalibrateTip && onOpenCalibrate && (
              <button
                type="button"
                data-testid="ay-calibrate-tip-btn"
                onClick={onOpenCalibrate}
                className="min-h-[40px] px-3 rounded-xl border border-ss-accent-border bg-ss-raised text-xs font-semibold text-ss-accent-text hover:underline whitespace-nowrap"
              >
                Confusing A/Y? Calibrate for me
              </button>
            )}
          </div>
        </div>
      )}

      {/* Interactive Demo Sign Selector bar (only visible in Demo Simulator mode) */}
      {cameraState === 'simulated' && (
        <div className="px-4 py-3 border-t border-ss-border bg-ss-subtle space-y-2.5">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <label
              htmlFor="simulator-sign-select"
              className="text-xs font-semibold text-ss-ink-secondary"
            >
              Simulate a sign gesture (feeds real 21-point landmarks into recognizer):
            </label>
            <button
              type="button"
              onClick={onStartCamera}
              className="text-xs font-semibold text-ss-accent-text hover:underline whitespace-nowrap"
            >
              Switch to Real Camera
            </button>
          </div>
          <div className="flex flex-wrap items-center gap-1.5">
            {BASIC_WORDS.map((word) => (
              <button
                key={word}
                type="button"
                onClick={() => onChangeSimulatedSign(word)}
                className={`min-h-[36px] px-3 py-1 rounded-lg text-xs font-semibold transition-colors whitespace-nowrap ${
                  simulatedSign === word
                    ? 'bg-ss-accent text-ss-on-accent'
                    : 'bg-ss-raised border border-ss-control text-ss-ink hover:bg-ss-hover'
                }`}
              >
                {word}
              </button>
            ))}
            <select
              id="simulator-sign-select"
              value={simulatedSign}
              onChange={(e) => onChangeSimulatedSign(e.target.value)}
              aria-label="Choose simulated ASL letter or word"
              className="min-h-[36px] px-2.5 rounded-lg border border-ss-control bg-ss-raised text-xs font-semibold text-ss-ink"
            >
              <optgroup label="ASL Alphabet A–Z">
                {ASL_LETTERS.map((l) => (
                  <option key={l} value={l}>
                    Letter {l}
                    {l === 'J' || l === 'Z' ? ' (Dynamic · experimental)' : ''}
                  </option>
                ))}
              </optgroup>
              <optgroup label="Basic Words (Words mode)">
                {BASIC_WORDS.map((w) => (
                  <option key={w} value={w}>{w}</option>
                ))}
              </optgroup>
            </select>
          </div>

          <div className="flex flex-wrap items-center justify-between gap-2 pt-1 border-t border-ss-border">
            <div className="flex flex-wrap items-center gap-2 text-xs">
              {onChangeSimulatedHand && (
                <div role="group" aria-label="Simulated hand side" className="inline-flex rounded-lg border border-ss-control overflow-hidden">
                  {(['Right', 'Left'] as const).map((hand) => (
                    <button
                      key={hand}
                      type="button"
                      data-testid={`sim-hand-${hand.toLowerCase()}`}
                      aria-pressed={simulatedHand === hand}
                      onClick={() => onChangeSimulatedHand(hand)}
                      className={`min-h-[32px] px-2.5 text-xs font-semibold transition-colors ${
                        simulatedHand === hand
                          ? 'bg-ss-accent text-ss-on-accent'
                          : 'bg-ss-raised text-ss-ink-secondary hover:bg-ss-hover'
                      }`}
                    >
                      {hand} Hand
                    </button>
                  ))}
                </div>
              )}

              {onChangeSimulatedCameraFacing && (
                <div role="group" aria-label="Simulated camera facing" className="inline-flex rounded-lg border border-ss-control overflow-hidden">
                  {([
                    { id: 'user', label: 'Front Cam' },
                    { id: 'environment', label: 'Back Cam' },
                  ] as const).map((cam) => (
                    <button
                      key={cam.id}
                      type="button"
                      data-testid={`sim-cam-${cam.id}`}
                      aria-pressed={simulatedCameraFacing === cam.id}
                      onClick={() => onChangeSimulatedCameraFacing(cam.id)}
                      className={`min-h-[32px] px-2.5 text-xs font-semibold transition-colors ${
                        simulatedCameraFacing === cam.id
                          ? 'bg-ss-accent text-ss-on-accent'
                          : 'bg-ss-raised text-ss-ink-secondary hover:bg-ss-hover'
                      }`}
                    >
                      {cam.label}
                    </button>
                  ))}
                </div>
              )}
            </div>

            {language === 'ASL' && recognitionMode === 'letters' && (BASIC_WORDS as readonly string[]).includes(simulatedSign) && (
              <span className="text-[11px] font-medium text-ss-warning-text">
                Word gestures stay silent in Letters mode — switch to Words mode above to test words.
              </span>
            )}
          </div>
        </div>
      )}

      {/* Stage 1.3: Enhanced Hidden-by-Default Debug Panel */}
      {showDebug && (
        <div
          data-testid="debug-panel"
          className="px-4 py-3 border-t border-ss-camera-border bg-ss-camera text-ss-camera-ink font-mono text-xs space-y-2.5"
        >
          <div className="grid grid-cols-2 gap-x-4 gap-y-2.5">
            <div className="min-w-0">
              <div className="text-ss-camera-muted">FPS / Latency</div>
              <div className="mt-0.5 text-sm font-semibold text-ss-camera-ink tabular-nums truncate">
                {debugMetrics.fps.toFixed(1)} fps · {debugMetrics.inferenceMs.toFixed(1)} ms
              </div>
            </div>
            <div className="min-w-0">
              <div className="text-ss-camera-muted">Frame Confidence</div>
              <div className="mt-0.5 text-sm font-semibold text-ss-camera-accent tabular-nums truncate">
                {debugMetrics.rawLabel || '—'} ({Math.round(debugMetrics.rawConfidence * 100)}%)
              </div>
            </div>
            <div className="min-w-0">
              <div className="text-ss-camera-muted">Velocity / Agreement / Gate</div>
              <div className="mt-0.5 text-sm font-semibold text-ss-camera-ink tabular-nums truncate">
                {debugMetrics.handVelocity.toFixed(2)} pw/s ·{' '}
                {Math.round(debugMetrics.top1Agreement * 100)}% agree ·{' '}
                {debugMetrics.adjustingDuringHold || debugMetrics.velocityBlocked
                  ? 'adjusting'
                  : debugMetrics.awaitingPoseExit
                    ? 'pose-exit'
                    : 'still'}
              </div>
            </div>
            <div className="min-w-0">
              <div className="text-ss-camera-muted">Engine / Window</div>
              <div className="mt-0.5 text-sm font-semibold text-ss-camera-success truncate">
                {debugMetrics.source === 'builtin-dynamic'
                  ? 'heuristic (J/Z/words)'
                  : debugMetrics.source}
                {debugMetrics.source === 'bundled-static' && debugMetrics.bundledModelVersion
                  ? ` v${debugMetrics.bundledModelVersion}`
                  : ''}{' '}
                · {debugMetrics.windowFill}/{debugMetrics.windowCapacity}
              </div>
            </div>
          </div>

          <div className="pt-2 border-t border-ss-camera-border flex flex-wrap items-center gap-x-4 gap-y-1 text-[11px]">
            <span className="text-ss-camera-muted">Top-3 Candidates:</span>
            {debugMetrics.topCandidates.length > 0 ? (
              debugMetrics.topCandidates.slice(0, 3).map((c, idx) => (
                <span key={`${c.label}-${idx}`} className="tabular-nums text-ss-camera-ink">
                  #{idx + 1} <strong className="text-ss-camera-accent">{c.label}</strong>{' '}
                  {(c.confidence * 100).toFixed(1)}%
                </span>
              ))
            ) : (
              <span className="text-ss-camera-muted">None</span>
            )}
          </div>

          {/* Stage 1: Debug Raw Mode side-by-side comparison (raw per-frame top-3 vs gated pipeline) */}
          {showRawMode && (
            <div
              data-testid="raw-mode-comparison"
              className="pt-2 border-t border-ss-camera-border grid grid-cols-1 sm:grid-cols-2 gap-2.5 text-[11px]"
            >
              <div className="rounded-lg border border-ss-camera-border bg-ss-camera-panel p-2 space-y-1">
                <div className="font-bold text-ss-camera-accent uppercase tracking-wide text-[10px]">
                  Raw Classifier (ungated frame)
                </div>
                {debugMetrics.rawTopCandidates.length > 0 ? (
                  <div className="flex flex-wrap gap-x-3 gap-y-0.5 tabular-nums text-ss-camera-ink">
                    {debugMetrics.rawTopCandidates.slice(0, 3).map((c, idx) => (
                      <span key={`raw-${c.label}-${idx}`}>
                        #{idx + 1} <strong className="text-ss-camera-accent">{c.label}</strong>{' '}
                        {(c.confidence * 100).toFixed(0)}%
                      </span>
                    ))}
                  </div>
                ) : (
                  <div className="text-ss-camera-muted">No raw prediction</div>
                )}
                <div className="text-ss-camera-muted">
                  Source: {debugMetrics.source}
                </div>
              </div>

              <div className="rounded-lg border border-ss-camera-border bg-ss-camera-panel p-2 space-y-1">
                <div className="font-bold text-ss-camera-ink uppercase tracking-wide text-[10px]">
                  Gated Pipeline (TemporalSmoother)
                </div>
                <div className="tabular-nums text-ss-camera-ink">
                  Gate:{' '}
                  <strong className="text-ss-camera-warning">
                    {debugMetrics.gatedStatusReason}
                  </strong>
                </div>
                <div className="tabular-nums text-ss-camera-muted">
                  Last commit:{' '}
                  <strong className="text-ss-camera-success">
                    {debugMetrics.gatedLastCommitted ?? '—'}
                  </strong>{' '}
                  · {Math.round(debugMetrics.holdMs)}/{Math.round(debugMetrics.requiredHoldMs)}ms
                </div>
              </div>
            </div>
          )}

          {/* Opt-in on-device diagnostics (off by default; zero video/images stored) */}
          <div className="pt-2 border-t border-ss-camera-border flex flex-wrap items-center gap-2 text-[11px]">
            {onToggleRawMode && (
              <button
                type="button"
                data-testid="debug-raw-mode-btn"
                aria-pressed={showRawMode}
                onClick={onToggleRawMode}
                className={`min-h-[32px] px-2.5 rounded-lg border font-semibold transition-colors ${
                  showRawMode
                    ? 'border-ss-camera-accent bg-ss-camera-accent text-ss-camera-on-accent'
                    : 'border-ss-camera-border bg-ss-camera-panel text-ss-camera-ink hover:bg-ss-camera-panel-hover'
                }`}
              >
                Raw Mode: {showRawMode ? 'ON' : 'OFF'}
              </button>
            )}

            {onToggleDebugTrace && (
              <button
                type="button"
                data-testid="debug-trace-toggle-btn"
                aria-pressed={enableDebugTrace}
                onClick={onToggleDebugTrace}
                className={`min-h-[32px] px-2.5 rounded-lg border font-semibold transition-colors ${
                  enableDebugTrace
                    ? 'border-ss-camera-success bg-ss-camera-success-bg text-ss-camera-success'
                    : 'border-ss-camera-border bg-ss-camera-panel text-ss-camera-ink hover:bg-ss-camera-panel-hover'
                }`}
              >
                Trace: {enableDebugTrace ? `ON (${debugTraceCount}f)` : 'OFF'}
              </button>
            )}

            {onExportDebugTrace && (
              <button
                type="button"
                data-testid="debug-trace-export-btn"
                disabled={debugTraceCount === 0}
                onClick={onExportDebugTrace}
                className="min-h-[32px] px-2.5 rounded-lg border border-ss-camera-border bg-ss-camera-panel text-ss-camera-ink hover:bg-ss-camera-panel-hover disabled:opacity-45 inline-flex items-center gap-1.5 font-semibold"
              >
                <Download className="w-3.5 h-3.5" aria-hidden="true" />
                <span>Export JSON</span>
              </button>
            )}

            {onClearDebugTrace && debugTraceCount > 0 && (
              <button
                type="button"
                onClick={onClearDebugTrace}
                className="min-h-[32px] px-2.5 rounded-lg border border-ss-camera-border bg-ss-camera-panel text-ss-camera-ink hover:bg-ss-camera-panel-hover font-semibold"
              >
                Clear
              </button>
            )}

            {onToggleThumbDebugOverlay && (
              <button
                type="button"
                data-testid="debug-thumb-overlay-btn"
                aria-pressed={showThumbDebugOverlay}
                onClick={onToggleThumbDebugOverlay}
                className={`min-h-[32px] px-2.5 rounded-lg border font-semibold transition-colors ${
                  showThumbDebugOverlay
                    ? 'border-ss-camera-error bg-ss-camera-error-bg text-ss-camera-error'
                    : 'border-ss-camera-border bg-ss-camera-panel text-ss-camera-ink hover:bg-ss-camera-panel-hover'
                }`}
              >
                Thumb Overlay: {showThumbDebugOverlay ? 'ON (raw/smooth)' : 'OFF'}
              </button>
            )}

            {onReplaySequenceFile && (
              <>
                <input
                  ref={replayFileInputRef}
                  type="file"
                  accept="application/json"
                  className="hidden"
                  onChange={(e) => {
                    const file = e.target.files?.[0];
                    if (file) onReplaySequenceFile(file);
                    e.target.value = '';
                  }}
                />
                <button
                  type="button"
                  data-testid="debug-replay-json-btn"
                  onClick={() => replayFileInputRef.current?.click()}
                  className="min-h-[32px] px-2.5 rounded-lg border border-ss-camera-border bg-ss-camera-panel text-ss-camera-ink hover:bg-ss-camera-panel-hover inline-flex items-center gap-1.5 font-semibold"
                >
                  <Upload className="w-3.5 h-3.5" aria-hidden="true" />
                  <span>Replay JSON</span>
                </button>
              </>
            )}
          </div>

          {replaySummary && (
            <div
              data-testid="debug-replay-summary"
              className="rounded-lg border border-ss-camera-border bg-ss-camera-panel px-2.5 py-1.5 text-[11px] text-ss-camera-accent"
            >
              Replay: {replaySummary}
            </div>
          )}
        </div>
      )}
    </section>
  );
};
