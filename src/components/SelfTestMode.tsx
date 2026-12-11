import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  AlertTriangle,
  Camera,
  CameraOff,
  CheckCircle2,
  ClipboardCheck,
  Download,
  Hand,
  Play,
  RefreshCw,
  RotateCcw,
  ShieldCheck,
  Sparkles,
  Trash2,
} from 'lucide-react';
import { CameraState } from '../hooks/useSignCamera';
import { drawHandSkeletonOverlay } from '../ml/handTracker';
import {
  ASL_LETTERS,
  ASL_STATIC_LETTERS,
  ISL_PRIORITY_WORDS,
  Landmark3D,
  RecognitionPrediction,
  SignLanguageCode,
} from '../ml/types';
import {
  EXPERIMENTAL_DYNAMIC_TAG,
  isExperimentalDynamicLetter,
} from '../ml/confusableGroups';
import { ISL_UNREVIEWED_TAG, isIslOutputUnreviewed } from '../ml/islVocabulary';
import {
  SELF_TEST_DISCLAIMER,
  SELF_TEST_WEAK_LETTERS_DISCLAIMER,
  SelfTestAttemptRecord,
  SelfTestPrompt,
  SelfTestRun,
  buildDeviceMetadata,
  createSelfTestDeck,
  deleteSelfTestRun,
  exportSelfTestRunToCsv,
  exportSelfTestRunToJson,
  isSelfTestMatch,
  loadSelfTestRuns,
  saveSelfTestRun,
  summarizeSelfTestRun,
  summarizeWeakLettersForSelfTest,
} from '../ml/selfTest';
import { Stage1VerificationStatus } from '../ml/abComparison';
import { AbComparisonPanel, LiveSmootherSnapshot } from './AbComparisonPanel';

interface SelfTestModeProps {
  language: SignLanguageCode;
  islDynamicWords: readonly string[];
  highContrast: boolean;
  cameraState: CameraState;
  mediaStream: MediaStream | null;
  facingMode: 'user' | 'environment';
  mirrorVideo: boolean;
  showSkeleton: boolean;
  handsDetected: number;
  latestHandsRef: React.RefObject<Landmark3D[][]>;
  latestPrediction: RecognitionPrediction | null;
  simulatedSign: string;
  stage1Status: Stage1VerificationStatus;
  liveSmoother: LiveSmootherSnapshot;
  onApplyAbRunSettings: (params: {
    liveAspectCorrection: boolean;
    readingSpeedPreset: 'balanced' | 'careful';
  }) => void;
  onAbRunActiveChange: (active: boolean) => void;
  onChangeSimulatedSign: (label: string) => void;
  onChangeLanguage: (lang: SignLanguageCode) => void;
  onStartCamera: () => void;
  onStopCamera: () => void;
  onSwitchCamera: () => void;
  onStartSimulator: () => void;
}

type PresetId =
  | 'asl-az'
  | 'asl-static-24'
  | 'asl-quick-5'
  | 'isl-50-words'
  | 'isl-quick-5';

type RunPhase = 'idle' | 'signing' | 'reform' | 'summary';

function triggerDownload(filename: string, content: string, mime: string): void {
  const blob = new Blob([content], { type: mime });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  URL.revokeObjectURL(url);
}

export const SelfTestMode: React.FC<SelfTestModeProps> = ({
  language,
  islDynamicWords,
  highContrast,
  cameraState,
  mediaStream,
  facingMode,
  mirrorVideo,
  showSkeleton,
  handsDetected,
  latestHandsRef,
  latestPrediction,
  simulatedSign,
  stage1Status,
  liveSmoother,
  onApplyAbRunSettings,
  onAbRunActiveChange,
  onChangeSimulatedSign,
  onChangeLanguage,
  onStartCamera,
  onStopCamera,
  onSwitchCamera,
  onStartSimulator,
}) => {
  const [subMode, setSubMode] = useState<'standard' | 'ab'>('standard');
  const [presetId, setPresetId] = useState<PresetId>(() =>
    language === 'ISL' ? 'isl-50-words' : 'asl-az',
  );
  const [attemptsPerLabel, setAttemptsPerLabel] = useState<number>(3);
  const [randomizeOrder, setRandomizeOrder] = useState<boolean>(true);
  const [phase, setPhase] = useState<RunPhase>('idle');

  const [deck, setDeck] = useState<SelfTestPrompt[]>([]);
  const [promptIndex, setPromptIndex] = useState<number>(0);
  const [records, setRecords] = useState<SelfTestAttemptRecord[]>([]);
  const [runStartedAt, setRunStartedAt] = useState<string>('');
  const [activeSummaryRun, setActiveSummaryRun] = useState<SelfTestRun | null>(null);
  const [savedRuns, setSavedRuns] = useState<SelfTestRun[]>([]);
  const [reformClearedFrames, setReformClearedFrames] = useState<number>(0);
  const [reformedForCurrent, setReformedForCurrent] = useState<boolean>(true);

  const previewVideoRef = useRef<HTMLVideoElement | null>(null);
  const previewCanvasRef = useRef<HTMLCanvasElement | null>(null);

  // Sync default preset when language changes (while idle)
  useEffect(() => {
    if (phase !== 'idle') return;
    setPresetId(language === 'ISL' ? 'isl-50-words' : 'asl-az');
  }, [language, phase]);

  // Load saved runs from local IndexedDB
  useEffect(() => {
    let cancelled = false;
    void loadSelfTestRuns().then((runs) => {
      if (!cancelled) setSavedRuns(runs);
    });
    return () => {
      cancelled = true;
    };
  }, []);

  // Attach shared camera stream to preview video
  useEffect(() => {
    const el = previewVideoRef.current;
    if (!el) return;
    if (cameraState === 'active' && mediaStream) {
      if (el.srcObject !== mediaStream) {
        el.srcObject = mediaStream;
      }
      void el.play().catch(() => {
        // Ignore autoplay interruption
      });
    } else {
      el.srcObject = null;
    }
  }, [cameraState, mediaStream]);

  // Draw hand skeleton overlay on preview canvas
  useEffect(() => {
    let rafId = 0;
    const draw = () => {
      const canvas = previewCanvasRef.current;
      if (canvas) {
        const ctx = canvas.getContext('2d');
        if (ctx) {
          if (showSkeleton && (cameraState === 'active' || cameraState === 'simulated')) {
            const shouldMirror = cameraState === 'active' && facingMode === 'user' && mirrorVideo;
            drawHandSkeletonOverlay(
              ctx,
              canvas.width,
              canvas.height,
              latestHandsRef.current ?? [],
              shouldMirror,
              highContrast,
            );
          } else {
            ctx.clearRect(0, 0, canvas.width, canvas.height);
          }
        }
      }
      rafId = requestAnimationFrame(draw);
    };
    rafId = requestAnimationFrame(draw);
    return () => cancelAnimationFrame(rafId);
  }, [cameraState, facingMode, highContrast, latestHandsRef, mirrorVideo, showSkeleton]);

  // Auto-detect hand lowered/removed during the "Re-form hand" step in live camera mode
  useEffect(() => {
    if (phase !== 'reform') {
      setReformClearedFrames(0);
      return;
    }
    if (cameraState !== 'active') return;

    const timer = window.setInterval(() => {
      if ((latestHandsRef.current?.length ?? 0) === 0) {
        setReformClearedFrames((prev) => {
          const next = prev + 1;
          if (next >= 5) {
            setReformedForCurrent(true);
            setPhase('signing');
            return 0;
          }
          return next;
        });
      } else {
        setReformClearedFrames(0);
      }
    }, 100);
    return () => window.clearInterval(timer);
  }, [cameraState, latestHandsRef, phase]);

  const availablePresets = useMemo(() => {
    const islWords = islDynamicWords.length > 0 ? islDynamicWords : ISL_PRIORITY_WORDS;
    if (language === 'ISL') {
      return [
        {
          id: 'isl-50-words' as PresetId,
          name: `ISL Word List (${islWords.length} words)`,
          labels: [...islWords],
        },
        {
          id: 'isl-quick-5' as PresetId,
          name: 'ISL Quick Check (5 words)',
          labels: [...islWords.slice(0, 5)],
        },
      ];
    }
    return [
      {
        id: 'asl-az' as PresetId,
        name: 'ASL Full Alphabet (A–Z · 26 letters)',
        labels: [...ASL_LETTERS],
      },
      {
        id: 'asl-static-24' as PresetId,
        name: 'ASL Static Alphabet (24 letters, excl. J/Z)',
        labels: [...ASL_STATIC_LETTERS],
      },
      {
        id: 'asl-quick-5' as PresetId,
        name: 'ASL Quick Check (5 letters: A, C, P, R, T)',
        labels: ['A', 'C', 'P', 'R', 'T'],
      },
    ];
  }, [islDynamicWords, language]);

  const selectedPreset =
    availablePresets.find((p) => p.id === presetId) ?? availablePresets[0];

  const currentPrompt = deck[promptIndex] ?? null;

  const handleStartRun = () => {
    const nextDeck = createSelfTestDeck(selectedPreset.labels, attemptsPerLabel, {
      shuffle: randomizeOrder,
    });
    if (nextDeck.length === 0) return;
    setDeck(nextDeck);
    setPromptIndex(0);
    setRecords([]);
    setRunStartedAt(new Date().toISOString());
    setActiveSummaryRun(null);
    setReformedForCurrent(true);
    setPhase('signing');
    if (cameraState === 'simulated') {
      onChangeSimulatedSign(nextDeck[0].label);
    }
  };

  const finishRun = async (finalRecords: SelfTestAttemptRecord[]) => {
    const completedRun: SelfTestRun = {
      id: `st-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
      language,
      presetName: selectedPreset.name,
      attemptsPerLabel,
      randomizedOrder: randomizeOrder,
      startedAt: runStartedAt || new Date().toISOString(),
      completedAt: new Date().toISOString(),
      device: buildDeviceMetadata(cameraState === 'active' ? 'camera' : 'simulated'),
      note: SELF_TEST_DISCLAIMER,
      attempts: finalRecords,
    };

    try {
      await saveSelfTestRun(completedRun);
      const updated = await loadSelfTestRuns();
      setSavedRuns(updated);
    } catch {
      // Keep run in memory even if storage quota is blocked
    }
    setActiveSummaryRun(completedRun);
    setPhase('summary');
  };

  const handleRecordAttempt = (asNotDetected = false) => {
    if (!currentPrompt) return;
    const predictedLabel = asNotDetected ? null : latestPrediction?.label ?? null;
    const confidence = asNotDetected ? 0 : latestPrediction?.confidence ?? 0;
    const source = asNotDetected ? 'none' : latestPrediction?.source ?? 'none';

    const record: SelfTestAttemptRecord = {
      promptId: currentPrompt.id,
      targetLabel: currentPrompt.label,
      attemptNumber: currentPrompt.attemptNumber,
      predictedLabel,
      confidence,
      source,
      matched: isSelfTestMatch(currentPrompt.label, predictedLabel),
      reformedBeforeAttempt: reformedForCurrent,
      recordedAt: new Date().toISOString(),
    };

    const nextRecords = [...records, record];
    setRecords(nextRecords);

    if (promptIndex + 1 >= deck.length) {
      void finishRun(nextRecords);
    } else {
      const nextIdx = promptIndex + 1;
      setPromptIndex(nextIdx);
      setReformedForCurrent(false);
      setPhase('reform');
      if (cameraState === 'simulated' && deck[nextIdx]) {
        onChangeSimulatedSign(deck[nextIdx].label);
      }
    }
  };

  const handleConfirmReformed = () => {
    setReformedForCurrent(true);
    setPhase('signing');
  };

  const handleAbortRun = () => {
    setPhase('idle');
    setDeck([]);
    setPromptIndex(0);
    setRecords([]);
  };

  const handleDeleteSavedRun = async (runId: string) => {
    try {
      await deleteSelfTestRun(runId);
      setSavedRuns((prev) => prev.filter((r) => r.id !== runId));
      if (activeSummaryRun?.id === runId) {
        setActiveSummaryRun(null);
        setPhase('idle');
      }
    } catch {
      // Ignore storage error
    }
  };

  const summaryData = useMemo(
    () => (activeSummaryRun ? summarizeSelfTestRun(activeSummaryRun.attempts) : null),
    [activeSummaryRun],
  );

  const weakLettersSummary = useMemo(
    () =>
      activeSummaryRun && activeSummaryRun.language === 'ASL'
        ? summarizeWeakLettersForSelfTest(activeSummaryRun.attempts)
        : null,
    [activeSummaryRun],
  );

  const isMirroredVideo = cameraState === 'active' && facingMode === 'user' && mirrorVideo;
  const isLiveFeed = cameraState === 'active' || cameraState === 'simulated';

  return (
    <div className="space-y-5" data-testid="self-test-workspace">
      {/* Header */}
      <div className="flex flex-col md:flex-row md:items-center md:justify-between gap-4">
        <div>
          <h1 className="text-xl sm:text-2xl font-bold text-ss-ink tracking-tight">
            Local Self-Test
          </h1>
          <p className="mt-1 text-sm text-ss-ink-muted">
            Prompt random letters or ISL words, record top prediction + confidence, and review your
            personal confusion list on this device.
          </p>
        </div>

        <div
          role="group"
          aria-label="Self-test sign language pack"
          className="inline-flex p-1 rounded-xl border border-ss-border bg-ss-subtle self-start"
        >
          {(['ASL', 'ISL'] as const).map((code) => (
            <button
              key={code}
              type="button"
              disabled={phase === 'signing' || phase === 'reform'}
              onClick={() => onChangeLanguage(code)}
              aria-pressed={language === code}
              className={`min-h-[44px] min-w-[44px] px-3.5 rounded-lg text-xs font-semibold transition-colors whitespace-nowrap disabled:bg-ss-disabled-bg disabled:text-ss-disabled-text disabled:cursor-not-allowed ${
                language === code
                  ? 'bg-ss-accent text-ss-on-accent'
                  : 'text-ss-ink-secondary hover:text-ss-ink hover:bg-ss-hover'
              }`}
            >
              {code}
            </button>
          ))}
        </div>
      </div>

      {/* Prominent Privacy & Non-Benchmark Disclaimer */}
      <div
        data-testid="self-test-disclaimer"
        className="rounded-xl border border-ss-warning-border bg-ss-warning-bg px-4 py-3 text-xs text-ss-warning-text flex items-start gap-2.5"
      >
        <AlertTriangle className="w-4 h-4 text-ss-warning shrink-0 mt-0.5" aria-hidden="true" />
        <div className="space-y-1 leading-relaxed">
          <p className="font-bold">
            Personal check from one person — not an accuracy measurement.
          </p>
          <p>
            Runs are saved locally in your browser (IndexedDB) with timestamp, device metadata,
            predicted labels, and confidence scores. No video or images are stored or uploaded.
          </p>
        </div>
      </div>

      {/* Sub-mode switcher: Standard Self-Test vs Live Comparison Test (A/B) */}
      <div
        role="tablist"
        aria-label="Self-test mode"
        className="inline-flex p-1 rounded-xl border border-ss-border bg-ss-subtle"
      >
        <button
          type="button"
          role="tab"
          data-testid="self-test-submode-standard"
          aria-selected={subMode === 'standard'}
          onClick={() => setSubMode('standard')}
          className={`min-h-[44px] px-4 rounded-lg text-xs font-semibold transition-colors ${
            subMode === 'standard'
              ? 'bg-ss-accent text-ss-on-accent'
              : 'text-ss-ink-secondary hover:text-ss-ink hover:bg-ss-hover'
          }`}
        >
          Standard Self-Test
        </button>
        <button
          type="button"
          role="tab"
          data-testid="self-test-submode-ab"
          aria-selected={subMode === 'ab'}
          onClick={() => setSubMode('ab')}
          className={`min-h-[44px] px-4 rounded-lg text-xs font-semibold transition-colors ${
            subMode === 'ab'
              ? 'bg-ss-accent text-ss-on-accent'
              : 'text-ss-ink-secondary hover:text-ss-ink hover:bg-ss-hover'
          }`}
        >
          Live Comparison Test (A/B)
        </button>
      </div>

      {/* Main Two-Column Stage: Live Preview (Left) + Prompt / Setup / Summary (Right) */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
        {/* Left 6 cols: Live Camera / Demo Preview */}
        <section
          data-surface="card"
          aria-label="Self-test live preview"
          className="lg:col-span-6 rounded-2xl border border-ss-border bg-ss-raised overflow-hidden"
        >
          <div className="px-4 py-3 border-b border-ss-border flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2 text-xs font-semibold text-ss-ink-secondary">
              {cameraState === 'active' ? (
                <>
                  <span className="h-2.5 w-2.5 rounded-full bg-ss-error-solid" aria-hidden="true" />
                  <span className="text-ss-error-text">Camera On · On-device</span>
                </>
              ) : cameraState === 'paused' ? (
                <>
                  <CameraOff className="w-4 h-4 text-ss-warning-text" aria-hidden="true" />
                  <span className="text-ss-warning-text">Camera Paused</span>
                </>
              ) : cameraState === 'simulated' ? (
                <>
                  <Hand className="w-4 h-4 text-ss-accent-text" aria-hidden="true" />
                  <span className="text-ss-accent-text">Demo Hand Active</span>
                </>
              ) : (
                <>
                  <Camera className="w-4 h-4 text-ss-ink-muted" aria-hidden="true" />
                  <span>Camera idle</span>
                </>
              )}
              <span aria-hidden="true" className="text-ss-border">·</span>
              <span className="font-mono tabular-nums">Hands: {handsDetected}</span>
            </div>

            <div className="flex items-center gap-1.5">
              {cameraState === 'active' && (
                <button
                  type="button"
                  onClick={onSwitchCamera}
                  className="min-h-[36px] px-3 rounded-xl border border-ss-control bg-ss-surface text-xs font-semibold text-ss-ink hover:bg-ss-hover inline-flex items-center gap-1.5 transition-colors"
                >
                  <RefreshCw className="w-3.5 h-3.5" aria-hidden="true" />
                  <span>Flip</span>
                </button>
              )}
              {isLiveFeed || cameraState === 'starting' ? (
                <button
                  type="button"
                  onClick={onStopCamera}
                  className="min-h-[36px] px-3 rounded-xl bg-ss-error-solid hover:bg-ss-error-solid-hover text-ss-on-error text-xs font-semibold inline-flex items-center gap-1.5 transition-colors"
                >
                  <CameraOff className="w-3.5 h-3.5" aria-hidden="true" />
                  <span>
                    {cameraState === 'active'
                      ? 'Stop Camera'
                      : cameraState === 'starting'
                        ? 'Cancel'
                        : 'Stop Demo'}
                  </span>
                </button>
              ) : (
                <>
                  <button
                    type="button"
                    onClick={onStartSimulator}
                    className="min-h-[36px] px-3 rounded-xl border border-ss-control bg-ss-surface text-xs font-semibold text-ss-ink hover:bg-ss-hover inline-flex items-center gap-1.5 transition-colors"
                  >
                    <Sparkles className="w-3.5 h-3.5 text-ss-accent-text" aria-hidden="true" />
                    <span>Demo Hand</span>
                  </button>
                  <button
                    type="button"
                    onClick={onStartCamera}
                    className="min-h-[36px] px-3.5 rounded-xl bg-ss-accent hover:bg-ss-accent-hover active:bg-ss-accent-pressed text-ss-on-accent text-xs font-semibold inline-flex items-center gap-1.5 transition-colors"
                  >
                    <Camera className="w-3.5 h-3.5" aria-hidden="true" />
                    <span>{cameraState === 'paused' ? 'Resume Camera' : 'Start Camera'}</span>
                  </button>
                </>
              )}
            </div>
          </div>

          <div className="relative aspect-[4/3] w-full bg-ss-camera overflow-hidden flex items-center justify-center">
            <video
              ref={previewVideoRef}
              playsInline
              muted
              autoPlay
              className={`absolute inset-0 w-full h-full object-cover ${
                cameraState === 'active' ? 'opacity-100' : 'opacity-0 pointer-events-none'
              } ${isMirroredVideo ? 'scale-x-[-1]' : ''}`}
            />
            <canvas
              ref={previewCanvasRef}
              width={640}
              height={480}
              className="absolute inset-0 w-full h-full object-cover pointer-events-none"
            />
            {!isLiveFeed && (
              <div className="relative z-10 px-6 text-center space-y-2 max-w-sm">
                <p className="text-sm font-semibold text-ss-camera-ink">
                  {cameraState === 'paused'
                    ? 'Camera paused, tap to resume'
                    : 'Start your camera (or Demo Hand) to run a local self-test'}
                </p>
                <p className="text-xs text-ss-camera-muted">
                  {cameraState === 'paused'
                    ? 'Your camera was released while backgrounded. Video never leaves your device.'
                    : 'Live predictions appear here so you can check how the model behaves on your own hands and lighting.'}
                </p>
              </div>
            )}

            {/* Live Prediction HUD */}
            {isLiveFeed && (
              <div className="absolute inset-x-0 bottom-0 z-10 bg-ss-camera-scrim border-t border-ss-camera-border px-4 py-3 flex items-end justify-between gap-3">
                <div>
                  <div className="text-[11px] uppercase tracking-wider font-semibold text-ss-camera-muted">
                    Current Top Prediction
                  </div>
                  <div
                    data-testid="self-test-live-prediction"
                    className="flex flex-wrap items-center gap-2 text-xl font-extrabold text-ss-camera-ink font-mono tabular-nums"
                  >
                    <span>
                      {latestPrediction
                        ? `${latestPrediction.label} (${Math.round(latestPrediction.confidence * 100)}%)`
                        : handsDetected === 0
                          ? 'No hand detected'
                          : 'Waiting…'}
                    </span>
                    {language === 'ISL' &&
                      latestPrediction &&
                      isIslOutputUnreviewed(latestPrediction.label) && (
                        <span
                          data-testid="selftest-unreviewed-tag"
                          className="font-sans text-[10px] font-semibold uppercase tracking-wide text-ss-camera-warning border border-ss-camera-warning bg-ss-camera-panel px-1.5 py-0.5 rounded"
                        >
                          {ISL_UNREVIEWED_TAG}
                        </span>
                      )}
                    {language === 'ASL' &&
                      latestPrediction &&
                      isExperimentalDynamicLetter(latestPrediction.label, 'ASL') && (
                        <span
                          data-testid="selftest-experimental-tag"
                          className="font-sans text-[10px] font-semibold uppercase tracking-wide text-ss-camera-warning border border-ss-camera-warning bg-ss-camera-panel px-1.5 py-0.5 rounded"
                        >
                          {EXPERIMENTAL_DYNAMIC_TAG}
                        </span>
                      )}
                  </div>
                </div>
                {latestPrediction && (
                  <div className="text-[11px] text-ss-camera-muted font-mono">
                    {latestPrediction.source}
                  </div>
                )}
              </div>
            )}
          </div>

          {/* Demo Hand quick selector when testing in Demo mode */}
          {cameraState === 'simulated' && phase === 'signing' && (
            <div className="px-4 py-2.5 border-t border-ss-border bg-ss-subtle flex flex-wrap items-center justify-between gap-2 text-xs">
              <span className="text-ss-ink-muted">
                Simulated sign: <strong className="text-ss-ink">{simulatedSign}</strong>
              </span>
              <div className="flex items-center gap-1.5">
                {currentPrompt && (
                  <button
                    type="button"
                    onClick={() => onChangeSimulatedSign(currentPrompt.label)}
                    className="min-h-[30px] px-2.5 rounded-lg border border-ss-control bg-ss-raised hover:bg-ss-hover text-ss-ink font-semibold transition-colors"
                  >
                    Match “{currentPrompt.label}”
                  </button>
                )}
                <button
                  type="button"
                  onClick={() => onChangeSimulatedSign(simulatedSign === 'G' ? 'U' : 'G')}
                  className="min-h-[30px] px-2.5 rounded-lg border border-ss-control bg-ss-raised hover:bg-ss-hover text-ss-ink font-semibold transition-colors"
                >
                  Simulate Wrong Sign
                </button>
              </div>
            </div>
          )}
        </section>

        {/* Right 6 cols: Setup / Active Prompt / Summary (or Live Comparison A/B Harness) */}
        <section
          data-surface="card"
          aria-label="Self-test controls and results"
          className="lg:col-span-6 rounded-2xl border border-ss-border bg-ss-raised p-5 sm:p-6 space-y-5"
        >
          {subMode === 'ab' ? (
            <AbComparisonPanel
              cameraState={cameraState}
              facingMode={facingMode}
              stage1Status={stage1Status}
              liveSmoother={liveSmoother}
              onApplyRunSettings={onApplyAbRunSettings}
              onAbRunActiveChange={onAbRunActiveChange}
            />
          ) : (
            <>
          {phase === 'idle' && (
            <div className="space-y-4" data-testid="self-test-setup">
              <div className="flex items-center gap-2">
                <ClipboardCheck className="w-5 h-5 text-ss-accent-text" aria-hidden="true" />
                <h2 className="text-base font-bold text-ss-ink">
                  Configure Local Self-Test ({language})
                </h2>
              </div>

              <div className="space-y-3">
                <div>
                  <label
                    htmlFor="selftest-preset-select"
                    className="block text-xs font-semibold text-ss-ink-muted mb-1"
                  >
                    Sign list
                  </label>
                  <select
                    id="selftest-preset-select"
                    value={selectedPreset.id}
                    onChange={(e) => setPresetId(e.target.value as PresetId)}
                    className="w-full min-h-[42px] px-3 rounded-xl border border-ss-control bg-ss-surface text-sm font-medium text-ss-ink"
                  >
                    {availablePresets.map((p) => (
                      <option key={p.id} value={p.id}>
                        {p.name}
                      </option>
                    ))}
                  </select>
                </div>

                <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                  <div>
                    <label
                      htmlFor="selftest-attempts-select"
                      className="block text-xs font-semibold text-ss-ink-muted mb-1"
                    >
                      Attempts per sign
                    </label>
                    <select
                      id="selftest-attempts-select"
                      value={attemptsPerLabel}
                      onChange={(e) => setAttemptsPerLabel(parseInt(e.target.value, 10))}
                      className="w-full min-h-[42px] px-3 rounded-xl border border-ss-control bg-ss-surface text-sm font-medium text-ss-ink"
                    >
                      <option value={1}>1 attempt each</option>
                      <option value={2}>2 attempts each</option>
                      <option value={3}>3 attempts each (recommended)</option>
                    </select>
                  </div>

                  <label className="flex items-center justify-between gap-3 rounded-xl border border-ss-control bg-ss-surface px-3 py-2 cursor-pointer self-end min-h-[42px]">
                    <span className="text-xs font-semibold text-ss-ink">
                      Randomize order
                    </span>
                    <input
                      type="checkbox"
                      checked={randomizeOrder}
                      onChange={(e) => setRandomizeOrder(e.target.checked)}
                      className="h-4 w-4"
                    />
                  </label>
                </div>
              </div>

              <div className="rounded-xl bg-ss-subtle border border-ss-border p-3.5 text-xs text-ss-ink-muted space-y-1">
                <div>
                  <strong className="text-ss-ink">Total prompts:</strong>{' '}
                  {selectedPreset.labels.length * attemptsPerLabel} ({selectedPreset.labels.length}{' '}
                  signs × {attemptsPerLabel} attempts)
                </div>
                <div>
                  <strong className="text-ss-ink">Between attempts:</strong>{' '}
                  A hand re-form step ensures each attempt starts from a fresh hand posture rather
                  than reusing the same frozen frame.
                </div>
              </div>

              <button
                type="button"
                data-testid="start-self-test-btn"
                onClick={handleStartRun}
                className="w-full min-h-[46px] px-5 rounded-xl bg-ss-accent hover:bg-ss-accent-hover active:bg-ss-accent-pressed text-ss-on-accent font-semibold text-sm inline-flex items-center justify-center gap-2 transition-colors"
              >
                <Play className="w-4 h-4" aria-hidden="true" />
                <span>Start Self-Test</span>
              </button>
            </div>
          )}

          {(phase === 'signing' || phase === 'reform') && currentPrompt && (
            <div className="space-y-4" data-testid="self-test-active">
              <div className="flex items-center justify-between gap-2 text-xs text-ss-ink-muted">
                <span className="font-mono tabular-nums font-semibold">
                  Prompt {promptIndex + 1} / {deck.length}
                </span>
                <button
                  type="button"
                  onClick={handleAbortRun}
                  className="font-semibold text-ss-ink-secondary hover:text-ss-error-text hover:underline"
                >
                  Cancel run
                </button>
              </div>

              <div className="h-2 w-full rounded-full bg-ss-hover overflow-hidden">
                <div
                  className="h-full bg-ss-accent transition-[width] duration-200"
                  style={{ width: `${Math.round((records.length / Math.max(1, deck.length)) * 100)}%` }}
                />
              </div>

              {phase === 'reform' ? (
                <div
                  data-testid="self-test-reform-step"
                  className="rounded-2xl border-2 border-dashed border-ss-warning-border bg-ss-warning-bg p-6 text-center space-y-3"
                >
                  <RotateCcw className="w-8 h-8 text-ss-warning mx-auto" aria-hidden="true" />
                  <h2 className="text-lg font-extrabold text-ss-ink">
                    Re-form your hand
                  </h2>
                  <p className="text-xs text-ss-ink-secondary leading-relaxed">
                    Lower or relax your hand briefly before signing the next prompt (
                    <strong>{currentPrompt.label}</strong> · Attempt {currentPrompt.attemptNumber}{' '}
                    of {currentPrompt.totalAttemptsForLabel}).
                    {cameraState === 'active'
                      ? ' Lowering your hand out of frame advances automatically.'
                      : ''}
                  </p>
                  {cameraState === 'active' && reformClearedFrames > 0 && (
                    <p className="text-xs font-mono text-ss-success-text">
                      Hand lowered — advancing…
                    </p>
                  )}
                  <button
                    type="button"
                    data-testid="self-test-ready-btn"
                    onClick={handleConfirmReformed}
                    className="min-h-[44px] px-5 rounded-xl bg-ss-accent hover:bg-ss-accent-hover active:bg-ss-accent-pressed text-ss-on-accent text-sm font-semibold transition-colors"
                  >
                    Hand Re-formed — Ready
                  </button>
                </div>
              ) : (
                <div className="space-y-4">
                  <div className="rounded-2xl border border-ss-border bg-ss-subtle p-6 text-center space-y-1.5">
                    <div className="text-xs font-semibold uppercase tracking-wider text-ss-ink-muted">
                      Sign this prompt · Attempt {currentPrompt.attemptNumber} of{' '}
                      {currentPrompt.totalAttemptsForLabel}
                    </div>
                    <div
                      data-testid="self-test-target-label"
                      className="text-5xl font-extrabold tracking-tight text-ss-ink inline-flex items-center justify-center gap-2"
                    >
                      <span>{currentPrompt.label}</span>
                      {language === 'ASL' && isExperimentalDynamicLetter(currentPrompt.label, 'ASL') && (
                        <span className="text-xs font-semibold uppercase tracking-wide text-ss-warning-text border border-ss-warning-border bg-ss-warning-bg px-2 py-0.5 rounded align-middle">
                          {EXPERIMENTAL_DYNAMIC_TAG}
                        </span>
                      )}
                    </div>
                  </div>

                  <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5">
                    <button
                      type="button"
                      data-testid="self-test-record-btn"
                      disabled={!isLiveFeed}
                      onClick={() => handleRecordAttempt(false)}
                      className="min-h-[46px] px-4 rounded-xl bg-ss-accent hover:bg-ss-accent-hover active:bg-ss-accent-pressed disabled:bg-ss-disabled-bg disabled:text-ss-disabled-text disabled:cursor-not-allowed text-ss-on-accent text-sm font-semibold inline-flex items-center justify-center gap-2 transition-colors"
                    >
                      <CheckCircle2 className="w-4 h-4" aria-hidden="true" />
                      <span>
                        Record{' '}
                        {latestPrediction
                          ? `“${latestPrediction.label}” (${Math.round(latestPrediction.confidence * 100)}%)`
                          : 'Prediction'}
                      </span>
                    </button>

                    <button
                      type="button"
                      data-testid="self-test-skip-btn"
                      onClick={() => handleRecordAttempt(true)}
                      className="min-h-[46px] px-4 rounded-xl border border-ss-control bg-ss-surface text-ss-ink hover:bg-ss-hover text-sm font-semibold transition-colors"
                    >
                      Not Detected / Skip
                    </button>
                  </div>

                  {!isLiveFeed && (
                    <p className="text-xs text-ss-warning-text">
                      Start Camera or Demo Hand on the left to record live model predictions.
                    </p>
                  )}
                </div>
              )}
            </div>
          )}

          {phase === 'summary' && activeSummaryRun && summaryData && (
            <div className="space-y-4" data-testid="self-test-summary">
              <div className="flex flex-wrap items-start justify-between gap-2">
                <div>
                  <div className="flex flex-wrap items-center gap-2">
                    <h2 className="text-base font-bold text-ss-ink">
                      Self-Test Summary · {activeSummaryRun.language}
                    </h2>
                    {activeSummaryRun.language === 'ISL' && (
                      <span
                        data-testid="selftest-summary-unreviewed-tag"
                        className="text-[10px] font-semibold uppercase tracking-wide text-ss-warning-text border border-ss-warning-border bg-ss-warning-bg px-1.5 py-0.5 rounded"
                      >
                        {ISL_UNREVIEWED_TAG}
                      </span>
                    )}
                  </div>
                  <p className="text-xs text-ss-ink-muted">
                    {activeSummaryRun.presetName} ·{' '}
                    {new Date(activeSummaryRun.completedAt).toLocaleString()}
                  </p>
                </div>
                <button
                  type="button"
                  onClick={() => setPhase('idle')}
                  className="min-h-[36px] px-3 rounded-xl border border-ss-control bg-ss-surface text-xs font-semibold text-ss-ink hover:bg-ss-hover transition-colors"
                >
                  New Run
                </button>
              </div>

              <div className="rounded-xl border border-ss-warning-border bg-ss-warning-bg px-3 py-2 text-xs text-ss-warning-text font-medium">
                {SELF_TEST_DISCLAIMER}
              </div>

              {/* Overall Personal Hit Rate */}
              <div className="grid grid-cols-3 gap-2.5 text-center">
                <div className="rounded-xl border border-ss-border bg-ss-subtle p-3">
                  <div className="text-[11px] font-semibold text-ss-ink-muted">
                    Personal Hit Rate
                  </div>
                  <div
                    data-testid="self-test-hit-rate"
                    className="mt-0.5 text-xl font-extrabold font-mono tabular-nums text-ss-ink"
                  >
                    {Math.round(summaryData.overallHitRate * 100)}%
                  </div>
                </div>
                <div className="rounded-xl border border-ss-border bg-ss-subtle p-3">
                  <div className="text-[11px] font-semibold text-ss-ink-muted">
                    Hits / Attempts
                  </div>
                  <div className="mt-0.5 text-xl font-extrabold font-mono tabular-nums text-ss-ink">
                    {summaryData.totalHits}/{summaryData.totalAttempts}
                  </div>
                </div>
                <div className="rounded-xl border border-ss-border bg-ss-subtle p-3">
                  <div className="text-[11px] font-semibold text-ss-ink-muted">
                    Not Detected
                  </div>
                  <div className="mt-0.5 text-xl font-extrabold font-mono tabular-nums text-ss-ink">
                    {summaryData.totalNoDetection}
                  </div>
                </div>
              </div>

              {/* Export Buttons */}
              <div className="flex flex-wrap gap-2">
                <button
                  type="button"
                  data-testid="self-test-export-json"
                  onClick={() =>
                    triggerDownload(
                      `signspeak-selftest-${activeSummaryRun.language.toLowerCase()}-${activeSummaryRun.id}.json`,
                      exportSelfTestRunToJson(activeSummaryRun),
                      'application/json',
                    )
                  }
                  className="min-h-[38px] px-3.5 rounded-xl bg-ss-accent hover:bg-ss-accent-hover text-ss-on-accent text-xs font-semibold inline-flex items-center gap-1.5 transition-colors"
                >
                  <Download className="w-3.5 h-3.5" aria-hidden="true" />
                  <span>Export JSON</span>
                </button>
                <button
                  type="button"
                  data-testid="self-test-export-csv"
                  onClick={() =>
                    triggerDownload(
                      `signspeak-selftest-${activeSummaryRun.language.toLowerCase()}-${activeSummaryRun.id}.csv`,
                      exportSelfTestRunToCsv(activeSummaryRun),
                      'text/csv;charset=utf-8',
                    )
                  }
                  className="min-h-[38px] px-3.5 rounded-xl border border-ss-control bg-ss-surface text-ss-ink hover:bg-ss-hover text-xs font-semibold inline-flex items-center gap-1.5 transition-colors"
                >
                  <Download className="w-3.5 h-3.5" aria-hidden="true" />
                  <span>Export CSV</span>
                </button>
              </div>

              {/* Confusion List */}
              <div className="space-y-1.5">
                <h3 className="text-xs font-bold uppercase tracking-wide text-ss-ink-muted">
                  Confusion List
                </h3>
                {summaryData.confusions.length === 0 ? (
                  <p className="text-xs text-ss-success-text font-medium">
                    No mismatches recorded in this run.
                  </p>
                ) : (
                  <ul
                    data-testid="self-test-confusions"
                    className="space-y-1 text-xs font-mono text-ss-ink"
                  >
                    {summaryData.confusions.slice(0, 12).map((c) => (
                      <li
                        key={`${c.trueLabel}-${c.predictedLabel}`}
                        className="flex items-center justify-between rounded-lg bg-ss-subtle border border-ss-border px-3 py-1.5"
                      >
                        <span>
                          {c.trueLabel} → {c.predictedLabel}
                        </span>
                        <span className="text-ss-ink-muted">
                          {c.count}/{c.trueLabelTotal}
                        </span>
                      </li>
                    ))}
                  </ul>
                )}
              </div>

              {/* Known Weak ASL Letters Table */}
              {weakLettersSummary && (
                <div className="space-y-1.5" data-testid="self-test-weak-letters-section">
                  <div className="flex flex-wrap items-baseline justify-between gap-2">
                    <h3 className="text-xs font-bold uppercase tracking-wide text-ss-ink-muted">
                      Known Weak Letters (A, T, S, N, M, X, Q, P, R, D)
                    </h3>
                    <span className="text-[11px] font-medium text-ss-warning-text">
                      {SELF_TEST_WEAK_LETTERS_DISCLAIMER}
                    </span>
                  </div>
                  <div className="overflow-x-auto rounded-xl border border-ss-border bg-ss-subtle">
                    <table
                      data-testid="self-test-weak-letters-table"
                      className="w-full text-left text-xs border-collapse"
                    >
                      <caption className="sr-only">
                        Known weak ASL letters summary — {SELF_TEST_WEAK_LETTERS_DISCLAIMER}
                      </caption>
                      <thead>
                        <tr className="border-b border-ss-border text-[11px] uppercase tracking-wide text-ss-ink-muted">
                          <th scope="col" className="px-3 py-2 font-semibold">
                            Letter
                          </th>
                          <th scope="col" className="px-3 py-2 font-semibold">
                            Attempts
                          </th>
                          <th scope="col" className="px-3 py-2 font-semibold">
                            Personal Hit Rate
                          </th>
                          <th scope="col" className="px-3 py-2 font-semibold">
                            Confusions
                          </th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-ss-border font-mono tabular-nums">
                        {weakLettersSummary.map((row) => (
                          <tr key={row.letter}>
                            <td className="px-3 py-1.5 font-bold text-ss-ink">{row.letter}</td>
                            <td className="px-3 py-1.5 text-ss-ink-secondary">{row.attempts}</td>
                            <td className="px-3 py-1.5">
                              {row.hitRate === null ? (
                                <span className="text-ss-ink-muted">Not tested</span>
                              ) : (
                                <span
                                  className={
                                    row.hitRate >= 0.67
                                      ? 'text-ss-success-text font-semibold'
                                      : 'text-ss-warning-text font-semibold'
                                  }
                                >
                                  {Math.round(row.hitRate * 100)}% ({row.hits}/{row.attempts})
                                </span>
                              )}
                            </td>
                            <td className="px-3 py-1.5 font-sans text-ss-ink-secondary">
                              {row.attempts === 0
                                ? '—'
                                : row.confusions.length === 0
                                  ? 'None'
                                  : row.confusions
                                      .map((c) => `${c.predictedLabel} (${c.count})`)
                                      .join(', ')}
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              )}

              {/* Per-Sign Hit Rate */}
              <div className="space-y-1.5">
                <h3 className="text-xs font-bold uppercase tracking-wide text-ss-ink-muted">
                  Per-Sign Hit Rate
                </h3>
                <div className="max-h-52 overflow-y-auto grid grid-cols-2 sm:grid-cols-3 gap-1.5 text-xs">
                  {summaryData.perLabel.map((row) => (
                    <div
                      key={row.label}
                      className="rounded-lg border border-ss-border bg-ss-subtle px-2.5 py-1.5 flex items-center justify-between font-mono tabular-nums"
                    >
                      <span className="font-bold text-ss-ink truncate pr-1">
                        {row.label}
                      </span>
                      <span
                        className={
                          row.hitRate >= 0.67
                            ? 'text-ss-success-text font-semibold'
                            : 'text-ss-warning-text font-semibold'
                        }
                      >
                        {row.hits}/{row.attempts}
                      </span>
                    </div>
                  ))}
                </div>
              </div>
            </div>
          )}
            </>
          )}
        </section>
      </div>

      {/* Saved Local Self-Test History (IndexedDB) */}
      <section
        data-surface="card"
        data-testid="self-test-history"
        aria-label="Saved local self-test runs"
        className="rounded-2xl border border-ss-border bg-ss-raised p-5 space-y-3"
      >
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <ShieldCheck className="w-4 h-4 text-ss-accent-text" aria-hidden="true" />
            <h2 className="text-sm font-bold text-ss-ink">
              Saved Local Runs ({savedRuns.length})
            </h2>
          </div>
          <span className="text-xs text-ss-ink-muted">
            Stored only in IndexedDB on this device · No video or images stored
          </span>
        </div>

        {savedRuns.length === 0 ? (
          <p className="text-xs text-ss-ink-muted">
            No saved self-test runs yet. Complete a run above to inspect your personal hit rates
            and export JSON/CSV reports.
          </p>
        ) : (
          <div className="space-y-2">
            {savedRuns.map((run) => {
              const sum = summarizeSelfTestRun(run.attempts);
              return (
                <div
                  key={run.id}
                  data-testid="self-test-saved-run"
                  className="rounded-xl border border-ss-border bg-ss-subtle px-3.5 py-2.5 flex flex-wrap items-center justify-between gap-3 text-xs"
                >
                  <div className="space-y-0.5">
                    <div className="font-bold text-ss-ink">
                      {run.language} · {run.presetName} ·{' '}
                      <span className="font-mono tabular-nums">
                        {Math.round(sum.overallHitRate * 100)}% ({sum.totalHits}/{sum.totalAttempts})
                      </span>
                    </div>
                    <div className="text-ss-ink-muted">
                      {new Date(run.completedAt).toLocaleString()} · {run.device.inputMode} ·{' '}
                      {run.device.platform}
                    </div>
                  </div>
                  <div className="flex items-center gap-1.5">
                    <button
                      type="button"
                      onClick={() => {
                        setActiveSummaryRun(run);
                        setPhase('summary');
                      }}
                      className="min-h-[34px] px-3 rounded-lg border border-ss-control bg-ss-raised hover:bg-ss-hover text-ss-ink font-semibold transition-colors"
                    >
                      View
                    </button>
                    <button
                      type="button"
                      onClick={() =>
                        triggerDownload(
                          `signspeak-selftest-${run.language.toLowerCase()}-${run.id}.json`,
                          exportSelfTestRunToJson(run),
                          'application/json',
                        )
                      }
                      className="min-h-[34px] px-2.5 rounded-lg border border-ss-control bg-ss-raised hover:bg-ss-hover text-ss-ink font-semibold transition-colors"
                    >
                      JSON
                    </button>
                    <button
                      type="button"
                      onClick={() =>
                        triggerDownload(
                          `signspeak-selftest-${run.language.toLowerCase()}-${run.id}.csv`,
                          exportSelfTestRunToCsv(run),
                          'text/csv;charset=utf-8',
                        )
                      }
                      className="min-h-[34px] px-2.5 rounded-lg border border-ss-control bg-ss-raised hover:bg-ss-hover text-ss-ink font-semibold transition-colors"
                    >
                      CSV
                    </button>
                    <button
                      type="button"
                      aria-label={`Delete self-test run from ${new Date(run.completedAt).toLocaleString()}`}
                      onClick={() => void handleDeleteSavedRun(run.id)}
                      className="min-h-[34px] min-w-[34px] inline-flex items-center justify-center rounded-lg text-ss-ink-muted hover:text-ss-error-text hover:bg-ss-error-bg transition-colors"
                    >
                      <Trash2 className="w-4 h-4" aria-hidden="true" />
                    </button>
                  </div>
                </div>
              );
            })}
          </div>
        )}
      </section>
    </div>
  );
};
