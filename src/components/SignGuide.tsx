import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  AlertCircle,
  ArrowUpRight,
  Camera,
  CameraOff,
  CheckCircle2,
  ChevronLeft,
  ChevronRight,
  Eye,
  EyeOff,
  Gauge,
  Hand,
  ListOrdered,
  Pause,
  Play,
  RefreshCw,
  RotateCcw,
  Search,
  SkipBack,
  SkipForward,
  Sparkles,
  Tag,
  Vibrate,
  X,
} from 'lucide-react';
import { CameraState } from '../hooks/useSignCamera';
import { generateSimulatedHandPose } from '../ml/aslClassifier';
import { RETRY_NOTICE_DURATION_MS } from '../utils/uiHelpers';
import {
  PLAYBACK_SPEED_OPTIONS,
  WALKTHROUGH_FRAME_STEP,
  WALKTHROUGH_TOTAL_FRAMES,
  WalkthroughPlaybackState,
  advancePlaybackClock,
  createInitialPlaybackState,
  formatPlaybackSpeedLabel,
  getKeyFrameForStep,
  setPlaybackFrame,
  setPlaybackSpeed,
  stepPlaybackFrame,
  togglePlayPause,
  toggleSlowMotion,
  toggleStepByStepMode,
} from '../ml/walkthroughPlayback';
import {
  ALL_WALKTHROUGH_LABELS,
  detectWalkthroughRetryGesture,
  evaluateWalkthroughFrame,
  generateCloseDemoPose,
  generateRetryGesturePose,
  getAllWalkthroughs,
  getWalkthroughForSign,
  LANDMARK_SHORT_NAMES,
  projectTargetGhostOntoUserHand,
  triggerGentleHaptic,
  WalkthroughEvaluation,
  WristSample,
} from '../ml/walkthrough';
import { drawWalkthroughOverlay } from '../ml/walkthroughOverlay';
import {
  ASL_LETTERS,
  BASIC_WORDS,
  Landmark3D,
  SIGN_LANGUAGE_PACKS,
  SignLanguageCode,
} from '../ml/types';
import {
  ISL_NO_RECOGNITION_LABEL,
  ISL_UNREVIEWED_GUIDANCE_BANNER,
  ISL_UNREVIEWED_TAG,
  canShowIslGuidanceForLabel,
  getVisibleIslVocabularyEntries,
  isIslWordReviewed,
} from '../ml/islVocabulary';

interface SignGuideProps {
  language: SignLanguageCode;
  islDynamicWords?: readonly string[];
  showUnreviewedIslGuidance: boolean;
  onToggleUnreviewedIslGuidance: (show: boolean) => void;
  highContrast: boolean;
  cameraState: CameraState;
  mediaStream: MediaStream | null;
  facingMode: 'user' | 'environment';
  mirrorVideo: boolean;
  latestHandsRef: React.RefObject<Landmark3D[][]>;
  motionEnergyRef: React.RefObject<number>;
  onChangeLanguage: (lang: SignLanguageCode) => void;
  onStartCamera: () => void;
  onStopCamera: () => void;
  onSwitchCamera: () => void;
  onStartSimulator: () => void;
  onPracticeInSimulator: (label: string) => void;
}

type GuideViewMode = 'vocabulary' | 'walkthrough' | 'catalog';
type DemoHandPosture = 'neutral' | 'close' | 'match' | 'retry';

export const SignGuide: React.FC<SignGuideProps> = ({
  language,
  islDynamicWords = [],
  showUnreviewedIslGuidance,
  onToggleUnreviewedIslGuidance,
  highContrast,
  cameraState,
  mediaStream,
  facingMode,
  mirrorVideo,
  latestHandsRef,
  motionEnergyRef,
  onChangeLanguage,
  onStartCamera,
  onStopCamera,
  onSwitchCamera,
  onStartSimulator,
  onPracticeInSimulator,
}) => {
  const [viewMode, setViewMode] = useState<GuideViewMode>(() =>
    language === 'ISL' && !showUnreviewedIslGuidance ? 'vocabulary' : 'walkthrough',
  );
  const [query, setQuery] = useState('');
  const [vocabQuery, setVocabQuery] = useState('');
  const [vocabFilter, setVocabFilter] = useState<'all' | 'supported' | 'reference'>('all');
  const [filter, setFilter] = useState<'all' | 'word' | 'letter'>('all');
  const [selectedLabel, setSelectedLabel] = useState<string>(() =>
    language === 'ISL' ? 'Hello' : 'F',
  );
  const [stepIndex, setStepIndex] = useState<number>(0);
  const [completedSteps, setCompletedSteps] = useState<Set<number>>(new Set());
  const [signCompleted, setSignCompleted] = useState<boolean>(false);

  const [showGhostGuide, setShowGhostGuide] = useState<boolean>(true);
  const [showLandmarkLabels, setShowLandmarkLabels] = useState<boolean>(true);
  const [hapticsEnabled, setHapticsEnabled] = useState<boolean>(true);
  const [autoAdvance, setAutoAdvance] = useState<boolean>(true);
  const [demoPosture, setDemoPosture] = useState<DemoHandPosture>('neutral');
  const [holdProgress, setHoldProgress] = useState<number>(0);
  const [retryProgress, setRetryProgress] = useState<number>(0);
  const [retryNotice, setRetryNotice] = useState<string | null>(null);
  const [nudgePulse, setNudgePulse] = useState<boolean>(false);
  const [playback, setPlayback] = useState<WalkthroughPlaybackState>(() =>
    createInitialPlaybackState(),
  );

  const walkthroughVideoRef = useRef<HTMLVideoElement | null>(null);
  const overlayCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const holdFramesRef = useRef<number>(0);
  const stepIndexRef = useRef<number>(stepIndex);
  const autoAdvanceRef = useRef<boolean>(autoAdvance);
  const hapticsEnabledRef = useRef<boolean>(hapticsEnabled);
  const demoPostureRef = useRef<DemoHandPosture>(demoPosture);
  const signCompletedRef = useRef<boolean>(signCompleted);
  const playbackRef = useRef<WalkthroughPlaybackState>(playback);
  const wristHistoryRef = useRef<WristSample[]>([]);
  const lastHapticRef = useRef<number>(-5000);
  const lastRetryAtRef = useRef<number>(-5000);
  const retryNoticeTimerRef = useRef<number | null>(null);
  const nudgePulseTimerRef = useRef<number | null>(null);

  stepIndexRef.current = stepIndex;
  autoAdvanceRef.current = autoAdvance;
  hapticsEnabledRef.current = hapticsEnabled;
  demoPostureRef.current = demoPosture;
  signCompletedRef.current = signCompleted;

  const updatePlayback = (
    updater: (prev: WalkthroughPlaybackState) => WalkthroughPlaybackState,
  ) => {
    const next = updater(playbackRef.current);
    playbackRef.current = next;
    setPlayback(next);
  };

  const allWalkthroughs = useMemo(() => getAllWalkthroughs(language), [language]);
  const visibleWalkthroughs = useMemo(() => {
    if (language === 'ISL') {
      return allWalkthroughs.filter((w) =>
        canShowIslGuidanceForLabel(w.label, showUnreviewedIslGuidance),
      );
    }
    return allWalkthroughs;
  }, [allWalkthroughs, language, showUnreviewedIslGuidance]);
  const hiddenUnreviewedCount = allWalkthroughs.length - visibleWalkthroughs.length;

  const visibleIslVocab = useMemo(() => getVisibleIslVocabularyEntries(), []);
  const islSupportedCount = useMemo(
    () => visibleIslVocab.filter((e) => e.hasModelSupport).length,
    [visibleIslVocab],
  );
  const islReferenceOnlyCount = visibleIslVocab.length - islSupportedCount;
  const filteredIslVocab = useMemo(() => {
    const q = vocabQuery.trim().toLowerCase();
    return visibleIslVocab.filter((entry) => {
      if (vocabFilter === 'supported' && !entry.hasModelSupport) return false;
      if (vocabFilter === 'reference' && entry.hasModelSupport) return false;
      if (!q) return true;
      return (
        entry.english.toLowerCase().includes(q) ||
        entry.category.toLowerCase().includes(q) ||
        entry.source.toLowerCase().includes(q)
      );
    });
  }, [visibleIslVocab, vocabFilter, vocabQuery]);

  const effectiveSelectedLabel = useMemo(() => {
    if (visibleWalkthroughs.some((w) => w.label === selectedLabel)) {
      return selectedLabel;
    }
    return visibleWalkthroughs[0]?.label ?? (language === 'ISL' ? 'Hello' : 'F');
  }, [language, selectedLabel, visibleWalkthroughs]);

  const currentWalkthrough = useMemo(
    () => getWalkthroughForSign(effectiveSelectedLabel, language),
    [effectiveSelectedLabel, language],
  );
  const currentStep =
    currentWalkthrough.steps[Math.min(stepIndex, currentWalkthrough.steps.length - 1)];

  const [evaluation, setEvaluation] = useState<WalkthroughEvaluation>(() =>
    evaluateWalkthroughFrame([], currentWalkthrough, 0, 0),
  );

  // Clean up transient feedback timers on unmount
  useEffect(() => {
    return () => {
      if (retryNoticeTimerRef.current !== null) {
        window.clearTimeout(retryNoticeTimerRef.current);
      }
      if (nudgePulseTimerRef.current !== null) {
        window.clearTimeout(nudgePulseTimerRef.current);
      }
    };
  }, []);

  // Keep viewMode & selected sign aligned with language and ISL unreviewed-guidance gating
  useEffect(() => {
    if (language === 'ASL') {
      setViewMode((prev) => (prev === 'vocabulary' ? 'walkthrough' : prev));
    } else if (language === 'ISL') {
      if (visibleWalkthroughs.length === 0) {
        setViewMode('vocabulary');
      }
    }
  }, [language, visibleWalkthroughs.length]);

  // Reset step progression & playback frame whenever the user picks a different sign or switches language
  useEffect(() => {
    setStepIndex(0);
    setCompletedSteps(new Set());
    setSignCompleted(false);
    signCompletedRef.current = false;
    setHoldProgress(0);
    setRetryProgress(0);
    setRetryNotice(null);
    holdFramesRef.current = 0;
    wristHistoryRef.current = [];
    const resetPb: WalkthroughPlaybackState = {
      ...playbackRef.current,
      frameIndex: 0,
      frameAccumulatorMs: 0,
      virtualTimeMs: 0,
    };
    playbackRef.current = resetPb;
    setPlayback(resetPb);
  }, [selectedLabel, language]);

  // Attach shared live MediaStream to the walkthrough <video> element when camera is active
  useEffect(() => {
    const videoEl = walkthroughVideoRef.current;
    if (!videoEl) return;
    if (cameraState === 'active' && mediaStream) {
      if (videoEl.srcObject !== mediaStream) {
        videoEl.srcObject = mediaStream;
      }
      void videoEl.play().catch(() => {
        // Ignore autoplay interruption when switching views
      });
    } else {
      videoEl.srcObject = null;
    }
  }, [cameraState, mediaStream, viewMode]);

  // Real-time landmark highlighting & step-alignment animation loop (~30fps)
  useEffect(() => {
    if (viewMode !== 'walkthrough') return;
    if (language === 'ISL' && visibleWalkthroughs.length === 0) return;

    let rafId = 0;
    let lastDraw = 0;
    let lastClockNow = 0;
    let lastUiSync = 0;
    let lastSyncedFrame = playbackRef.current.frameIndex;

    const renderLoop = (now: number) => {
      if (now - lastDraw < 32) {
        rafId = requestAnimationFrame(renderLoop);
        return;
      }
      const deltaMs = lastClockNow > 0 ? Math.max(0, now - lastClockNow) : 0;
      lastClockNow = now;
      lastDraw = now;

      playbackRef.current = advancePlaybackClock(playbackRef.current, deltaMs);
      const activeFrame = playbackRef.current.frameIndex;

      const activeStepIdx = Math.min(stepIndexRef.current, currentWalkthrough.steps.length - 1);
      const activeStep = currentWalkthrough.steps[activeStepIdx];

      // Source live hand landmarks: real camera MediaPipe landmarks, or Guide Demo Hand
      let userHands: Landmark3D[][] = [];
      let motionEnergy = 0;

      if (cameraState === 'active') {
        userHands = latestHandsRef.current ?? [];
        motionEnergy = motionEnergyRef.current ?? 0;
      } else if (cameraState === 'simulated') {
        if (demoPostureRef.current === 'match') {
          userHands = projectTargetGhostOntoUserHand(
            currentWalkthrough.label,
            language,
            [],
            activeFrame,
          );
          motionEnergy = currentWalkthrough.isDynamic ? 0.025 : 0.002;
        } else if (demoPostureRef.current === 'close') {
          userHands = generateCloseDemoPose(currentWalkthrough.label, language, activeFrame);
          motionEnergy = currentWalkthrough.isDynamic ? 0.005 : 0;
        } else if (demoPostureRef.current === 'retry') {
          userHands = generateRetryGesturePose(activeFrame);
          motionEnergy = 0.03;
        } else {
          // Neutral open palm (so user sees amber adjustment cues before forming target sign)
          // For signs whose step expects an open palm (Hello/Thank you/Please), show a closed fist as neutral mismatch
          const neutralPose =
            currentWalkthrough.label === 'Hello' ||
            currentWalkthrough.label === 'Thank you' ||
            currentWalkthrough.label === 'Please'
              ? 'S'
              : 'Hello';
          userHands = generateSimulatedHandPose(neutralPose, 0);
          motionEnergy = 0;
        }
      }

      // Hands-free Retry Gesture detector: brisk horizontal wrist shake resets current sign to Step 1
      let activeRetryProgress = 0;
      if (userHands.length > 0 && userHands[0].length === 21) {
        const wrist = userHands[0][0];
        wristHistoryRef.current.push({ x: wrist.x, y: wrist.y, t: now });
        if (wristHistoryRef.current.length > 40) {
          wristHistoryRef.current = wristHistoryRef.current.filter((s) => now - s.t <= 1100);
        }

        const retryState = detectWalkthroughRetryGesture(wristHistoryRef.current, {
          activeLabel: currentWalkthrough.label,
          nowMs: now,
        });
        activeRetryProgress = retryState.progress;

        if (retryState.triggered && now - lastRetryAtRef.current >= 1200) {
          lastRetryAtRef.current = now;
          wristHistoryRef.current = [];
          holdFramesRef.current = 0;
          stepIndexRef.current = 0;
          signCompletedRef.current = false;
          activeRetryProgress = 0;

          setStepIndex(0);
          setCompletedSteps(new Set());
          setSignCompleted(false);
          setHoldProgress(0);
          setRetryProgress(0);
          triggerGentleHaptic('retry', lastHapticRef, hapticsEnabledRef.current, now);

          setRetryNotice('Retry gesture detected — restarted at Step 1');
          if (retryNoticeTimerRef.current !== null) {
            window.clearTimeout(retryNoticeTimerRef.current);
          }
          retryNoticeTimerRef.current = window.setTimeout(() => {
            setRetryNotice(null);
            retryNoticeTimerRef.current = null;
          }, RETRY_NOTICE_DURATION_MS);

          if (demoPostureRef.current === 'retry') {
            demoPostureRef.current = 'neutral';
            setDemoPosture('neutral');
          }
        }
      } else if (wristHistoryRef.current.length > 0) {
        wristHistoryRef.current = [];
      }

      const evalResult = evaluateWalkthroughFrame(
        userHands,
        currentWalkthrough,
        activeStepIdx,
        motionEnergy,
      );

      // Trigger gentle cooldown-throttled haptic & subtle pulse when posture is close but slightly off
      if (evalResult.postureState === 'close' && userHands.length > 0) {
        const nudged = triggerGentleHaptic(
          'close',
          lastHapticRef,
          hapticsEnabledRef.current,
          now,
        );
        if (nudged) {
          setNudgePulse(true);
          if (nudgePulseTimerRef.current !== null) {
            window.clearTimeout(nudgePulseTimerRef.current);
          }
          nudgePulseTimerRef.current = window.setTimeout(() => {
            setNudgePulse(false);
          }, 700);
        }
      }

      // Hold-to-confirm logic for advancing steps smoothly
      const HOLD_TARGET = 12; // ~0.45s steady alignment at 30fps
      if (evalResult.stepMatched && userHands.length > 0) {
        if (holdFramesRef.current < HOLD_TARGET) {
          holdFramesRef.current += 1;
        }
        if (holdFramesRef.current >= HOLD_TARGET) {
          let newlyCompleted = false;
          setCompletedSteps((prev) => {
            if (prev.has(activeStepIdx)) return prev;
            newlyCompleted = true;
            const next = new Set(prev);
            next.add(activeStepIdx);
            return next;
          });
          if (newlyCompleted) {
            triggerGentleHaptic('aligned', lastHapticRef, hapticsEnabledRef.current, now);
          }

          if (activeStepIdx < currentWalkthrough.steps.length - 1) {
            if (autoAdvanceRef.current) {
              holdFramesRef.current = 0;
              stepIndexRef.current = activeStepIdx + 1;
              setStepIndex(activeStepIdx + 1);
            }
          } else if (!signCompletedRef.current) {
            signCompletedRef.current = true;
            setSignCompleted(true);
          }
        }
      } else {
        holdFramesRef.current = Math.max(0, holdFramesRef.current - 2);
      }

      const ghostHands = projectTargetGhostOntoUserHand(
        currentWalkthrough.label,
        language,
        userHands,
        activeFrame,
      );

      const canvas = overlayCanvasRef.current;
      if (canvas) {
        const ctx = canvas.getContext('2d');
        if (ctx) {
          const shouldMirror =
            cameraState === 'active' && facingMode === 'user' && mirrorVideo;
          drawWalkthroughOverlay(ctx, {
            width: canvas.width,
            height: canvas.height,
            userHands,
            ghostHands,
            step: activeStep,
            evaluation: evalResult,
            mirror: shouldMirror,
            highContrast,
            showGhostGuide,
            showLandmarkLabels,
            timeMs: playbackRef.current.virtualTimeMs,
            retryProgress: activeRetryProgress,
          });
        }
      }

      // Sync React UI metrics at ~8Hz (never 60Hz setState)
      if (now - lastUiSync >= 120) {
        lastUiSync = now;
        setEvaluation(evalResult);
        setHoldProgress(holdFramesRef.current / HOLD_TARGET);
        setRetryProgress(activeRetryProgress);
        if (playbackRef.current.frameIndex !== lastSyncedFrame) {
          lastSyncedFrame = playbackRef.current.frameIndex;
          setPlayback({ ...playbackRef.current });
        }
      }

      rafId = requestAnimationFrame(renderLoop);
    };

    rafId = requestAnimationFrame(renderLoop);
    return () => cancelAnimationFrame(rafId);
  }, [
    cameraState,
    currentWalkthrough,
    facingMode,
    highContrast,
    language,
    latestHandsRef,
    mirrorVideo,
    motionEnergyRef,
    showGhostGuide,
    showLandmarkLabels,
    viewMode,
    visibleWalkthroughs.length,
  ]);

  const filteredCatalog = useMemo(() => {
    return visibleWalkthroughs.filter((entry) => {
      if (filter !== 'all' && entry.category !== filter) return false;
      if (!query.trim()) return true;
      const q = query.trim().toLowerCase();
      return (
        entry.label.toLowerCase().includes(q) ||
        entry.summary.toLowerCase().includes(q)
      );
    });
  }, [visibleWalkthroughs, filter, query]);

  const visibleLabels = useMemo(
    () => visibleWalkthroughs.map((w) => w.label),
    [visibleWalkthroughs],
  );
  const navLabels = visibleLabels.length > 0 ? visibleLabels : ALL_WALKTHROUGH_LABELS;
  const currentLabelIdx = Math.max(0, navLabels.indexOf(currentWalkthrough.label));
  const handlePrevSign = () => {
    const prevIdx = (currentLabelIdx - 1 + navLabels.length) % navLabels.length;
    setSelectedLabel(navLabels[prevIdx]);
  };
  const handleNextSign = () => {
    const nextIdx = (currentLabelIdx + 1) % navLabels.length;
    setSelectedLabel(navLabels[nextIdx]);
  };

  const handleSelectStep = (idx: number) => {
    setStepIndex(idx);
    holdFramesRef.current = 0;
    setHoldProgress(0);
    if (playbackRef.current.stepByStepMode) {
      const keyFrame = getKeyFrameForStep(idx, currentWalkthrough.steps.length);
      updatePlayback((prev) => setPlaybackFrame(prev, keyFrame));
    }
  };

  const handleToggleStepByStep = () => {
    const enteringStepMode = !playbackRef.current.stepByStepMode;
    const keyFrame = getKeyFrameForStep(stepIndexRef.current, currentWalkthrough.steps.length);
    updatePlayback((prev) => toggleStepByStepMode(prev, enteringStepMode ? keyFrame : undefined));
    setAutoAdvance(!enteringStepMode);
  };

  const handleTogglePlayPause = () => {
    const wasStepMode = playbackRef.current.stepByStepMode;
    updatePlayback(togglePlayPause);
    if (wasStepMode) {
      setAutoAdvance(true);
    }
  };

  const handleResetSign = () => {
    setStepIndex(0);
    setCompletedSteps(new Set());
    setSignCompleted(false);
    signCompletedRef.current = false;
    holdFramesRef.current = 0;
    wristHistoryRef.current = [];
    setHoldProgress(0);
    setRetryProgress(0);
    updatePlayback((prev) => ({
      ...prev,
      frameIndex: 0,
      frameAccumulatorMs: 0,
      virtualTimeMs: 0,
    }));
  };

  const handleDismissRetryNotice = () => {
    if (retryNoticeTimerRef.current !== null) {
      window.clearTimeout(retryNoticeTimerRef.current);
      retryNoticeTimerRef.current = null;
    }
    setRetryNotice(null);
  };

  const pack = SIGN_LANGUAGE_PACKS[language];
  const isMirroredVideo =
    cameraState === 'active' && facingMode === 'user' && mirrorVideo;
  const isLiveFeed = cameraState === 'active' || cameraState === 'simulated';

  return (
    <div className="space-y-5">
      {/* Top Walkthrough Header & Language / View Switcher */}
      <div className="flex flex-col md:flex-row md:items-center md:justify-between gap-4">
        <div>
          <h1 className="text-xl sm:text-2xl font-bold text-ss-ink tracking-tight">
            Interactive Sign Walkthrough
          </h1>
          <p className="mt-1 text-sm text-ss-ink-muted">
            {pack.name} · Highlights exact 21-point hand landmarks over your video feed
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2.5">
          {/* Language pack segmented control (ASL vs ISL) */}
          <div
            role="group"
            aria-label="Sign language pack"
            className="inline-flex p-1 rounded-xl border border-ss-border bg-ss-subtle"
          >
            {(['ASL', 'ISL'] as const).map((code) => (
              <button
                key={code}
                type="button"
                onClick={() => onChangeLanguage(code)}
                aria-pressed={language === code}
                className={`min-h-[44px] px-3.5 rounded-lg text-xs font-semibold transition-colors whitespace-nowrap ${
                  language === code
                    ? 'bg-ss-accent text-ss-on-accent'
                    : 'text-ss-ink-muted hover:text-ss-ink'
                }`}
              >
                {code === 'ASL' ? 'ASL · 1-hand' : 'ISL · 2-hand'}
              </button>
            ))}
          </div>

          {/* Mode toggle: ISL Vocabulary List (ISL only) + Guided Practice + Walkthrough Catalog */}
          <div
            role="group"
            aria-label="Guide view mode"
            className="inline-flex p-1 rounded-xl border border-ss-border bg-ss-subtle"
          >
            {language === 'ISL' && (
              <button
                type="button"
                data-testid="guide-tab-vocabulary"
                onClick={() => setViewMode('vocabulary')}
                aria-pressed={viewMode === 'vocabulary'}
                className={`min-h-[36px] px-3.5 rounded-lg text-xs font-semibold transition-colors whitespace-nowrap ${
                  viewMode === 'vocabulary'
                    ? 'bg-ss-accent text-ss-on-accent'
                    : 'text-ss-ink-muted hover:text-ss-ink'
                }`}
              >
                ISL Vocabulary ({visibleIslVocab.length})
              </button>
            )}
            <button
              type="button"
              onClick={() => setViewMode('walkthrough')}
              aria-pressed={viewMode === 'walkthrough'}
              className={`min-h-[36px] px-3.5 rounded-lg text-xs font-semibold transition-colors whitespace-nowrap ${
                viewMode === 'walkthrough'
                  ? 'bg-ss-accent text-ss-on-accent'
                  : 'text-ss-ink-muted hover:text-ss-ink'
              }`}
            >
              Guided Practice
            </button>
            <button
              type="button"
              onClick={() => setViewMode('catalog')}
              aria-pressed={viewMode === 'catalog'}
              className={`min-h-[36px] px-3.5 rounded-lg text-xs font-semibold transition-colors whitespace-nowrap ${
                viewMode === 'catalog'
                  ? 'bg-ss-accent text-ss-on-accent'
                  : 'text-ss-ink-muted hover:text-ss-ink'
              }`}
            >
              All Signs ({visibleWalkthroughs.length})
            </button>
          </div>
        </div>
      </div>

      {/* ISL Review Safety Controls & Experimental Notice */}
      {language === 'ISL' && (
        <section
          data-testid="isl-word-vocabulary"
          aria-label="ISL vocabulary review status and guidance safety"
          className="rounded-2xl border border-ss-border bg-ss-surface p-4 sm:p-5 space-y-3"
        >
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h2 className="text-sm font-bold text-ss-ink">
                ISL Vocabulary &amp; Review Gate ({islDynamicWords.length || islSupportedCount} bundled model words · {islReferenceOnlyCount} reference-only)
              </h2>
              <p className="mt-0.5 text-xs text-ss-ink-muted">
                Vocabulary drawn from INCLUDE-50 and the Ramakrishna Mission (RKMVERI) ISL
                dictionary portal (names only, no media used), not yet reviewed by an ISL signer.
                Not the government ISLRTC dictionary.
              </p>
            </div>
          </div>

          {/* Off-by-default toggle to reveal unreviewed draft ISL walkthroughs */}
          <div className="pt-2 border-t border-ss-border flex flex-wrap items-center justify-between gap-3">
            <label className="flex items-center gap-2.5 cursor-pointer text-xs font-semibold text-ss-ink">
              <input
                type="checkbox"
                data-testid="toggle-unreviewed-isl-guidance"
                checked={showUnreviewedIslGuidance}
                onChange={(e) => onToggleUnreviewedIslGuidance(e.target.checked)}
                className="h-4 w-4"
              />
              <span>Show unreviewed ISL guidance</span>
            </label>
            <span className="text-xs text-ss-ink-muted">
              {showUnreviewedIslGuidance
                ? `Showing ${visibleWalkthroughs.length} unreviewed draft ISL walkthroughs with warning banners.`
                : `All ${hiddenUnreviewedCount} unreviewed ISL walkthroughs are hidden until confirmed by an ISL signer.`}
            </span>
          </div>

          {showUnreviewedIslGuidance && (
            <div
              data-testid="isl-unreviewed-guidance-banner"
              role="alert"
              className="rounded-xl border-2 border-ss-warning-border bg-ss-warning-bg px-3 py-2 text-xs font-bold text-ss-warning-text flex items-center gap-2"
            >
              <AlertCircle className="w-4 h-4 shrink-0 text-ss-warning" aria-hidden="true" />
              <span>{ISL_UNREVIEWED_GUIDANCE_BANNER}</span>
            </div>
          )}

          <p className="text-xs text-ss-warning-text">
            <strong>Experimental:</strong> Trained on a small public dataset; accuracy on other
            people and phones is unverified. ISL varies regionally across India, uses facial/body
            grammar not tracked here, and this tool is not a substitute for an interpreter.
          </p>
        </section>
      )}

      {/* ISL Vocabulary List Screen (names & provenance only — zero sign descriptions) */}
      {language === 'ISL' && viewMode === 'vocabulary' && (
        <section
          data-surface="card"
          data-testid="isl-vocabulary-screen"
          aria-label="ISL vocabulary list"
          className="rounded-2xl border border-ss-border bg-ss-surface p-5 sm:p-6 space-y-5"
        >
          <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
            <div>
              <h2 className="text-base font-bold text-ss-ink">
                ISL Vocabulary List ({visibleIslVocab.length} words)
              </h2>
              <p className="mt-0.5 text-xs text-ss-ink-muted">
                Words without bundled model support are listed by name only with no sign
                descriptions or walkthroughs. Every entry starts unreviewed until confirmed by a
                fluent Deaf ISL signer.
              </p>
            </div>
          </div>

          <div className="flex flex-col sm:flex-row gap-3">
            <div className="relative flex-1">
              <Search
                className="w-4 h-4 text-ss-ink-muted absolute left-3.5 top-1/2 -translate-y-1/2 pointer-events-none"
                aria-hidden="true"
              />
              <input
                type="search"
                data-testid="isl-vocab-search"
                value={vocabQuery}
                onChange={(e) => setVocabQuery(e.target.value)}
                placeholder="Search ISL vocabulary by word, category, or source..."
                aria-label="Search ISL vocabulary list"
                className="w-full min-h-[44px] pl-10 pr-4 rounded-xl border border-ss-control bg-ss-raised text-sm text-ss-ink placeholder:text-ss-ink-muted"
              />
            </div>

            <div className="inline-flex p-1 rounded-xl border border-ss-border bg-ss-subtle self-start">
              {(
                [
                  ['all', `All (${visibleIslVocab.length})`],
                  ['supported', `Model Recognition (${islSupportedCount})`],
                  ['reference', `Reference Only (${islReferenceOnlyCount})`],
                ] as const
              ).map(([tabId, tabLabel]) => (
                <button
                  key={tabId}
                  type="button"
                  data-testid={`isl-vocab-filter-${tabId}`}
                  onClick={() => setVocabFilter(tabId)}
                  aria-pressed={vocabFilter === tabId}
                  className={`min-h-[36px] px-3 rounded-lg text-xs font-semibold transition-colors whitespace-nowrap ${
                    vocabFilter === tabId
                      ? 'bg-ss-accent text-ss-on-accent'
                      : 'text-ss-ink-muted hover:text-ss-ink'
                  }`}
                >
                  {tabLabel}
                </button>
              ))}
            </div>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-2.5">
            {filteredIslVocab.map((entry) => {
              const reviewed = isIslWordReviewed(entry.english);
              return (
                <div
                  key={entry.id}
                  data-testid={`isl-vocab-item-${entry.id}`}
                  data-has-model-support={entry.hasModelSupport ? 'true' : 'false'}
                  data-review-status={entry.reviewStatus}
                  className="p-3.5 rounded-xl border border-ss-border bg-ss-subtle space-y-1.5"
                >
                  <div className="flex items-start justify-between gap-2">
                    <div className="text-base font-extrabold text-ss-ink">
                      {entry.english}
                    </div>
                    {entry.hasModelSupport ? (
                      reviewed ? (
                        <span className="text-[10px] font-semibold uppercase tracking-wide text-ss-success-text border border-ss-success-border bg-ss-success-bg px-1.5 py-0.5 rounded shrink-0">
                          reviewed
                        </span>
                      ) : (
                        <span
                          data-testid="isl-vocab-unreviewed-tag"
                          className="text-[10px] font-semibold uppercase tracking-wide text-ss-warning-text border border-ss-warning-border bg-ss-warning-bg px-1.5 py-0.5 rounded shrink-0"
                        >
                          {ISL_UNREVIEWED_TAG}
                        </span>
                      )
                    ) : null}
                  </div>

                  {entry.hasModelSupport ? (
                    <div className="text-xs font-semibold text-ss-accent-text">
                      Bundled INCLUDE-50 recognition
                    </div>
                  ) : (
                    <div
                      data-testid="isl-vocab-no-recognition-label"
                      className="text-xs font-semibold text-ss-warning-text"
                    >
                      {ISL_NO_RECOGNITION_LABEL}
                    </div>
                  )}

                  <div className="text-[11px] text-ss-ink-muted">
                    Category: {entry.category} · Source: {entry.source}
                  </div>

                  {entry.notes && (
                    <div className="text-[11px] text-ss-ink-muted leading-snug">
                      {entry.notes}
                    </div>
                  )}
                </div>
              );
            })}
          </div>
        </section>
      )}

      {/* Empty State when ISL has 0 reviewed walkthroughs and toggle is OFF */}
      {language === 'ISL' &&
        (viewMode === 'walkthrough' || viewMode === 'catalog') &&
        visibleWalkthroughs.length === 0 && (
          <section
            data-surface="card"
            data-testid="isl-no-reviewed-walkthroughs"
            aria-label="No reviewed ISL walkthroughs available"
            className="rounded-2xl border border-ss-border bg-ss-surface p-6 sm:p-8 text-center space-y-4"
          >
            <AlertCircle
              className="w-8 h-8 text-ss-warning mx-auto"
              aria-hidden="true"
            />
            <div className="max-w-lg mx-auto space-y-1.5">
              <h2 className="text-base font-bold text-ss-ink">
                No reviewed ISL walkthroughs yet
              </h2>
              <p className="text-xs sm:text-sm text-ss-ink-muted leading-relaxed">
                All {allWalkthroughs.length} draft ISL walkthroughs are unreviewed and hidden by
                default so unverified sign guidance is never presented as verified. Turn on{' '}
                <strong className="text-ss-ink">“Show unreviewed ISL guidance”</strong> above only if you are reviewing
                drafts with a fluent Deaf ISL signer.
              </p>
            </div>
            <div className="flex flex-wrap items-center justify-center gap-2.5">
              <button
                type="button"
                onClick={() => setViewMode('vocabulary')}
                className="min-h-[42px] px-4 rounded-xl bg-ss-accent hover:bg-ss-accent-hover active:bg-ss-accent-pressed text-ss-on-accent text-xs font-semibold transition-colors"
              >
                View ISL Vocabulary List ({visibleIslVocab.length} words)
              </button>
            </div>
          </section>
        )}

      {/* Mode 1: Two-Zone Interactive Walkthrough Stage */}
      {viewMode === 'walkthrough' && visibleWalkthroughs.length > 0 && (
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
          {/* Left Zone (7 cols): Live Hand Video Feed + Specific Landmark Highlighting */}
          <section
            data-surface="card"
            aria-label="Interactive landmark walkthrough video stage"
            className="lg:col-span-7 rounded-2xl border border-ss-border bg-ss-surface overflow-hidden"
          >
            {/* Stage Toolbar */}
            <div className="px-4 py-3 border-b border-ss-border flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2 text-xs font-medium text-ss-ink-secondary">
                {cameraState === 'active' ? (
                  <>
                    <span
                      className="h-2.5 w-2.5 rounded-full bg-ss-error-solid shrink-0"
                      aria-hidden="true"
                    />
                    <span className="font-semibold text-ss-error-text">
                      Camera On
                    </span>
                    <span aria-hidden="true" className="text-ss-ink-muted">
                      ·
                    </span>
                    <span>On-device only</span>
                  </>
                ) : cameraState === 'paused' ? (
                  <>
                    <CameraOff className="w-4 h-4 text-ss-warning-text" aria-hidden="true" />
                    <span className="font-semibold text-ss-warning-text">
                      Camera paused, tap to resume
                    </span>
                  </>
                ) : cameraState === 'simulated' ? (
                  <>
                    <Hand className="w-4 h-4 text-ss-accent-text" aria-hidden="true" />
                    <span className="font-semibold text-ss-accent-text">
                      Demo Hand Active
                    </span>
                    <span aria-hidden="true" className="text-ss-ink-muted">
                      ·
                    </span>
                    <span>Interactive preview</span>
                  </>
                ) : (
                  <>
                    <Camera className="w-4 h-4 text-ss-ink-muted" aria-hidden="true" />
                    <span className="text-ss-ink font-semibold">Target Guide Preview</span>
                    <span aria-hidden="true" className="text-ss-ink-muted">
                      ·
                    </span>
                    <span className="text-ss-ink-muted">
                      Start camera for live tracking
                    </span>
                  </>
                )}
              </div>

              <div className="flex flex-wrap items-center gap-1.5">
                <button
                  type="button"
                  onClick={() => setShowGhostGuide((v) => !v)}
                  aria-pressed={showGhostGuide}
                  className={`min-h-[38px] px-3 rounded-xl border text-xs font-semibold inline-flex items-center gap-1.5 transition-colors whitespace-nowrap ${
                    showGhostGuide
                      ? 'border-ss-accent-border bg-ss-accent-subtle text-ss-accent-text'
                      : 'border-ss-control bg-ss-raised text-ss-ink hover:bg-ss-hover'
                  }`}
                >
                  {showGhostGuide ? (
                    <Eye className="w-3.5 h-3.5" aria-hidden="true" />
                  ) : (
                    <EyeOff className="w-3.5 h-3.5" aria-hidden="true" />
                  )}
                  <span>Target Guide</span>
                </button>

                <button
                  type="button"
                  onClick={() => setShowLandmarkLabels((v) => !v)}
                  aria-pressed={showLandmarkLabels}
                  className={`min-h-[38px] px-3 rounded-xl border text-xs font-semibold inline-flex items-center gap-1.5 transition-colors whitespace-nowrap ${
                    showLandmarkLabels
                      ? 'border-ss-accent-border bg-ss-accent-subtle text-ss-accent-text'
                      : 'border-ss-control bg-ss-raised text-ss-ink hover:bg-ss-hover'
                  }`}
                >
                  <Tag className="w-3.5 h-3.5" aria-hidden="true" />
                  <span>Labels</span>
                </button>

                <button
                  type="button"
                  onClick={() => setHapticsEnabled((v) => !v)}
                  aria-pressed={hapticsEnabled}
                  aria-label="Haptics — toggle gentle posture nudges"
                  className={`min-h-[38px] px-3 rounded-xl border text-xs font-semibold inline-flex items-center gap-1.5 transition-colors whitespace-nowrap ${
                    hapticsEnabled
                      ? 'border-ss-accent-border bg-ss-accent-subtle text-ss-accent-text'
                      : 'border-ss-control bg-ss-raised text-ss-ink hover:bg-ss-hover'
                  }`}
                >
                  <Vibrate className="w-3.5 h-3.5" aria-hidden="true" />
                  <span>Haptics</span>
                </button>

                {cameraState === 'active' && (
                  <button
                    type="button"
                    onClick={onSwitchCamera}
                    aria-label="Flip — switch between front and back camera"
                    className="min-h-[38px] px-3 rounded-xl border border-ss-control bg-ss-raised text-ss-ink hover:bg-ss-hover text-xs font-semibold inline-flex items-center gap-1.5 whitespace-nowrap"
                  >
                    <RefreshCw className="w-3.5 h-3.5" aria-hidden="true" />
                    <span>Flip</span>
                  </button>
                )}

                {isLiveFeed || cameraState === 'starting' ? (
                  <button
                    type="button"
                    onClick={onStopCamera}
                    className="min-h-[38px] px-3 rounded-xl bg-ss-error-solid hover:bg-ss-error-solid-hover text-ss-on-error text-xs font-semibold inline-flex items-center gap-1.5 whitespace-nowrap"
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
                  <button
                    type="button"
                    onClick={onStartCamera}
                    className="min-h-[38px] px-3.5 rounded-xl bg-ss-accent hover:bg-ss-accent-hover active:bg-ss-accent-pressed text-ss-on-accent text-xs font-semibold inline-flex items-center gap-1.5 whitespace-nowrap transition-colors"
                  >
                    <Camera className="w-3.5 h-3.5" aria-hidden="true" />
                    <span>{cameraState === 'paused' ? 'Resume Camera' : 'Start Camera'}</span>
                  </button>
                )}
              </div>
            </div>

            {/* Live Video + Landmark Highlighting Canvas */}
            <div className="relative aspect-[4/3] w-full bg-ss-camera overflow-hidden flex items-center justify-center">
              <video
                ref={walkthroughVideoRef}
                playsInline
                muted
                autoPlay
                className={`absolute inset-0 w-full h-full object-cover ${
                  cameraState === 'active' ? 'opacity-100' : 'opacity-0 pointer-events-none'
                } ${isMirroredVideo ? 'scale-x-[-1]' : ''}`}
              />

              {cameraState !== 'active' && (
                <div
                  aria-hidden="true"
                  className="absolute inset-0 bg-ss-camera"
                />
              )}

              <canvas
                ref={overlayCanvasRef}
                data-testid="walkthrough-canvas"
                width={640}
                height={480}
                className="absolute inset-0 w-full h-full object-cover pointer-events-none"
              />

              {/* Top-left unobtrusive active step & playback kicker over scrim */}
              <div
                data-testid="walkthrough-stage-hud"
                className="absolute top-3 left-3 z-10 px-3 py-1.5 rounded-lg bg-ss-camera-scrim border border-ss-camera-border text-xs text-ss-camera-muted flex flex-wrap items-center gap-2"
              >
                <span className="font-bold text-ss-camera-ink">
                  Sign {currentWalkthrough.label}
                </span>
                <span aria-hidden="true" className="text-ss-camera-muted">
                  ·
                </span>
                <span className="font-mono tabular-nums text-ss-camera-accent">
                  Step {stepIndex + 1}/{currentWalkthrough.steps.length}
                </span>
                {playback.stepByStepMode ? (
                  <>
                    <span aria-hidden="true" className="text-ss-camera-muted">
                      ·
                    </span>
                    <span className="font-semibold text-ss-camera-warning">Step-by-Step</span>
                    <span aria-hidden="true" className="text-ss-camera-muted">
                      ·
                    </span>
                    <span className="font-mono tabular-nums text-ss-camera-ink">
                      Frame {playback.frameIndex + 1}/{WALKTHROUGH_TOTAL_FRAMES}
                    </span>
                  </>
                ) : !playback.isPlaying ? (
                  <>
                    <span aria-hidden="true" className="text-ss-camera-muted">
                      ·
                    </span>
                    <span className="font-semibold text-ss-camera-warning">Paused</span>
                    <span aria-hidden="true" className="text-ss-camera-muted">
                      ·
                    </span>
                    <span className="font-mono tabular-nums text-ss-camera-ink">
                      Frame {playback.frameIndex + 1}/{WALKTHROUGH_TOTAL_FRAMES}
                    </span>
                  </>
                ) : playback.speed < 1 ? (
                  <>
                    <span aria-hidden="true" className="text-ss-camera-muted">
                      ·
                    </span>
                    <span className="font-mono tabular-nums font-semibold text-ss-camera-accent">
                      {formatPlaybackSpeedLabel(playback.speed)} Slow-Mo
                    </span>
                  </>
                ) : null}
              </div>

              {/* Persistent screen-reader live region so retry announcements are always spoken */}
              <div
                data-testid="retry-live-region"
                aria-live="polite"
                aria-atomic="true"
                className="sr-only"
              >
                {retryNotice ?? ''}
              </div>

              {/* Top-right live retry gesture progress or dismissible confirmation banner */}
              {retryNotice ? (
                <div
                  data-testid="retry-notice"
                  role="status"
                  className="absolute top-3 right-3 z-20 max-w-[calc(100%-1.5rem)] pl-3 pr-1.5 py-1.5 rounded-lg bg-ss-camera-close-solid border border-ss-camera-close text-xs font-semibold text-ss-on-error flex items-center gap-2 shadow-md"
                >
                  <RotateCcw className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
                  <span>{retryNotice}</span>
                  <button
                    type="button"
                    onClick={handleDismissRetryNotice}
                    aria-label="Dismiss retry notice"
                    className="min-h-[28px] min-w-[28px] inline-flex items-center justify-center rounded-md hover:bg-ss-camera-close-bg shrink-0"
                  >
                    <X className="w-3.5 h-3.5" aria-hidden="true" />
                  </button>
                </div>
              ) : isLiveFeed && retryProgress >= 0.25 ? (
                <div
                  role="status"
                  className="absolute top-3 right-3 z-20 px-3 py-1.5 rounded-lg bg-ss-camera-scrim border border-ss-camera-close text-xs font-semibold text-ss-camera-close flex items-center gap-1.5"
                >
                  <RotateCcw className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
                  <span>Shake wrist to retry ({Math.round(retryProgress * 100)}%)</span>
                </div>
              ) : null}

              {/* Camera-off floating quick-start controls (keeps target skeleton clearly visible behind) */}
              {!isLiveFeed && !retryNotice && (
                <div className="absolute top-3 right-3 z-10 flex items-center gap-2">
                  <button
                    type="button"
                    onClick={onStartSimulator}
                    className="min-h-[38px] px-3 rounded-xl bg-ss-camera-panel hover:bg-ss-camera-panel-hover border border-ss-camera-border text-ss-camera-ink text-xs font-semibold inline-flex items-center gap-1.5 whitespace-nowrap"
                  >
                    <Sparkles className="w-3.5 h-3.5 text-ss-camera-accent" aria-hidden="true" />
                    <span>Try Demo Hand</span>
                  </button>
                </div>
              )}

              {/* Solid translucent Deep Navy bottom scrim with 3-tier dual-coded live coaching feedback + hold bar */}
              <div className="absolute inset-x-0 bottom-0 z-10 bg-ss-camera-scrim border-t border-ss-camera-border px-4 py-3">
                <div className="flex flex-col sm:flex-row sm:items-end justify-between gap-3">
                  <div className="min-w-0">
                    <div className="flex flex-wrap items-center gap-2 text-xs font-semibold">
                      {!isLiveFeed ? (
                        <span className="text-ss-camera-accent">
                          Previewing target hand landmarks
                        </span>
                      ) : evaluation.postureState === 'aligned' ? (
                        <span
                          data-testid="walkthrough-status"
                          className="inline-flex items-center gap-1.5 text-ss-camera-success"
                        >
                          <CheckCircle2 className="w-4 h-4 shrink-0" aria-hidden="true" />
                          <span>Aligned</span>
                        </span>
                      ) : evaluation.postureState === 'close' ? (
                        <span
                          data-testid="walkthrough-status"
                          className="inline-flex items-center gap-1.5 text-ss-camera-close"
                        >
                          <ArrowUpRight className="w-4 h-4 shrink-0" aria-hidden="true" />
                          <span>Almost there — nudge closer</span>
                        </span>
                      ) : (
                        <span
                          data-testid="walkthrough-status"
                          className="inline-flex items-center gap-1.5 text-ss-camera-warning"
                        >
                          <AlertCircle className="w-4 h-4 shrink-0" aria-hidden="true" />
                          <span>Adjust landmarks</span>
                        </span>
                      )}
                      {isLiveFeed && evaluation.postureState === 'close' && hapticsEnabled && (
                        <span
                          className={`inline-flex items-center gap-1 text-[11px] font-medium transition-opacity text-ss-camera-close ${
                            nudgePulse ? 'opacity-100' : 'opacity-85'
                          }`}
                        >
                          <Vibrate className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
                          <span>Gentle nudge</span>
                        </span>
                      )}
                      {currentWalkthrough.handsRequired === 2 && (
                        <>
                          <span aria-hidden="true" className="text-ss-camera-muted">
                            ·
                          </span>
                          <span className="text-ss-camera-muted font-mono tabular-nums">
                            Hands: {evaluation.handsDetected}/2
                          </span>
                        </>
                      )}
                    </div>
                    <p
                      data-testid="walkthrough-coach-tip"
                      className="mt-1 text-sm sm:text-base font-semibold text-ss-camera-ink leading-snug"
                    >
                      {isLiveFeed ? evaluation.coachTip : currentStep.instruction}
                    </p>
                  </div>

                  {/* Step closeness / hold confirmation meter */}
                  <div className="w-full sm:w-44 shrink-0">
                    <div className="flex items-center justify-between text-[11px] font-medium text-ss-camera-muted mb-1">
                      <span>
                        {evaluation.postureState === 'aligned'
                          ? 'Hold to confirm'
                          : evaluation.postureState === 'close'
                            ? 'Pose closeness'
                            : 'Step match'}
                      </span>
                      <span className="font-mono tabular-nums">
                        {Math.round(
                          (evaluation.postureState === 'aligned'
                            ? Math.max(evaluation.progress, holdProgress)
                            : evaluation.postureState === 'close'
                              ? evaluation.closenessScore
                              : evaluation.progress) * 100,
                        )}
                        %
                      </span>
                    </div>
                    <div className="h-2 w-full rounded-full bg-ss-camera-panel border border-ss-camera-border overflow-hidden">
                      <div
                        className={`h-full transition-[width] duration-75 ${
                          evaluation.postureState === 'aligned'
                            ? 'bg-ss-camera-success'
                            : evaluation.postureState === 'close'
                              ? 'bg-ss-camera-close'
                              : 'bg-ss-camera-warning'
                        }`}
                        style={{
                          width: `${Math.round(
                            (evaluation.postureState === 'aligned'
                              ? Math.max(0.35, holdProgress)
                              : evaluation.postureState === 'close'
                                ? evaluation.closenessScore
                                : evaluation.progress) * 100,
                          )}%`,
                        }}
                      />
                    </div>
                  </div>
                </div>
              </div>
            </div>

            {/* Slow-Motion & Step-by-Step Playback Controls */}
            <div
              data-testid="guide-playback-controls"
              className="px-3 sm:px-4 py-3 border-t border-ss-border bg-ss-surface space-y-2.5"
            >
              <div className="flex flex-wrap items-center justify-between gap-1.5">
                {/* Play/Pause, Frame Stepping, and Step-by-Step Mode */}
                <div className="flex flex-wrap items-center gap-1">
                  <button
                    type="button"
                    data-testid="guide-play-pause"
                    onClick={handleTogglePlayPause}
                    aria-pressed={playback.isPlaying && !playback.stepByStepMode}
                    aria-label={
                      playback.isPlaying && !playback.stepByStepMode
                        ? 'Pause guide animation'
                        : 'Play guide animation'
                    }
                    className={`min-h-[38px] px-2.5 rounded-xl border text-xs font-semibold inline-flex items-center gap-1.5 transition-colors whitespace-nowrap ${
                      playback.isPlaying && !playback.stepByStepMode
                        ? 'border-ss-control bg-ss-raised text-ss-ink hover:bg-ss-hover'
                        : 'border-ss-accent bg-ss-accent hover:bg-ss-accent-hover active:bg-ss-accent-pressed text-ss-on-accent'
                    }`}
                  >
                    {playback.isPlaying && !playback.stepByStepMode ? (
                      <>
                        <Pause className="w-3.5 h-3.5" aria-hidden="true" />
                        <span>Pause</span>
                      </>
                    ) : (
                      <>
                        <Play className="w-3.5 h-3.5" aria-hidden="true" />
                        <span>Play</span>
                      </>
                    )}
                  </button>

                  <button
                    type="button"
                    data-testid="guide-step-back"
                    onClick={() =>
                      updatePlayback((prev) => stepPlaybackFrame(prev, -WALKTHROUGH_FRAME_STEP))
                    }
                    aria-label="Back — step animation backward"
                    title={`Step backward ${WALKTHROUGH_FRAME_STEP} frames`}
                    className="min-h-[38px] px-2 rounded-xl border border-ss-control bg-ss-raised hover:bg-ss-hover text-ss-ink inline-flex items-center gap-1 text-xs font-semibold whitespace-nowrap"
                  >
                    <SkipBack className="w-3.5 h-3.5" aria-hidden="true" />
                    <span className="hidden sm:inline">Back</span>
                  </button>

                  <button
                    type="button"
                    data-testid="guide-step-forward"
                    onClick={() =>
                      updatePlayback((prev) => stepPlaybackFrame(prev, WALKTHROUGH_FRAME_STEP))
                    }
                    aria-label="Fwd — step animation forward"
                    title={`Step forward ${WALKTHROUGH_FRAME_STEP} frames`}
                    className="min-h-[38px] px-2 rounded-xl border border-ss-control bg-ss-raised hover:bg-ss-hover text-ss-ink inline-flex items-center gap-1 text-xs font-semibold whitespace-nowrap"
                  >
                    <span className="hidden sm:inline">Fwd</span>
                    <SkipForward className="w-3.5 h-3.5" aria-hidden="true" />
                  </button>

                  <button
                    type="button"
                    data-testid="guide-step-mode-toggle"
                    onClick={handleToggleStepByStep}
                    aria-pressed={playback.stepByStepMode}
                    className={`min-h-[38px] px-2.5 rounded-xl border text-xs font-semibold inline-flex items-center gap-1.5 transition-colors whitespace-nowrap ${
                      playback.stepByStepMode
                        ? 'border-ss-accent-border bg-ss-accent-subtle text-ss-accent-text'
                        : 'border-ss-control bg-ss-raised text-ss-ink hover:bg-ss-hover'
                    }`}
                  >
                    <ListOrdered className="w-3.5 h-3.5" aria-hidden="true" />
                    <span>Step-by-Step</span>
                  </button>
                </div>

                {/* Slow-Motion Toggle & Speed Selector */}
                <div className="flex flex-wrap items-center gap-1">
                  <button
                    type="button"
                    data-testid="guide-slowmo-toggle"
                    onClick={() => updatePlayback(toggleSlowMotion)}
                    aria-pressed={playback.speed < 1}
                    className={`min-h-[38px] px-2.5 rounded-xl border text-xs font-semibold inline-flex items-center gap-1.5 transition-colors whitespace-nowrap ${
                      playback.speed < 1
                        ? 'border-ss-accent-border bg-ss-accent-subtle text-ss-accent-text'
                        : 'border-ss-control bg-ss-raised text-ss-ink hover:bg-ss-hover'
                    }`}
                  >
                    <Gauge className="w-3.5 h-3.5" aria-hidden="true" />
                    <span>Slow-Mo</span>
                  </button>

                  <div
                    role="group"
                    aria-label="Playback speed"
                    className="inline-flex p-0.5 rounded-xl border border-ss-border bg-ss-subtle"
                  >
                    {PLAYBACK_SPEED_OPTIONS.map((spd) => {
                      const active = playback.speed === spd;
                      return (
                        <button
                          key={spd}
                          type="button"
                          data-testid={`guide-speed-${spd}`}
                          onClick={() => updatePlayback((prev) => setPlaybackSpeed(prev, spd))}
                          aria-pressed={active}
                          className={`min-h-[34px] px-2 rounded-lg text-xs font-mono tabular-nums font-semibold transition-colors whitespace-nowrap ${
                            active
                              ? 'bg-ss-accent text-ss-on-accent'
                              : 'text-ss-ink-muted hover:text-ss-ink'
                          }`}
                        >
                          {formatPlaybackSpeedLabel(spd)}
                        </button>
                      );
                    })}
                  </div>
                </div>
              </div>

              {/* Labeled Motion Frame Scrubber */}
              <div className="flex items-center gap-2 sm:gap-3 min-w-0">
                <label
                  htmlFor="guide-frame-scrubber"
                  className="text-[11px] font-semibold text-ss-ink-muted whitespace-nowrap shrink-0"
                >
                  Motion Frame
                </label>
                <input
                  id="guide-frame-scrubber"
                  data-testid="guide-frame-scrubber"
                  type="range"
                  min={0}
                  max={WALKTHROUGH_TOTAL_FRAMES - 1}
                  step={1}
                  value={playback.frameIndex}
                  onChange={(e) => {
                    const nextFrame = Number(e.target.value);
                    updatePlayback((prev) => setPlaybackFrame(prev, nextFrame));
                  }}
                  aria-label="Scrub walkthrough animation frame"
                  className="flex-1 min-w-0 w-full h-2 cursor-pointer"
                />
                <span
                  data-testid="guide-frame-readout"
                  className="text-[11px] font-mono tabular-nums text-ss-ink-secondary whitespace-nowrap shrink-0"
                >
                  {String(playback.frameIndex + 1).padStart(2, '0')}/{WALKTHROUGH_TOTAL_FRAMES} ·{' '}
                  {formatPlaybackSpeedLabel(playback.speed)}
                </span>
              </div>

              {playback.stepByStepMode && (
                <p
                  data-testid="guide-step-mode-hint"
                  className="text-[11px] text-ss-ink-muted leading-snug"
                >
                  Step-by-step mode is active — continuous motion and auto-advance are paused so you
                  can inspect each formation step or scrub frames at your own pace.
                </p>
              )}
            </div>

            {/* Interactive Sign Switcher + Demo Posture Tester Bar */}
            <div className="px-3 sm:px-4 py-3 border-t border-ss-border bg-ss-subtle space-y-2.5">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex items-center gap-1.5 w-full sm:w-auto min-w-0">
                  <button
                    type="button"
                    onClick={handlePrevSign}
                    aria-label="Prev — previous sign"
                    className="min-h-[44px] px-2 sm:px-2.5 rounded-xl border border-ss-control bg-ss-raised hover:bg-ss-hover text-ss-ink inline-flex items-center gap-1 text-xs font-semibold whitespace-nowrap shrink-0"
                  >
                    <ChevronLeft className="w-4 h-4 shrink-0" aria-hidden="true" />
                    <span>Prev</span>
                  </button>

                  <select
                    value={currentWalkthrough.label}
                    onChange={(e) => setSelectedLabel(e.target.value)}
                    aria-label="Choose sign to walk through"
                    className="min-w-0 flex-1 sm:flex-initial max-w-full min-h-[44px] px-2 sm:px-3 rounded-xl border border-ss-control bg-ss-raised text-xs font-semibold text-ss-ink"
                  >
                    {visibleWalkthroughs.some((w) => w.category === 'word') && (
                      <optgroup label="Basic Words">
                        {BASIC_WORDS.filter((w) => visibleLabels.includes(w)).map((w) => (
                          <option key={w} value={w}>
                            {w}
                          </option>
                        ))}
                      </optgroup>
                    )}
                    {visibleWalkthroughs.some((w) => w.category === 'letter') && (
                      <optgroup label="Alphabet A–Z">
                        {ASL_LETTERS.filter((l) => visibleLabels.includes(l)).map((l) => {
                          const isDynamicLetter = language === 'ISL' ? l === 'J' : l === 'J' || l === 'Z';
                          return (
                            <option key={l} value={l}>
                              Letter {l}
                              {isDynamicLetter ? ' (Dynamic)' : ''}
                            </option>
                          );
                        })}
                      </optgroup>
                    )}
                  </select>

                  <button
                    type="button"
                    onClick={handleNextSign}
                    aria-label="Next sign"
                    className="min-h-[44px] px-2 sm:px-2.5 rounded-xl border border-ss-control bg-ss-raised hover:bg-ss-hover text-ss-ink inline-flex items-center gap-1 text-xs font-semibold whitespace-nowrap shrink-0"
                  >
                    <span>Next</span>
                    <ChevronRight className="w-4 h-4 shrink-0" aria-hidden="true" />
                  </button>
                </div>

                {/* When Demo Hand is active, let user test neutral, close-but-incorrect, matched, and retry-shake poses */}
                {cameraState === 'simulated' && (
                  <div className="flex flex-wrap items-center gap-1.5">
                    <span className="text-[11px] font-medium text-ss-ink-muted">
                      Demo hand:
                    </span>
                    <button
                      type="button"
                      onClick={() => setDemoPosture('neutral')}
                      aria-pressed={demoPosture === 'neutral'}
                      className={`min-h-[34px] px-2.5 rounded-lg text-xs font-semibold transition-colors whitespace-nowrap ${
                        demoPosture === 'neutral'
                          ? 'bg-ss-warning text-ss-on-warning'
                          : 'bg-ss-raised border border-ss-control text-ss-ink hover:bg-ss-hover'
                      }`}
                    >
                      Needs Adjust
                    </button>
                    <button
                      type="button"
                      onClick={() => setDemoPosture('close')}
                      aria-pressed={demoPosture === 'close'}
                      className={`min-h-[34px] px-2.5 rounded-lg text-xs font-semibold transition-colors whitespace-nowrap ${
                        demoPosture === 'close'
                          ? 'bg-ss-close-solid text-ss-on-error'
                          : 'bg-ss-raised border border-ss-control text-ss-ink hover:bg-ss-hover'
                      }`}
                    >
                      Close (Almost)
                    </button>
                    <button
                      type="button"
                      onClick={() => setDemoPosture('match')}
                      aria-pressed={demoPosture === 'match'}
                      className={`min-h-[34px] px-2.5 rounded-lg text-xs font-semibold transition-colors whitespace-nowrap ${
                        demoPosture === 'match'
                          ? 'bg-ss-success text-ss-on-success'
                          : 'bg-ss-raised border border-ss-control text-ss-ink hover:bg-ss-hover'
                      }`}
                    >
                      Match Target Pose
                    </button>
                    <button
                      type="button"
                      onClick={() => {
                        wristHistoryRef.current = [];
                        setDemoPosture('retry');
                      }}
                      aria-pressed={demoPosture === 'retry'}
                      className={`min-h-[34px] px-2.5 rounded-lg text-xs font-semibold inline-flex items-center gap-1 transition-colors whitespace-nowrap ${
                        demoPosture === 'retry'
                          ? 'bg-ss-accent text-ss-on-accent'
                          : 'bg-ss-raised border border-ss-control text-ss-ink hover:bg-ss-hover'
                      }`}
                    >
                      <RotateCcw className="w-3 h-3" aria-hidden="true" />
                      <span>Retry Shake</span>
                    </button>
                  </div>
                )}
              </div>

              {/* Clean unboxed visual landmark & gesture legend */}
              <div className="flex flex-wrap items-center gap-x-4 gap-y-1 text-[11px] text-ss-ink-muted">
                <span>
                  <strong className="text-ss-success-text">✓ Emerald:</strong>{' '}
                  Aligned
                </span>
                <span>
                  <strong className="text-ss-close-text">↗ Coral:</strong>{' '}
                  Close — follow arrow nudge
                </span>
                <span>
                  <strong className="text-ss-warning-text">• Amber:</strong>{' '}
                  Adjust joint
                </span>
                <span>
                  <strong className="text-ss-ink">↻ Quick wrist shake:</strong>{' '}
                  Retry sign
                </span>
              </div>
            </div>
          </section>

          {/* Right Zone (5 cols): Interactive Step-by-Step Formation Deck */}
          <aside
            data-surface="card"
            aria-label="Sign formation steps"
            className="lg:col-span-5 rounded-2xl border border-ss-border bg-ss-surface p-5 sm:p-6 space-y-5"
          >
            {/* Sign Heading & Unboxed Metadata */}
            <div>
              <div className="flex items-baseline justify-between gap-3">
                <h2
                  data-testid="walkthrough-sign-title"
                  className="text-3xl font-extrabold text-ss-ink tracking-tight"
                >
                  {currentWalkthrough.label}
                </h2>
                <span className="text-xs font-medium text-ss-ink-muted">
                  {language} ·{' '}
                  {currentWalkthrough.handsRequired === 2 ? '2 hands' : '1 hand'} ·{' '}
                  {currentWalkthrough.isDynamic ? 'Dynamic motion' : 'Static hold'}
                </span>
              </div>
              {currentWalkthrough.needsSignerReview && (
                <div
                  data-testid="needs-signer-review-badge"
                  role="alert"
                  className="mt-2.5 rounded-xl border-2 border-ss-warning-border bg-ss-warning-bg px-3 py-2.5 text-xs text-ss-warning-text space-y-1"
                >
                  <div className="inline-flex items-center gap-1.5 font-bold">
                    <AlertCircle className="w-4 h-4 shrink-0 text-ss-warning" aria-hidden="true" />
                    <span>Not reviewed by an ISL signer. May be incorrect.</span>
                  </div>
                  {currentWalkthrough.signerReviewNote && (
                    <p className="leading-relaxed">
                      {currentWalkthrough.signerReviewNote}
                    </p>
                  )}
                </div>
              )}
              {language === 'ASL' && (
                <div
                  data-testid="asl-unreviewed-guidance-note"
                  className="mt-2.5 rounded-xl border border-ss-warning-border bg-ss-warning-bg px-3 py-2.5 text-xs text-ss-warning-text space-y-1"
                >
                  <div className="inline-flex items-center gap-1.5 font-bold">
                    <AlertCircle className="w-4 h-4 shrink-0 text-ss-warning" aria-hidden="true" />
                    <span>Not reviewed by an ASL signer. May be incorrect.</span>
                  </div>
                  <p className="leading-relaxed">
                    Draft landmark guide authored from written ASL descriptions; verify handshapes
                    with a fluent ASL signer.
                  </p>
                </div>
              )}
              <p className="mt-2 text-sm leading-relaxed text-ss-ink-secondary">
                {currentWalkthrough.summary}
              </p>
            </div>

            {/* Completed Sign Confirmation */}
            {signCompleted && (
              <div
                data-testid="walkthrough-sign-completed"
                role="status"
                className="p-3.5 rounded-xl border border-ss-success-border bg-ss-success-bg flex items-center justify-between gap-3"
              >
                <div className="flex items-center gap-2.5 min-w-0">
                  <CheckCircle2
                    className="w-5 h-5 text-ss-success shrink-0"
                    aria-hidden="true"
                  />
                  <div className="text-xs sm:text-sm font-semibold text-ss-success-text">
                    Great job — you formed “{currentWalkthrough.label}”!
                  </div>
                </div>
                <button
                  type="button"
                  onClick={handleNextSign}
                  className="min-h-[36px] px-3 rounded-lg bg-ss-success hover:bg-ss-success-hover text-ss-on-success text-xs font-semibold whitespace-nowrap shrink-0"
                >
                  Next Sign
                </button>
              </div>
            )}

            {/* Step List (Click any step to highlight its exact landmarks on the live video feed) */}
            <div className="space-y-2.5">
              <div className="flex items-center justify-between">
                <span className="text-xs font-semibold text-ss-ink-muted">
                  Tap a step to highlight its landmarks
                </span>
                <button
                  type="button"
                  onClick={handleResetSign}
                  className="text-xs font-semibold text-ss-ink-muted hover:text-ss-ink inline-flex items-center gap-1"
                >
                  <RotateCcw className="w-3.5 h-3.5" aria-hidden="true" />
                  <span>Reset</span>
                </button>
              </div>

              <ol className="space-y-2.5">
                {currentWalkthrough.steps.map((step, idx) => {
                  const isActive = idx === stepIndex;
                  const isDone = completedSteps.has(idx);
                  const landmarkNames = step.highlightLandmarks
                    .slice(0, 5)
                    .map((id) => LANDMARK_SHORT_NAMES[id] ?? `#${id}`)
                    .join(' · ');

                  return (
                    <li key={step.id}>
                      <button
                        type="button"
                        onClick={() => handleSelectStep(idx)}
                        aria-current={isActive ? 'step' : undefined}
                        className={`w-full text-left p-3.5 rounded-xl border transition-colors ${
                          isActive
                            ? 'border-ss-accent-border bg-ss-accent-subtle'
                            : isDone
                              ? 'border-ss-success-border bg-ss-success-bg hover:opacity-95'
                              : 'border-ss-border bg-ss-subtle hover:bg-ss-hover'
                        }`}
                      >
                        <div className="flex items-center justify-between gap-2">
                          <span className="text-sm font-bold text-ss-ink">
                            0{idx + 1}. {step.title}
                          </span>
                          <span
                            className={`text-[11px] font-semibold whitespace-nowrap ${
                              isDone
                                ? 'text-ss-success-text'
                                : isActive
                                  ? 'text-ss-accent-text'
                                  : 'text-ss-ink-muted'
                            }`}
                          >
                            {isDone ? '✓ Done' : isActive ? 'Active' : 'Upcoming'}
                          </span>
                        </div>
                        <p className="mt-1 text-xs leading-relaxed text-ss-ink-secondary">
                          {step.instruction}
                        </p>
                        <div className="mt-2 font-mono text-[11px] text-ss-ink-muted">
                          Landmarks: {landmarkNames}
                          {step.secondaryLandmarks && step.secondaryLandmarks.length > 0
                            ? ` + 2nd hand (${step.secondaryLandmarks.map((n) => `#${n}`).join(', ')})`
                            : ''}
                        </div>
                      </button>
                    </li>
                  );
                })}
              </ol>
            </div>

            {/* Step Controls + Auto-Advance */}
            <div className="pt-2 border-t border-ss-border space-y-3">
              <div className="grid grid-cols-2 gap-2.5">
                <button
                  type="button"
                  onClick={() => handleSelectStep(Math.max(0, stepIndex - 1))}
                  disabled={stepIndex === 0}
                  className="min-h-[42px] px-4 rounded-xl border border-ss-control bg-ss-raised text-xs font-semibold text-ss-ink hover:bg-ss-hover disabled:bg-ss-disabled-bg disabled:text-ss-disabled-text disabled:border-ss-border disabled:cursor-not-allowed inline-flex items-center justify-center gap-1.5 whitespace-nowrap"
                >
                  <ChevronLeft className="w-4 h-4" aria-hidden="true" />
                  <span>Previous Step</span>
                </button>
                <button
                  type="button"
                  onClick={() =>
                    handleSelectStep(
                      Math.min(currentWalkthrough.steps.length - 1, stepIndex + 1),
                    )
                  }
                  disabled={stepIndex >= currentWalkthrough.steps.length - 1}
                  className="min-h-[42px] px-4 rounded-xl border border-ss-control bg-ss-raised text-xs font-semibold text-ss-ink hover:bg-ss-hover disabled:bg-ss-disabled-bg disabled:text-ss-disabled-text disabled:border-ss-border disabled:cursor-not-allowed inline-flex items-center justify-center gap-1.5 whitespace-nowrap"
                >
                  <span>Next Step</span>
                  <ChevronRight className="w-4 h-4" aria-hidden="true" />
                </button>
              </div>

              <label className="flex items-center justify-between gap-3 text-xs font-medium text-ss-ink-secondary cursor-pointer">
                <span>Auto-advance step when landmarks align</span>
                <input
                  type="checkbox"
                  checked={autoAdvance}
                  onChange={(e) => setAutoAdvance(e.target.checked)}
                  className="h-4 w-4 rounded"
                />
              </label>

              <button
                type="button"
                onClick={() => onPracticeInSimulator(currentWalkthrough.label)}
                className="w-full min-h-[46px] px-5 rounded-xl bg-ss-accent hover:bg-ss-accent-hover active:bg-ss-accent-pressed text-ss-on-accent font-semibold text-sm inline-flex items-center justify-center gap-2 transition-colors whitespace-nowrap"
              >
                <Play className="w-4 h-4" aria-hidden="true" />
                <span>Test “{currentWalkthrough.label}” in Live Interpreter</span>
              </button>
            </div>
          </aside>
        </div>
      )}

      {/* Mode 2: Searchable Sign Catalog (Clicking any sign launches its Interactive Walkthrough) */}
      {viewMode === 'catalog' && visibleWalkthroughs.length > 0 && (
        <section
          data-surface="card"
          aria-label="Sign catalog"
          className="rounded-2xl border border-ss-border bg-ss-surface p-5 sm:p-6 space-y-5"
        >
          <div className="flex flex-col sm:flex-row gap-3">
            <div className="relative flex-1">
              <Search
                className="w-4 h-4 text-ss-ink-muted absolute left-3.5 top-1/2 -translate-y-1/2 pointer-events-none"
                aria-hidden="true"
              />
              <input
                type="search"
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                placeholder={`Search ${language} letters or words...`}
                aria-label="Search sign language guide"
                className="w-full min-h-[44px] pl-10 pr-4 rounded-xl border border-ss-control bg-ss-raised text-sm text-ss-ink placeholder:text-ss-ink-muted"
              />
            </div>

            <div className="inline-flex p-1 rounded-xl border border-ss-border bg-ss-subtle self-start">
              {(['all', 'word', 'letter'] as const).map((tab) => (
                <button
                  key={tab}
                  type="button"
                  onClick={() => setFilter(tab)}
                  className={`min-h-[36px] px-3.5 rounded-lg text-xs font-semibold transition-colors whitespace-nowrap ${
                    filter === tab
                      ? 'bg-ss-accent text-ss-on-accent'
                      : 'text-ss-ink-muted hover:text-ss-ink'
                  }`}
                >
                  {tab === 'all' ? 'All' : tab === 'word' ? 'Basic Words' : 'Alphabet A–Z'}
                </button>
              ))}
            </div>
          </div>

          <div className="grid grid-cols-2 sm:grid-cols-3 md:grid-cols-4 lg:grid-cols-6 gap-2.5">
            {filteredCatalog.map((item) => {
              const active = item.label === currentWalkthrough.label;
              return (
                <button
                  key={item.label}
                  type="button"
                  onClick={() => {
                    setSelectedLabel(item.label);
                    setViewMode('walkthrough');
                  }}
                  className={`min-h-[82px] p-3.5 rounded-xl border text-left transition-colors flex flex-col justify-between ${
                    active
                      ? 'border-ss-accent-border bg-ss-accent-subtle'
                      : 'border-ss-border bg-ss-subtle hover:bg-ss-hover'
                  }`}
                >
                  <div className="text-xl font-extrabold text-ss-ink">
                    {item.label}
                  </div>
                  <div className="mt-1 space-y-0.5">
                    <div className="text-[11px] text-ss-ink-muted">
                      {item.handsRequired === 2 ? '2 hands' : '1 hand'} ·{' '}
                      {item.steps.length} steps
                    </div>
                    {item.needsSignerReview && (
                      <div className="text-[10px] font-semibold text-ss-warning-text">
                        Not reviewed by an ISL signer. May be incorrect.
                      </div>
                    )}
                    {language === 'ASL' && (
                      <div className="text-[10px] font-semibold text-ss-warning-text">
                        Not reviewed by an ASL signer. May be incorrect.
                      </div>
                    )}
                  </div>
                </button>
              );
            })}
          </div>
        </section>
      )}
    </div>
  );
};
