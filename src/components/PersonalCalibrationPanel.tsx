import React, { useMemo, useRef, useState } from 'react';
import {
  AlertTriangle,
  CheckCircle2,
  Download,
  Hand,
  RotateCcw,
  ShieldCheck,
  Sliders,
  Sparkles,
  Upload,
} from 'lucide-react';
import { CameraState } from '../hooks/useSignCamera';
import { generateSimulatedHandPose } from '../ml/aslClassifier';
import { getRecommendedCalibrationLetters } from '../ml/confusableGroups';
import { normalizeTwoHandFrame } from '../ml/normalization';
import {
  CalibrationAttemptSample,
  CalibrationCompatibilityCheck,
  DEFAULT_DO_NO_HARM_MAX_DROP,
  MIN_CALIBRATION_ATTEMPTS_PER_LETTER,
  PERSONAL_CALIBRATION_PRIVACY_COPY,
  PERSONAL_CHECK_LABEL,
  PersonalCalibrationMetadata,
  PortablePersonalCalibrationBundle,
  checkNearDuplicateCalibrationAttempt,
  getCalibrationAttemptGuidance,
} from '../ml/personalCalibration';
import { ASL_STATIC_LETTERS, BundledModelMetadata } from '../ml/types';

interface PersonalCalibrationPanelProps {
  cameraState: CameraState;
  handsDetected: number;
  latestFeaturesRef: React.RefObject<number[] | null>;
  bundledModelMeta: BundledModelMetadata | null;
  signerId: string;
  sessionId: string;
  samples: CalibrationAttemptSample[];
  calibrationMeta: PersonalCalibrationMetadata | null;
  calibrationCompatibility: CalibrationCompatibilityCheck;
  onAddSample: (sample: CalibrationAttemptSample) => void;
  onClearLetterSamples: (label: string) => void;
  onTrainCalibration: (maxAllowedDrop: number) => Promise<void>;
  onResetCalibration: () => Promise<void>;
  onExportCalibration: () => Promise<void>;
  onImportCalibration: (bundle: PortablePersonalCalibrationBundle) => Promise<void>;
  onStartCamera: () => void;
  onStartSimulator: () => void;
  onSelectSimulatedSign?: (label: string) => void;
}

const RECOMMENDED_WEAK_LETTERS = getRecommendedCalibrationLetters('ASL');

export const PersonalCalibrationPanel: React.FC<PersonalCalibrationPanelProps> = ({
  cameraState,
  handsDetected,
  latestFeaturesRef,
  bundledModelMeta,
  signerId,
  sessionId,
  samples,
  calibrationMeta,
  calibrationCompatibility,
  onAddSample,
  onClearLetterSamples,
  onTrainCalibration,
  onResetCalibration,
  onExportCalibration,
  onImportCalibration,
  onStartCamera,
  onStartSimulator,
  onSelectSimulatedSign,
}) => {
  const [selectedLetters, setSelectedLetters] = useState<string[]>(() =>
    RECOMMENDED_WEAK_LETTERS.slice(0, 3),
  );
  const [activeLetter, setActiveLetter] = useState<string>(
    () => RECOMMENDED_WEAK_LETTERS[0] ?? 'P',
  );
  const [maxAllowedDrop, setMaxAllowedDrop] = useState<number>(DEFAULT_DO_NO_HARM_MAX_DROP);
  const [isTraining, setIsTraining] = useState(false);
  const [feedback, setFeedback] = useState<{ kind: 'ok' | 'warn'; text: string } | null>(null);
  const importInputRef = useRef<HTMLInputElement | null>(null);

  const isFeedReady = cameraState === 'active' || cameraState === 'simulated';

  const samplesByLetter = useMemo(() => {
    const map = new Map<string, CalibrationAttemptSample[]>();
    for (const s of samples) {
      const lbl = s.label.toUpperCase();
      const arr = map.get(lbl) ?? [];
      arr.push(s);
      map.set(lbl, arr);
    }
    return map;
  }, [samples]);

  const activeLetterSamples = samplesByLetter.get(activeLetter) ?? [];
  const guidance = getCalibrationAttemptGuidance(
    activeLetterSamples.length,
    MIN_CALIBRATION_ATTEMPTS_PER_LETTER,
  );

  const toggleLetter = (letter: string) => {
    setSelectedLetters((prev) => {
      if (prev.includes(letter)) {
        if (prev.length <= 1) return prev;
        const next = prev.filter((l) => l !== letter);
        if (activeLetter === letter) {
          setActiveLetter(next[0]);
        }
        return next;
      }
      const next = [...prev, letter];
      setActiveLetter(letter);
      return next;
    });
  };

  const handleSelectAllWeakLetters = () => {
    const list =
      RECOMMENDED_WEAK_LETTERS.length > 0 ? [...RECOMMENDED_WEAK_LETTERS] : ['P', 'T', 'R'];
    setSelectedLetters(list);
    setActiveLetter(list[0]);
    setFeedback(null);
  };

  const handleCaptureAttempt = (useVariedDemoSample = false) => {
    setFeedback(null);

    let candidateFeatures: number[] | null = null;
    if (useVariedDemoSample && cameraState === 'simulated') {
      const attemptIdx = activeLetterSamples.length;
      if (onSelectSimulatedSign) {
        onSelectSimulatedSign(activeLetter);
      }
      const baseHands = generateSimulatedHandPose(activeLetter, attemptIdx * 7 + 3, 'ASL');
      const angle = ((attemptIdx % 5) - 2) * 0.08;
      const scale = 1 + ((attemptIdx % 4) - 1.5) * 0.06;
      const cosA = Math.cos(angle);
      const sinA = Math.sin(angle);
      const variedHands = baseHands.map((hand) =>
        hand.map((lm, idx) => {
          const dx = lm.x - hand[0].x;
          const dy = lm.y - hand[0].y;
          const jitter = Math.sin((attemptIdx + 1) * 1.7 + idx * 0.6) * 0.015;
          return {
            x: hand[0].x + (dx * cosA - dy * sinA) * scale + jitter,
            y: hand[0].y + (dx * sinA + dy * cosA) * scale - jitter * 0.5,
            z: lm.z + Math.cos((attemptIdx + 1) * 1.3 + idx * 0.4) * 0.018,
          };
        }),
      );
      candidateFeatures = normalizeTwoHandFrame(variedHands);
    } else {
      if (!isFeedReady || handsDetected === 0 || !latestFeaturesRef.current) {
        setFeedback({
          kind: 'warn',
          text: 'No hand detected in preview. Hold your hand clearly in view (or start Demo Feed) to capture an attempt.',
        });
        return;
      }
      candidateFeatures = [...latestFeaturesRef.current];
    }

    const dupCheck = checkNearDuplicateCalibrationAttempt(candidateFeatures, activeLetterSamples);
    if (dupCheck.rejected) {
      setFeedback({
        kind: 'warn',
        text: dupCheck.reason ?? 'Near-duplicate frame rejected. Drop your hand and re-form.',
      });
      return;
    }

    const attemptNumber = activeLetterSamples.length + 1;
    const sample: CalibrationAttemptSample = {
      id: `cal-${activeLetter}-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
      label: activeLetter,
      attemptId: `att-${activeLetter}-${attemptNumber}-${Date.now()}`,
      sessionId,
      signerId,
      features: candidateFeatures,
      promptVariation: guidance.variationKey,
      createdAt: Date.now(),
    };
    onAddSample(sample);

    if (attemptNumber >= MIN_CALIBRATION_ATTEMPTS_PER_LETTER) {
      const nextIncomplete = selectedLetters.find(
        (l) =>
          l !== activeLetter &&
          (samplesByLetter.get(l)?.length ?? 0) < MIN_CALIBRATION_ATTEMPTS_PER_LETTER,
      );
      if (nextIncomplete) {
        setActiveLetter(nextIncomplete);
        setFeedback({
          kind: 'ok',
          text: `Recorded ${attemptNumber}/${MIN_CALIBRATION_ATTEMPTS_PER_LETTER} separate attempts for “${activeLetter}”. Next letter: “${nextIncomplete}”.`,
        });
      } else {
        setFeedback({
          kind: 'ok',
          text: `Recorded ${attemptNumber}/${MIN_CALIBRATION_ATTEMPTS_PER_LETTER} separate attempts for “${activeLetter}”. Ready to run Personal Calibration.`,
        });
      }
    } else {
      setFeedback({
        kind: 'ok',
        text: `Attempt ${attemptNumber}/${MIN_CALIBRATION_ATTEMPTS_PER_LETTER} saved for “${activeLetter}”. Drop your hand before the next attempt.`,
      });
    }
  };

  const lettersReadyCount = selectedLetters.filter(
    (l) => (samplesByLetter.get(l)?.length ?? 0) >= MIN_CALIBRATION_ATTEMPTS_PER_LETTER,
  ).length;
  const allSelectedReady =
    selectedLetters.length > 0 && lettersReadyCount === selectedLetters.length;
  const canTrain =
    allSelectedReady && Boolean(bundledModelMeta) && !isTraining;

  const handleTrainClick = async () => {
    setFeedback(null);
    setIsTraining(true);
    try {
      await onTrainCalibration(maxAllowedDrop);
      setFeedback({
        kind: 'ok',
        text: 'Personal calibration check completed on your held-out attempts.',
      });
    } catch (err) {
      setFeedback({
        kind: 'warn',
        text: err instanceof Error ? err.message : 'Personal calibration failed.',
      });
    } finally {
      setIsTraining(false);
    }
  };

  const handleResetClick = async () => {
    setFeedback(null);
    await onResetCalibration();
    setFeedback({
      kind: 'ok',
      text: 'Personal calibration reset. Bundled ASL model is untouched and active.',
    });
  };

  const handleExportClick = async () => {
    setFeedback(null);
    try {
      await onExportCalibration();
      setFeedback({
        kind: 'ok',
        text: 'Exported personal calibration (landmarks and head weights only — no video or images).',
      });
    } catch (err) {
      setFeedback({
        kind: 'warn',
        text: err instanceof Error ? err.message : 'Unable to export personal calibration.',
      });
    }
  };

  const handleImportFile = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setFeedback(null);
    try {
      const text = await file.text();
      const parsed = JSON.parse(text) as PortablePersonalCalibrationBundle;
      await onImportCalibration(parsed);
      setFeedback({
        kind: 'ok',
        text: `Imported personal calibration for ${parsed.metadata.calibratedLetters.join(', ')}.`,
      });
    } catch (err) {
      setFeedback({
        kind: 'warn',
        text: err instanceof Error ? err.message : 'Failed to import personal calibration file.',
      });
    } finally {
      e.target.value = '';
    }
  };

  return (
    <div data-testid="personal-calibration-panel" className="space-y-5">
      {/* Privacy & Local-Only Statement */}
      <section
        data-surface="card"
        className="rounded-2xl border border-ss-accent-border bg-ss-accent-subtle p-4 sm:p-5 space-y-2"
      >
        <div className="flex items-start gap-2.5">
          <ShieldCheck
            className="w-5 h-5 text-ss-accent-text shrink-0 mt-0.5"
            aria-hidden="true"
          />
          <div className="space-y-1">
            <h2 className="text-base font-bold text-ss-ink">
              Calibrate for me (On-Device ASL Layer)
            </h2>
            <p
              data-testid="calibration-privacy-copy"
              className="text-xs sm:text-sm font-medium text-ss-ink leading-relaxed"
            >
              {PERSONAL_CALIBRATION_PRIVACY_COPY}
            </p>
            <p className="text-xs text-ss-ink-secondary leading-relaxed">
              Fine-tunes only a tiny personal output head on top of the frozen bundled ASL model
              {bundledModelMeta ? ` (v${bundledModelMeta.version})` : ''}, stored separately in
              IndexedDB so Teach models and bundled weights are never changed.
            </p>
          </div>
        </div>
      </section>

      {/* Version Mismatch Disabled Warning */}
      {calibrationMeta && !calibrationCompatibility.compatible && calibrationCompatibility.reason && (
        <div
          role="alert"
          data-testid="calibration-version-mismatch"
          className="rounded-xl border border-ss-warning-border bg-ss-warning-bg p-3.5 text-xs text-ss-warning-text flex items-start gap-2.5"
        >
          <AlertTriangle
            className="w-4 h-4 text-ss-warning shrink-0 mt-0.5"
            aria-hidden="true"
          />
          <span>{calibrationCompatibility.reason}</span>
        </div>
      )}

      {feedback && (
        <div
          role={feedback.kind === 'warn' ? 'alert' : 'status'}
          data-testid="calibration-feedback"
          className={`rounded-xl border px-4 py-3 text-xs font-medium flex items-start gap-2 ${
            feedback.kind === 'warn'
              ? 'border-ss-warning-border bg-ss-warning-bg text-ss-warning-text'
              : 'border-ss-success-border bg-ss-success-bg text-ss-success-text'
          }`}
        >
          {feedback.kind === 'warn' ? (
            <AlertTriangle className="w-4 h-4 shrink-0 mt-0.5" aria-hidden="true" />
          ) : (
            <CheckCircle2 className="w-4 h-4 shrink-0 mt-0.5" aria-hidden="true" />
          )}
          <span>{feedback.text}</span>
        </div>
      )}

      {/* Step 1: Pick Letters to Calibrate */}
      <section
        data-surface="card"
        className="rounded-2xl border border-ss-border bg-ss-raised p-5 space-y-3.5"
      >
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h3 className="text-sm font-bold text-ss-ink">
              1. Pick ASL letters to calibrate
            </h3>
            <p className="text-xs text-ss-ink-muted">
              Suggested weak letters from config: {RECOMMENDED_WEAK_LETTERS.join(', ')}
            </p>
          </div>
          <button
            type="button"
            data-testid="calibration-select-weak-btn"
            onClick={handleSelectAllWeakLetters}
            className="min-h-[34px] px-3 rounded-lg border border-ss-accent-border bg-ss-accent-subtle text-xs font-semibold text-ss-accent-text hover:bg-ss-hover transition-colors"
          >
            Select all weak letters
          </button>
        </div>

        <div className="grid grid-cols-6 sm:grid-cols-8 gap-1.5">
          {ASL_STATIC_LETTERS.map((letter) => {
            const isSelected = selectedLetters.includes(letter);
            const isWeak = RECOMMENDED_WEAK_LETTERS.includes(letter);
            const count = samplesByLetter.get(letter)?.length ?? 0;
            const done = count >= MIN_CALIBRATION_ATTEMPTS_PER_LETTER;
            return (
              <button
                key={letter}
                type="button"
                data-testid={`calibration-pick-${letter}`}
                aria-pressed={isSelected}
                onClick={() => toggleLetter(letter)}
                className={`min-h-[44px] rounded-xl border text-xs font-bold flex flex-col items-center justify-center transition-colors ${
                  isSelected
                    ? done
                      ? 'border-ss-success-border bg-ss-success-bg text-ss-success-text'
                      : 'border-ss-accent bg-ss-accent text-ss-on-accent'
                    : isWeak
                      ? 'border-ss-warning-border bg-ss-warning-bg text-ss-warning-text hover:bg-ss-hover'
                      : 'border-ss-border bg-ss-subtle text-ss-ink-secondary hover:bg-ss-hover hover:text-ss-ink'
                }`}
              >
                <span>{letter}</span>
                <span className="text-[10px] font-mono tabular-nums">
                  {count}/{MIN_CALIBRATION_ATTEMPTS_PER_LETTER}
                </span>
              </button>
            );
          })}
        </div>
      </section>

      {/* Step 2: Guided Attempt Capture (>= 10 Separate Attempts per Letter) */}
      <section
        data-surface="card"
        className="rounded-2xl border border-ss-border bg-ss-raised p-5 space-y-4"
      >
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h3 className="text-sm font-bold text-ss-ink">
              2. Record {MIN_CALIBRATION_ATTEMPTS_PER_LETTER}+ separate attempts per letter
            </h3>
            <p className="text-xs text-ss-ink-muted">
              Drop your hand and re-form between attempts. Burst/duplicate frames are automatically
              rejected.
            </p>
          </div>
          {activeLetterSamples.length > 0 && (
            <button
              type="button"
              onClick={() => onClearLetterSamples(activeLetter)}
              className="text-xs font-semibold text-ss-error-text hover:underline"
            >
              Clear “{activeLetter}”
            </button>
          )}
        </div>

        {/* Selected letter tabs */}
        <div className="flex flex-wrap gap-1.5">
          {selectedLetters.map((letter) => {
            const count = samplesByLetter.get(letter)?.length ?? 0;
            const isCurrent = activeLetter === letter;
            return (
              <button
                key={letter}
                type="button"
                data-testid={`calibration-active-letter-${letter}`}
                onClick={() => setActiveLetter(letter)}
                className={`min-h-[36px] px-3 rounded-lg text-xs font-bold border transition-colors ${
                  isCurrent
                    ? 'border-ss-accent bg-ss-accent text-ss-on-accent'
                    : count >= MIN_CALIBRATION_ATTEMPTS_PER_LETTER
                      ? 'border-ss-success-border bg-ss-success-bg text-ss-success-text'
                      : 'border-ss-control bg-ss-surface text-ss-ink hover:bg-ss-hover'
                }`}
              >
                {letter} · {count}/{MIN_CALIBRATION_ATTEMPTS_PER_LETTER}
              </button>
            );
          })}
        </div>

        {/* Guided Attempt Prompt Card */}
        <div
          data-testid="calibration-guidance-card"
          className="rounded-xl border border-ss-border bg-ss-subtle p-4 space-y-2.5"
        >
          <div className="flex items-center justify-between gap-2">
            <span className="text-xs font-bold uppercase tracking-wider text-ss-accent-text">
              Letter “{activeLetter}” · Attempt{' '}
              {Math.min(activeLetterSamples.length + 1, MIN_CALIBRATION_ATTEMPTS_PER_LETTER)} of{' '}
              {MIN_CALIBRATION_ATTEMPTS_PER_LETTER}
            </span>
            <span className="font-mono text-xs tabular-nums text-ss-ink-muted">
              {activeLetterSamples.length} recorded
            </span>
          </div>

          <p className="text-sm font-semibold text-ss-ink leading-snug">
            {guidance.instruction}
          </p>

          <div className="h-2 w-full rounded-full bg-ss-hover overflow-hidden">
            <div
              className="h-full bg-ss-accent transition-[width] duration-150"
              style={{
                width: `${Math.min(
                  100,
                  Math.round(
                    (activeLetterSamples.length / MIN_CALIBRATION_ATTEMPTS_PER_LETTER) * 100,
                  ),
                )}%`,
              }}
            />
          </div>
        </div>

        {/* Capture Buttons */}
        {!isFeedReady ? (
          <div className="flex flex-wrap gap-2">
            <button
              type="button"
              onClick={onStartCamera}
              className="min-h-[44px] px-4 rounded-xl bg-ss-accent hover:bg-ss-accent-hover active:bg-ss-accent-pressed text-ss-on-accent text-xs font-semibold inline-flex items-center gap-2 transition-colors"
            >
              <Hand className="w-4 h-4" aria-hidden="true" />
              <span>Start Camera</span>
            </button>
            <button
              type="button"
              data-testid="calibration-start-demo-btn"
              onClick={onStartSimulator}
              className="min-h-[44px] px-4 rounded-xl border border-ss-control bg-ss-surface text-ss-ink hover:bg-ss-hover text-xs font-semibold inline-flex items-center gap-2 transition-colors"
            >
              <Sparkles className="w-4 h-4 text-ss-accent-text" aria-hidden="true" />
              <span>Use Demo Feed</span>
            </button>
          </div>
        ) : (
          <div className="flex flex-wrap gap-2.5">
            <button
              type="button"
              data-testid="calibration-capture-attempt-btn"
              onClick={() => handleCaptureAttempt(false)}
              className="flex-1 min-w-[180px] min-h-[46px] px-4 rounded-xl bg-ss-accent hover:bg-ss-accent-hover active:bg-ss-accent-pressed text-ss-on-accent text-sm font-semibold inline-flex items-center justify-center gap-2 transition-colors"
            >
              <Hand className="w-4 h-4" aria-hidden="true" />
              <span>Record Attempt for “{activeLetter}”</span>
            </button>
            {cameraState === 'simulated' && (
              <button
                type="button"
                data-testid="calibration-demo-attempt-btn"
                onClick={() => handleCaptureAttempt(true)}
                className="min-h-[46px] px-4 rounded-xl border border-ss-accent-border bg-ss-accent-subtle hover:bg-ss-hover text-ss-accent-text text-xs font-semibold inline-flex items-center justify-center gap-1.5 whitespace-nowrap transition-colors"
              >
                <Sparkles className="w-4 h-4" aria-hidden="true" />
                <span>Varied Demo Attempt</span>
              </button>
            )}
          </div>
        )}
      </section>

      {/* Step 3: Train, Do-No-Harm Check & Manage */}
      <section
        data-surface="card"
        className="rounded-2xl border border-ss-border bg-ss-raised p-5 space-y-4"
      >
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h3 className="text-sm font-bold text-ss-ink">
              3. Check &amp; activate personal layer
            </h3>
            <p className="text-xs text-ss-ink-muted">
              Splits strictly by attempt (never by frame) and runs a do-no-harm gate before
              activating.
            </p>
          </div>
          <label className="flex items-center gap-2 text-xs font-semibold text-ss-ink-secondary">
            <span>Max drop margin:</span>
            <select
              aria-label="Do-no-harm maximum allowed drop margin"
              value={maxAllowedDrop}
              onChange={(e) => setMaxAllowedDrop(parseFloat(e.target.value))}
              className="min-h-[34px] px-2 rounded-lg border border-ss-control bg-ss-surface text-ss-ink text-xs font-mono"
            >
              <option value={0.03}>3%</option>
              <option value={0.05}>5% (default)</option>
              <option value={0.08}>8%</option>
            </select>
          </label>
        </div>

        <button
          type="button"
          data-testid="calibration-train-btn"
          disabled={!canTrain}
          onClick={() => void handleTrainClick()}
          className="w-full min-h-[46px] px-4 rounded-xl bg-ss-accent hover:bg-ss-accent-hover active:bg-ss-accent-pressed disabled:bg-ss-disabled-bg disabled:text-ss-disabled-text disabled:cursor-not-allowed text-ss-on-accent text-sm font-semibold inline-flex items-center justify-center gap-2 transition-colors"
        >
          <Sliders className="w-4 h-4" aria-hidden="true" />
          <span>
            {isTraining
              ? 'Training personal calibration layer...'
              : allSelectedReady
                ? `Run Personal Calibration (${selectedLetters.length} ${selectedLetters.length === 1 ? 'letter' : 'letters'})`
                : `Record ${MIN_CALIBRATION_ATTEMPTS_PER_LETTER} attempts for all selected letters (${lettersReadyCount}/${selectedLetters.length} ready)`}
          </span>
        </button>

        {/* Calibration Gate Results */}
        {calibrationMeta && (
          <div
            data-testid="calibration-result-card"
            className={`rounded-xl border p-4 space-y-2.5 text-xs ${
              calibrationMeta.active && calibrationCompatibility.compatible
                ? 'border-ss-success-border bg-ss-success-bg text-ss-success-text'
                : 'border-ss-warning-border bg-ss-warning-bg text-ss-warning-text'
            }`}
          >
            <div className="flex flex-wrap items-center justify-between gap-2">
              <span className="font-bold">
                {calibrationMeta.active && calibrationCompatibility.compatible
                  ? 'Personal calibration active'
                  : 'Base model kept (personal calibration inactive)'}
              </span>
              <span className="font-mono tabular-nums">
                {calibrationMeta.trainingDurationMs}ms · {calibrationMeta.epochsTrained} epochs
              </span>
            </div>

            <p className="leading-relaxed">{calibrationMeta.gateResult.reason}</p>

            <div className="rounded-lg bg-ss-raised border border-ss-border px-3 py-2 space-y-1 text-ss-ink-secondary">
              <div className="font-mono tabular-nums">
                Held-out attempts: <strong className="text-ss-ink">{calibrationMeta.gateResult.heldOutCount}</strong> ·
                Base:{' '}
                <strong className="text-ss-ink">{Math.round(calibrationMeta.gateResult.baseHitRate * 100)}%</strong> →
                Calibrated:{' '}
                <strong className="text-ss-ink">{Math.round(calibrationMeta.gateResult.calibratedHitRate * 100)}%</strong>
              </div>
              <div
                data-testid="calibration-personal-disclaimer"
                className="text-[11px] font-semibold text-ss-warning-text"
              >
                {PERSONAL_CHECK_LABEL}
              </div>
            </div>

            {calibrationMeta.gateResult.perClassComparison.length > 0 && (
              <div className="flex flex-wrap gap-1.5 pt-1">
                {calibrationMeta.gateResult.perClassComparison.map((row) => (
                  <span
                    key={row.label}
                    className="font-mono tabular-nums px-2 py-1 rounded-md border border-ss-border bg-ss-raised text-[11px] text-ss-ink"
                  >
                    {row.label}: {row.baseHits}/{row.heldOutCount} → {row.calibratedHits}/
                    {row.heldOutCount}
                  </span>
                ))}
              </div>
            )}
          </div>
        )}

        {/* Reset / Export / Import */}
        <div className="pt-2 border-t border-ss-border flex flex-wrap gap-2">
          <button
            type="button"
            data-testid="calibration-export-btn"
            disabled={!calibrationMeta}
            onClick={() => void handleExportClick()}
            className="min-h-[40px] px-3.5 rounded-xl border border-ss-control bg-ss-surface hover:bg-ss-hover disabled:bg-ss-disabled-bg disabled:text-ss-disabled-text disabled:border-ss-border disabled:cursor-not-allowed text-xs font-semibold text-ss-ink inline-flex items-center gap-1.5 transition-colors"
          >
            <Download className="w-3.5 h-3.5" aria-hidden="true" />
            <span>Export calibration</span>
          </button>

          <button
            type="button"
            data-testid="calibration-import-btn"
            onClick={() => importInputRef.current?.click()}
            className="min-h-[40px] px-3.5 rounded-xl border border-ss-control bg-ss-surface hover:bg-ss-hover text-xs font-semibold text-ss-ink inline-flex items-center gap-1.5 transition-colors"
          >
            <Upload className="w-3.5 h-3.5" aria-hidden="true" />
            <span>Import calibration</span>
          </button>
          <input
            ref={importInputRef}
            type="file"
            accept="application/json,.json"
            onChange={handleImportFile}
            className="hidden"
          />

          <button
            type="button"
            data-testid="calibration-reset-btn"
            disabled={!calibrationMeta && samples.length === 0}
            onClick={() => void handleResetClick()}
            className="min-h-[40px] px-3.5 rounded-xl border border-ss-error-border text-ss-error-text hover:bg-ss-error-bg disabled:bg-ss-disabled-bg disabled:text-ss-disabled-text disabled:border-ss-border disabled:cursor-not-allowed text-xs font-semibold inline-flex items-center gap-1.5 transition-colors"
          >
            <RotateCcw className="w-3.5 h-3.5" aria-hidden="true" />
            <span>Reset calibration</span>
          </button>
        </div>
      </section>
    </div>
  );
};
