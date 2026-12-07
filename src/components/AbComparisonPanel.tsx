import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  AlertTriangle,
  CheckCircle2,
  Clock,
  Download,
  Lock,
  Play,
  ShieldAlert,
  Trash2,
} from 'lucide-react';
import { CameraState } from '../hooks/useSignCamera';
import {
  AB_COMPARISON_DISCLAIMER,
  AB_COMPARISON_RUN_CONFIGS,
  AbComparisonDeviceMetadata,
  AbComparisonRunConfigId,
  AbComparisonRunRecord,
  AbLetterOutcome,
  DEFAULT_AB_LETTER_TIMEOUT_MS,
  Stage1VerificationStatus,
  buildDefaultAbDeviceMetadata,
  createAbRunSettingsSnapshot,
  deleteAbComparisonRun,
  evaluateAbLiveComparisonGate,
  exportAbComparisonRunToCsv,
  exportAbComparisonRunToJson,
  getAbComparisonAlphabet,
  getAbComparisonRunConfig,
  loadAbComparisonRuns,
  recordAbLetterOutcome,
  saveAbComparisonRun,
  summarizeAbComparisonRun,
} from '../ml/abComparison';
import { CandidateScore } from '../ml/types';

export interface LiveSmootherSnapshot {
  commitSeq: number;
  lastCommittedLabel: string | null;
  stabilityProgress: number;
  holdMs: number;
  requiredHoldMs: number;
  top1Agreement: number;
  adjustingDuringHold: boolean;
  top3Chips: CandidateScore[];
}

interface AbComparisonPanelProps {
  cameraState: CameraState;
  facingMode: 'user' | 'environment';
  stage1Status: Stage1VerificationStatus;
  liveSmoother: LiveSmootherSnapshot;
  onApplyRunSettings: (params: {
    liveAspectCorrection: boolean;
    readingSpeedPreset: 'balanced' | 'careful';
  }) => void;
  onAbRunActiveChange: (active: boolean) => void;
}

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

export const AbComparisonPanel: React.FC<AbComparisonPanelProps> = ({
  cameraState,
  facingMode,
  stage1Status,
  liveSmoother,
  onApplyRunSettings,
  onAbRunActiveChange,
}) => {
  const gate = useMemo(() => evaluateAbLiveComparisonGate(stage1Status), [stage1Status]);
  const alphabet = useMemo(() => getAbComparisonAlphabet(), []);

  const [device, setDevice] = useState<AbComparisonDeviceMetadata>(() =>
    buildDefaultAbDeviceMetadata(facingMode),
  );
  const [timeoutSeconds, setTimeoutSeconds] = useState<number>(
    Math.round(DEFAULT_AB_LETTER_TIMEOUT_MS / 1000),
  );
  const [savedRuns, setSavedRuns] = useState<AbComparisonRunRecord[]>([]);
  const [selectedConfigId, setSelectedConfigId] =
    useState<AbComparisonRunConfigId>('a-on-balanced');

  // Active run state
  const [activeRunConfigId, setActiveRunConfigId] = useState<AbComparisonRunConfigId | null>(null);
  const [letterIndex, setLetterIndex] = useState<number>(0);
  const [letterResults, setLetterResults] = useState<AbLetterOutcome[]>([]);
  const [committedInOrder, setCommittedInOrder] = useState<string[]>([]);
  const [runStartedAtIso, setRunStartedAtIso] = useState<string>('');
  const [letterStartedAtMs, setLetterStartedAtMs] = useState<number>(0);
  const [remainingMs, setRemainingMs] = useState<number>(DEFAULT_AB_LETTER_TIMEOUT_MS);
  const [lastCompletedRun, setLastCompletedRun] = useState<AbComparisonRunRecord | null>(null);

  const lastSeenCommitSeqRef = useRef<number>(liveSmoother.commitSeq);
  const latestTop3Ref = useRef<CandidateScore[]>(liveSmoother.top3Chips);
  latestTop3Ref.current = liveSmoother.top3Chips;

  // Load locally persisted A/B runs
  useEffect(() => {
    let cancelled = false;
    void loadAbComparisonRuns().then((runs) => {
      if (!cancelled) setSavedRuns(runs);
    });
    return () => {
      cancelled = true;
    };
  }, []);

  // Notify parent when an A/B run starts or ends so smoother runs in Self-Test
  useEffect(() => {
    onAbRunActiveChange(activeRunConfigId !== null);
    return () => {
      onAbRunActiveChange(false);
    };
  }, [activeRunConfigId, onAbRunActiveChange]);

  const finishActiveRun = async (
    configId: AbComparisonRunConfigId,
    finalOutcomes: AbLetterOutcome[],
    finalCommitted: string[],
  ) => {
    const cfg = getAbComparisonRunConfig(configId);
    const completed: AbComparisonRunRecord = {
      schemaVersion: 'signspeak-ab-run-v1',
      id: `ab-${cfg.code.toLowerCase()}-${Date.now()}`,
      configId: cfg.id,
      configCode: cfg.code,
      configLabel: cfg.label,
      disclaimer: AB_COMPARISON_DISCLAIMER,
      containsVideoOrImages: false,
      stage1HashesVerified: stage1Status.aslStaticHashVerified,
      modelVersion: stage1Status.aslModelVersion,
      modelHash: stage1Status.aslModelHash,
      timeoutMs: timeoutSeconds * 1000,
      startedAt: runStartedAtIso || new Date().toISOString(),
      completedAt: new Date().toISOString(),
      device: { ...device },
      settingsUsed: createAbRunSettingsSnapshot(cfg.id),
      committedLettersInOrder: finalCommitted,
      letterResults: finalOutcomes,
    };

    try {
      await saveAbComparisonRun(completed);
      const updated = await loadAbComparisonRuns();
      setSavedRuns(updated);
    } catch {
      // Keep in memory if IndexedDB is unavailable
    }

    setLastCompletedRun(completed);
    setActiveRunConfigId(null);

    // Advance default selection to next uncompleted run in order A -> B -> C -> D
    const nextCfg = AB_COMPARISON_RUN_CONFIGS.find((c) => c.orderIndex === cfg.orderIndex + 1);
    if (nextCfg) {
      setSelectedConfigId(nextCfg.id);
    }
  };

  const advanceWithOutcome = (outcome: AbLetterOutcome, committedLabel: string | null) => {
    if (!activeRunConfigId) return;
    const nextOutcomes = [...letterResults, outcome];
    const nextCommitted = committedLabel ? [...committedInOrder, committedLabel] : committedInOrder;
    setLetterResults(nextOutcomes);
    setCommittedInOrder(nextCommitted);

    if (letterIndex + 1 >= alphabet.length) {
      void finishActiveRun(activeRunConfigId, nextOutcomes, nextCommitted);
    } else {
      setLetterIndex(letterIndex + 1);
      const now = Date.now();
      setLetterStartedAtMs(now);
      setRemainingMs(timeoutSeconds * 1000);
    }
  };

  // Observe new smoother commits while an A/B run is active
  useEffect(() => {
    if (!activeRunConfigId) {
      lastSeenCommitSeqRef.current = liveSmoother.commitSeq;
      return;
    }
    if (
      liveSmoother.commitSeq > lastSeenCommitSeqRef.current &&
      liveSmoother.lastCommittedLabel
    ) {
      lastSeenCommitSeqRef.current = liveSmoother.commitSeq;
      const target = alphabet[letterIndex];
      if (!target) return;
      const outcome = recordAbLetterOutcome({
        targetLetter: target,
        committedLetter: liveSmoother.lastCommittedLabel,
        startedAtMs: letterStartedAtMs,
        endedAtMs: Date.now(),
        top3Chips: liveSmoother.top3Chips,
      });
      advanceWithOutcome(outcome, liveSmoother.lastCommittedLabel);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [liveSmoother.commitSeq, activeRunConfigId]);

  // Timeout countdown timer per letter during an active run
  useEffect(() => {
    if (!activeRunConfigId) return;
    const timeoutMs = timeoutSeconds * 1000;
    const interval = window.setInterval(() => {
      const elapsed = Date.now() - letterStartedAtMs;
      const left = Math.max(0, timeoutMs - elapsed);
      setRemainingMs(left);
      if (left <= 0) {
        const target = alphabet[letterIndex];
        if (!target) return;
        const outcome = recordAbLetterOutcome({
          targetLetter: target,
          committedLetter: null,
          startedAtMs: letterStartedAtMs,
          endedAtMs: Date.now(),
          top3Chips: latestTop3Ref.current,
        });
        advanceWithOutcome(outcome, null);
      }
    }, 100);
    return () => window.clearInterval(interval);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [activeRunConfigId, letterIndex, letterStartedAtMs, timeoutSeconds]);

  const handleStartAbRun = (configId: AbComparisonRunConfigId) => {
    if (!gate.allowed || cameraState !== 'active') return;
    const cfg = getAbComparisonRunConfig(configId);
    onApplyRunSettings({
      liveAspectCorrection: cfg.liveAspectCorrection,
      readingSpeedPreset: cfg.readingSpeedPreset,
    });
    lastSeenCommitSeqRef.current = liveSmoother.commitSeq;
    setSelectedConfigId(configId);
    setActiveRunConfigId(configId);
    setLetterIndex(0);
    setLetterResults([]);
    setCommittedInOrder([]);
    setRunStartedAtIso(new Date().toISOString());
    setLetterStartedAtMs(Date.now());
    setRemainingMs(timeoutSeconds * 1000);
    setLastCompletedRun(null);
  };

  const handleMarkTimeoutNow = () => {
    if (!activeRunConfigId) return;
    const target = alphabet[letterIndex];
    if (!target) return;
    const outcome = recordAbLetterOutcome({
      targetLetter: target,
      committedLetter: null,
      startedAtMs: letterStartedAtMs,
      endedAtMs: Date.now(),
      top3Chips: liveSmoother.top3Chips,
    });
    advanceWithOutcome(outcome, null);
  };

  const handleDeleteRun = async (runId: string) => {
    try {
      await deleteAbComparisonRun(runId);
      setSavedRuns((prev) => prev.filter((r) => r.id !== runId));
      if (lastCompletedRun?.id === runId) {
        setLastCompletedRun(null);
      }
    } catch {
      // Ignore storage error
    }
  };

  const completedConfigIds = useMemo(
    () => new Set(savedRuns.map((r) => r.configId)),
    [savedRuns],
  );

  const ringRadius = 24;
  const ringCircumference = 2 * Math.PI * ringRadius;
  const ringOffset =
    ringCircumference * (1 - Math.max(0, Math.min(1, liveSmoother.stabilityProgress)));

  const currentTarget = activeRunConfigId ? alphabet[letterIndex] : null;
  const activeCfg = activeRunConfigId ? getAbComparisonRunConfig(activeRunConfigId) : null;

  return (
    <div className="space-y-4" data-testid="ab-comparison-panel">
      {/* Stage 1 Hash Verification Refusal Banner */}
      {!gate.allowed && (
        <div
          role="alert"
          data-testid="ab-stage1-refusal-banner"
          className="rounded-xl border-2 border-ss-error-border bg-ss-error-bg p-3.5 text-xs text-ss-error-text flex items-start gap-2.5"
        >
          <ShieldAlert className="w-5 h-5 text-ss-error shrink-0 mt-0.5" aria-hidden="true" />
          <div className="space-y-1 leading-relaxed">
            <div className="font-bold flex items-center gap-1.5">
              <Lock className="w-3.5 h-3.5" aria-hidden="true" />
              <span>Live comparison test blocked until Stage 1 hashes verify</span>
            </div>
            <p>{gate.refusalReason}</p>
          </div>
        </div>
      )}

      {/* Disclaimer */}
      <div className="rounded-xl border border-ss-warning-border bg-ss-warning-bg px-3.5 py-2.5 text-xs text-ss-warning-text flex items-start gap-2">
        <AlertTriangle className="w-4 h-4 text-ss-warning shrink-0 mt-0.5" aria-hidden="true" />
        <span>
          <strong>One person&apos;s check, not an accuracy measurement.</strong> Walks through four
          A–Z runs on the same device: (A) Aspect On + Balanced, (B) On + Careful, (C) Off +
          Balanced, (D) Off + Careful. No video or images are stored.
        </span>
      </div>

      {/* Editable Device / Browser / Camera / Orientation Metadata */}
      {!activeRunConfigId && (
        <div
          data-testid="ab-device-metadata-form"
          className="rounded-xl border border-ss-border bg-ss-subtle p-3.5 space-y-3"
        >
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h3 className="text-xs font-bold text-ss-ink">
              Device &amp; Setup Details (saved with every run)
            </h3>
            <div className="flex items-center gap-1.5 text-[11px] text-ss-ink-muted">
              <label htmlFor="ab-timeout-select" className="font-semibold">
                Letter timeout:
              </label>
              <select
                id="ab-timeout-select"
                value={timeoutSeconds}
                onChange={(e) => setTimeoutSeconds(parseInt(e.target.value, 10))}
                className="min-h-[32px] px-2 rounded-lg border border-ss-control bg-ss-raised text-xs font-mono text-ss-ink"
              >
                <option value={6}>6s</option>
                <option value={8}>8s (default)</option>
                <option value={10}>10s</option>
                <option value={12}>12s</option>
              </select>
            </div>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5 text-xs">
            <label className="space-y-1">
              <span className="block text-[11px] font-semibold text-ss-ink-muted">
                Device &amp; OS
              </span>
              <input
                type="text"
                data-testid="ab-meta-device"
                value={device.deviceAndOs}
                onChange={(e) => setDevice((d) => ({ ...d, deviceAndOs: e.target.value }))}
                placeholder="e.g. Pixel 8 / Android 15"
                className="w-full min-h-[38px] px-2.5 rounded-lg border border-ss-control bg-ss-raised text-ss-ink placeholder:text-ss-ink-muted"
              />
            </label>

            <label className="space-y-1">
              <span className="block text-[11px] font-semibold text-ss-ink-muted">
                Browser
              </span>
              <input
                type="text"
                data-testid="ab-meta-browser"
                value={device.browser}
                onChange={(e) => setDevice((d) => ({ ...d, browser: e.target.value }))}
                placeholder="e.g. Chrome 131"
                className="w-full min-h-[38px] px-2.5 rounded-lg border border-ss-control bg-ss-raised text-ss-ink placeholder:text-ss-ink-muted"
              />
            </label>

            <label className="space-y-1">
              <span className="block text-[11px] font-semibold text-ss-ink-muted">
                Camera
              </span>
              <input
                type="text"
                data-testid="ab-meta-camera"
                value={device.camera}
                onChange={(e) => setDevice((d) => ({ ...d, camera: e.target.value }))}
                placeholder="front / back / webcam"
                className="w-full min-h-[38px] px-2.5 rounded-lg border border-ss-control bg-ss-raised text-ss-ink placeholder:text-ss-ink-muted"
              />
            </label>

            <label className="space-y-1">
              <span className="block text-[11px] font-semibold text-ss-ink-muted">
                Orientation
              </span>
              <input
                type="text"
                data-testid="ab-meta-orientation"
                value={device.orientation}
                onChange={(e) => setDevice((d) => ({ ...d, orientation: e.target.value }))}
                placeholder="portrait / landscape"
                className="w-full min-h-[38px] px-2.5 rounded-lg border border-ss-control bg-ss-raised text-ss-ink placeholder:text-ss-ink-muted"
              />
            </label>

            <label className="space-y-1">
              <span className="block text-[11px] font-semibold text-ss-ink-muted">
                Signing hand
              </span>
              <input
                type="text"
                data-testid="ab-meta-hand"
                value={device.hand}
                onChange={(e) => setDevice((d) => ({ ...d, hand: e.target.value }))}
                placeholder="Right / Left"
                className="w-full min-h-[38px] px-2.5 rounded-lg border border-ss-control bg-ss-raised text-ss-ink placeholder:text-ss-ink-muted"
              />
            </label>

            <label className="space-y-1">
              <span className="block text-[11px] font-semibold text-ss-ink-muted">
                Lighting &amp; distance
              </span>
              <input
                type="text"
                data-testid="ab-meta-lighting"
                value={device.lighting}
                onChange={(e) => setDevice((d) => ({ ...d, lighting: e.target.value }))}
                placeholder="e.g. window light, ~50 cm"
                className="w-full min-h-[38px] px-2.5 rounded-lg border border-ss-control bg-ss-raised text-ss-ink placeholder:text-ss-ink-muted"
              />
            </label>
          </div>
        </div>
      )}

      {/* 4-Run Selector (A, B, C, D) */}
      {!activeRunConfigId && (
        <div className="space-y-2.5" data-testid="ab-run-cards">
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
            {AB_COMPARISON_RUN_CONFIGS.map((cfg) => {
              const selected = selectedConfigId === cfg.id;
              const done = completedConfigIds.has(cfg.id);
              return (
                <button
                  key={cfg.id}
                  type="button"
                  data-testid={`ab-config-${cfg.id}`}
                  aria-pressed={selected}
                  onClick={() => setSelectedConfigId(cfg.id)}
                  className={`min-h-[48px] p-3 rounded-xl border text-left transition-colors ${
                    selected
                      ? 'border-2 border-ss-accent-border bg-ss-accent-subtle text-ss-ink'
                      : 'border-ss-border bg-ss-surface hover:bg-ss-hover text-ss-ink'
                  }`}
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-xs font-bold text-ss-ink">
                      Run {cfg.code}: {cfg.shortLabel}
                    </span>
                    {done && (
                      <CheckCircle2
                        className="w-4 h-4 text-ss-success shrink-0"
                        aria-label="Completed"
                      />
                    )}
                  </div>
                  <div className="mt-1 text-[11px] font-mono text-ss-ink-muted">
                    Aspect: {cfg.liveAspectCorrection ? 'On' : 'Off'} · Speed:{' '}
                    {cfg.readingSpeedPreset === 'balanced' ? 'Balanced (~0.7s)' : 'Careful (~1.0s)'}
                  </div>
                </button>
              );
            })}
          </div>

          <button
            type="button"
            data-testid="ab-start-run-btn"
            disabled={!gate.allowed || cameraState !== 'active'}
            onClick={() => handleStartAbRun(selectedConfigId)}
            className="w-full min-h-[46px] px-4 rounded-xl bg-ss-accent hover:bg-ss-accent-hover active:bg-ss-accent-pressed disabled:bg-ss-disabled-bg disabled:text-ss-disabled-text disabled:cursor-not-allowed text-ss-on-accent font-semibold text-sm inline-flex items-center justify-center gap-2 transition-colors"
          >
            <Play className="w-4 h-4" aria-hidden="true" />
            <span>
              {!gate.allowed
                ? 'Start Live Run (Locked until Stage 1 hashes verify)'
                : cameraState !== 'active'
                  ? 'Start Live Camera First to Begin Run'
                  : `Start ${getAbComparisonRunConfig(selectedConfigId).label} (A–Z)`}
            </span>
          </button>
        </div>
      )}

      {/* Active A–Z Walkthrough Panel */}
      {activeRunConfigId && activeCfg && currentTarget && (
        <div
          data-testid="ab-active-run"
          className="rounded-2xl border border-ss-accent-border bg-ss-accent-subtle p-4 space-y-4"
        >
          <div className="flex items-center justify-between gap-2 text-xs">
            <span className="font-bold text-ss-ink">
              {activeCfg.label} · Letter {letterIndex + 1} / {alphabet.length}
            </span>
            <button
              type="button"
              onClick={() => setActiveRunConfigId(null)}
              className="font-semibold text-ss-error-text hover:underline"
            >
              Cancel run
            </button>
          </div>

          <div className="flex items-center justify-between gap-4 rounded-xl bg-ss-raised border border-ss-border p-4">
            <div>
              <div className="text-[11px] font-semibold uppercase tracking-wider text-ss-ink-muted">
                Sign &amp; hold until ring fills
              </div>
              <div
                data-testid="ab-target-letter"
                className="text-5xl font-extrabold text-ss-ink leading-none mt-1"
              >
                {currentTarget}
              </div>
              <div className="mt-2 inline-flex items-center gap-1.5 text-xs font-mono text-ss-ink-muted">
                <Clock className="w-3.5 h-3.5" aria-hidden="true" />
                <span>Timeout in {(remainingMs / 1000).toFixed(1)}s</span>
              </div>
            </div>

            <div className="flex flex-col items-center gap-1">
              <div className="relative w-16 h-16 flex items-center justify-center">
                <svg className="w-16 h-16 -rotate-90" viewBox="0 0 60 60" aria-hidden="true">
                  <circle
                    cx="30"
                    cy="30"
                    r={ringRadius}
                    fill="none"
                    stroke="currentColor"
                    strokeWidth="5"
                    className="text-ss-border"
                  />
                  <circle
                    cx="30"
                    cy="30"
                    r={ringRadius}
                    fill="none"
                    stroke="currentColor"
                    strokeWidth="5"
                    strokeLinecap="round"
                    strokeDasharray={ringCircumference}
                    strokeDashoffset={ringOffset}
                    className={
                      liveSmoother.adjustingDuringHold
                        ? 'text-ss-warning transition-[stroke-dashoffset] duration-75'
                        : 'text-ss-hold-ring transition-[stroke-dashoffset] duration-75'
                    }
                  />
                </svg>
                <span className="absolute font-mono text-xs font-bold text-ss-ink">
                  {Math.round(liveSmoother.stabilityProgress * 100)}%
                </span>
              </div>
              <span className="text-[11px] font-medium text-ss-ink-muted">
                {liveSmoother.adjustingDuringHold
                  ? 'Adjusting, hold steady'
                  : `${(liveSmoother.holdMs / 1000).toFixed(1)}s / ${(liveSmoother.requiredHoldMs / 1000).toFixed(1)}s`}
              </span>
            </div>
          </div>

          {liveSmoother.top3Chips.length > 0 && (
            <div className="flex flex-wrap items-center gap-1.5 text-xs">
              <span className="text-ss-ink-muted font-semibold">Top-3 chips:</span>
              {liveSmoother.top3Chips.map((c) => (
                <span
                  key={c.label}
                  className="font-mono px-2 py-0.5 rounded-md border border-ss-border bg-ss-raised text-ss-ink"
                >
                  {c.label} {Math.round(c.confidence * 100)}%
                </span>
              ))}
            </div>
          )}

          <button
            type="button"
            onClick={handleMarkTimeoutNow}
            className="w-full min-h-[40px] px-3 rounded-xl border border-ss-control bg-ss-raised text-xs font-semibold text-ss-ink hover:bg-ss-hover transition-colors"
          >
            Mark “{currentTarget}” Not Committed &amp; Next
          </button>
        </div>
      )}

      {/* Last Completed Run Quick Summary */}
      {lastCompletedRun && !activeRunConfigId && (
        <div
          data-testid="ab-last-summary"
          className="rounded-xl border border-ss-success-border bg-ss-success-bg p-3.5 space-y-2 text-xs text-ss-success-text"
        >
          {(() => {
            const sum = summarizeAbComparisonRun(lastCompletedRun);
            return (
              <>
                <div className="font-bold">
                  Completed {lastCompletedRun.configLabel}: {sum.correctCount}/{sum.totalLetters}{' '}
                  correct, {sum.wrongCount} wrong, {sum.timeoutCount} timed out
                  {sum.avgTimeToCommitMs !== null
                    ? ` · avg ${(sum.avgTimeToCommitMs / 1000).toFixed(2)}s`
                    : ''}
                </div>
                <div className="flex flex-wrap gap-2">
                  <button
                    type="button"
                    onClick={() =>
                      triggerDownload(
                        `signspeak-ab-${lastCompletedRun.configId}-${lastCompletedRun.id}.json`,
                        exportAbComparisonRunToJson(lastCompletedRun),
                        'application/json',
                      )
                    }
                    className="min-h-[34px] px-3 rounded-lg bg-ss-accent hover:bg-ss-accent-hover text-ss-on-accent font-semibold inline-flex items-center gap-1.5 transition-colors"
                  >
                    <Download className="w-3.5 h-3.5" aria-hidden="true" />
                    <span>Export JSON</span>
                  </button>
                  <button
                    type="button"
                    onClick={() =>
                      triggerDownload(
                        `signspeak-ab-${lastCompletedRun.configId}-${lastCompletedRun.id}.csv`,
                        exportAbComparisonRunToCsv(lastCompletedRun),
                        'text/csv;charset=utf-8',
                      )
                    }
                    className="min-h-[34px] px-3 rounded-lg border border-ss-control bg-ss-raised hover:bg-ss-hover text-ss-ink font-semibold inline-flex items-center gap-1.5 transition-colors"
                  >
                    <Download className="w-3.5 h-3.5" aria-hidden="true" />
                    <span>Export CSV</span>
                  </button>
                </div>
              </>
            );
          })()}
        </div>
      )}

      {/* Saved Local A/B Comparison Runs */}
      <div className="space-y-2 pt-2 border-t border-ss-border">
        <div className="flex items-center justify-between gap-2 text-xs">
          <span className="font-bold text-ss-ink">
            Saved A/B Comparison Runs ({savedRuns.length})
          </span>
          <span className="text-[11px] text-ss-ink-muted">
            Summarize multiple exports with python_pipeline/summarize_ab_runs.py
          </span>
        </div>

        {savedRuns.length === 0 ? (
          <p className="text-xs text-ss-ink-muted">
            No live comparison runs saved yet.
          </p>
        ) : (
          <div className="space-y-2">
            {savedRuns.map((run) => {
              const sum = summarizeAbComparisonRun(run);
              return (
                <div
                  key={run.id}
                  data-testid="ab-saved-run"
                  className="rounded-xl border border-ss-border bg-ss-subtle px-3 py-2 flex flex-wrap items-center justify-between gap-2 text-xs"
                >
                  <div>
                    <div className="font-bold text-ss-ink">
                      {run.configLabel} ·{' '}
                      <span className="font-mono">
                        {sum.correctCount}/{sum.totalLetters} OK, {sum.wrongCount} wrong,{' '}
                        {sum.timeoutCount} timeout
                      </span>
                    </div>
                    <div className="text-[11px] text-ss-ink-muted">
                      {new Date(run.completedAt).toLocaleString()} · {run.device.deviceAndOs} ·{' '}
                      {run.device.camera} ({run.device.orientation})
                    </div>
                  </div>
                  <div className="flex items-center gap-1.5">
                    <button
                      type="button"
                      onClick={() =>
                        triggerDownload(
                          `signspeak-ab-${run.configId}-${run.id}.json`,
                          exportAbComparisonRunToJson(run),
                          'application/json',
                        )
                      }
                      className="min-h-[32px] px-2.5 rounded-lg border border-ss-control bg-ss-raised hover:bg-ss-hover text-ss-ink font-semibold transition-colors"
                    >
                      JSON
                    </button>
                    <button
                      type="button"
                      onClick={() =>
                        triggerDownload(
                          `signspeak-ab-${run.configId}-${run.id}.csv`,
                          exportAbComparisonRunToCsv(run),
                          'text/csv;charset=utf-8',
                        )
                      }
                      className="min-h-[32px] px-2.5 rounded-lg border border-ss-control bg-ss-raised hover:bg-ss-hover text-ss-ink font-semibold transition-colors"
                    >
                      CSV
                    </button>
                    <button
                      type="button"
                      aria-label={`Delete A/B run ${run.configLabel}`}
                      onClick={() => void handleDeleteRun(run.id)}
                      className="min-h-[32px] min-w-[32px] inline-flex items-center justify-center rounded-lg text-ss-ink-muted hover:text-ss-error-text hover:bg-ss-error-bg transition-colors"
                    >
                      <Trash2 className="w-3.5 h-3.5" aria-hidden="true" />
                    </button>
                  </div>
                </div>
              );
            })}
          </div>
        )}
      </div>
    </div>
  );
};
