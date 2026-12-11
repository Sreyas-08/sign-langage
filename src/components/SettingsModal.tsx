import React, { useCallback, useEffect, useState } from 'react';
import {
  AlertTriangle,
  BookOpen,
  CheckCircle2,
  Contrast,
  Database,
  Download,
  Moon,
  ShieldCheck,
  Sun,
  Trash2,
  Volume2,
  X,
} from 'lucide-react';
import { formatWeakLettersDisclosure } from '../ml/confusableGroups';
import {
  VerifiedModelEvaluation,
  formatModelStatusBadge,
  getWorstConfusions,
} from '../ml/modelEvaluation';
import {
  CalibrationCompatibilityCheck,
  PersonalCalibrationMetadata,
} from '../ml/personalCalibration';
import {
  READING_SPEED_CONFIG,
  READING_SPEED_PRESET_ORDER,
  applyReadingSpeedPreset,
  detectReadingSpeedPreset,
} from '../ml/readingSpeed';
import {
  AppSettings,
  BundledModelMetadata,
  MIN_DYNAMIC_SAMPLES_PER_CLASS,
  SIGN_LANGUAGE_PACKS,
  SignLanguageCode,
  TrainedModelSummary,
} from '../ml/types';
import {
  DeviceDataCategoryId,
  DeviceDataInventory,
  deleteAllLocalDeviceData,
  deleteDeviceDataCategory,
  exportDeviceDataCategory,
  formatByteSize,
  getDeviceDataInventory,
} from '../utils/localDataStore';
import { VoiceOption } from '../utils/speech';
import { PWAInstallButton } from './PWAInstallButton';

interface SettingsModalProps {
  settings: AppSettings;
  voices: VoiceOption[];
  speechSupported: boolean;
  speechUnlocked?: boolean;
  bundledModelMeta: BundledModelMetadata | null;
  bundledModelEval: VerifiedModelEvaluation;
  aslBundledModelMeta?: BundledModelMetadata | null;
  aslBundledModelEval?: VerifiedModelEvaluation;
  bundledDynamicMeta: BundledModelMetadata | null;
  bundledDynamicEval: VerifiedModelEvaluation;
  staticModelSummary: TrainedModelSummary | null;
  dynamicModelSummary: TrainedModelSummary | null;
  personalCalibrationMeta?: PersonalCalibrationMetadata | null;
  personalCalibrationCompatibility?: CalibrationCompatibilityCheck;
  islStaticModelAvailable?: boolean;
  islDynamicModelAvailable?: boolean;
  onUpdate: (next: AppSettings) => void;
  onTestVoice: () => void;
  onEnableVoice?: () => void;
  onOpenCredits: () => void;
  onOpenPrivacy?: () => void;
  onLocalDataChanged?: (category: DeviceDataCategoryId | 'all') => void;
  onClose: () => void;
}

const SPEECH_LANGUAGES = [
  { code: 'en-US', label: 'English (US)' },
  { code: 'en-GB', label: 'English (UK)' },
  { code: 'en-IN', label: 'English (India)' },
  { code: 'hi-IN', label: 'Hindi (India)' },
  { code: 'es-ES', label: 'Spanish' },
  { code: 'fr-FR', label: 'French' },
];

export const SettingsModal: React.FC<SettingsModalProps> = ({
  settings,
  voices,
  speechSupported,
  speechUnlocked = true,
  bundledModelMeta,
  bundledModelEval,
  aslBundledModelMeta,
  aslBundledModelEval,
  bundledDynamicMeta,
  bundledDynamicEval,
  staticModelSummary,
  dynamicModelSummary,
  personalCalibrationMeta = null,
  personalCalibrationCompatibility,
  islStaticModelAvailable = false,
  islDynamicModelAvailable = true,
  onUpdate,
  onTestVoice,
  onEnableVoice,
  onOpenCredits,
  onOpenPrivacy,
  onLocalDataChanged,
  onClose,
}) => {
  const [dataInventory, setDataInventory] = useState<DeviceDataInventory | null>(null);
  const [dataActionNotice, setDataActionNotice] = useState<string | null>(null);
  const [confirmDeleteAll, setConfirmDeleteAll] = useState(false);
  const [confirmDeleteCategory, setConfirmDeleteCategory] = useState<DeviceDataCategoryId | null>(
    null,
  );
  const [busyDataAction, setBusyDataAction] = useState(false);

  const refreshDataInventory = useCallback(async () => {
    const inv = await getDeviceDataInventory();
    setDataInventory(inv);
  }, []);

  useEffect(() => {
    void refreshDataInventory();
  }, [refreshDataInventory]);

  const handleExportCategory = async (categoryId: DeviceDataCategoryId) => {
    try {
      const { filename, json } = await exportDeviceDataCategory(categoryId);
      const blob = new Blob([json], { type: 'application/json' });
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = filename;
      document.body.appendChild(a);
      a.click();
      document.body.removeChild(a);
      URL.revokeObjectURL(url);
      setDataActionNotice(`Exported ${filename}.`);
    } catch {
      setDataActionNotice('Could not export this data category.');
    }
  };

  const handleDeleteCategory = async (categoryId: DeviceDataCategoryId) => {
    setBusyDataAction(true);
    try {
      await deleteDeviceDataCategory(categoryId);
      setConfirmDeleteCategory(null);
      setDataActionNotice('Deleted selected local data from this device.');
      onLocalDataChanged?.(categoryId);
      await refreshDataInventory();
    } finally {
      setBusyDataAction(false);
    }
  };

  const handleDeleteEverything = async () => {
    setBusyDataAction(true);
    try {
      await deleteAllLocalDeviceData();
      setConfirmDeleteAll(false);
      setConfirmDeleteCategory(null);
      setDataActionNotice('All local SignSpeak data on this device has been deleted.');
      onLocalDataChanged?.('all');
      await refreshDataInventory();
    } finally {
      setBusyDataAction(false);
    }
  };

  const aslPackBadge = formatModelStatusBadge({
    evaluation: aslBundledModelEval ?? bundledModelEval,
    metadata: aslBundledModelMeta ?? bundledModelMeta,
  });
  const activeStaticBadge = formatModelStatusBadge({
    evaluation: bundledModelEval,
    metadata: bundledModelMeta,
  });
  const aslWeakLettersNote = formatWeakLettersDisclosure('ASL');

  const updateSpeech = (partial: Partial<AppSettings['speech']>) => {
    onUpdate({
      ...settings,
      speech: { ...settings.speech, ...partial },
    });
  };

  const updateRecognitionTuning = (partial: Partial<AppSettings>) => {
    const merged: AppSettings = { ...settings, ...partial };
    onUpdate({
      ...merged,
      readingSpeedPreset: detectReadingSpeedPreset(merged),
    });
  };

  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-labelledby="settings-modal-title"
      className="fixed inset-0 z-50 flex items-end sm:items-center justify-center bg-[var(--ss-backdrop)] sm:p-4"
    >
      <div
        data-surface="card"
        className="w-full sm:max-w-xl max-h-[90vh] overflow-y-auto rounded-t-3xl sm:rounded-2xl border border-ss-border bg-ss-raised shadow-[var(--ss-shadow-modal)]"
      >
        {/* Header */}
        <div className="sticky top-0 z-10 flex items-center justify-between gap-4 px-6 py-4 border-b border-ss-border bg-ss-raised">
          <h2 id="settings-modal-title" className="text-lg font-bold text-ss-ink">
            Settings &amp; Accessibility
          </h2>
          <button
            type="button"
            onClick={onClose}
            aria-label="Close settings"
            className="min-h-[44px] min-w-[44px] flex items-center justify-center rounded-xl border border-transparent text-ss-ink-muted hover:text-ss-ink hover:bg-ss-hover transition-colors"
          >
            <X className="w-5 h-5" />
          </button>
        </div>

        <div className="p-6 space-y-6">
          {/* 1. Sign Language Pack */}
          <section className="space-y-3">
            <h3 className="text-sm font-bold text-ss-ink">Sign Language Pack</h3>
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5">
              {(['ASL', 'ISL'] as SignLanguageCode[]).map((code) => {
                const pack = SIGN_LANGUAGE_PACKS[code];
                const active = settings.language === code;
                return (
                  <button
                    key={code}
                    type="button"
                    onClick={() => onUpdate({ ...settings, language: code })}
                    aria-pressed={active}
                    className={`p-3.5 rounded-xl border text-left transition-colors ${
                      active
                        ? 'border-2 border-ss-accent-border bg-ss-accent-subtle text-ss-ink'
                        : 'border-ss-border bg-ss-surface hover:bg-ss-hover text-ss-ink'
                    }`}
                  >
                    <div className="text-sm font-bold text-ss-ink">
                      {pack.shortName} · {pack.handsRequired}
                    </div>
                    <div className="mt-1 text-xs text-ss-ink-muted">
                      {code === 'ASL'
                        ? aslPackBadge.packSubtitle
                        : islDynamicModelAvailable
                          ? 'Experimental · 50 ISL words (INCLUDE-50); fingerspelling off by default'
                          : 'ISL: vocabulary and review only (recognition unavailable)'}
                    </div>
                  </button>
                );
              })}
            </div>

            {settings.language === 'ISL' && (
              <div
                data-testid="isl-safety-toggles"
                className="rounded-xl border border-ss-warning-border bg-ss-warning-bg p-3.5 space-y-2.5"
              >
                <div className="text-xs font-bold text-ss-warning-text">
                  ISL Experimental Controls (Off by Default)
                </div>

                <label
                  className={`flex items-start justify-between gap-4 ${
                    islStaticModelAvailable ? 'cursor-pointer' : 'cursor-not-allowed'
                  }`}
                >
                  <div>
                    <div className="flex flex-wrap items-center gap-2">
                      <span className="text-xs font-semibold text-ss-ink">
                        Experimental ISL fingerspelling (very low accuracy)
                      </span>
                      {!islStaticModelAvailable && (
                        <span
                          data-testid="isl-static-unavailable-badge"
                          className="text-[10px] font-bold uppercase tracking-wide text-ss-warning-text border border-ss-warning-border bg-ss-raised px-1.5 py-0.5 rounded"
                        >
                          Model unavailable
                        </span>
                      )}
                    </div>
                    <div className="text-[11px] text-ss-ink-secondary leading-relaxed">
                      {islStaticModelAvailable
                        ? 'Disabled by default because the Mendeley 4-participant static model does not generalize across signers or regions. Keep off to use the 50-word ISL model.'
                        : 'Model unavailable: isl-static-v1 is missing or has no verified evaluation.json. Kept off until verified model files are restored.'}
                    </div>
                  </div>
                  <input
                    type="checkbox"
                    data-testid="toggle-experimental-isl-fingerspelling"
                    disabled={!islStaticModelAvailable}
                    checked={islStaticModelAvailable && settings.enableExperimentalIslFingerspelling}
                    onChange={(e) => {
                      if (!islStaticModelAvailable) return;
                      onUpdate({
                        ...settings,
                        enableExperimentalIslFingerspelling: e.target.checked,
                      });
                    }}
                    className="h-5 w-5 mt-0.5 shrink-0 disabled:cursor-not-allowed"
                  />
                </label>

                <label className="flex items-start justify-between gap-4 cursor-pointer pt-2 border-t border-ss-warning-border">
                  <div>
                    <div className="text-xs font-semibold text-ss-ink">
                      Show unreviewed ISL guidance
                    </div>
                    <div className="text-[11px] text-ss-ink-secondary leading-relaxed">
                      Reveals all 32 unreviewed draft ISL walkthroughs in the Guide tab, each
                      marked “Not reviewed by an ISL signer. May be incorrect.”
                    </div>
                  </div>
                  <input
                    type="checkbox"
                    data-testid="settings-toggle-unreviewed-isl-guidance"
                    checked={settings.showUnreviewedIslGuidance}
                    onChange={(e) =>
                      onUpdate({
                        ...settings,
                        showUnreviewedIslGuidance: e.target.checked,
                      })
                    }
                    className="h-5 w-5 mt-0.5 shrink-0"
                  />
                </label>
              </div>
            )}
          </section>

          {/* 2. Appearance & Accessibility */}
          <section className="space-y-3 pt-4 border-t border-ss-border">
            <h3 className="text-sm font-bold text-ss-ink">
              Appearance &amp; High Contrast
            </h3>
            <div className="grid grid-cols-2 gap-2.5">
              <button
                type="button"
                onClick={() => onUpdate({ ...settings, theme: 'light' })}
                aria-pressed={settings.theme === 'light'}
                className={`min-h-[44px] px-4 rounded-xl border text-sm font-semibold inline-flex items-center justify-center gap-2 transition-colors ${
                  settings.theme === 'light'
                    ? 'border-2 border-ss-accent-border bg-ss-accent-subtle text-ss-accent-text'
                    : 'border-ss-control bg-ss-surface text-ss-ink-secondary hover:bg-ss-hover hover:text-ss-ink'
                }`}
              >
                <Sun className="w-4 h-4" aria-hidden="true" />
                <span>Light Mode</span>
              </button>
              <button
                type="button"
                onClick={() => onUpdate({ ...settings, theme: 'dark' })}
                aria-pressed={settings.theme === 'dark'}
                className={`min-h-[44px] px-4 rounded-xl border text-sm font-semibold inline-flex items-center justify-center gap-2 transition-colors ${
                  settings.theme === 'dark'
                    ? 'border-2 border-ss-accent-border bg-ss-accent-subtle text-ss-accent-text'
                    : 'border-ss-control bg-ss-surface text-ss-ink-secondary hover:bg-ss-hover hover:text-ss-ink'
                }`}
              >
                <Moon className="w-4 h-4" aria-hidden="true" />
                <span>Dark Mode</span>
              </button>
            </div>

            <label className="flex items-center justify-between gap-4 py-2 cursor-pointer">
              <div className="flex items-center gap-2.5">
                <Contrast className="w-4 h-4 text-ss-ink-muted" aria-hidden="true" />
                <div>
                  <div className="text-sm font-semibold text-ss-ink">
                    High-Contrast Borders
                  </div>
                  <div className="text-xs text-ss-ink-muted">
                    Boosts border contrast and yellow/black skeleton visibility
                  </div>
                </div>
              </div>
              <input
                type="checkbox"
                checked={settings.highContrast}
                onChange={(e) => onUpdate({ ...settings, highContrast: e.target.checked })}
                className="h-5 w-5"
              />
            </label>
          </section>

          {/* 3. Speech Output */}
          <section className="space-y-3 pt-4 border-t border-ss-border">
            <div className="flex items-center justify-between gap-2">
              <h3 className="text-sm font-bold text-ss-ink">
                Speech Output (Web Speech API)
              </h3>
              <button
                type="button"
                disabled={!speechSupported}
                onClick={onTestVoice}
                className="min-h-[36px] px-3 rounded-lg border border-ss-control bg-ss-surface text-xs font-semibold text-ss-ink hover:bg-ss-hover inline-flex items-center gap-1.5 disabled:bg-ss-disabled-bg disabled:text-ss-disabled-text disabled:border-ss-border disabled:cursor-not-allowed transition-colors"
              >
                <Volume2 className="w-3.5 h-3.5" aria-hidden="true" />
                <span>Test Voice</span>
              </button>
            </div>

            {!speechSupported ? (
              <p className="text-xs text-ss-ink-muted">
                Speech synthesis is not supported in this browser.
              </p>
            ) : (
              <div className="space-y-3">
                <label className="flex items-center justify-between gap-4 py-1 cursor-pointer">
                  <span className="text-sm font-medium text-ss-ink-secondary">
                    Auto-speak completed words
                  </span>
                  <input
                    type="checkbox"
                    checked={settings.speech.autoSpeak}
                    onChange={(e) => updateSpeech({ autoSpeak: e.target.checked })}
                    className="h-5 w-5"
                  />
                </label>

                <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                  <div>
                    <label
                      htmlFor="speech-lang-select"
                      className="block text-xs font-semibold text-ss-ink-muted mb-1"
                    >
                      Speech language
                    </label>
                    <select
                      id="speech-lang-select"
                      value={settings.speech.lang}
                      onChange={(e) => updateSpeech({ lang: e.target.value })}
                      className="w-full min-h-[42px] px-3 rounded-xl border border-ss-control bg-ss-surface text-sm text-ss-ink"
                    >
                      {SPEECH_LANGUAGES.map((l) => (
                        <option key={l.code} value={l.code}>
                          {l.label}
                        </option>
                      ))}
                    </select>
                  </div>

                  <div>
                    <label
                      htmlFor="speech-voice-select"
                      className="block text-xs font-semibold text-ss-ink-muted mb-1"
                    >
                      Voice
                    </label>
                    <select
                      id="speech-voice-select"
                      value={settings.speech.voiceURI}
                      onChange={(e) => updateSpeech({ voiceURI: e.target.value })}
                      className="w-full min-h-[42px] px-3 rounded-xl border border-ss-control bg-ss-surface text-sm text-ss-ink"
                    >
                      <option value="">System Default</option>
                      {voices.map((v) => (
                        <option key={v.voiceURI} value={v.voiceURI}>
                          {v.name} ({v.lang})
                        </option>
                      ))}
                    </select>
                  </div>
                </div>

                {voices.length === 0 && (
                  <div
                    role="status"
                    data-testid="settings-no-voices-notice"
                    className="rounded-xl border border-ss-warning-border bg-ss-warning-bg px-3 py-2 text-xs text-ss-warning-text"
                  >
                    No speech voices are currently available in this browser. Visual captions still
                    work; if your OS provides voices, tap Enable voice or reload after installing a
                    system voice.
                  </div>
                )}

                {!speechUnlocked && onEnableVoice && (
                  <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-ss-accent-border bg-ss-accent-subtle px-3 py-2 text-xs text-ss-ink">
                    <span>
                      Mobile browsers (such as iOS Safari) require a tap before automatic speech can
                      play.
                    </span>
                    <button
                      type="button"
                      data-testid="settings-enable-voice-btn"
                      onClick={onEnableVoice}
                      className="min-h-[36px] px-3 rounded-lg bg-ss-accent text-ss-on-accent font-semibold hover:bg-ss-accent-hover whitespace-nowrap"
                    >
                      Enable voice
                    </button>
                  </div>
                )}

                {settings.language === 'ISL' &&
                  settings.speech.lang !== 'en-IN' &&
                  settings.speech.lang !== 'hi-IN' && (
                    <div
                      data-testid="isl-speech-hint"
                      className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-ss-border bg-ss-subtle px-3 py-2 text-xs text-ss-ink-secondary"
                    >
                      <span>Using ISL pack — Indian English speech voice is available.</span>
                      <button
                        type="button"
                        onClick={() => updateSpeech({ lang: 'en-IN' })}
                        className="font-semibold text-ss-accent-text hover:underline whitespace-nowrap"
                      >
                        Switch to English (India)
                      </button>
                    </div>
                  )}

                <div className="grid grid-cols-1 sm:grid-cols-2 gap-4 pt-1">
                  <div>
                    <div className="flex justify-between text-xs font-semibold text-ss-ink-muted mb-1">
                      <label htmlFor="speech-rate-range">Speed</label>
                      <span className="font-mono tabular-nums">{settings.speech.rate.toFixed(1)}x</span>
                    </div>
                    <input
                      id="speech-rate-range"
                      type="range"
                      min="0.5"
                      max="2.0"
                      step="0.1"
                      value={settings.speech.rate}
                      onChange={(e) => updateSpeech({ rate: parseFloat(e.target.value) })}
                      className="w-full"
                    />
                  </div>
                  <div>
                    <div className="flex justify-between text-xs font-semibold text-ss-ink-muted mb-1">
                      <label htmlFor="speech-volume-range">Volume</label>
                      <span className="font-mono tabular-nums">{Math.round(settings.speech.volume * 100)}%</span>
                    </div>
                    <input
                      id="speech-volume-range"
                      type="range"
                      min="0"
                      max="1"
                      step="0.05"
                      value={settings.speech.volume}
                      onChange={(e) => updateSpeech({ volume: parseFloat(e.target.value) })}
                      className="w-full"
                    />
                  </div>
                </div>
              </div>
            )}
          </section>

          {/* 4. Recognition & Debug */}
          <section className="space-y-3 pt-4 border-t border-ss-border">
            <h3 className="text-sm font-bold text-ss-ink">
              Recognition &amp; Diagnostics
            </h3>

            {settings.language === 'ASL' && (
              <div className="rounded-xl border border-ss-border bg-ss-subtle p-3 space-y-2">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div>
                    <div className="text-xs font-bold text-ss-ink">
                      ASL Recognition Mode
                    </div>
                    <div className="text-[11px] text-ss-ink-muted">
                      Letters mode turns word gestures off so fingerspelling never fires stray words.
                    </div>
                  </div>
                  <div
                    role="group"
                    aria-label="ASL recognition mode in settings"
                    className="inline-flex p-0.5 rounded-lg border border-ss-border bg-ss-surface"
                  >
                    {(['letters', 'words'] as const).map((mode) => (
                      <button
                        key={mode}
                        type="button"
                        data-testid={`settings-recognition-mode-${mode}`}
                        aria-pressed={settings.recognitionMode === mode}
                        onClick={() => onUpdate({ ...settings, recognitionMode: mode })}
                        className={`min-h-[36px] px-3 rounded-md text-xs font-semibold transition-colors ${
                          settings.recognitionMode === mode
                            ? 'bg-ss-accent text-ss-on-accent'
                            : 'text-ss-ink-secondary hover:text-ss-ink'
                        }`}
                      >
                        {mode === 'letters' ? 'Letters (default)' : 'Words'}
                      </button>
                    ))}
                  </div>
                </div>
              </div>
            )}

            {/* ASL Static: Live aspect correction (On default / Off) */}
            {settings.language === 'ASL' && (
              <div
                data-testid="live-aspect-correction-section"
                className="rounded-xl border border-ss-border bg-ss-subtle p-3 space-y-2"
              >
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="max-w-md">
                    <div className="text-xs font-bold text-ss-ink">
                      Live aspect correction
                    </div>
                    <div className="text-[11px] text-ss-ink-muted leading-relaxed">
                      On (default) converts non-square camera frames to square 1:1 before ASL static
                      normalization. Off passes raw camera coordinates (for A/B comparison because
                      ASLNow training landmarks had unknown webcam aspect ratios). Stored in debug
                      traces and A/B exports.
                    </div>
                  </div>
                  <div
                    role="group"
                    aria-label="Live aspect correction"
                    className="inline-flex p-0.5 rounded-lg border border-ss-border bg-ss-surface"
                  >
                    <button
                      type="button"
                      data-testid="settings-live-aspect-on"
                      aria-pressed={settings.liveAspectCorrection}
                      onClick={() => onUpdate({ ...settings, liveAspectCorrection: true })}
                      className={`min-h-[36px] px-3 rounded-md text-xs font-semibold transition-colors ${
                        settings.liveAspectCorrection
                          ? 'bg-ss-accent text-ss-on-accent'
                          : 'text-ss-ink-secondary hover:text-ss-ink'
                      }`}
                    >
                      On (default)
                    </button>
                    <button
                      type="button"
                      data-testid="settings-live-aspect-off"
                      aria-pressed={!settings.liveAspectCorrection}
                      onClick={() => onUpdate({ ...settings, liveAspectCorrection: false })}
                      className={`min-h-[36px] px-3 rounded-md text-xs font-semibold transition-colors ${
                        !settings.liveAspectCorrection
                          ? 'bg-ss-accent text-ss-on-accent'
                          : 'text-ss-ink-secondary hover:text-ss-ink'
                      }`}
                    >
                      Off
                    </button>
                  </div>
                </div>
              </div>
            )}

            {/* Reading speed presets (Fast / Balanced default / Careful / Custom) */}
            <div
              data-testid="reading-speed-section"
              className="rounded-xl border border-ss-border bg-ss-subtle p-3.5 space-y-2.5"
            >
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div>
                  <div className="text-xs font-bold text-ss-ink">
                    Reading speed
                  </div>
                  <div className="text-[11px] text-ss-ink-muted leading-relaxed">
                    Balanced (default, ~0.7s hold) balances speed and steadiness. Choose Careful
                    (slower, steadier, ~1.0s hold) if letters misfire, or Fast (~0.4s hold, may
                    misfire between letters). Full camera frame rate and probability averaging stay
                    on in all presets.
                  </div>
                </div>
                {settings.readingSpeedPreset === 'custom' && (
                  <span
                    data-testid="reading-speed-custom-badge"
                    className="text-[11px] font-semibold text-ss-accent-text"
                  >
                    Custom values active
                  </span>
                )}
              </div>

              <div
                role="group"
                aria-label="Reading speed preset"
                className="grid grid-cols-1 sm:grid-cols-3 gap-2"
              >
                {READING_SPEED_PRESET_ORDER.map((presetId) => {
                  const preset = READING_SPEED_CONFIG.presets[presetId];
                  const active = settings.readingSpeedPreset === presetId;
                  return (
                    <button
                      key={presetId}
                      type="button"
                      data-testid={`reading-speed-${presetId}`}
                      aria-pressed={active}
                      onClick={() => onUpdate(applyReadingSpeedPreset(settings, presetId))}
                      className={`min-h-[44px] p-2.5 rounded-xl border text-left flex flex-col justify-start transition-colors ${
                        active
                          ? 'border-2 border-ss-accent-border bg-ss-accent-subtle text-ss-ink'
                          : 'border-ss-border bg-ss-raised hover:bg-ss-hover text-ss-ink'
                      }`}
                    >
                      <div className="flex flex-col gap-0.5">
                        <span className="text-xs font-bold text-ss-ink">
                          {preset.label}
                        </span>
                        <span className="font-mono text-[10px] font-semibold text-ss-ink-muted">
                          {preset.shortHint}
                        </span>
                      </div>
                      <p className="mt-1 text-[11px] leading-snug text-ss-ink-muted">
                        {preset.description}
                      </p>
                    </button>
                  );
                })}
              </div>
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
              <div>
                <div className="flex justify-between text-xs font-semibold text-ss-ink-muted mb-1">
                  <label htmlFor="confidence-range">Averaged confidence threshold</label>
                  <span className="font-mono tabular-nums">
                    {Math.round(settings.confidenceThreshold * 100)}%
                  </span>
                </div>
                <input
                  id="confidence-range"
                  type="range"
                  min="0.45"
                  max="0.90"
                  step="0.02"
                  value={settings.confidenceThreshold}
                  onChange={(e) =>
                    updateRecognitionTuning({ confidenceThreshold: parseFloat(e.target.value) })
                  }
                  className="w-full"
                />
              </div>

              <div>
                <div className="flex justify-between text-xs font-semibold text-ss-ink-muted mb-1">
                  <label htmlFor="hold-duration-range">Hold time to confirm</label>
                  <span className="font-mono tabular-nums">{settings.holdDurationMs} ms</span>
                </div>
                <input
                  id="hold-duration-range"
                  type="range"
                  min="300"
                  max="1500"
                  step="50"
                  value={settings.holdDurationMs}
                  onChange={(e) =>
                    updateRecognitionTuning({ holdDurationMs: parseInt(e.target.value, 10) })
                  }
                  className="w-full"
                />
                <p className="text-[11px] text-ss-ink-muted mt-0.5">
                  How long your hand stays still before a letter or ISL word commits.
                </p>
              </div>

              <div>
                <div className="flex justify-between text-xs font-semibold text-ss-ink-muted mb-1">
                  <label htmlFor="frame-agreement-range">Frame agreement required</label>
                  <span className="font-mono tabular-nums">
                    {Math.round(settings.topOneAgreementFraction * 100)}%
                  </span>
                </div>
                <input
                  id="frame-agreement-range"
                  type="range"
                  min="0.50"
                  max="1.00"
                  step="0.05"
                  value={settings.topOneAgreementFraction}
                  onChange={(e) =>
                    updateRecognitionTuning({
                      topOneAgreementFraction: parseFloat(e.target.value),
                    })
                  }
                  className="w-full"
                />
                <p className="text-[11px] text-ss-ink-muted mt-0.5">
                  Share of frames in the hold window that must agree on the top sign; otherwise
                  shows top-3 choices.
                </p>
              </div>

              <div>
                <div className="flex justify-between text-xs font-semibold text-ss-ink-muted mb-1">
                  <label htmlFor="stillness-velocity-range">Stillness speed limit</label>
                  <span className="font-mono tabular-nums">
                    {settings.holdVelocityThreshold.toFixed(2)} pw/s
                  </span>
                </div>
                <input
                  id="stillness-velocity-range"
                  type="range"
                  min="0.20"
                  max="2.00"
                  step="0.05"
                  value={settings.holdVelocityThreshold}
                  onChange={(e) =>
                    updateRecognitionTuning({ holdVelocityThreshold: parseFloat(e.target.value) })
                  }
                  className="w-full"
                />
                <p className="text-[11px] text-ss-ink-muted mt-0.5">
                  Pauses commits and shows “Adjusting, hold steady” only when your hand keeps moving
                  faster than this speed.
                </p>
              </div>

              <div>
                <div className="flex justify-between text-xs font-semibold text-ss-ink-muted mb-1">
                  <label htmlFor="velocity-spike-tolerance-range">Jitter spike tolerance</label>
                  <span className="font-mono tabular-nums">
                    {settings.velocitySpikeToleranceMs} ms
                  </span>
                </div>
                <input
                  id="velocity-spike-tolerance-range"
                  data-testid="velocity-spike-tolerance-range"
                  type="range"
                  min="0"
                  max="400"
                  step="20"
                  value={settings.velocitySpikeToleranceMs}
                  onChange={(e) =>
                    updateRecognitionTuning({
                      velocitySpikeToleranceMs: parseInt(e.target.value, 10),
                    })
                  }
                  className="w-full"
                />
                <p className="text-[11px] text-ss-ink-muted mt-0.5">
                  Ignores brief 1–2 frame camera jitter spikes so your hold timer does not reset.
                  Real movement lasting longer than this (at least {settings.velocitySpikeMinFrames}{' '}
                  frames) or raising recent median speed still resets the hold.
                </p>
              </div>

              <div>
                <div className="flex justify-between text-xs font-semibold text-ss-ink-muted mb-1">
                  <label htmlFor="confusable-margin-range">Confusable-letter gap</label>
                  <span className="font-mono tabular-nums">
                    {Math.round(settings.confusableMarginThreshold * 100)}%
                  </span>
                </div>
                <input
                  id="confusable-margin-range"
                  type="range"
                  min="0.05"
                  max="0.35"
                  step="0.01"
                  value={settings.confusableMarginThreshold}
                  onChange={(e) =>
                    updateRecognitionTuning({
                      confusableMarginThreshold: parseFloat(e.target.value),
                    })
                  }
                  className="w-full"
                />
                <p className="text-[11px] text-ss-ink-muted mt-0.5">
                  Extra averaged probability gap needed between similar letters (e.g. A/E/M/N/S/T,
                  P/G/K, R/U/V).
                </p>
              </div>

              <div>
                <div className="flex justify-between text-xs font-semibold text-ss-ink-muted mb-1">
                  <label htmlFor="repeat-exit-velocity-range">Repeat pose-exit speed</label>
                  <span className="font-mono tabular-nums">
                    {settings.repeatExitVelocityThreshold.toFixed(2)} pw/s
                  </span>
                </div>
                <input
                  id="repeat-exit-velocity-range"
                  type="range"
                  min="0.40"
                  max="1.80"
                  step="0.05"
                  value={settings.repeatExitVelocityThreshold}
                  onChange={(e) =>
                    onUpdate({
                      ...settings,
                      repeatExitVelocityThreshold: parseFloat(e.target.value),
                    })
                  }
                  className="w-full"
                />
                <p className="text-[11px] text-ss-ink-muted mt-0.5">
                  To type the same letter twice, move or drop your hand first.
                </p>
              </div>

              {settings.language === 'ASL' && (
                <div>
                  <div className="flex justify-between text-xs font-semibold text-ss-ink-muted mb-1">
                    <label htmlFor="y-over-a-margin-range">Y-over-A confidence margin</label>
                    <span className="font-mono tabular-nums">
                      {Math.round(settings.yOverAMargin * 100)}%
                    </span>
                  </div>
                  <input
                    id="y-over-a-margin-range"
                    type="range"
                    min="0"
                    max="0.35"
                    step="0.05"
                    value={settings.yOverAMargin}
                    onChange={(e) =>
                      onUpdate({ ...settings, yOverAMargin: parseFloat(e.target.value) })
                    }
                    className="w-full"
                  />
                  <p className="text-[11px] text-ss-ink-muted mt-0.5">
                    Requires Y to beat A by this gap; otherwise shows A/Y chips without auto-speaking.
                  </p>
                </div>
              )}

              <div>
                <div className="flex justify-between text-xs font-semibold text-ss-ink-muted mb-1">
                  <label htmlFor="stability-range">Minimum hold frames</label>
                  <span className="font-mono tabular-nums">{settings.stabilityFrames} frames</span>
                </div>
                <input
                  id="stability-range"
                  type="range"
                  min="4"
                  max="20"
                  step="1"
                  value={settings.stabilityFrames}
                  onChange={(e) =>
                    updateRecognitionTuning({ stabilityFrames: parseInt(e.target.value, 10) })
                  }
                  className="w-full"
                />
              </div>
            </div>

            <div className="space-y-2 pt-1">
              <label className="flex items-start justify-between gap-4 py-1 cursor-pointer">
                <div>
                  <div className="text-sm font-medium text-ss-ink-secondary">
                    Light thumb smoothing (joints 1–4 only)
                  </div>
                  <div className="text-xs text-ss-ink-muted">
                    Dampens thumb landmark jitter without slowing down other fingers.
                  </div>
                </div>
                <input
                  type="checkbox"
                  data-testid="toggle-thumb-smoothing"
                  checked={settings.enableThumbSmoothing}
                  onChange={(e) =>
                    onUpdate({ ...settings, enableThumbSmoothing: e.target.checked })
                  }
                  className="h-5 w-5 mt-0.5 shrink-0"
                />
              </label>

              {settings.enableThumbSmoothing && (
                <div className="pl-2 pb-1">
                  <div className="flex justify-between text-xs font-semibold text-ss-ink-muted mb-1">
                    <label htmlFor="thumb-alpha-range">Thumb responsiveness (EMA alpha)</label>
                    <span className="font-mono tabular-nums">
                      {settings.thumbSmoothingAlpha.toFixed(2)}
                    </span>
                  </div>
                  <input
                    id="thumb-alpha-range"
                    type="range"
                    min="0.30"
                    max="0.90"
                    step="0.05"
                    value={settings.thumbSmoothingAlpha}
                    onChange={(e) =>
                      onUpdate({ ...settings, thumbSmoothingAlpha: parseFloat(e.target.value) })
                    }
                    className="w-full"
                  />
                </div>
              )}

              <label className="flex items-start justify-between gap-4 py-1 cursor-pointer">
                <div>
                  <div className="text-sm font-medium text-ss-ink-secondary">
                    Low-visibility thumb gating (off by default)
                  </div>
                  <div className="text-xs text-ss-ink-muted">
                    Treats low-visibility or off-frame thumbs as neutral instead of extended. Kept
                    off by default because MediaPipe HandLandmarker does not report per-landmark
                    visibility on standard hand models, so this could not be validated on dev
                    signers.
                  </div>
                </div>
                <input
                  type="checkbox"
                  data-testid="toggle-low-vis-thumb-gating"
                  checked={settings.enableLowVisibilityThumbGating}
                  onChange={(e) =>
                    onUpdate({ ...settings, enableLowVisibilityThumbGating: e.target.checked })
                  }
                  className="h-5 w-5 mt-0.5 shrink-0"
                />
              </label>

              <label className="flex items-center justify-between gap-4 py-1 cursor-pointer">
                <span className="text-sm font-medium text-ss-ink-secondary">
                  {settings.language === 'ISL'
                    ? 'Enable dynamic movement signs (J & words, 30-frame window)'
                    : 'Enable dynamic movement signs (J, Z & Words mode, 30-frame window)'}
                </span>
                <input
                  type="checkbox"
                  checked={settings.enableDynamicSigns}
                  onChange={(e) => onUpdate({ ...settings, enableDynamicSigns: e.target.checked })}
                  className="h-5 w-5"
                />
              </label>

              {settings.language === 'ASL' && settings.enableDynamicSigns && (
                <label className="flex items-start justify-between gap-4 py-1 cursor-pointer">
                  <div>
                    <div className="text-sm font-medium text-ss-ink-secondary">
                      Require confirmation tap for J and Z (experimental)
                    </div>
                    <div className="text-xs text-ss-ink-muted">
                      J and Z use a motion heuristic and are never auto-spoken.
                    </div>
                  </div>
                  <input
                    type="checkbox"
                    data-testid="toggle-confirm-experimental-jz"
                    checked={settings.confirmExperimentalDynamicLetters}
                    onChange={(e) =>
                      onUpdate({
                        ...settings,
                        confirmExperimentalDynamicLetters: e.target.checked,
                      })
                    }
                    className="h-5 w-5 mt-0.5 shrink-0"
                  />
                </label>
              )}

              <label className="flex items-center justify-between gap-4 py-1 cursor-pointer">
                <span className="text-sm font-medium text-ss-ink-secondary">
                  Offline word autocomplete &amp; spell correction
                </span>
                <input
                  type="checkbox"
                  checked={settings.enableAutocomplete}
                  onChange={(e) => onUpdate({ ...settings, enableAutocomplete: e.target.checked })}
                  className="h-5 w-5"
                />
              </label>

              {settings.enableAutocomplete && (
                <div className="py-1">
                  <label
                    htmlFor="accept-gesture-select"
                    className="block text-xs font-semibold text-ss-ink-muted mb-1"
                  >
                    Gesture to accept top word suggestion
                  </label>
                  <select
                    id="accept-gesture-select"
                    value={settings.acceptSuggestionGesture}
                    onChange={(e) =>
                      onUpdate({
                        ...settings,
                        acceptSuggestionGesture: e.target.value as AppSettings['acceptSuggestionGesture'],
                      })
                    }
                    className="w-full min-h-[42px] px-3 rounded-xl border border-ss-control bg-ss-surface text-sm text-ss-ink"
                  >
                    <option value="thumbs-up">Hold Thumbs-Up</option>
                    <option value="open-palm">Hold Open Palm</option>
                    <option value="off">Tap only (gesture off)</option>
                  </select>
                </div>
              )}

              <label className="flex items-center justify-between gap-4 py-1 cursor-pointer">
                <span className="text-sm font-medium text-ss-ink-secondary">
                  Prefer custom TensorFlow.js models when trained
                </span>
                <input
                  type="checkbox"
                  checked={settings.useCustomModels}
                  onChange={(e) => onUpdate({ ...settings, useCustomModels: e.target.checked })}
                  className="h-5 w-5"
                />
              </label>

              <label className="flex items-center justify-between gap-4 py-1 cursor-pointer">
                <span className="text-sm font-medium text-ss-ink-secondary">
                  Mirror front camera video
                </span>
                <input
                  type="checkbox"
                  checked={settings.mirrorVideo}
                  onChange={(e) => onUpdate({ ...settings, mirrorVideo: e.target.checked })}
                  className="h-5 w-5"
                />
              </label>

              <label className="flex items-center justify-between gap-4 py-1 cursor-pointer">
                <div>
                  <div className="text-sm font-medium text-ss-ink-secondary">
                    Show FPS &amp; confidence debug panel
                  </div>
                  <div className="text-xs text-ss-ink-muted">
                    Or long-press “SignSpeak” in the header (or press D)
                  </div>
                </div>
                <input
                  type="checkbox"
                  checked={settings.showDebug}
                  onChange={(e) => onUpdate({ ...settings, showDebug: e.target.checked })}
                  className="h-5 w-5"
                />
              </label>

              <label className="flex items-start justify-between gap-4 py-1 cursor-pointer">
                <div>
                  <div className="text-sm font-medium text-ss-ink-secondary">
                    Debug Raw Mode (off by default)
                  </div>
                  <div className="text-xs text-ss-ink-muted">
                    Shows raw per-frame top-3 classifier predictions next to what the gated
                    pipeline holds or commits (opens Debug Panel automatically).
                  </div>
                </div>
                <input
                  type="checkbox"
                  data-testid="settings-toggle-raw-mode"
                  checked={settings.showRawMode}
                  onChange={(e) =>
                    onUpdate({
                      ...settings,
                      showRawMode: e.target.checked,
                      showDebug: e.target.checked ? true : settings.showDebug,
                    })
                  }
                  className="h-5 w-5 mt-0.5 shrink-0"
                />
              </label>

              <label className="flex items-start justify-between gap-4 py-1 cursor-pointer">
                <div>
                  <div className="text-sm font-medium text-ss-ink-secondary">
                    Record on-device debug trace (off by default)
                  </div>
                  <div className="text-xs text-ss-ink-muted">
                    Captures per-frame velocity, handedness, thumb/pinky points, top-3 scores, and
                    smoother state in memory for JSON export. Never records video or images.
                  </div>
                </div>
                <input
                  type="checkbox"
                  data-testid="settings-toggle-debug-trace"
                  checked={settings.enableDebugTrace}
                  onChange={(e) => onUpdate({ ...settings, enableDebugTrace: e.target.checked })}
                  className="h-5 w-5 mt-0.5 shrink-0"
                />
              </label>

              <label className="flex items-start justify-between gap-4 py-1 cursor-pointer">
                <div>
                  <div className="text-sm font-medium text-ss-ink-secondary">
                    Thumb landmark debug overlay (off by default)
                  </div>
                  <div className="text-xs text-ss-ink-muted">
                    Highlights thumb joints 1–4: raw magenta dashed vs smoothed amber solid.
                  </div>
                </div>
                <input
                  type="checkbox"
                  data-testid="settings-toggle-thumb-overlay"
                  checked={settings.showThumbDebugOverlay}
                  onChange={(e) =>
                    onUpdate({ ...settings, showThumbDebugOverlay: e.target.checked })
                  }
                  className="h-5 w-5 mt-0.5 shrink-0"
                />
              </label>
            </div>
          </section>

          {/* 5. Model Provenance & Evaluation */}
          <section
            data-testid="model-provenance-section"
            className="space-y-3 pt-4 border-t border-ss-border"
          >
            <h3 className="text-sm font-bold text-ss-ink">
              Model Status &amp; Evaluation Provenance
            </h3>

            <div className="rounded-xl border border-ss-border bg-ss-subtle p-4 space-y-3 text-xs">
              {/* ISL Word-Level Bundled Dynamic Model (Shown First in ISL Mode) */}
              {settings.language === 'ISL' && (
                <div
                  data-testid="isl-dynamic-provenance"
                  className="space-y-1.5 pb-3 border-b border-ss-border"
                >
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <span className="font-bold text-ss-ink">
                      Bundled ISL Word Model (Priority)
                      {bundledDynamicMeta ? ` · v${bundledDynamicMeta.version}` : ''}
                    </span>
                    <span
                      data-testid="isl-dynamic-eval-badge"
                      className="inline-flex items-center gap-1 font-semibold text-ss-warning-text"
                    >
                      <AlertTriangle className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
                      <span>
                        Experimental ·{' '}
                        {bundledDynamicEval.verified
                          ? bundledDynamicEval.badgeHeadline
                          : bundledDynamicEval.displayLabel}
                      </span>
                    </span>
                  </div>

                  {bundledDynamicMeta ? (
                    <div className="space-y-1 text-ss-ink-muted leading-relaxed">
                      <div>
                        Dataset:{' '}
                        <strong className="text-ss-ink">
                          {bundledDynamicEval.verified
                            ? bundledDynamicEval.manifest.dataset.name
                            : bundledDynamicEval.manifestMeta?.datasetName ??
                              bundledDynamicMeta.datasetVersion}
                        </strong>{' '}
                        · {bundledDynamicMeta.labels.length} everyday ISL words (30-frame temporal
                        model) · License:{' '}
                        {bundledDynamicEval.verified
                          ? bundledDynamicEval.manifest.dataset.license
                          : bundledDynamicEval.manifestMeta?.datasetLicense ?? 'CC-BY-4.0'}
                      </div>
                      <div>
                        Signers:{' '}
                        <strong className="text-ss-ink">
                          {bundledDynamicEval.verified
                            ? bundledDynamicEval.manifest.splits.testSigners
                            : bundledDynamicEval.manifestMeta?.documentedSigners ??
                              bundledDynamicMeta.documentedSigners ??
                              7}{' '}
                          documented signers
                        </strong>{' '}
                        · Split:{' '}
                        {bundledDynamicEval.verified
                          ? 'signer-held-out'
                          : 'not signer-held-out (accuracy hidden until independent multi-signer test)'}
                      </div>
                    </div>
                  ) : (
                    <p className="text-ss-ink-muted leading-relaxed">
                      Bundled ISL dynamic word model not loaded.
                    </p>
                  )}
                </div>
              )}

              {/* Bundled Static Model Status */}
              <div className="space-y-1.5">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <span className="font-bold text-ss-ink">
                    {settings.language === 'ISL'
                      ? 'Bundled ISL Static Alphabet (Secondary · Very limited)'
                      : 'Bundled ASL Static Model'}
                    {activeStaticBadge.version ? ` (v${activeStaticBadge.version})` : ''}
                  </span>
                  {bundledModelEval.verified ? (
                    <span
                      data-testid="evaluation-status-badge"
                      className={`inline-flex items-center gap-1 font-semibold ${
                        bundledModelEval.isExperimentalReal
                          ? 'text-ss-warning-text'
                          : 'text-ss-success-text'
                      }`}
                    >
                      {bundledModelEval.isExperimentalReal ? (
                        <AlertTriangle className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
                      ) : (
                        <CheckCircle2 className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
                      )}
                      <span>
                        {bundledModelEval.isExperimentalReal ? 'Experimental · ' : ''}
                        {activeStaticBadge.accuracyHeadline}
                      </span>
                    </span>
                  ) : (
                    <span
                      data-testid="evaluation-status-badge"
                      className="inline-flex items-center gap-1 font-semibold text-ss-warning-text"
                    >
                      <AlertTriangle className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
                      <span>
                        {settings.language === 'ISL' && bundledModelMeta
                          ? `Experimental · Very limited · ${bundledModelEval.displayLabel}`
                          : bundledModelEval.displayLabel}
                      </span>
                    </span>
                  )}
                </div>

                {bundledModelEval.isExperimentalSynthetic && (
                  <p
                    data-testid="bundled-model-experimental-badge"
                    className="font-semibold text-ss-warning-text"
                  >
                    Experimental: trained on synthetic data
                  </p>
                )}

                {bundledModelEval.verified ? (
                  <div className="space-y-1.5 text-ss-ink-muted leading-relaxed">
                    <div>
                      Dataset:{' '}
                      <strong className="text-ss-ink">
                        {bundledModelEval.manifest.dataset.name}
                      </strong>{' '}
                      ({bundledModelEval.manifest.dataset.version}) · License:{' '}
                      {bundledModelEval.manifest.dataset.license}
                    </div>
                    <div className="font-mono tabular-nums">
                      Feature set:{' '}
                      <strong className="text-ss-ink">
                        {bundledModelEval.manifest.featureSetVersion ??
                          bundledModelMeta?.featureSetVersion ??
                          'landmarks-v1'}
                      </strong>{' '}
                      ({bundledModelMeta?.inputDim ?? 126} features)
                    </div>
                    {bundledModelEval.manifest.crossValidation && (
                      <div
                        data-testid="dev-cv-summary"
                        className="font-mono tabular-nums text-ss-ink-secondary"
                      >
                        Dev cross-validation:{' '}
                        <strong>
                          {(bundledModelEval.manifest.crossValidation.meanAccuracy * 100).toFixed(1)}% ±{' '}
                          {(bundledModelEval.manifest.crossValidation.stdAccuracy * 100).toFixed(1)}%
                        </strong>{' '}
                        mean across {bundledModelEval.manifest.crossValidation.unseenSigners} unseen
                        signers ({bundledModelEval.manifest.crossValidation.method})
                      </div>
                    )}
                    <div
                      data-testid="held-out-test-summary"
                      className="font-mono tabular-nums"
                    >
                      Held-out test split
                      {bundledModelEval.testSetPreviouslyInspected ? ' (previously inspected)' : ''}:{' '}
                      <strong className="text-ss-ink">
                        {bundledModelEval.headline}
                      </strong>{' '}
                      ({bundledModelEval.manifest.splits.testSamples} test samples ·{' '}
                      {bundledModelEval.manifest.splits.trainSigners} train /{' '}
                      {bundledModelEval.manifest.splits.valSigners} val /{' '}
                      {bundledModelEval.manifest.splits.testSigners} test signers)
                    </div>
                    {bundledModelEval.manifest.crossDatasetEvaluations &&
                      bundledModelEval.manifest.crossDatasetEvaluations.length > 0 && (
                        <div
                          data-testid="cross-dataset-eval-summary"
                          className="rounded-lg border border-ss-border bg-ss-raised px-2.5 py-2 space-y-1"
                        >
                          <div className="font-semibold text-ss-ink">
                            Cross-dataset check, signer count unknown, previously inspected:
                          </div>
                          {bundledModelEval.manifest.crossDatasetEvaluations.map((entry, idx) => (
                            <div key={idx} className="text-ss-ink-muted">
                              <strong className="text-ss-ink">
                                {entry.dataset.name}
                              </strong>{' '}
                              ({entry.dataset.license}, {entry.samples} detected samples) ·{' '}
                              <strong className="font-mono tabular-nums text-ss-ink">
                                {(entry.overallAccuracy * 100).toFixed(1)}%
                              </strong>{' '}
                              · cross-dataset check, signer count unknown, previously inspected
                              (excluded from headline badge; Experimental badge kept until evaluated
                              on 6+ fresh unseen signers).
                            </div>
                          ))}
                        </div>
                      )}
                    {bundledModelEval.testSetPreviouslyInspected && (
                      <div
                        data-testid="test-set-previously-inspected-note"
                        className="rounded-lg border border-ss-warning-border bg-ss-warning-bg px-2.5 py-1.5 text-ss-warning-text font-medium"
                      >
                        Test split previously inspected: target confusions were identified from an
                        earlier evaluation on these {bundledModelEval.manifest.splits.testSigners}{' '}
                        held-out signers; all feature selection and tuning used validation signers
                        only before this single final test check.
                      </div>
                    )}
                    {(() => {
                      const worst = getWorstConfusions(bundledModelEval.manifest, 5);
                      if (worst.length === 0) return null;
                      return (
                        <div>
                          <span className="font-semibold text-ss-ink">
                            Top test confusions:{' '}
                          </span>
                          {worst
                            .map(
                              (c) =>
                                `${c.trueLabel}→${c.predictedLabel} (${c.count}/${c.trueClassTotal})`,
                            )
                            .join(', ')}
                        </div>
                      );
                    })()}
                    {bundledModelEval.manifest.warnings.length > 0 && (
                      <ul className="list-disc pl-4 space-y-0.5 text-ss-warning-text">
                        {bundledModelEval.manifest.warnings.map((w, i) => (
                          <li key={i}>{w}</li>
                        ))}
                      </ul>
                    )}
                    <div
                      data-testid="settings-known-weak-letters"
                      className="rounded-lg border border-ss-border bg-ss-raised px-2.5 py-2 text-ss-ink-secondary"
                    >
                      {aslWeakLettersNote}
                    </div>
                  </div>
                ) : settings.language === 'ISL' && bundledModelMeta ? (
                  <div className="space-y-1.5 text-ss-ink-muted leading-relaxed">
                    <div>
                      Dataset:{' '}
                      <strong className="text-ss-ink">
                        {bundledModelEval.manifestMeta?.datasetName ??
                          bundledModelMeta.datasetVersion}
                      </strong>{' '}
                      · {bundledModelMeta.labels.length} static letters (excluding dynamic J) ·
                      License:{' '}
                      {bundledModelEval.manifestMeta?.datasetLicense ?? 'CC-BY-4.0'}
                    </div>
                    <div>
                      Signers:{' '}
                      <strong className="text-ss-ink">
                        {bundledModelEval.manifestMeta?.documentedSigners ??
                          bundledModelMeta.documentedSigners ??
                          4}{' '}
                        participants
                      </strong>{' '}
                      · Very limited (single-camera static alphabet; not signer-held-out, so
                      accuracy is not shown).
                    </div>
                  </div>
                ) : (
                  <p className="text-ss-ink-muted leading-relaxed">
                    {bundledModelEval.reasonDetail}
                  </p>
                )}

                {settings.language === 'ISL' && (
                  <div
                    data-testid="isl-settings-limitations"
                    className="mt-2 rounded-lg border border-ss-warning-border bg-ss-warning-bg p-3 space-y-2 text-ss-warning-text"
                  >
                    <p className="font-semibold">
                      Trained on a small public dataset; accuracy on other people and phones is
                      unverified.
                    </p>
                    <div>
                      <div className="font-bold">ISL Limitations</div>
                      <ul className="mt-1 list-disc pl-4 space-y-0.5">
                        <li>
                          <strong>Regional variation:</strong> ISL signs vary across regions of
                          India (e.g., Delhi/ISLRTC, Chennai, Mumbai/Pune).
                        </li>
                        <li>
                          <strong>Hand-only tracking:</strong> Does not read facial expressions,
                          head movement, or body posture that carry essential ISL grammar.
                        </li>
                        <li>
                          <strong>Small training data:</strong> Trained on small public datasets
                          (7 signers for words, 4 participants for static letters) without
                          signer-held-out verification.
                        </li>
                        <li>
                          <strong>Not a substitute for an interpreter:</strong> Experimental aid
                          only; rely on a qualified human ISL interpreter for medical, legal, or
                          formal communication.
                        </li>
                      </ul>
                    </div>
                  </div>
                )}

                {settings.language === 'ISL' && (
                  <p
                    data-testid="isl-mirroring-policy-note"
                    className="text-ss-ink-muted leading-relaxed"
                  >
                    <strong className="text-ss-ink">
                      ISL mirroring policy:
                    </strong>{' '}
                    Horizontal mirroring is disabled by default during ISL training to preserve
                    asymmetric two-hand roles.
                  </p>
                )}
              </div>

              {/* Dynamic Recognition Status */}
              <div className="pt-2.5 border-t border-ss-border space-y-1">
                <div className="font-bold text-ss-ink">
                  {settings.language === 'ISL'
                    ? 'Dynamic Signs (50 ISL Words + Personal Clips)'
                    : 'Dynamic Signs (J, Z & Basic Words)'}
                </div>
                <p className="text-ss-ink-muted leading-relaxed">
                  {dynamicModelSummary && settings.useCustomModels
                    ? `Personal ${settings.language} 30-frame dynamic model active (${dynamicModelSummary.labels.length} classes, single-signer — not independently evaluated).`
                    : settings.language === 'ISL' && bundledDynamicMeta
                      ? `Bundled ISL 30-frame word model active (${bundledDynamicMeta.labels.length} everyday words from INCLUDE-50, prioritized ahead of static letters; not signer-held-out). Letter Z is static two-handed in ISL.`
                      : `Experimental motion rules active for J, Z, and basic words until a trained 30-frame model meets at least ${MIN_DYNAMIC_SAMPLES_PER_CLASS} clips/class.`}
                </p>
              </div>

              {/* Isolated User Models & Personal Calibration Storage */}
              <div className="pt-2.5 border-t border-ss-border space-y-1">
                <div className="font-bold text-ss-ink">
                  Personal {settings.language} Models &amp; Calibration Storage
                </div>
                <p className="text-ss-ink-muted leading-relaxed">
                  {staticModelSummary || dynamicModelSummary
                    ? `Active personal ${settings.language} models (${[
                        staticModelSummary ? `static: ${staticModelSummary.labels.length} classes` : null,
                        dynamicModelSummary ? `dynamic: ${dynamicModelSummary.labels.length} classes` : null,
                      ]
                        .filter(Boolean)
                        .join(', ')}) are stored in isolated per-language IndexedDB storage separate from bundled models and other language packs so updates or switching packs never overwrite them.`
                    : `Personal ${settings.language} models trained in the Teach tab are stored in isolated per-language IndexedDB storage separate from bundled models and other language packs so updates or switching packs never overwrite them.`}
                </p>
                {settings.language === 'ASL' && personalCalibrationMeta && (
                  <div className="pt-1.5 space-y-1.5">
                    <p className="text-ss-ink-muted leading-relaxed">
                      <strong className="text-ss-ink">
                        Personal calibration layer:
                      </strong>{' '}
                      {personalCalibrationMeta.active && personalCalibrationCompatibility?.compatible
                        ? settings.personalCalibrationEnabled
                          ? `Active on this device (${personalCalibrationMeta.calibratedLetters.join(', ')}; built on v${personalCalibrationMeta.baseModelVersion}). Stored separately from bundled and Teach models.`
                          : `Paused by user (${personalCalibrationMeta.calibratedLetters.join(', ')} saved on device).`
                        : personalCalibrationCompatibility?.reason ??
                          personalCalibrationMeta.gateResult.reason}
                    </p>
                    {personalCalibrationMeta.active && personalCalibrationCompatibility?.compatible && (
                      <label className="flex items-center justify-between gap-3 cursor-pointer">
                        <span className="text-xs font-semibold text-ss-ink">
                          Use personal calibration layer
                        </span>
                        <input
                          type="checkbox"
                          data-testid="settings-toggle-personal-calibration"
                          checked={settings.personalCalibrationEnabled}
                          onChange={(e) =>
                            onUpdate({
                              ...settings,
                              personalCalibrationEnabled: e.target.checked,
                            })
                          }
                          className="h-5 w-5 shrink-0"
                        />
                      </label>
                    )}
                  </div>
                )}
              </div>
            </div>
          </section>

          {/* 6. Your data on this device */}
          <section
            data-testid="settings-device-data-section"
            className="space-y-3 pt-4 border-t border-ss-border"
          >
            <div className="flex flex-wrap items-center justify-between gap-2">
              <h3 className="text-xs font-bold uppercase tracking-wider text-ss-ink-muted flex items-center gap-1.5">
                <Database className="w-3.5 h-3.5 text-ss-accent-text" aria-hidden="true" />
                <span>Your data on this device</span>
              </h3>
              <span className="text-xs font-mono text-ss-ink-muted">
                Total: {formatByteSize(dataInventory?.totalApproxBytes ?? 0)}
              </span>
            </div>
            <p className="text-xs text-ss-ink-muted leading-relaxed">
              SignSpeak stores settings, optional landmark samples, personal models, and Self-Test
              / A/B results only inside your browser. No video or photos are ever saved or sent.
            </p>

            {dataActionNotice && (
              <div
                role="status"
                aria-live="polite"
                className="rounded-lg border border-ss-accent-border bg-ss-accent-subtle px-3 py-2 text-xs text-ss-ink"
              >
                {dataActionNotice}
              </div>
            )}

            <div className="space-y-2">
              {(dataInventory?.categories ?? []).map((cat) => (
                <div
                  key={cat.id}
                  data-testid={`device-data-row-${cat.id}`}
                  className="rounded-xl border border-ss-border bg-ss-subtle px-3.5 py-3 flex flex-col sm:flex-row sm:items-center justify-between gap-2.5"
                >
                  <div className="min-w-0 space-y-0.5">
                    <div className="flex flex-wrap items-center gap-2">
                      <span className="text-xs font-bold text-ss-ink">{cat.title}</span>
                      <span className="text-[11px] font-mono text-ss-ink-muted">
                        {formatByteSize(cat.approxBytes)}
                      </span>
                    </div>
                    <p className="text-[11px] text-ss-ink-muted">{cat.itemSummary}</p>
                  </div>
                  <div className="flex items-center gap-2 shrink-0">
                    <button
                      type="button"
                      disabled={!cat.canExport || busyDataAction}
                      onClick={() => void handleExportCategory(cat.id)}
                      className="min-h-[36px] px-2.5 rounded-lg border border-ss-control bg-ss-surface hover:bg-ss-hover disabled:opacity-40 text-xs font-semibold text-ss-ink inline-flex items-center gap-1 transition-colors"
                    >
                      <Download className="w-3.5 h-3.5" aria-hidden="true" />
                      <span>Export</span>
                    </button>
                    {confirmDeleteCategory === cat.id ? (
                      <div className="inline-flex items-center gap-1.5">
                        <button
                          type="button"
                          disabled={busyDataAction}
                          onClick={() => void handleDeleteCategory(cat.id)}
                          className="min-h-[36px] px-2.5 rounded-lg bg-ss-error-solid text-ss-on-error text-xs font-bold hover:opacity-90"
                        >
                          Confirm
                        </button>
                        <button
                          type="button"
                          disabled={busyDataAction}
                          onClick={() => setConfirmDeleteCategory(null)}
                          className="min-h-[36px] px-2 rounded-lg border border-ss-control bg-ss-surface text-xs text-ss-ink"
                        >
                          Cancel
                        </button>
                      </div>
                    ) : (
                      <button
                        type="button"
                        disabled={!cat.hasData || busyDataAction}
                        onClick={() => {
                          setConfirmDeleteAll(false);
                          setConfirmDeleteCategory(cat.id);
                        }}
                        className="min-h-[36px] px-2.5 rounded-lg border border-ss-error-border bg-ss-error-bg hover:opacity-90 disabled:opacity-40 text-xs font-semibold text-ss-error-text inline-flex items-center gap-1 transition-colors"
                      >
                        <Trash2 className="w-3.5 h-3.5" aria-hidden="true" />
                        <span>Delete</span>
                      </button>
                    )}
                  </div>
                </div>
              ))}
            </div>

            {!confirmDeleteAll ? (
              <button
                type="button"
                data-testid="settings-delete-everything-btn"
                disabled={busyDataAction}
                onClick={() => {
                  setConfirmDeleteCategory(null);
                  setConfirmDeleteAll(true);
                }}
                className="w-full min-h-[44px] px-4 rounded-xl border border-ss-error-border bg-ss-error-bg hover:opacity-90 text-xs font-bold text-ss-error-text inline-flex items-center justify-center gap-2 transition-colors"
              >
                <Trash2 className="w-4 h-4" aria-hidden="true" />
                <span>Delete everything on this device</span>
              </button>
            ) : (
              <div
                data-testid="settings-delete-everything-confirm"
                className="rounded-xl border border-ss-error-border bg-ss-error-bg p-3.5 space-y-2.5"
              >
                <p className="text-xs font-semibold text-ss-error-text leading-relaxed">
                  Delete all saved settings, Teach samples, personal calibration, trained models,
                  Self-Test/A/B runs, and local signer ID from this browser? Bundled read-only
                  models will not be affected. This cannot be undone.
                </p>
                <div className="flex flex-wrap items-center gap-2">
                  <button
                    type="button"
                    data-testid="settings-confirm-delete-everything-btn"
                    disabled={busyDataAction}
                    onClick={() => void handleDeleteEverything()}
                    className="min-h-[44px] px-4 rounded-xl bg-ss-error-solid text-ss-on-error text-xs font-bold hover:opacity-90"
                  >
                    Yes, delete everything
                  </button>
                  <button
                    type="button"
                    disabled={busyDataAction}
                    onClick={() => setConfirmDeleteAll(false)}
                    className="min-h-[44px] px-4 rounded-xl border border-ss-control bg-ss-surface text-xs font-semibold text-ss-ink hover:bg-ss-hover"
                  >
                    Cancel
                  </button>
                </div>
              </div>
            )}
          </section>

          {/* 7. Offline PWA Install, Credits & Privacy */}
          <section className="space-y-3 pt-4 border-t border-ss-border">
            <PWAInstallButton variant="full" />

            <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5">
              <button
                type="button"
                data-testid="settings-open-credits-btn"
                onClick={() => {
                  onClose();
                  onOpenCredits();
                }}
                className="w-full min-h-[44px] px-4 rounded-xl border border-ss-control bg-ss-surface hover:bg-ss-hover text-xs font-semibold text-ss-ink inline-flex items-center justify-center gap-2 transition-colors"
              >
                <BookOpen className="w-4 h-4 text-ss-accent-text shrink-0" aria-hidden="true" />
                <span>Credits &amp; Data Sources</span>
              </button>

              {onOpenPrivacy && (
                <button
                  type="button"
                  data-testid="settings-open-privacy-btn"
                  onClick={() => {
                    onClose();
                    onOpenPrivacy();
                  }}
                  className="w-full min-h-[44px] px-4 rounded-xl border border-ss-control bg-ss-surface hover:bg-ss-hover text-xs font-semibold text-ss-ink inline-flex items-center justify-center gap-2 transition-colors"
                >
                  <ShieldCheck className="w-4 h-4 text-ss-accent-text shrink-0" aria-hidden="true" />
                  <span>Privacy &amp; On-Device Details</span>
                </button>
              )}
            </div>

            <div className="rounded-xl bg-ss-subtle border border-ss-border p-4 flex items-start gap-3">
              <ShieldCheck className="w-5 h-5 text-ss-accent-text shrink-0 mt-0.5" aria-hidden="true" />
              <div className="text-xs leading-relaxed text-ss-ink-muted">
                <strong className="text-ss-ink">Privacy Notice:</strong> All hand tracking, sign
                classification, speech synthesis, and custom model training run 100% locally in your
                browser. No video frames, camera images, or transcripts are ever uploaded or stored
                on external servers.
              </div>
            </div>
          </section>
        </div>
      </div>
    </div>
  );
};
