import React from 'react';
import {
  CornerDownLeft,
  Delete,
  Maximize2,
  Space,
  Sparkles,
  Trash2,
  Volume2,
  VolumeX,
} from 'lucide-react';
import { WordSuggestion } from '../ml/autocomplete';
import { EXPERIMENTAL_DYNAMIC_TAG } from '../ml/confusableGroups';
import { ISL_UNREVIEWED_TAG } from '../ml/islVocabulary';
import { AcceptSuggestionGesture, BASIC_WORDS, ISL_PRIORITY_WORDS, SignLanguageCode } from '../ml/types';

interface CaptionTranscriptProps {
  language?: SignLanguageCode;
  hasUnreviewedIslOutput?: boolean;
  hasExperimentalDynamicOutput?: boolean;
  quickWords?: readonly string[];
  transcript: string;
  currentWord: string;
  suggestions: WordSuggestion[];
  acceptGesture: AcceptSuggestionGesture;
  gestureAcceptProgress: number;
  autoSpeak: boolean;
  isSpeaking: boolean;
  speechSupported: boolean;
  speechUnlocked?: boolean;
  voicesAvailable?: boolean;
  onAcceptSuggestion: (word: string) => void;
  onAddSpace: () => void;
  onDelete: () => void;
  onClear: () => void;
  onSpeak: () => void;
  onStopSpeak: () => void;
  onToggleAutoSpeak: () => void;
  onEnableVoice?: () => void;
  onOpenFullscreen: () => void;
  onQuickWord: (word: string) => void;
}

export const CaptionTranscript: React.FC<CaptionTranscriptProps> = ({
  language = 'ASL',
  hasUnreviewedIslOutput = false,
  hasExperimentalDynamicOutput = false,
  quickWords,
  transcript,
  currentWord,
  suggestions,
  acceptGesture,
  gestureAcceptProgress,
  autoSpeak,
  isSpeaking,
  speechSupported,
  speechUnlocked = true,
  voicesAvailable = true,
  onAcceptSuggestion,
  onAddSpace,
  onDelete,
  onClear,
  onSpeak,
  onStopSpeak,
  onToggleAutoSpeak,
  onEnableVoice,
  onOpenFullscreen,
  onQuickWord,
}) => {
  const hasText = transcript.trim().length > 0;
  const resolvedQuickWords =
    quickWords && quickWords.length > 0
      ? quickWords
      : language === 'ISL'
        ? ISL_PRIORITY_WORDS
        : BASIC_WORDS;
  const gestureHint =
    acceptGesture === 'thumbs-up'
      ? 'or hold Thumbs-Up'
      : acceptGesture === 'open-palm'
      ? 'or hold Open Palm'
      : '';

  return (
    <section
      data-surface="card"
      aria-label="Live caption transcript"
      className="h-full flex flex-col justify-between rounded-2xl border border-ss-border bg-ss-surface p-5 sm:p-6"
    >
      <div className="flex-1 flex flex-col">
        <div className="flex flex-wrap items-center justify-between gap-3 pb-3 border-b border-ss-border">
          <div>
            <h2 className="text-base font-bold text-ss-ink">Live Caption</h2>
            <p className="text-xs text-ss-ink-muted">
              {language === 'ISL'
                ? 'Word-level ISL signs speak automatically · Fingerspelling letters are secondary'
                : 'Letters combine into words · Tap Space to finish a spelled word'}
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            {speechSupported && !speechUnlocked && onEnableVoice && (
              <button
                type="button"
                data-testid="enable-voice-btn"
                onClick={onEnableVoice}
                className="min-h-[40px] px-3 rounded-xl border border-ss-accent-border bg-ss-accent text-ss-on-accent hover:bg-ss-accent-hover text-xs font-semibold inline-flex items-center gap-1.5 transition-colors whitespace-nowrap shrink-0"
              >
                <Volume2 className="w-4 h-4" aria-hidden="true" />
                <span>Enable voice</span>
              </button>
            )}
            <button
              type="button"
              onClick={onToggleAutoSpeak}
              aria-pressed={autoSpeak}
              disabled={!speechSupported}
              className={`min-h-[40px] px-3 rounded-xl text-xs font-semibold inline-flex items-center gap-1.5 border transition-colors whitespace-nowrap shrink-0 ${
                autoSpeak
                  ? 'border-ss-accent-border bg-ss-accent-subtle text-ss-accent-text'
                  : 'border-ss-control bg-ss-raised text-ss-ink hover:bg-ss-hover'
              } disabled:bg-ss-disabled-bg disabled:text-ss-disabled-text disabled:border-ss-border disabled:cursor-not-allowed`}
            >
              {autoSpeak ? <Volume2 className="w-4 h-4" /> : <VolumeX className="w-4 h-4" />}
              <span>Auto-Speak {autoSpeak ? 'On' : 'Off'}</span>
            </button>
            <button
              type="button"
              onClick={onOpenFullscreen}
              disabled={!hasText}
              aria-label="Show Big — caption in large fullscreen view"
              className="min-h-[40px] px-3 rounded-xl border border-ss-control bg-ss-raised text-xs font-semibold text-ss-ink hover:bg-ss-hover disabled:bg-ss-disabled-bg disabled:text-ss-disabled-text disabled:border-ss-border disabled:cursor-not-allowed inline-flex items-center gap-1.5 transition-colors whitespace-nowrap shrink-0"
            >
              <Maximize2 className="w-4 h-4" />
              <span>Show Big</span>
            </button>
          </div>
        </div>

        {speechSupported && !voicesAvailable && (
          <div
            role="status"
            data-testid="speech-no-voices-notice"
            className="mt-2.5 rounded-lg border border-ss-border bg-ss-subtle px-3 py-2 text-[11px] text-ss-ink-muted"
          >
            No speech voices are reported by this browser yet. Captions still work normally.
          </div>
        )}

        {/* High-contrast large caption display */}
        <div
          data-testid="transcript-output"
          aria-live="polite"
          className="mt-4 flex-1 min-h-[160px] rounded-xl bg-ss-subtle border border-ss-border p-4 sm:p-5 flex flex-col justify-between"
        >
          {hasText ? (
            <div className="space-y-2">
              {language === 'ISL' && hasUnreviewedIslOutput && (
                <div className="flex items-center gap-2">
                  <span
                    data-testid="transcript-unreviewed-tag"
                    className="text-[11px] font-semibold uppercase tracking-wide text-ss-warning-text border border-ss-warning-border bg-ss-warning-bg px-1.5 py-0.5 rounded"
                  >
                    {ISL_UNREVIEWED_TAG}
                  </span>
                  <span className="text-[11px] text-ss-ink-muted">
                    ISL recognition output not yet verified by an ISL signer
                  </span>
                </div>
              )}
              {language === 'ASL' && hasExperimentalDynamicOutput && (
                <div className="flex items-center gap-2">
                  <span
                    data-testid="transcript-experimental-tag"
                    className="text-[11px] font-semibold uppercase tracking-wide text-ss-warning-text border border-ss-warning-border bg-ss-warning-bg px-1.5 py-0.5 rounded"
                  >
                    {EXPERIMENTAL_DYNAMIC_TAG}
                  </span>
                  <span className="text-[11px] text-ss-ink-muted">
                    Includes J or Z motion heuristic output (experimental, never auto-spoken)
                  </span>
                </div>
              )}
              <p className="text-3xl sm:text-4xl font-extrabold leading-snug tracking-tight text-ss-ink break-words">
                {transcript}
                <span
                  aria-hidden="true"
                  className="inline-block w-1 h-8 ml-1 align-middle bg-ss-accent rounded-sm"
                />
              </p>
            </div>
          ) : (
            <p className="text-xl sm:text-2xl font-medium text-ss-ink-muted leading-relaxed">
              Recognized signs and spelled words will appear here in large text...
            </p>
          )}

          {currentWord && (
            <div className="mt-3 pt-2.5 border-t border-ss-border flex items-center justify-between text-xs text-ss-ink-muted">
              <span>
                Building word: <strong className="text-ss-ink">{currentWord}</strong>
              </span>
              <button
                type="button"
                onClick={onAddSpace}
                className="inline-flex items-center gap-1 font-semibold text-ss-accent-text hover:underline"
              >
                <CornerDownLeft className="w-3.5 h-3.5" />
                Finish word
              </button>
            </div>
          )}
        </div>

        {/* Stage 3.1: Offline Word Autocomplete & Spell-Correction Bar */}
        {suggestions.length > 0 && (
          <div
            data-testid="autocomplete-bar"
            aria-label="Word autocomplete and spelling suggestions"
            className="mt-3 rounded-xl border border-ss-accent-border bg-ss-accent-subtle p-3 space-y-2"
          >
            <div className="flex items-center justify-between gap-2 text-xs text-ss-ink-secondary">
              <span className="inline-flex items-center gap-1.5 font-semibold text-ss-accent-text">
                <Sparkles className="w-3.5 h-3.5" aria-hidden="true" />
                <span>
                  Suggestions {gestureHint ? `· Tap ${gestureHint}` : ''}
                </span>
              </span>
              {gestureAcceptProgress > 0 && (
                <span className="font-mono text-[11px] font-semibold text-ss-accent-text tabular-nums">
                  Accepting {Math.round(gestureAcceptProgress * 100)}%
                </span>
              )}
            </div>

            <div className="flex flex-wrap gap-2">
              {suggestions.map((item, idx) => (
                <button
                  key={item.word}
                  type="button"
                  onClick={() => onAcceptSuggestion(item.word)}
                  aria-label={`Accept ${item.kind === 'correction' ? 'spelling correction' : 'suggestion'} ${item.word}`}
                  className={`min-h-[40px] px-3.5 rounded-xl text-sm font-bold inline-flex items-center gap-1.5 transition-colors whitespace-nowrap ${
                    idx === 0
                      ? 'bg-ss-accent hover:bg-ss-accent-hover active:bg-ss-accent-pressed text-ss-on-accent'
                      : 'bg-ss-raised border border-ss-control text-ss-ink hover:bg-ss-hover'
                  }`}
                >
                  <span>{item.word}</span>
                  {item.kind === 'correction' && (
                    <span className={`text-[11px] font-medium ${idx === 0 ? 'opacity-85' : 'text-ss-ink-muted'}`}>
                      fix
                    </span>
                  )}
                </button>
              ))}
            </div>
          </div>
        )}
      </div>

      {/* Primary Speech + Editing Actions */}
      <div className="mt-4 space-y-3">
        <div className="grid grid-cols-2 sm:grid-cols-4 gap-2.5">
          <button
            type="button"
            onClick={isSpeaking ? onStopSpeak : onSpeak}
            disabled={!hasText || !speechSupported}
            className="col-span-2 sm:col-span-1 min-h-[48px] px-4 rounded-xl bg-ss-accent hover:bg-ss-accent-hover active:bg-ss-accent-pressed disabled:bg-ss-disabled-bg disabled:text-ss-disabled-text disabled:cursor-not-allowed text-ss-on-accent font-semibold text-sm inline-flex items-center justify-center gap-2 transition-colors whitespace-nowrap"
          >
            {isSpeaking ? <VolumeX className="w-4 h-4" /> : <Volume2 className="w-4 h-4" />}
            <span>{isSpeaking ? 'Stop Audio' : 'Speak'}</span>
          </button>

          <button
            type="button"
            onClick={onAddSpace}
            disabled={!hasText}
            className="min-h-[48px] px-4 rounded-xl border border-ss-control bg-ss-raised hover:bg-ss-hover disabled:bg-ss-disabled-bg disabled:text-ss-disabled-text disabled:border-ss-border disabled:cursor-not-allowed text-ss-ink font-semibold text-sm inline-flex items-center justify-center gap-2 transition-colors whitespace-nowrap"
          >
            <Space className="w-4 h-4" />
            <span>Space</span>
          </button>

          <button
            type="button"
            onClick={onDelete}
            disabled={!hasText}
            className="min-h-[48px] px-4 rounded-xl border border-ss-control bg-ss-raised hover:bg-ss-hover disabled:bg-ss-disabled-bg disabled:text-ss-disabled-text disabled:border-ss-border disabled:cursor-not-allowed text-ss-ink font-semibold text-sm inline-flex items-center justify-center gap-2 transition-colors whitespace-nowrap"
          >
            <Delete className="w-4 h-4" />
            <span>Delete</span>
          </button>

          <button
            type="button"
            onClick={onClear}
            disabled={!hasText}
            className="min-h-[48px] px-4 rounded-xl border border-ss-control bg-ss-raised hover:bg-ss-error-bg hover:border-ss-error-border hover:text-ss-error-text disabled:bg-ss-disabled-bg disabled:text-ss-disabled-text disabled:border-ss-border disabled:cursor-not-allowed text-ss-ink font-semibold text-sm inline-flex items-center justify-center gap-2 transition-colors whitespace-nowrap"
          >
            <Trash2 className="w-4 h-4" />
            <span>Clear</span>
          </button>
        </div>

        {/* Quick phrase bar for immediate one-tap communication */}
        <div
          data-testid={language === 'ISL' ? 'isl-tts-quick-phrases' : 'asl-quick-phrases'}
          className="pt-2 border-t border-ss-border"
        >
          <div className="mb-2">
            <div className="text-xs font-medium text-ss-ink-muted">
              {language === 'ISL'
                ? 'Quick spoken phrases (text-to-speech only)'
                : 'Quick phrases'}
            </div>
            {language === 'ISL' && (
              <p className="mt-0.5 text-[11px] text-ss-ink-muted">
                Speaks English text aloud only — makes no claim about ISL signs.
              </p>
            )}
          </div>
          <div className="flex flex-wrap gap-2">
            {resolvedQuickWords.map((word) => (
              <button
                key={word}
                type="button"
                onClick={() => onQuickWord(word)}
                className="min-h-[40px] px-3.5 rounded-xl border border-ss-border bg-ss-subtle hover:bg-ss-hover text-sm font-semibold text-ss-ink transition-colors whitespace-nowrap"
              >
                {word}
              </button>
            ))}
          </div>
        </div>
      </div>
    </section>
  );
};
