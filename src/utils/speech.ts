import { SpeechSettings } from '../ml/types';

export interface VoiceOption {
  voiceURI: string;
  name: string;
  lang: string;
  default: boolean;
}

export interface SpeechUtteranceLike {
  text: string;
  lang: string;
  rate: number;
  volume: number;
  voice?: unknown;
  onstart: (() => void) | null;
  onend: (() => void) | null;
  onerror: (() => void) | null;
}

export interface SpeechSynthesisLike {
  speaking: boolean;
  pending: boolean;
  cancel(): void;
  speak(utterance: SpeechUtteranceLike): void;
  getVoices(): Array<{ voiceURI: string; name: string; lang: string; default: boolean }>;
}

export interface SpeechControllerOptions {
  synth?: SpeechSynthesisLike | null;
  createUtterance?: (text: string) => SpeechUtteranceLike;
  cancelDelayMs?: number;
  setTimer?: (fn: () => void, ms: number) => ReturnType<typeof setTimeout>;
  clearTimer?: (id: ReturnType<typeof setTimeout>) => void;
}

export const DEFAULT_CANCEL_SPEAK_DELAY_MS = 50;

export class SpeechController {
  private readonly getSynth: () => SpeechSynthesisLike | null;
  private readonly createUtterance: (text: string) => SpeechUtteranceLike;
  private readonly cancelDelayMs: number;
  private readonly setTimer: (fn: () => void, ms: number) => ReturnType<typeof setTimeout>;
  private readonly clearTimer: (id: ReturnType<typeof setTimeout>) => void;

  private unlocked = false;
  private speakToken = 0;
  private pendingTimer: ReturnType<typeof setTimeout> | null = null;

  constructor(options: SpeechControllerOptions = {}) {
    this.getSynth = () => {
      if (options.synth !== undefined) return options.synth;
      if (typeof window !== 'undefined' && 'speechSynthesis' in window) {
        return window.speechSynthesis as unknown as SpeechSynthesisLike;
      }
      return null;
    };
    this.createUtterance =
      options.createUtterance ??
      ((text: string) => new SpeechSynthesisUtterance(text) as unknown as SpeechUtteranceLike);
    this.cancelDelayMs = options.cancelDelayMs ?? DEFAULT_CANCEL_SPEAK_DELAY_MS;
    this.setTimer = options.setTimer ?? ((fn, ms) => setTimeout(fn, ms));
    this.clearTimer = options.clearTimer ?? ((id) => clearTimeout(id));
  }

  isSupported(): boolean {
    return this.getSynth() !== null;
  }

  isUnlocked(): boolean {
    return this.unlocked;
  }

  getVoices(): VoiceOption[] {
    const synth = this.getSynth();
    if (!synth) return [];
    try {
      return synth.getVoices().map((v) => ({
        voiceURI: v.voiceURI,
        name: v.name,
        lang: v.lang,
        default: v.default,
      }));
    } catch {
      return [];
    }
  }

  /**
   * Unlocks Web Speech API audio inside a user gesture (required by iOS Safari and
   * autoplay-restricted browsers). Silent-safe and never throws.
   */
  unlock(): boolean {
    const synth = this.getSynth();
    if (!synth) return false;
    try {
      const warmup = this.createUtterance(' ');
      warmup.volume = 0;
      warmup.rate = 1;
      synth.speak(warmup);
      this.unlocked = true;
      return true;
    } catch {
      return false;
    }
  }

  /**
   * Speaks `text` safely, handling the Chrome/Safari `cancel()`-then-`speak()` race
   * by waiting briefly when cancelling an active/pending utterance and dropping stale
   * queued utterances via a monotonic token. Never throws or blocks recognition.
   */
  speak(
    text: string,
    settings: SpeechSettings,
    onStart?: () => void,
    onEnd?: () => void,
  ): boolean {
    const clean = text.trim();
    const synth = this.getSynth();
    if (!clean || !synth) {
      return false;
    }

    try {
      this.clearPendingTimer();
      const token = ++this.speakToken;
      const hadActiveSpeech = Boolean(synth.speaking || synth.pending);
      if (hadActiveSpeech) {
        synth.cancel();
      }

      const dispatchSpeak = () => {
        if (token !== this.speakToken) return;
        try {
          const utterance = this.createUtterance(clean);
          utterance.lang = settings.lang || 'en-US';
          utterance.rate = Math.max(0.5, Math.min(2.0, settings.rate));
          utterance.volume = Math.max(0, Math.min(1, settings.volume));

          if (settings.voiceURI) {
            const match = synth
              .getVoices()
              .find((v) => v.voiceURI === settings.voiceURI);
            if (match) {
              utterance.voice = match;
            }
          }

          utterance.onstart = () => {
            if (token === this.speakToken) {
              this.unlocked = true;
              onStart?.();
            }
          };
          const handleDone = () => {
            if (token === this.speakToken) {
              onEnd?.();
            }
          };
          utterance.onend = handleDone;
          utterance.onerror = handleDone;

          synth.speak(utterance);
        } catch {
          onEnd?.();
        }
      };

      if (hadActiveSpeech && this.cancelDelayMs > 0) {
        this.pendingTimer = this.setTimer(() => {
          this.pendingTimer = null;
          dispatchSpeak();
        }, this.cancelDelayMs);
      } else {
        dispatchSpeak();
      }
      return true;
    } catch {
      onEnd?.();
      return false;
    }
  }

  stop(): void {
    this.speakToken += 1;
    this.clearPendingTimer();
    const synth = this.getSynth();
    if (!synth) return;
    try {
      synth.cancel();
    } catch {
      // Ignore
    }
  }

  private clearPendingTimer(): void {
    if (this.pendingTimer !== null) {
      this.clearTimer(this.pendingTimer);
      this.pendingTimer = null;
    }
  }
}

const defaultSpeechController = new SpeechController();

export function isSpeechSupported(): boolean {
  return defaultSpeechController.isSupported();
}

export function isSpeechUnlocked(): boolean {
  return defaultSpeechController.isUnlocked();
}

export function unlockSpeechSynthesis(): boolean {
  return defaultSpeechController.unlock();
}

export function getAvailableVoices(): VoiceOption[] {
  return defaultSpeechController.getVoices();
}

export function speakText(
  text: string,
  settings: SpeechSettings,
  onStart?: () => void,
  onEnd?: () => void,
): boolean {
  return defaultSpeechController.speak(text, settings, onStart, onEnd);
}

export function stopSpeaking(): void {
  defaultSpeechController.stop();
}
