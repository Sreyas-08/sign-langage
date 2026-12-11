import test from 'node:test';
import assert from 'node:assert/strict';
import {
  SpeechController,
  SpeechSynthesisLike,
  SpeechUtteranceLike,
} from './speech';
import { SpeechSettings } from '../ml/types';

function createMockSynth(voicesCount = 1) {
  const events: string[] = [];
  const spoken: SpeechUtteranceLike[] = [];
  let throwOnSpeak = false;

  const synth: SpeechSynthesisLike = {
    speaking: false,
    pending: false,
    cancel() {
      events.push('cancel');
      synth.speaking = false;
      synth.pending = false;
    },
    speak(utterance: SpeechUtteranceLike) {
      if (throwOnSpeak) {
        throw new Error('Blocked by autoplay policy');
      }
      events.push(`speak:${utterance.text}`);
      spoken.push(utterance);
      synth.speaking = true;
      utterance.onstart?.();
    },
    getVoices() {
      return Array.from({ length: voicesCount }, (_, i) => ({
        voiceURI: `voice-${i}`,
        name: `Voice ${i}`,
        lang: 'en-US',
        default: i === 0,
      }));
    },
  };

  return {
    synth,
    events,
    spoken,
    setThrowOnSpeak(v: boolean) {
      throwOnSpeak = v;
    },
  };
}

function makeUtterance(text: string): SpeechUtteranceLike {
  return {
    text,
    lang: 'en-US',
    rate: 1,
    volume: 1,
    onstart: null,
    onend: null,
    onerror: null,
  };
}

const DEFAULT_SPEECH: SpeechSettings = {
  autoSpeak: true,
  lang: 'en-US',
  voiceURI: '',
  rate: 1,
  volume: 1,
};

test('SpeechController unlocks on user gesture and reports available voices cleanly', () => {
  const { synth, events } = createMockSynth(0);
  const ctrl = new SpeechController({ synth, createUtterance: makeUtterance });

  assert.equal(ctrl.isSupported(), true);
  assert.equal(ctrl.isUnlocked(), false);
  assert.equal(ctrl.getVoices().length, 0);

  assert.equal(ctrl.unlock(), true);
  assert.equal(ctrl.isUnlocked(), true);
  assert.equal(events[0], 'speak: ');
});

test('SpeechController serializes cancel()-then-speak() race and drops superseded utterances', () => {
  const { synth, events } = createMockSynth(1);
  const scheduled: Array<{ fn: () => void; ms: number; cleared: boolean }> = [];
  const ctrl = new SpeechController({
    synth,
    createUtterance: makeUtterance,
    cancelDelayMs: 50,
    setTimer: (fn, ms) => {
      const entry = { fn, ms, cleared: false };
      scheduled.push(entry);
      return entry as unknown as ReturnType<typeof setTimeout>;
    },
    clearTimer: (id) => {
      const entry = id as unknown as { cleared: boolean };
      entry.cleared = true;
    },
  });

  // First utterance speaks immediately when idle
  ctrl.speak('Hello', DEFAULT_SPEECH);
  assert.deepEqual(events, ['speak:Hello']);
  assert.equal(synth.speaking, true);

  // Second utterance while speaking cancels first and schedules speak after cancelDelayMs
  ctrl.speak('World', DEFAULT_SPEECH);
  assert.deepEqual(events, ['speak:Hello', 'cancel']);
  assert.equal(scheduled.length, 1);
  assert.equal(scheduled[0].ms, 50);

  // Third utterance supersedes second before timer fires
  synth.speaking = true;
  ctrl.speak('SignSpeak', DEFAULT_SPEECH);
  assert.equal(scheduled[0].cleared, true);
  assert.equal(scheduled.length, 2);

  // Even if stale timer ran, token blocks it; only latest timer speaks
  scheduled[0].fn();
  assert.ok(!events.includes('speak:World'));
  scheduled[1].fn();
  assert.equal(events[events.length - 1], 'speak:SignSpeak');
});

test('SpeechController is silent-safe and never throws when browser blocks speech', () => {
  const { synth, setThrowOnSpeak } = createMockSynth(0);
  setThrowOnSpeak(true);
  const ctrl = new SpeechController({ synth, createUtterance: makeUtterance, cancelDelayMs: 0 });

  let ended = false;
  const ok = ctrl.speak('Test', DEFAULT_SPEECH, undefined, () => {
    ended = true;
  });
  assert.equal(ok, true);
  assert.equal(ended, true);
});
