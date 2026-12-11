import test from 'node:test';
import assert from 'node:assert/strict';
import { normalizeTwoHandFrame } from './normalization';
import {
  DEFAULT_CONFUSABLE_GROUPS_CONFIG,
  EXPERIMENTAL_DYNAMIC_TAG,
  applyYOverAMarginRule,
  evaluateCandidateChips,
  findSharedConfusableGroup,
  getConfusableGroupsConfig,
  getRequiredStabilityFrames,
  isAYCalibrationSuggested,
  isExperimentalDynamicLetter,
  isInConfusableGroup,
  requiresConfirmationTapForSign,
  shouldAllowAutoSpeakForSign,
} from './confusableGroups';
import { describeGatedPipelineStatus } from './diagnostics';
import { SlidingWindowBuffer, TemporalSmoother, TranscriptBuilder } from './smoother';
import {
  DEFAULT_READING_SPEED_PRESET,
  READING_SPEED_CONFIG,
  applyReadingSpeedPreset,
  detectReadingSpeedPreset,
  getReadingSpeedPreset,
} from './readingSpeed';
import {
  classifyDynamicWindow,
  classifyStaticSign,
  detectAcceptSuggestionGesture,
  generateSimulatedHandPose,
} from './aslClassifier';
import {
  getSpellCorrectionConfig,
  getWordSuggestions,
  getWordSuggestionsWithCandidates,
  isConfiguredConfusionPair,
  loadWordList,
  rankCandidateChipsByVocabulary,
  weightedEditDistance,
} from './autocomplete';
import {
  DEFAULT_APP_SETTINGS,
  DEFAULT_WINDOW_SIZE,
  Landmark3D,
  TWO_HAND_DIM,
} from './types';

test('TemporalSmoother requires stabilityFrames above confidenceThreshold and filters flicker', () => {
  const smoother = new TemporalSmoother({
    confidenceThreshold: 0.7,
    stabilityFrames: 5,
    cooldownFrames: 8,
  });

  for (let i = 0; i < 10; i++) {
    const out = smoother.push({
      label: 'A',
      confidence: 0.5,
      source: 'builtin-static',
      isWord: false,
      isDynamic: false,
    });
    assert.equal(out.committed, null);
  }

  for (let i = 0; i < 4; i++) {
    const out = smoother.push({
      label: 'B',
      confidence: 0.9,
      source: 'builtin-static',
      isWord: false,
      isDynamic: false,
    });
    assert.equal(out.committed, null);
    assert.equal(out.candidateLabel, 'B');
  }

  const committedOut = smoother.push({
    label: 'B',
    confidence: 0.9,
    source: 'builtin-static',
    isWord: false,
    isDynamic: false,
  });
  assert.equal(committedOut.committed?.label, 'B');

  for (let i = 0; i < 6; i++) {
    const out = smoother.push({
      label: 'B',
      confidence: 0.92,
      source: 'builtin-static',
      isWord: false,
      isDynamic: false,
    });
    assert.equal(out.committed, null);
  }

  for (let i = 0; i < 6; i++) {
    smoother.push(null);
  }
  let repeatCommitted: string | null = null;
  for (let i = 0; i < 5; i++) {
    const out = smoother.push({
      label: 'B',
      confidence: 0.92,
      source: 'builtin-static',
      isWord: false,
      isDynamic: false,
    });
    if (out.committed) repeatCommitted = out.committed.label;
  }
  assert.equal(repeatCommitted, 'B');
});

test('TranscriptBuilder combines letters into words and triggers spoken segments on words/space', () => {
  const builder = new TranscriptBuilder();

  assert.equal(builder.addSign('H', false).spokenSegment, null);
  assert.equal(builder.addSign('I', false).spokenSegment, null);
  assert.equal(builder.getText(), 'HI');
  assert.equal(builder.getCurrentWord(), 'HI');

  const spaceRes = builder.addSpace();
  assert.equal(spaceRes.text, 'HI ');
  assert.equal(spaceRes.spokenSegment, 'HI');
  assert.equal(builder.getCurrentWord(), '');

  const wordRes = builder.addSign('Thank you', true);
  assert.equal(wordRes.text, 'HI Thank you ');
  assert.equal(wordRes.spokenSegment, 'Thank you');

  builder.backspace();
  assert.equal(builder.getText(), 'HI Thank you');

  builder.clear();
  assert.equal(builder.getText(), '');
  assert.equal(builder.getCurrentWord(), '');
});

test('SlidingWindowBuffer maintains 30-frame window and distinguishes static vs dynamic motion energy', () => {
  const staticBuf = new SlidingWindowBuffer(DEFAULT_WINDOW_SIZE);
  const dynamicBuf = new SlidingWindowBuffer(DEFAULT_WINDOW_SIZE);

  for (let f = 0; f < 35; f++) {
    const sHands = generateSimulatedHandPose('L', f);
    staticBuf.push({
      features: normalizeTwoHandFrame(sHands),
      wristPos: sHands[0][0],
      handCount: sHands.length,
      timestamp: f * 33,
    });

    const dHands = generateSimulatedHandPose('Hello', f);
    dynamicBuf.push({
      features: normalizeTwoHandFrame(dHands),
      wristPos: dHands[0][0],
      handCount: dHands.length,
      timestamp: f * 33,
    });
  }

  assert.equal(staticBuf.size(), DEFAULT_WINDOW_SIZE);
  assert.equal(staticBuf.toFeatureMatrix().length, DEFAULT_WINDOW_SIZE);
  assert.equal(staticBuf.toFeatureMatrix()[0].length, TWO_HAND_DIM);
  assert.ok(dynamicBuf.computeMotionEnergy() > staticBuf.computeMotionEnergy() + 0.01);
});

test('Phase 1 static classifier recognizes key ASL fingerspelling poses accurately', () => {
  const staticChecks = ['A', 'B', 'C', 'D', 'F', 'I', 'L', 'O', 'U', 'V', 'W', 'Y'];
  for (const letter of staticChecks) {
    const hands = generateSimulatedHandPose(letter, 0);
    const pred = classifyStaticSign(hands, 'ASL');
    assert.ok(pred, `Expected prediction for ${letter}`);
    assert.equal(pred.label, letter, `Expected ${letter} but got ${pred.label}`);
    assert.ok(pred.confidence >= 0.75, `Low confidence for ${letter}: ${pred.confidence}`);
  }
});

test('Phase 2 dynamic classifier recognizes movement-based words over 30-frame sliding windows', () => {
  const dynamicChecks = ['Hello', 'Thank you', 'Yes', 'No', 'Please', 'Help'];
  for (const sign of dynamicChecks) {
    const buf = new SlidingWindowBuffer(DEFAULT_WINDOW_SIZE);
    let latest: Landmark3D[][] = [];
    for (let f = 0; f < 28; f++) {
      latest = generateSimulatedHandPose(sign, f);
      buf.push({
        features: normalizeTwoHandFrame(latest),
        wristPos: latest[0][0],
        handCount: latest.length,
        timestamp: f * 33,
      });
    }
    const pred = classifyDynamicWindow(buf.getFrames(), latest);
    assert.ok(pred, `Expected dynamic prediction for ${sign}`);
    assert.equal(pred.label, sign, `Expected ${sign} but got ${pred.label}`);
    assert.equal(pred.isDynamic, true);
  }
});

test('J and Z are excluded from static classification and recognized by the 30-frame dynamic window', () => {
  for (const dynLetter of ['J', 'Z']) {
    // Single static frame must never output J or Z
    const single = generateSimulatedHandPose(dynLetter, 0);
    const staticPred = classifyStaticSign(single, 'ASL');
    assert.notEqual(staticPred?.label, dynLetter);

    // 30-frame motion sequence must recognize J and Z dynamically
    const buf = new SlidingWindowBuffer(DEFAULT_WINDOW_SIZE);
    let latest: Landmark3D[][] = [];
    for (let f = 0; f < 28; f++) {
      latest = generateSimulatedHandPose(dynLetter, f);
      buf.push({
        features: normalizeTwoHandFrame(latest),
        wristPos: latest[0][0],
        handCount: latest.length,
        timestamp: f * 33,
      });
    }
    const dynPred = classifyDynamicWindow(buf.getFrames(), latest);
    assert.ok(dynPred, `Expected dynamic prediction for ${dynLetter}`);
    assert.equal(dynPred.label, dynLetter);
    assert.equal(dynPred.isDynamic, true);
  }
});

test('Offline word list lazy-loads cleanly and supports prefix autocomplete + edit-distance spell correction', async () => {
  const words = await loadWordList('en-US');
  assert.ok(words.length >= 200);

  // Prefix suggestions as letters arrive
  const prefixSugs = getWordSuggestions('TH', words, 4);
  assert.ok(prefixSugs.length >= 2);
  assert.ok(prefixSugs.every((s) => s.kind === 'prefix' && s.word.startsWith('TH')));

  // Edit-distance correction for likely misclassification ("HELLP" -> "HELLO")
  const hellpSugs = getWordSuggestions('HELLP', words, 4);
  assert.ok(hellpSugs.length >= 1);
  assert.equal(hellpSugs[0].word, 'HELLO');
  assert.equal(hellpSugs[0].kind, 'correction');

  // ASL fist-letter confusion weighting (A/S confusion: "THSNK" -> "THANK")
  assert.ok(weightedEditDistance('THSNK', 'THANK') < weightedEditDistance('THXNK', 'THANK'));
  const thsnkSugs = getWordSuggestions('THSNK', words, 4);
  assert.ok(thsnkSugs.some((s) => s.word === 'THANK'));
});

test('TranscriptBuilder.replaceCurrentWord commits accepted suggestion cleanly and triggers speech', () => {
  const builder = new TranscriptBuilder();
  builder.addSign('H', false);
  builder.addSign('E', false);
  builder.addSign('L', false);
  builder.addSign('L', false);
  builder.addSign('P', false);
  assert.equal(builder.getText(), 'HELLP');

  const res = builder.replaceCurrentWord('HELLO');
  assert.equal(res.text, 'HELLO ');
  assert.equal(res.spokenSegment, 'HELLO');
  assert.equal(builder.getCurrentWord(), '');
});

test('detectAcceptSuggestionGesture recognizes configurable thumbs-up and open-palm gestures', () => {
  const thumbsUp = generateSimulatedHandPose('A', 0);
  const openPalm = generateSimulatedHandPose('Hello', 0);
  const letterL = generateSimulatedHandPose('L', 0);

  assert.equal(detectAcceptSuggestionGesture(thumbsUp, 'thumbs-up'), true);
  assert.equal(detectAcceptSuggestionGesture(letterL, 'thumbs-up'), false);
  assert.equal(detectAcceptSuggestionGesture(openPalm, 'open-palm'), true);
  assert.equal(detectAcceptSuggestionGesture(thumbsUp, 'open-palm'), false);
  assert.equal(detectAcceptSuggestionGesture(thumbsUp, 'off'), false);
});

test('Confusable-group config defines fist, crescent, and crossed-finger groups and supports editable overrides', () => {
  for (const letter of ['A', 'E', 'M', 'N', 'O', 'S', 'T', 'C', 'R', 'U', 'V']) {
    assert.equal(isInConfusableGroup(letter), true, `Expected ${letter} to be in a confusable group`);
  }
  assert.equal(isInConfusableGroup('B'), false);
  assert.equal(isInConfusableGroup('L'), false);

  assert.equal(findSharedConfusableGroup('S', 'N')?.id, 'closed-fist');
  assert.equal(findSharedConfusableGroup('E', 'M')?.id, 'closed-fist');
  assert.equal(findSharedConfusableGroup('C', 'O')?.id, 'curved-aperture');
  assert.equal(findSharedConfusableGroup('R', 'U')?.id, 'two-finger-vertical');
  assert.equal(findSharedConfusableGroup('R', 'S'), null);

  // Editable custom config override works without modifying code
  const customCfg = {
    ...DEFAULT_CONFUSABLE_GROUPS_CONFIG,
    stabilityMultiplier: 2.0,
    topTwoMarginThreshold: 0.25,
    groups: [{ id: 'custom', name: 'Custom pair', letters: ['D', 'X'] }],
  };
  assert.equal(isInConfusableGroup('D', customCfg), true);
  assert.equal(isInConfusableGroup('E', customCfg), false);
  // ISL confusable groups use ONLY observed ISL validation confusions (not ASL's fist group)
  const islCfg = getConfusableGroupsConfig('ISL');
  assert.equal(findSharedConfusableGroup('C', 'E', islCfg)?.id, 'isl-val-c-e');
  assert.equal(findSharedConfusableGroup('K', 'P', islCfg)?.id, 'isl-val-k-p');
  assert.equal(findSharedConfusableGroup('G', 'Q', islCfg)?.id, 'isl-val-g-q');
  assert.equal(findSharedConfusableGroup('S', 'N', islCfg), null);
  assert.equal(isInConfusableGroup('A', islCfg), false);
});

test('TemporalSmoother applies 1.5x stability extension to confusable-group letters only', () => {
  const smoother = new TemporalSmoother({
    confidenceThreshold: 0.68,
    stabilityFrames: 6,
    cooldownFrames: 10,
  });

  // Non-confusable letter 'B' commits on frame 6
  for (let i = 0; i < 5; i++) {
    const out = smoother.push({
      label: 'B',
      confidence: 0.9,
      source: 'bundled-static',
      isWord: false,
      isDynamic: false,
    });
    assert.equal(out.committed, null);
    assert.equal(out.isConfusableGroup, false);
    assert.equal(out.requiredFrames, 6);
  }
  const bCommit = smoother.push({
    label: 'B',
    confidence: 0.9,
    source: 'bundled-static',
    isWord: false,
    isDynamic: false,
  });
  assert.equal(bCommit.committed?.label, 'B');

  // Confusable fist letter 'S' requires ceil(6 * 1.5) = 9 consecutive frames
  smoother.reset();
  for (let i = 0; i < 8; i++) {
    const out = smoother.push({
      label: 'S',
      confidence: 0.91,
      source: 'bundled-static',
      isWord: false,
      isDynamic: false,
    });
    assert.equal(out.committed, null, `Confusable letter S must not commit early on frame ${i + 1}`);
    assert.equal(out.isConfusableGroup, true);
    assert.equal(out.requiredFrames, 9);
  }
  const sCommit = smoother.push({
    label: 'S',
    confidence: 0.91,
    source: 'bundled-static',
    isWord: false,
    isDynamic: false,
  });
  assert.equal(sCommit.committed?.label, 'S');
});

test('evaluateCandidateChips enforces confusable-pair margin rule even above normal confidence threshold and gates auto-speak', () => {
  // 1. E (0.78) vs M (0.64): both > threshold 0.68? Top-1 is 0.78 > 0.68, margin = 0.14 < 0.20 -> MUST show top-3 chips!
  const closeFist = evaluateCandidateChips({
    handsDetected: 1,
    confidenceThreshold: 0.68,
    prediction: {
      label: 'E',
      confidence: 0.78,
      source: 'bundled-static',
      isWord: false,
      isDynamic: false,
      topCandidates: [
        { label: 'E', confidence: 0.78 },
        { label: 'M', confidence: 0.64 },
        { label: 'N', confidence: 0.08 },
      ],
    },
  });
  assert.equal(closeFist.showChips, true);
  assert.equal(closeFist.reason, 'confusable-margin');
  assert.equal(closeFist.isConfusablePair, true);
  assert.equal(closeFist.candidates.length, 3);

  // 2. E (0.88) vs M (0.55): margin = 0.33 >= 0.20 -> clear winner, no chips needed
  const clearFist = evaluateCandidateChips({
    handsDetected: 1,
    confidenceThreshold: 0.68,
    prediction: {
      label: 'E',
      confidence: 0.88,
      source: 'bundled-static',
      isWord: false,
      isDynamic: false,
      topCandidates: [
        { label: 'E', confidence: 0.88 },
        { label: 'M', confidence: 0.55 },
        { label: 'N', confidence: 0.04 },
      ],
    },
  });
  assert.equal(clearFist.showChips, false);
  assert.equal(clearFist.reason, 'none');

  // 3. Non-confusable pair B (0.76) vs L (0.66) above threshold -> no chips
  const nonConfusable = evaluateCandidateChips({
    handsDetected: 1,
    confidenceThreshold: 0.68,
    prediction: {
      label: 'B',
      confidence: 0.76,
      source: 'bundled-static',
      isWord: false,
      isDynamic: false,
      topCandidates: [
        { label: 'B', confidence: 0.76 },
        { label: 'L', confidence: 0.66 },
        { label: 'D', confidence: 0.05 },
      ],
    },
  });
  assert.equal(nonConfusable.showChips, false);

  // 4. Low-confidence non-confusable pair below threshold -> low-confidence chips
  const lowConf = evaluateCandidateChips({
    handsDetected: 1,
    confidenceThreshold: 0.68,
    prediction: {
      label: 'B',
      confidence: 0.52,
      source: 'bundled-static',
      isWord: false,
      isDynamic: false,
      topCandidates: [
        { label: 'B', confidence: 0.52 },
        { label: 'F', confidence: 0.31 },
      ],
    },
  });
  assert.equal(lowConf.showChips, true);
  assert.equal(lowConf.reason, 'low-confidence');

  // 5. Auto-speak gate: never auto-speak unconfirmed confusable pair before extended stability window
  assert.equal(
    shouldAllowAutoSpeakForSign({
      label: 'S',
      topCandidates: [
        { label: 'S', confidence: 0.72 },
        { label: 'N', confidence: 0.60 },
      ],
      stabilityMet: false,
      explicitlyConfirmed: false,
    }),
    false,
  );
  assert.equal(
    shouldAllowAutoSpeakForSign({
      label: 'S',
      topCandidates: [
        { label: 'S', confidence: 0.72 },
        { label: 'N', confidence: 0.60 },
      ],
      stabilityMet: true,
      explicitlyConfirmed: false,
    }),
    true,
  );
  assert.equal(
    shouldAllowAutoSpeakForSign({
      label: 'S',
      topCandidates: [
        { label: 'S', confidence: 0.72 },
        { label: 'N', confidence: 0.60 },
      ],
      stabilityMet: false,
      explicitlyConfirmed: true,
    }),
    true,
  );
});

test('Candidate chips feed into autocomplete and prefer letters completing known or custom vocabulary words', async () => {
  const words = await loadWordList('en-US');

  // Given "TH" and close fist candidates [M(0.41), E(0.39), N(0.15)], E completes exact known word "THE"
  const rankedKnown = rankCandidateChipsByVocabulary(
    'TH',
    [
      { label: 'M', confidence: 0.41 },
      { label: 'E', confidence: 0.39 },
      { label: 'N', confidence: 0.15 },
    ],
    words,
  );
  assert.equal(rankedKnown[0].label, 'E');
  assert.equal(rankedKnown[0].suggestedWord, 'THE');

  // Word suggestions incorporating candidate chips should surface completions like THE / THEM / THEN
  const sugs = getWordSuggestionsWithCandidates(
    'TH',
    words,
    [
      { label: 'E', confidence: 0.44 },
      { label: 'M', confidence: 0.40 },
      { label: 'N', confidence: 0.12 },
    ],
    [],
    4,
  );
  assert.ok(sugs.some((s) => s.word === 'THE'));

  // Custom Teach vocabulary word ("SIGNM") lifts candidate 'M' over slightly higher raw 'E'
  const rankedCustom = rankCandidateChipsByVocabulary(
    'SIGN',
    [
      { label: 'E', confidence: 0.44 },
      { label: 'M', confidence: 0.42 },
      { label: 'N', confidence: 0.14 },
    ],
    words,
    ['SIGNM'],
  );
  assert.equal(rankedCustom[0].label, 'M');
  assert.equal(rankedCustom[0].suggestedWord, 'SIGNM');
  assert.equal(rankedCustom[0].matchesCustomVocab, true);
});

test('Stage 1: {P, G, K} confusable group and T/A closed-fist group extend stability, show top-3 chips, and gate auto-speak', () => {
  const cfg = getConfusableGroupsConfig('ASL');
  const pgkGroup = cfg.groups.find((g) => g.id === 'pointing-pgk');
  assert.ok(pgkGroup, 'pointing-pgk confusable group must exist in config');
  assert.deepEqual(pgkGroup.letters, ['P', 'G', 'K']);

  // Group membership checks
  assert.equal(isInConfusableGroup('P', cfg), true);
  assert.equal(isInConfusableGroup('G', cfg), true);
  assert.equal(isInConfusableGroup('K', cfg), true);
  assert.equal(isInConfusableGroup('T', cfg), true);
  assert.equal(isInConfusableGroup('A', cfg), true);
  assert.equal(findSharedConfusableGroup('P', 'G', cfg)?.id, 'pointing-pgk');
  assert.equal(findSharedConfusableGroup('P', 'K', cfg)?.id, 'pointing-pgk');
  assert.equal(findSharedConfusableGroup('G', 'K', cfg)?.id, 'pointing-pgk');
  assert.equal(findSharedConfusableGroup('T', 'A', cfg)?.id, 'closed-fist');

  // Stability extension (1.5x) for P/G/K and T/A
  const baseFrames = 10;
  for (const letter of ['P', 'G', 'K', 'T', 'A']) {
    assert.equal(
      getRequiredStabilityFrames({ label: letter, isDynamic: false, isWord: false }, baseFrames, cfg),
      15,
    );
  }

  // Top-3 chips appear when top-2 candidates are in {P, G, K} within margin, even above confidence threshold
  const pgkChips = evaluateCandidateChips({
    prediction: {
      label: 'G',
      confidence: 0.78,
      isWord: false,
      isDynamic: false,
      source: 'bundled-static',
      topCandidates: [
        { label: 'G', confidence: 0.78 },
        { label: 'P', confidence: 0.65 },
        { label: 'K', confidence: 0.42 },
        { label: 'D', confidence: 0.1 },
      ],
    },
    handsDetected: 1,
    confidenceThreshold: 0.7,
    config: cfg,
  });
  assert.equal(pgkChips.showChips, true);
  assert.equal(pgkChips.reason, 'confusable-margin');
  assert.equal(pgkChips.isConfusablePair, true);
  assert.ok(pgkChips.groupName?.includes('P/G/K'));
  assert.equal(pgkChips.candidates.length, 3);
  assert.deepEqual(
    pgkChips.candidates.map((c) => c.label),
    ['G', 'P', 'K'],
  );

  // Top-3 chips appear for T/A in closed-fist group
  const taChips = evaluateCandidateChips({
    prediction: {
      label: 'A',
      confidence: 0.76,
      isWord: false,
      isDynamic: false,
      source: 'bundled-static',
      topCandidates: [
        { label: 'A', confidence: 0.76 },
        { label: 'T', confidence: 0.62 },
        { label: 'S', confidence: 0.48 },
      ],
    },
    handsDetected: 1,
    confidenceThreshold: 0.7,
    config: cfg,
  });
  assert.equal(taChips.showChips, true);
  assert.equal(taChips.reason, 'confusable-margin');
  assert.equal(taChips.isConfusablePair, true);
  assert.equal(taChips.candidates.length, 3);

  // Auto-speak blocked until confirmation or extended stability for P/G/K and T/A
  assert.equal(
    shouldAllowAutoSpeakForSign({
      label: 'P',
      language: 'ASL',
      stabilityMet: false,
      explicitlyConfirmed: false,
      config: cfg,
    }),
    false,
  );
  assert.equal(
    shouldAllowAutoSpeakForSign({
      label: 'P',
      language: 'ASL',
      stabilityMet: true,
      explicitlyConfirmed: false,
      config: cfg,
    }),
    true,
  );
  assert.equal(
    shouldAllowAutoSpeakForSign({
      label: 'P',
      language: 'ASL',
      stabilityMet: false,
      explicitlyConfirmed: true,
      config: cfg,
    }),
    true,
  );
  assert.equal(
    shouldAllowAutoSpeakForSign({
      label: 'T',
      language: 'ASL',
      stabilityMet: false,
      explicitlyConfirmed: false,
      config: cfg,
    }),
    false,
  );
  assert.equal(
    shouldAllowAutoSpeakForSign({
      label: 'T',
      language: 'ASL',
      stabilityMet: true,
      explicitlyConfirmed: false,
      config: cfg,
    }),
    true,
  );
});

test('Stage 1: Spell correction loads P/G, P/K, T/A, R/U & fist pairs from config with provenance notes and only suggests (never silently mutates)', async () => {
  const spellCfg = getSpellCorrectionConfig();
  assert.ok(spellCfg.pairs.length >= 20, 'spellCorrection.json should define known confusion pairs');
  for (const entry of spellCfg.pairs) {
    assert.equal(entry.letters.length, 2);
    assert.ok(
      typeof entry.note === 'string' && entry.note.trim().length > 10 && !entry.note.includes('\n'),
      `Every spell-correction pair must have a one-line provenance note: ${entry.letters.join('/')}`,
    );
  }

  for (const [a, b] of [
    ['P', 'G'],
    ['P', 'K'],
    ['T', 'A'],
    ['R', 'U'],
    ['C', 'O'],
    ['E', 'M'],
    ['S', 'N'],
    ['M', 'N'],
  ] as const) {
    assert.equal(
      isConfiguredConfusionPair(a, b),
      true,
      `Expected ${a}/${b} in src/config/spellCorrection.json`,
    );
    assert.ok(
      weightedEditDistance(a, b) < weightedEditDistance('P', 'B'),
      `Configured confusion pair ${a}/${b} should have lower substitution cost than unrelated pair`,
    );
  }

  const words = await loadWordList('en');

  // Misread P->G: "GLEASE" -> suggests "PLEASE"
  const pgSugg = getWordSuggestions('GLEASE', words, 5);
  assert.ok(
    pgSugg.some((s) => s.word === 'PLEASE' && s.kind === 'correction'),
    `Expected PLEASE correction for GLEASE, got ${pgSugg.map((s) => s.word).join(', ')}`,
  );

  // Misread T->A: "AIME" -> suggests "TIME"
  const taSugg = getWordSuggestions('AIME', words, 5);
  assert.ok(
    taSugg.some((s) => s.word === 'TIME' && s.kind === 'correction'),
    `Expected TIME correction for AIME, got ${taSugg.map((s) => s.word).join(', ')}`,
  );

  // Misread R->U: "UOOM" -> suggests "ROOM"
  const ruSugg = getWordSuggestions('UOOM', words, 5);
  assert.ok(
    ruSugg.some((s) => s.word === 'ROOM' && s.kind === 'correction'),
    `Expected ROOM correction for UOOM, got ${ruSugg.map((s) => s.word).join(', ')}`,
  );

  // Misread A->S (fist): "THSNK" -> suggests "THANK"
  const fistSugg = getWordSuggestions('THSNK', words, 5);
  assert.ok(
    fistSugg.some((s) => s.word === 'THANK' && s.kind === 'correction'),
    `Expected THANK correction for THSNK, got ${fistSugg.map((s) => s.word).join(', ')}`,
  );

  // Suggestions are NEVER silently applied to TranscriptBuilder until explicitly accepted
  const builder = new TranscriptBuilder();
  for (const ch of ['G', 'L', 'E', 'A', 'S', 'E']) {
    builder.addSign(ch, false);
  }
  assert.equal(builder.getCurrentWord(), 'GLEASE', 'Misread letters must not be silently auto-corrected');
  assert.equal(builder.getText(), 'GLEASE');
  builder.replaceCurrentWord('PLEASE');
  assert.equal(builder.getText(), 'PLEASE ');
});

test('Stage 3: ASL J and Z are labeled experimental, require confirmation tap by default, and NEVER auto-speak', () => {
  assert.equal(EXPERIMENTAL_DYNAMIC_TAG, 'experimental');
  assert.equal(DEFAULT_APP_SETTINGS.confirmExperimentalDynamicLetters, true);

  assert.equal(isExperimentalDynamicLetter('J', 'ASL'), true);
  assert.equal(isExperimentalDynamicLetter('Z', 'ASL'), true);
  assert.equal(isExperimentalDynamicLetter('A', 'ASL'), false);
  assert.equal(isExperimentalDynamicLetter('P', 'ASL'), false);
  assert.equal(isExperimentalDynamicLetter('Z', 'ISL'), false, 'ISL Z is static, not ASL motion heuristic');

  // Confirmation tap gating respects Settings toggle (default true)
  assert.equal(
    requiresConfirmationTapForSign({ label: 'J', language: 'ASL', confirmExperimentalDynamicLetters: true }),
    true,
  );
  assert.equal(
    requiresConfirmationTapForSign({ label: 'Z', language: 'ASL', confirmExperimentalDynamicLetters: true }),
    true,
  );
  assert.equal(
    requiresConfirmationTapForSign({ label: 'J', language: 'ASL', confirmExperimentalDynamicLetters: false }),
    false,
  );
  assert.equal(
    requiresConfirmationTapForSign({ label: 'Z', language: 'ASL', confirmExperimentalDynamicLetters: false }),
    false,
  );
  assert.equal(
    requiresConfirmationTapForSign({ label: 'A', language: 'ASL', confirmExperimentalDynamicLetters: true }),
    false,
  );

  // J and Z must NEVER auto-speak, even when explicitly confirmed and stability is met
  assert.equal(
    shouldAllowAutoSpeakForSign({
      label: 'J',
      language: 'ASL',
      stabilityMet: true,
      explicitlyConfirmed: true,
    }),
    false,
  );
  assert.equal(
    shouldAllowAutoSpeakForSign({
      label: 'Z',
      language: 'ASL',
      stabilityMet: true,
      explicitlyConfirmed: true,
    }),
    false,
  );
  assert.equal(
    shouldAllowAutoSpeakForSign({
      label: 'J',
      language: 'ASL',
      stabilityMet: false,
      explicitlyConfirmed: false,
    }),
    false,
  );
});

test('Hold-to-commit blocks moving hand transitions, commits still letter once, never duplicates on long hold, and requires pose exit to repeat', () => {
  const smoother = new TemporalSmoother({
    confidenceThreshold: 0.68,
    stabilityFrames: 10,
    holdDurationMs: 600,
    holdVelocityThreshold: 0.55,
    requirePoseExitForRepeat: true,
    repeatExitVelocityThreshold: 0.85,
    repeatExitHandLostMs: 350,
    cooldownFrames: 36,
  });

  const predB = {
    label: 'B',
    confidence: 0.92,
    source: 'bundled-static' as const,
    isWord: false,
    isDynamic: false,
  };
  const predL = {
    label: 'L',
    confidence: 0.92,
    source: 'bundled-static' as const,
    isWord: false,
    isDynamic: false,
  };

  // 1. Moving hand transitioning between B and L (velocity > 0.55 pw/s) commits NEITHER
  let t = 0;
  let sawVelocityBlocked = false;
  for (let i = 0; i < 30; i++) {
    t += 33;
    const out = smoother.push(i < 15 ? predB : predL, {
      timestampMs: t,
      handVelocity: 0.95,
      handsDetected: 1,
    });
    assert.equal(out.committed, null, 'Moving hand must not commit mid-transition');
    if (out.velocityBlocked) sawVelocityBlocked = true;
  }
  assert.equal(sawVelocityBlocked, true, 'Sustained moving hand transition must trigger velocityBlocked');

  // 2. Still hand holding B for 600ms commits ONCE, then holding continuously for 3+ more seconds NEVER commits twice
  let commits = 0;
  for (let i = 0; i < 120; i++) {
    t += 33;
    const out = smoother.push(predB, {
      timestampMs: t,
      handVelocity: 0.08,
      handsDetected: 1,
    });
    if (out.committed) {
      assert.equal(out.committed.label, 'B');
      commits += 1;
    }
  }
  assert.equal(commits, 1, 'Holding a letter continuously for 4 seconds must commit exactly once');

  // 3. Deliberate repeat via velocity spike (>= repeatExitVelocityThreshold 0.85 pw/s)
  t += 33;
  smoother.push(predB, { timestampMs: t, handVelocity: 1.2, handsDetected: 1 });
  let repeatCommits = 0;
  for (let i = 0; i < 25; i++) {
    t += 33;
    const out = smoother.push(predB, { timestampMs: t, handVelocity: 0.05, handsDetected: 1 });
    if (out.committed) repeatCommits += 1;
  }
  assert.equal(repeatCommits, 1, 'Deliberate repeat after velocity spike must commit once');

  // 4. Deliberate repeat via hand lost (>= 350ms)
  for (let i = 0; i < 14; i++) {
    t += 33;
    smoother.push(null, { timestampMs: t, handVelocity: 0, handsDetected: 0 });
  }
  let repeatAfterDrop = 0;
  for (let i = 0; i < 25; i++) {
    t += 33;
    const out = smoother.push(predB, { timestampMs: t, handVelocity: 0.05, handsDetected: 1 });
    if (out.committed) repeatAfterDrop += 1;
  }
  assert.equal(repeatAfterDrop, 1, 'Deliberate repeat after hand drop (>=350ms) must commit once');

  // 5. Deliberate repeat via intermediate different candidate (>= 3 frames)
  for (let i = 0; i < 4; i++) {
    t += 33;
    smoother.push(predL, { timestampMs: t, handVelocity: 0.1, handsDetected: 1 });
  }
  let repeatAfterOther = 0;
  for (let i = 0; i < 25; i++) {
    t += 33;
    const out = smoother.push(predB, { timestampMs: t, handVelocity: 0.05, handsDetected: 1 });
    if (out.committed) repeatAfterOther += 1;
  }
  assert.equal(repeatAfterOther, 1, 'Deliberate repeat after brief different pose must commit once');

  // 6. ISL word outputs share the exact same hold-duration and pose-exit gating
  smoother.reset();
  const islWordPred = {
    label: 'Good Morning',
    confidence: 0.91,
    source: 'bundled-dynamic' as const,
    isWord: true,
    isDynamic: true,
  };
  let islCommits = 0;
  for (let i = 0; i < 90; i++) {
    t += 33;
    const out = smoother.push(islWordPred, { timestampMs: t, handVelocity: 0.15, handsDetected: 2 });
    if (out.committed) islCommits += 1;
  }
  assert.equal(islCommits, 1, 'Continuous ISL word prediction must commit once and require pose exit');
});

test('Word heuristics are completely silent in Letters mode, suppressed during stable static letters, and require >=2 pinch reversals for No in Words mode', () => {
  assert.equal(DEFAULT_APP_SETTINGS.recognitionMode, 'letters');

  const buildDynamicWindow = (word: string) => {
    const buf = new SlidingWindowBuffer(30);
    let lastHands = generateSimulatedHandPose(word, 0, 'ASL');
    for (let f = 0; f < 30; f++) {
      lastHands = generateSimulatedHandPose(word, f, 'ASL');
      buf.push({
        features: normalizeTwoHandFrame(lastHands),
        wristPos: lastHands[0][0],
        handCount: lastHands.length,
        timestamp: f * 33,
      });
    }
    return { frames: buf.getFrames(), hands: lastHands };
  };

  for (const word of ['Hello', 'Thank you', 'Yes', 'No', 'Please', 'Help']) {
    const { frames, hands } = buildDynamicWindow(word);
    const lettersModeOut = classifyDynamicWindow(frames, hands, 'ASL', {
      recognitionMode: 'letters',
    });
    assert.equal(
      lettersModeOut,
      null,
      `Word heuristic "${word}" must be silent in Letters mode`,
    );

    const suppressedOut = classifyDynamicWindow(frames, hands, 'ASL', {
      recognitionMode: 'words',
      suppressWords: true,
    });
    assert.equal(
      suppressedOut,
      null,
      `Word heuristic "${word}" must be suppressed while holding a static letter`,
    );
  }

  // Two-hand static "Help" must also stay silent in Letters mode
  const helpHands = generateSimulatedHandPose('Help', 0, 'ASL');
  const helpInLetters = classifyStaticSign(helpHands, 'ASL', { recognitionMode: 'letters' });
  assert.notEqual(helpInLetters?.label, 'Help', 'Static Help must not fire in Letters mode');

  // Monotonic single transition from F (pinched) -> G (open) must NOT trigger "No" even in Words mode
  const fHand = generateSimulatedHandPose('F', 0, 'ASL')[0];
  const gHand = generateSimulatedHandPose('G', 0, 'ASL')[0];
  const monotonicBuf = new SlidingWindowBuffer(30);
  let lastTransHand = fHand;
  for (let i = 0; i < 24; i++) {
    const u = i / 23;
    lastTransHand = fHand.map((p, idx) => ({
      x: p.x * (1 - u) + gHand[idx].x * u,
      y: p.y * (1 - u) + gHand[idx].y * u,
      z: p.z * (1 - u) + gHand[idx].z * u,
    }));
    monotonicBuf.push({
      features: normalizeTwoHandFrame([lastTransHand]),
      wristPos: lastTransHand[0],
      handCount: 1,
      timestamp: i * 33,
    });
  }
  const monotonicOut = classifyDynamicWindow(monotonicBuf.getFrames(), [lastTransHand], 'ASL', {
    recognitionMode: 'words',
    suppressWords: false,
  });
  assert.notEqual(
    monotonicOut?.label,
    'No',
    'Single monotonic finger transition must NOT fire "No" in Words mode',
  );
});

test('Y-over-A margin rule, {A, Y} confusable group & spell correction, and A/Y calibration tip', () => {
  const cfg = getConfusableGroupsConfig('ASL');
  assert.equal(findSharedConfusableGroup('A', 'Y', cfg)?.id, 'thumb-pinky-ay');
  assert.equal(isConfiguredConfusionPair('A', 'Y'), true);

  // Close Y (0.74) over A (0.65) -> margin 0.09 < 0.15 -> Y does not win outright; A promoted while preserving A/Y topCandidates
  const closeYA = applyYOverAMarginRule(
    {
      label: 'Y',
      confidence: 0.74,
      source: 'bundled-static',
      isWord: false,
      isDynamic: false,
      topCandidates: [
        { label: 'Y', confidence: 0.74 },
        { label: 'A', confidence: 0.65 },
        { label: 'S', confidence: 0.04 },
      ],
    },
    0.15,
  );
  assert.equal(closeYA.applied, true);
  assert.equal(closeYA.prediction?.label, 'A');
  assert.equal(isAYCalibrationSuggested(closeYA.prediction?.topCandidates ?? []), true);

  // Confusable chips show for A/Y and auto-speak stays blocked until extended stability or tap
  const chips = evaluateCandidateChips({
    prediction: closeYA.prediction,
    handsDetected: 1,
    confidenceThreshold: 0.68,
    config: cfg,
  });
  assert.equal(chips.showChips, true);
  assert.equal(chips.reason, 'confusable-margin');
  assert.equal(
    shouldAllowAutoSpeakForSign({
      label: 'A',
      language: 'ASL',
      topCandidates: closeYA.prediction?.topCandidates,
      stabilityMet: false,
      explicitlyConfirmed: false,
      config: cfg,
    }),
    false,
  );

  // Clear Y (0.94) over A (0.03) -> margin 0.91 >= 0.15 -> untouched
  const clearY = applyYOverAMarginRule(
    {
      label: 'Y',
      confidence: 0.94,
      source: 'bundled-static',
      isWord: false,
      isDynamic: false,
      topCandidates: [
        { label: 'Y', confidence: 0.94 },
        { label: 'A', confidence: 0.03 },
      ],
    },
    0.15,
  );
  assert.equal(clearY.applied, false);
  assert.equal(clearY.prediction?.label, 'Y');
});

test('Stage 4.1: Reading speed presets load from config and default to Balanced (~0.7s hold, 75% agreement)', () => {
  assert.equal(DEFAULT_READING_SPEED_PRESET, 'balanced');
  assert.equal(DEFAULT_APP_SETTINGS.readingSpeedPreset, 'balanced');
  assert.equal(DEFAULT_APP_SETTINGS.liveAspectCorrection, true);

  const fast = getReadingSpeedPreset('fast');
  const balanced = getReadingSpeedPreset('balanced');
  const careful = getReadingSpeedPreset('careful');

  assert.equal(fast.holdDurationMs, 400);
  assert.equal(balanced.holdDurationMs, 700);
  assert.equal(balanced.topOneAgreementFraction, 0.75);
  assert.equal(careful.holdDurationMs, 1000);
  assert.equal(careful.topOneAgreementFraction, 0.8);

  assert.equal(DEFAULT_APP_SETTINGS.holdDurationMs, balanced.holdDurationMs);
  assert.equal(DEFAULT_APP_SETTINGS.stabilityFrames, balanced.stabilityFrames);
  assert.equal(DEFAULT_APP_SETTINGS.confidenceThreshold, balanced.averagedConfidenceThreshold);
  assert.equal(DEFAULT_APP_SETTINGS.topOneAgreementFraction, balanced.topOneAgreementFraction);
  assert.equal(DEFAULT_APP_SETTINGS.holdVelocityThreshold, balanced.holdVelocityThreshold);
  assert.equal(DEFAULT_APP_SETTINGS.confusableMarginThreshold, balanced.confusableMarginThreshold);
  assert.equal(detectReadingSpeedPreset(DEFAULT_APP_SETTINGS), 'balanced');

  const switchedCareful = applyReadingSpeedPreset(DEFAULT_APP_SETTINGS, 'careful');
  assert.equal(switchedCareful.readingSpeedPreset, 'careful');
  assert.equal(switchedCareful.holdDurationMs, 1000);
  assert.equal(detectReadingSpeedPreset(switchedCareful), 'careful');

  const switchedFast = applyReadingSpeedPreset(DEFAULT_APP_SETTINGS, 'fast');
  assert.equal(switchedFast.readingSpeedPreset, 'fast');
  assert.equal(switchedFast.holdDurationMs, 400);
  assert.equal(detectReadingSpeedPreset(switchedFast), 'fast');

  const customized = { ...switchedFast, holdDurationMs: 850 };
  assert.equal(detectReadingSpeedPreset(customized), 'custom');
  assert.ok(READING_SPEED_CONFIG.presets.careful.shortHint.toLowerCase().includes('slower, steadier'));
  assert.ok(
    READING_SPEED_CONFIG.presets.fast.shortHint.toLowerCase().includes('may misfire between letters'),
  );
});

test('Stage 4.2: Probability averaging commits the true letter even when 1-2 noisy frames predict the wrong letter', () => {
  const careful = getReadingSpeedPreset('careful');
  const smoother = new TemporalSmoother({
    confidenceThreshold: careful.averagedConfidenceThreshold,
    stabilityFrames: careful.stabilityFrames,
    holdDurationMs: careful.holdDurationMs,
    topOneAgreementFraction: careful.topOneAgreementFraction,
    holdVelocityThreshold: careful.holdVelocityThreshold,
    confusableHoldMultiplier: careful.confusableHoldMultiplier,
    confusableMarginThreshold: careful.confusableMarginThreshold,
    cooldownFrames: 36,
  });

  // 32 still frames (~1056ms at 33ms/frame): 30 frames predict B (0.88), 2 noisy frames glitch to D (0.65)
  let t = 0;
  let committedLabel: string | null = null;
  let committedAgreement = 0;
  for (let i = 0; i < 34; i++) {
    t += 33;
    const isNoisy = i === 10 || i === 21;
    const pred = isNoisy
      ? {
          label: 'D',
          confidence: 0.65,
          source: 'bundled-static' as const,
          isWord: false,
          isDynamic: false,
          topCandidates: [
            { label: 'D', confidence: 0.65 },
            { label: 'B', confidence: 0.28 },
            { label: 'L', confidence: 0.07 },
          ],
          classProbabilities: { D: 0.65, B: 0.28, L: 0.07 },
        }
      : {
          label: 'B',
          confidence: 0.88,
          source: 'bundled-static' as const,
          isWord: false,
          isDynamic: false,
          topCandidates: [
            { label: 'B', confidence: 0.88 },
            { label: 'D', confidence: 0.08 },
            { label: 'L', confidence: 0.04 },
          ],
          classProbabilities: { B: 0.88, D: 0.08, L: 0.04 },
        };

    const out = smoother.push(pred, { timestampMs: t, handVelocity: 0.08, handsDetected: 1 });
    if (out.committed) {
      committedLabel = out.committed.label;
      committedAgreement = out.top1Agreement;
    }
  }

  assert.equal(committedLabel, 'B', 'Averaged hold must commit B despite 2 noisy D frames');
  assert.ok(committedAgreement >= 0.8, `Expected agreement >= 0.80, got ${committedAgreement}`);
});

test('Stage 4.3: Low agreement across frames does NOT commit and exposes top-3 averaged chips', () => {
  const careful = getReadingSpeedPreset('careful');
  const smoother = new TemporalSmoother({
    confidenceThreshold: careful.averagedConfidenceThreshold,
    stabilityFrames: careful.stabilityFrames,
    holdDurationMs: careful.holdDurationMs,
    topOneAgreementFraction: careful.topOneAgreementFraction,
    holdVelocityThreshold: careful.holdVelocityThreshold,
    confusableHoldMultiplier: careful.confusableHoldMultiplier,
    confusableMarginThreshold: careful.confusableMarginThreshold,
    cooldownFrames: 36,
  });

  // Oscillate 60% B / 40% D (below 80% agreement threshold) across > 1.2s
  let t = 0;
  let lastOut = smoother.push(null, { timestampMs: 0, handVelocity: 0, handsDetected: 0 });
  for (let i = 0; i < 40; i++) {
    t += 33;
    const isB = i % 5 < 3; // 60% B, 40% D
    const pred = isB
      ? {
          label: 'B',
          confidence: 0.82,
          source: 'bundled-static' as const,
          isWord: false,
          isDynamic: false,
          classProbabilities: { B: 0.82, D: 0.14, L: 0.04 },
        }
      : {
          label: 'D',
          confidence: 0.78,
          source: 'bundled-static' as const,
          isWord: false,
          isDynamic: false,
          classProbabilities: { D: 0.78, B: 0.18, L: 0.04 },
        };
    lastOut = smoother.push(pred, { timestampMs: t, handVelocity: 0.05, handsDetected: 1 });
    assert.equal(lastOut.committed, null, 'Low-agreement oscillation must never auto-commit');
  }

  assert.equal(lastOut.showAveragedChips, true);
  assert.ok(
    lastOut.averagedChipReason === 'low-agreement' || lastOut.averagedChipReason === 'low-confidence',
  );
  assert.equal(lastOut.averagedTopCandidates.length, 3);
  assert.equal(lastOut.averagedTopCandidates[0].label, 'B');
  assert.equal(lastOut.averagedTopCandidates[1].label, 'D');
  assert.ok(lastOut.top1Agreement < 0.8);
});

test('Stage 4.4: Hold progress advances smoothly while still and resets with adjustingDuringHold when hand moves', () => {
  const smoother = new TemporalSmoother({
    confidenceThreshold: 0.72,
    stabilityFrames: 14,
    holdDurationMs: 1000,
    topOneAgreementFraction: 0.8,
    holdVelocityThreshold: 0.48,
    cooldownFrames: 36,
  });

  const predL = {
    label: 'L',
    confidence: 0.91,
    source: 'bundled-static' as const,
    isWord: false,
    isDynamic: false,
    classProbabilities: { L: 0.91, B: 0.05, D: 0.04 },
  };

  let t = 0;
  let prevProgress = -1;
  for (let i = 0; i < 15; i++) {
    t += 33;
    const out = smoother.push(predL, { timestampMs: t, handVelocity: 0.05, handsDetected: 1 });
    assert.equal(out.committed, null);
    assert.equal(out.adjustingDuringHold, false);
    assert.ok(out.stabilityProgress >= prevProgress, 'Hold progress should advance monotonically while still');
    prevProgress = out.stabilityProgress;
  }
  assert.ok(prevProgress > 0.4 && prevProgress < 0.6, `Expected ~46% progress after ~462ms, got ${prevProgress}`);

  // Sustained hand movement during hold -> resets progress and sets adjustingDuringHold = true
  let movedOut = smoother.push(predL, { timestampMs: (t += 33), handVelocity: 0.82, handsDetected: 1 });
  for (let i = 0; i < 7; i++) {
    t += 33;
    movedOut = smoother.push(predL, { timestampMs: t, handVelocity: 0.82, handsDetected: 1 });
  }
  assert.equal(movedOut.committed, null);
  assert.equal(movedOut.stabilityProgress, 0);
  assert.equal(movedOut.holdMs, 0);
  assert.equal(movedOut.velocityBlocked, true);
  assert.equal(movedOut.adjustingDuringHold, true);
});

test('Stage 4.5: Changing reading speed preset at runtime updates hold time and agreement thresholds dynamically', () => {
  const fast = getReadingSpeedPreset('fast');
  const careful = getReadingSpeedPreset('careful');

  const smoother = new TemporalSmoother({
    confidenceThreshold: fast.averagedConfidenceThreshold,
    stabilityFrames: fast.stabilityFrames,
    holdDurationMs: fast.holdDurationMs,
    topOneAgreementFraction: fast.topOneAgreementFraction,
    holdVelocityThreshold: fast.holdVelocityThreshold,
    confusableHoldMultiplier: fast.confusableHoldMultiplier,
    confusableMarginThreshold: fast.confusableMarginThreshold,
    cooldownFrames: 36,
  });

  const predB = {
    label: 'B',
    confidence: 0.89,
    source: 'bundled-static' as const,
    isWord: false,
    isDynamic: false,
    classProbabilities: { B: 0.89, D: 0.07, L: 0.04 },
  };

  // Under Fast (~400ms), B commits by ~460ms (15 frames)
  let t = 0;
  let fastCommitMs: number | null = null;
  for (let i = 0; i < 20; i++) {
    t += 33;
    const out = smoother.push(predB, { timestampMs: t, handVelocity: 0.05, handsDetected: 1 });
    if (out.committed && fastCommitMs === null) fastCommitMs = out.holdMs;
  }
  assert.ok(fastCommitMs !== null && fastCommitMs >= 400 && fastCommitMs < 600);

  // Switch dynamically to Careful (~1000ms) and reset
  smoother.updateConfig({
    confidenceThreshold: careful.averagedConfidenceThreshold,
    stabilityFrames: careful.stabilityFrames,
    holdDurationMs: careful.holdDurationMs,
    topOneAgreementFraction: careful.topOneAgreementFraction,
    holdVelocityThreshold: careful.holdVelocityThreshold,
    confusableHoldMultiplier: careful.confusableHoldMultiplier,
    confusableMarginThreshold: careful.confusableMarginThreshold,
  });
  smoother.reset();

  // At 20 frames (~660ms) under Careful, B must NOT have committed yet
  t = 0;
  for (let i = 0; i < 20; i++) {
    t += 33;
    const out = smoother.push(predB, { timestampMs: t, handVelocity: 0.05, handsDetected: 1 });
    assert.equal(out.committed, null, 'Careful mode must not commit at 660ms');
  }
  // Continuing to ~1050ms commits B
  let carefulCommitMs: number | null = null;
  for (let i = 0; i < 16; i++) {
    t += 33;
    const out = smoother.push(predB, { timestampMs: t, handVelocity: 0.05, handsDetected: 1 });
    if (out.committed && carefulCommitMs === null) carefulCommitMs = out.holdMs;
  }
  assert.ok(carefulCommitMs !== null && carefulCommitMs >= 1000);
});

test('Stage 4.6 & 4.7: Confusable stricter hold/margin, Y-over-A margin, J/Z confirmation tap, and ISL word preset parity all hold', () => {
  const careful = getReadingSpeedPreset('careful');
  const smoother = new TemporalSmoother({
    confidenceThreshold: careful.averagedConfidenceThreshold,
    stabilityFrames: careful.stabilityFrames,
    holdDurationMs: careful.holdDurationMs,
    topOneAgreementFraction: careful.topOneAgreementFraction,
    holdVelocityThreshold: careful.holdVelocityThreshold,
    confusableHoldMultiplier: careful.confusableHoldMultiplier,
    confusableMarginThreshold: careful.confusableMarginThreshold,
    cooldownFrames: 36,
  });

  // 1. Confusable group {P, G, K}: P at 0.78 vs G at 0.66? (margin 0.12 < 0.20) -> must NOT commit even after 1.6s, shows confusable-margin chips
  let t = 0;
  let lastConfusableOut = smoother.push(null, { timestampMs: 0, handVelocity: 0, handsDetected: 0 });
  for (let i = 0; i < 52; i++) {
    t += 33;
    lastConfusableOut = smoother.push(
      {
        label: 'P',
        confidence: 0.76,
        source: 'bundled-static',
        isWord: false,
        isDynamic: false,
        classProbabilities: { P: 0.76, G: 0.62, K: 0.08 },
      },
      { timestampMs: t, handVelocity: 0.04, handsDetected: 1 },
    );
    assert.equal(lastConfusableOut.committed, null, 'Close P/G confusable margin must not auto-commit');
    assert.equal(lastConfusableOut.requiredHoldMs, 1500);
  }
  assert.equal(lastConfusableOut.showAveragedChips, true);
  assert.equal(lastConfusableOut.averagedChipReason, 'confusable-margin');

  // 2. Y-over-A margin preserves A ahead of Y even with full classProbabilities
  const margY = applyYOverAMarginRule(
    {
      label: 'Y',
      confidence: 0.56,
      source: 'bundled-static',
      isWord: false,
      isDynamic: false,
      topCandidates: [
        { label: 'Y', confidence: 0.56 },
        { label: 'A', confidence: 0.45 },
      ],
      classProbabilities: { Y: 0.56, A: 0.45, S: 0.05 },
    },
    0.15,
  );
  assert.equal(margY.applied, true);
  assert.equal(margY.prediction?.label, 'A');
  assert.ok(
    (margY.prediction?.classProbabilities?.A ?? 0) > (margY.prediction?.classProbabilities?.Y ?? 1),
  );

  // 3. J/Z confirmation tap & auto-speak suppression remain active
  assert.equal(
    requiresConfirmationTapForSign({
      label: 'J',
      language: 'ASL',
      confirmExperimentalDynamicLetters: DEFAULT_APP_SETTINGS.confirmExperimentalDynamicLetters,
    }),
    true,
  );
  assert.equal(
    shouldAllowAutoSpeakForSign({
      label: 'Z',
      language: 'ASL',
      stabilityMet: true,
      explicitlyConfirmed: true,
    }),
    false,
  );

  // 4. ISL word outputs obey the exact same Careful preset hold time (~1000ms) & agreement (80%)
  smoother.reset();
  t = 0;
  let islCommittedAt: number | null = null;
  for (let i = 0; i < 40; i++) {
    t += 33;
    const isGlitch = i === 12; // 1 noisy frame out of 32 still passes >= 80% agreement
    const islPred = isGlitch
      ? {
          label: 'Hello',
          confidence: 0.65,
          source: 'bundled-dynamic' as const,
          isWord: true,
          isDynamic: true,
          classProbabilities: { Hello: 0.65, 'Good Morning': 0.25, Thank: 0.1 },
        }
      : {
          label: 'Good Morning',
          confidence: 0.88,
          source: 'bundled-dynamic' as const,
          isWord: true,
          isDynamic: true,
          classProbabilities: { 'Good Morning': 0.88, Hello: 0.08, Thank: 0.04 },
        };
    const out = smoother.push(islPred, { timestampMs: t, handVelocity: 0.2, handsDetected: 2 });
    if (i < 28) {
      assert.equal(out.committed, null, 'ISL word must obey Careful 1000ms hold time');
    }
    if (out.committed && islCommittedAt === null) {
      assert.equal(out.committed.label, 'Good Morning');
      islCommittedAt = out.holdMs;
    }
  }
  assert.ok(islCommittedAt !== null && islCommittedAt >= 1000);
});

test('Stage 3: TemporalSmoother emits adaptive tentative chips on moderate confidence without premature auto-commit, and describeGatedPipelineStatus explains blocks', () => {
  const balanced = getReadingSpeedPreset('balanced');
  const smoother = new TemporalSmoother({
    confidenceThreshold: balanced.averagedConfidenceThreshold,
    stabilityFrames: balanced.stabilityFrames,
    holdDurationMs: balanced.holdDurationMs,
    topOneAgreementFraction: balanced.topOneAgreementFraction,
    holdVelocityThreshold: balanced.holdVelocityThreshold,
    confusableHoldMultiplier: balanced.confusableHoldMultiplier,
    confusableMarginThreshold: balanced.confusableMarginThreshold,
  });

  const moderatePred = {
    label: 'A',
    confidence: 0.54,
    source: 'bundled-static' as const,
    isWord: false,
    isDynamic: false,
    classProbabilities: { A: 0.54, S: 0.28, E: 0.18 },
  };

  // Push 8 steady frames with moderate confidence 0.54 (above 0.45 tentative floor, below 0.68 commit floor)
  let lastOut = smoother.push(null, { timestampMs: 0, handVelocity: 0, handsDetected: 0 });
  for (let i = 1; i <= 8; i++) {
    lastOut = smoother.push(moderatePred, {
      timestampMs: i * 40,
      handVelocity: 0.15,
      handsDetected: 1,
    });
    assert.equal(lastOut.committed, null, 'Moderate 0.54 confidence must not auto-commit');
  }

  assert.equal(lastOut.showTentativeChips, true, 'Expected tentative tap chips after >= 5 steady frames');
  const tentativeChips = lastOut.tentativeTopCandidates ?? [];
  assert.ok(tentativeChips.length >= 2);
  assert.equal(tentativeChips[0].label, 'A');

  const statusText = describeGatedPipelineStatus({
    handsDetected: 1,
    rawPrediction: moderatePred,
    smootherOut: lastOut,
  });
  assert.ok(statusText.length > 0);

  // Sustained fast movement triggers explicit velocity-blocked status explanation
  const highPred = {
    label: 'A',
    confidence: 0.9,
    source: 'bundled-static' as const,
    isWord: false,
    isDynamic: false,
  };
  let movingOut = smoother.push(highPred, {
    timestampMs: 400,
    handVelocity: 2.5,
    handsDetected: 1,
  });
  for (let step = 1; step <= 5; step++) {
    movingOut = smoother.push(highPred, {
      timestampMs: 400 + step * 60,
      handVelocity: 2.5,
      handsDetected: 1,
    });
  }
  const movingStatus = describeGatedPipelineStatus({
    handsDetected: 1,
    rawPrediction: highPred,
    smootherOut: movingOut,
  });
  assert.equal(movingStatus, 'velocity-blocked');
});

test('Part 2: Velocity gate ignores 1-2 frame jitter spikes without resetting hold timer or flashing Adjusting', () => {
  const smoother = new TemporalSmoother({
    confidenceThreshold: 0.6,
    stabilityFrames: 8,
    cooldownFrames: 10,
    holdDurationMs: 700,
    topOneAgreementFraction: 0.75,
    holdVelocityThreshold: 0.9,
    velocitySpikeToleranceMs: 200,
    velocitySpikeMinFrames: 3,
    velocityMedianWindowSize: 5,
  });

  const predB = {
    label: 'B',
    confidence: 0.92,
    source: 'bundled-static' as const,
    isWord: false,
    isDynamic: false,
    topCandidates: [
      { label: 'B', confidence: 0.92 },
      { label: 'F', confidence: 0.04 },
    ],
  };

  // Build hold cleanly for 300ms (7 frames @ 50ms)
  let t = 1000;
  let last = smoother.push(predB, { timestampMs: t, handVelocity: 0.1, handsDetected: 1 });
  for (let i = 1; i <= 6; i++) {
    t += 50;
    last = smoother.push(predB, { timestampMs: t, handVelocity: 0.1, handsDetected: 1 });
  }
  assert.equal(last.holdMs, 300);
  assert.equal(last.adjustingDuringHold, false);

  // Inject a 1-frame spike well above threshold (2.4 pw/s)
  t += 50;
  const spike1 = smoother.push(predB, { timestampMs: t, handVelocity: 2.4, handsDetected: 1 });
  assert.equal(spike1.adjustingDuringHold, false, '1-frame spike must NOT flash Adjusting, hold steady');
  assert.equal(spike1.velocityBlocked, false, '1-frame spike must NOT mark velocityBlocked');
  assert.equal(spike1.holdMs, 300, '1-frame spike must NOT reset hold timer');

  // Inject a 2nd consecutive spike (still below 3 frames & 200ms tolerance)
  t += 50;
  const spike2 = smoother.push(predB, { timestampMs: t, handVelocity: 2.2, handsDetected: 1 });
  assert.equal(spike2.adjustingDuringHold, false, '2-frame brief spike must NOT flash Adjusting');
  assert.equal(spike2.holdMs, 300, '2-frame brief spike must NOT reset hold timer');

  // Resume steady holding -> completes hold and commits B cleanly
  let committed: string | null = null;
  for (let i = 0; i < 12; i++) {
    t += 50;
    const out = smoother.push(predB, { timestampMs: t, handVelocity: 0.1, handsDetected: 1 });
    if (out.committed) {
      committed = out.committed.label;
      break;
    }
  }
  assert.equal(committed, 'B', 'Hold should recover and commit B after brief 1-2 frame jitter spikes');
});

test('Part 2: Velocity gate resets hold on sustained movement and commits neither letter during transitions', () => {
  const smoother = new TemporalSmoother({
    confidenceThreshold: 0.6,
    stabilityFrames: 8,
    cooldownFrames: 10,
    holdDurationMs: 700,
    topOneAgreementFraction: 0.75,
    holdVelocityThreshold: 0.9,
    velocitySpikeToleranceMs: 200,
    velocitySpikeMinFrames: 3,
    velocityMedianWindowSize: 5,
  });

  const predB = {
    label: 'B',
    confidence: 0.9,
    source: 'bundled-static' as const,
    isWord: false,
    isDynamic: false,
    topCandidates: [{ label: 'B', confidence: 0.9 }],
  };
  const predL = {
    label: 'L',
    confidence: 0.9,
    source: 'bundled-static' as const,
    isWord: false,
    isDynamic: false,
    topCandidates: [{ label: 'L', confidence: 0.9 }],
  };

  // Start holding B for 350ms
  let t = 2000;
  for (let i = 0; i < 8; i++) {
    smoother.push(predB, { timestampMs: t, handVelocity: 0.1, handsDetected: 1 });
    t += 50;
  }

  // Sustained movement transition from B -> L over 400ms (8 frames @ 50ms at velocity 1.8 pw/s)
  let sawAdjusting = false;
  const committedDuringTransition: string[] = [];
  for (let i = 0; i < 8; i++) {
    const p = i < 4 ? predB : predL;
    const out = smoother.push(p, { timestampMs: t, handVelocity: 1.8, handsDetected: 1 });
    if (out.adjustingDuringHold) sawAdjusting = true;
    if (out.committed) committedDuringTransition.push(out.committed.label);
    t += 50;
  }
  assert.equal(sawAdjusting, true, 'Sustained movement must trigger adjustingDuringHold and reset hold');
  assert.deepEqual(
    committedDuringTransition,
    [],
    'Transitions between two letters must commit neither letter',
  );
});
