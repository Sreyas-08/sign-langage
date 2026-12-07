import { distance3D, extractFingerGeometry, computeHandScale } from './normalization';
import {
  Landmark3D,
  RecognitionPrediction,
} from './types';

/**
 * Standard Indian Sign Language (ISL / ISLRTC) hand-count classification across A–Z + basic words.
 * Most ISL fingerspelling letters are two-handed; C is universally single-handed.
 * Basic words Thank you, Yes, and No are single-handed; Hello (Namaste), Please, and Help use two hands.
 */
export const ISL_SINGLE_HAND_LABELS: ReadonlySet<string> = new Set([
  'C',
  'Thank you',
  'Yes',
  'No',
]);

/** Dynamic motion-based ISL letters (J traces down the supporting palm; Z is static two-hand in ISL). */
export const ISL_DYNAMIC_LETTERS = ['J'] as const;

/** Static ISL alphabet labels (25 letters; J is dynamic). */
export const ISL_STATIC_LETTERS = [
  'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'K', 'L', 'M',
  'N', 'O', 'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X', 'Y', 'Z',
] as const;

/**
 * Subset of authentic ISL signs supported by the built-in geometric heuristic preview
 * when no trained/imported ISL TF.js model is loaded.
 */
export const ISL_HEURISTIC_PREVIEW_LABELS = [
  'Hello',
  'Help',
  'A',
  'B',
  'C',
  'E',
  'I',
  'O',
  'U',
  'X',
] as const;

export function getIslHandsRequired(label: string): 1 | 2 {
  return ISL_SINGLE_HAND_LABELS.has(label) ? 1 : 2;
}

/**
 * Checks whether a single hand has an extended index finger with middle/ring/pinky curled
 * (the pointing handshape used on the dominant hand for ISL vowels A, E, I, O, U and X).
 */
function isPointingIndexHand(g: ReturnType<typeof extractFingerGeometry>): boolean {
  return (
    g.indexExtended &&
    !g.middleExtended &&
    !g.ringExtended &&
    !g.pinkyExtended
  );
}

/**
 * Checks whether a hand is held open with fingers extended (the supporting palm for ISL vowels & Namaste).
 */
function isOpenPalmHand(g: ReturnType<typeof extractFingerGeometry>): boolean {
  return (
    g.indexExtended &&
    g.middleExtended &&
    g.ringExtended &&
    g.pinkyExtended
  );
}

/**
 * Checks whether a hand forms a closed thumb-index pinch ring (used on both hands in ISL B).
 */
function isThumbIndexRing(g: ReturnType<typeof extractFingerGeometry>): boolean {
  return g.thumbToIndex < 0.56;
}

/**
 * Built-in geometric heuristic preview for authentic Indian Sign Language (ISL) signs.
 *
 * Intentionally limited to high-separation ISL handshapes so we never misclassify ASL 1-hand
 * rules as ISL:
 * - Two-hand ISL Namaste ('Hello'): both open flat palms brought closely together upright
 * - Two-hand ISL 'Help': thumbs-up fist resting above open supporting palm
 * - Two-hand ISL vowels ('A', 'E', 'I', 'O', 'U'): pointing dominant index tip (#8) touching
 *   supporting open palm's thumb (#4), index (#8), middle (#12), ring (#16), or pinky (#20) tip
 * - Two-hand ISL 'B': both hands forming thumb-index rings held closely side-by-side
 * - Two-hand ISL 'X': both hands pointing single index fingers crossing closely near tips/joints
 * - Single-hand ISL 'C': curved crescent C handshape
 *
 * For full 26-letter ISL A–Z + custom vocabulary, users should train/import a real ISL TF.js model.
 */
export function classifyIslStaticSign(hands: Landmark3D[][]): RecognitionPrediction | null {
  const validHands = hands.filter((h) => h.length === 21);
  if (validHands.length === 0) return null;

  // --- Two-handed authentic ISL signs ---
  if (validHands.length >= 2) {
    const h0 = validHands[0];
    const h1 = validHands[1];
    const g0 = extractFingerGeometry(h0);
    const g1 = extractFingerGeometry(h1);
    const scale = Math.max(0.06, (computeHandScale(h0) + computeHandScale(h1)) / 2);

    const wristDistNorm = distance3D(h0[0], h1[0]) / scale;
    const palmCenterDistNorm = distance3D(h0[9], h1[9]) / scale;

    // 1. ISL Hello (Namaste): both open palms upright close together
    if (
      isOpenPalmHand(g0) &&
      isOpenPalmHand(g1) &&
      g0.handOrientation === 'up' &&
      g1.handOrientation === 'up' &&
      palmCenterDistNorm < 1.35 &&
      wristDistNorm < 1.55
    ) {
      return {
        label: 'Hello',
        confidence: 0.9,
        source: 'builtin-static',
        isWord: true,
        isDynamic: false,
        topCandidates: [{ label: 'Hello', confidence: 0.9 }],
      };
    }

    // 2. ISL Help: one open supporting palm + one thumbs-up fist close together
    const h0Open = isOpenPalmHand(g0);
    const h1Open = isOpenPalmHand(g1);
    const h0ThumbFist = g0.thumbExtended && !g0.indexExtended && !g0.middleExtended && !g0.ringExtended;
    const h1ThumbFist = g1.thumbExtended && !g1.indexExtended && !g1.middleExtended && !g1.ringExtended;
    if (((h0Open && h1ThumbFist) || (h1Open && h0ThumbFist)) && wristDistNorm < 2.2) {
      return {
        label: 'Help',
        confidence: 0.88,
        source: 'builtin-static',
        isWord: true,
        isDynamic: false,
        topCandidates: [{ label: 'Help', confidence: 0.88 }],
      };
    }

    // 3. ISL X: both hands pointing index finger only, crossing near PIP/DIP/tip (#6..#8)
    if (isPointingIndexHand(g0) && isPointingIndexHand(g1)) {
      const idxMidDist = distance3D(h0[7], h1[7]) / scale;
      const idxPipDist = distance3D(h0[6], h1[6]) / scale;
      const idxTipDist = distance3D(h0[8], h1[8]) / scale;
      if (Math.min(idxMidDist, idxPipDist, idxTipDist) < 0.72) {
        return {
          label: 'X',
          confidence: 0.86,
          source: 'builtin-static',
          isWord: false,
          isDynamic: false,
          topCandidates: [{ label: 'X', confidence: 0.86 }],
        };
      }
    }

    // 4. ISL B: both hands forming thumb-index rings held closely side-by-side
    if (
      isThumbIndexRing(g0) &&
      isThumbIndexRing(g1) &&
      !isOpenPalmHand(g0) &&
      !isOpenPalmHand(g1)
    ) {
      const ringTouchDist = Math.min(
        distance3D(h0[6], h1[6]),
        distance3D(h0[8], h1[8]),
        distance3D(h0[4], h1[4]),
      ) / scale;
      if (ringTouchDist < 0.95) {
        return {
          label: 'B',
          confidence: 0.86,
          source: 'builtin-static',
          isWord: false,
          isDynamic: false,
          topCandidates: [{ label: 'B', confidence: 0.86 }],
        };
      }
    }

    // 5. ISL Vowels (A, E, I, O, U): dominant pointing index tip (#8) touching supporting open hand's
    //    thumb (#4 -> A), index (#8 -> E), middle (#12 -> I), ring (#16 -> O), or pinky (#20 -> U)
    const pairs: Array<{ pointer: Landmark3D[]; support: Landmark3D[] }> = [];
    if (isPointingIndexHand(g0) && isOpenPalmHand(g1)) {
      pairs.push({ pointer: h0, support: h1 });
    }
    if (isPointingIndexHand(g1) && isOpenPalmHand(g0)) {
      pairs.push({ pointer: h1, support: h0 });
    }

    if (pairs.length > 0) {
      const { pointer, support } = pairs[0];
      const pointerTip = pointer[8];
      const vowelTargets: Array<{ label: 'A' | 'E' | 'I' | 'O' | 'U'; tipIdx: number }> = [
        { label: 'A', tipIdx: 4 },
        { label: 'E', tipIdx: 8 },
        { label: 'I', tipIdx: 12 },
        { label: 'O', tipIdx: 16 },
        { label: 'U', tipIdx: 20 },
      ];
      const scored = vowelTargets
        .map((t) => {
          const distNorm = distance3D(pointerTip, support[t.tipIdx]) / scale;
          const confidence = Math.max(0, Math.min(0.94, 1 - distNorm * 0.55));
          return { label: t.label, distNorm, confidence };
        })
        .sort((a, b) => a.distNorm - b.distNorm);

      const best = scored[0];
      if (best && best.distNorm < 0.62) {
        return {
          label: best.label,
          confidence: Math.max(0.76, best.confidence),
          source: 'builtin-static',
          isWord: false,
          isDynamic: false,
          topCandidates: scored.slice(0, 3).map((c) => ({
            label: c.label,
            confidence: Number(c.confidence.toFixed(3)),
          })),
        };
      }
    }

    return null;
  }

  // --- Single-handed authentic ISL letter 'C' ---
  const primary = validHands[0];
  const g = extractFingerGeometry(primary);
  const avgCurl = (g.ext.index + g.ext.middle + g.ext.ring + g.ext.pinky) / 4;
  const openCount =
    (g.indexExtended ? 1 : 0) +
    (g.middleExtended ? 1 : 0) +
    (g.ringExtended ? 1 : 0) +
    (g.pinkyExtended ? 1 : 0);
  if (
    openCount === 0 &&
    avgCurl >= 0.24 &&
    avgCurl < 0.74 &&
    g.thumbToIndex >= 0.42 &&
    g.thumbToIndex <= 1.28
  ) {
    return {
      label: 'C',
      confidence: 0.85,
      source: 'builtin-static',
      isWord: false,
      isDynamic: false,
      topCandidates: [{ label: 'C', confidence: 0.85 }],
    };
  }

  return null;
}

/**
 * Helper to construct a clean 21-point hand skeleton positioned at (originX, originY)
 * with configurable finger extensions, orientation, spread, pinch, and handedness flip.
 */
function buildIslHand(opts: {
  originX: number;
  originY: number;
  curl: { thumb: number; index: number; middle: number; ring: number; pinky: number };
  orient?: 'up' | 'down' | 'side';
  spread?: number;
  pinchIndex?: boolean;
  mirrorX?: boolean;
  tiltRad?: number;
}): Landmark3D[] {
  const {
    originX,
    originY,
    curl,
    orient = 'up',
    spread = 0.032,
    pinchIndex = false,
    mirrorX = false,
    tiltRad = 0,
  } = opts;
  const pts: Landmark3D[] = new Array(21);
  const palmLen = 0.135;
  const cosT = Math.cos(tiltRad);
  const sinT = Math.sin(tiltRad);

  const toWorld = (lx: number, ly: number, lz: number): Landmark3D => {
    const mx = mirrorX ? -lx : lx;
    let rx = mx;
    let ry = ly;
    if (orient === 'side') {
      rx = -ly * (mirrorX ? -1 : 1);
      ry = mx;
    } else if (orient === 'down') {
      rx = -mx;
      ry = -ly;
    }
    if (tiltRad !== 0) {
      const tx = rx * cosT - ry * sinT;
      const ty = rx * sinT + ry * cosT;
      rx = tx;
      ry = ty;
    }
    return { x: originX + rx, y: originY + ry, z: lz };
  };

  // Wrist #0
  pts[0] = toWorld(0, 0, 0);

  // Thumb #1..4
  pts[1] = toWorld(-0.044, -0.028, -0.004);
  pts[2] = toWorld(-0.072, -0.072, -0.008);
  if (pinchIndex) {
    pts[3] = toWorld(-0.052, -0.12, -0.018);
    pts[4] = toWorld(-0.03, -0.165, -0.02);
  } else if (curl.thumb >= 0.7) {
    pts[3] = toWorld(-0.11, -0.11, -0.008);
    pts[4] = toWorld(-0.148, -0.148, -0.01);
  } else {
    pts[3] = toWorld(-0.038, -0.09, -0.016);
    pts[4] = toWorld(0.004, -0.105, -0.02);
  }

  const fingerSpecs = [
    { baseIdx: 5, mcpX: -0.05, mcpY: -palmLen * 0.92, len: 0.13, ext: curl.index, spreadDir: -1.3 },
    { baseIdx: 9, mcpX: -0.012, mcpY: -palmLen, len: 0.145, ext: curl.middle, spreadDir: -0.25 },
    { baseIdx: 13, mcpX: 0.024, mcpY: -palmLen * 0.94, len: 0.135, ext: curl.ring, spreadDir: 0.5 },
    { baseIdx: 17, mcpX: 0.058, mcpY: -palmLen * 0.82, len: 0.11, ext: curl.pinky, spreadDir: 1.3 },
  ];

  for (const f of fingerSpecs) {
    pts[f.baseIdx] = toWorld(f.mcpX, f.mcpY, 0);
    const splay = f.spreadDir * spread * f.ext;
    if (f.ext >= 0.7) {
      pts[f.baseIdx + 1] = toWorld(f.mcpX + splay * 0.4, f.mcpY - f.len * 0.42, 0);
      pts[f.baseIdx + 2] = toWorld(f.mcpX + splay * 0.75, f.mcpY - f.len * 0.72, 0);
      pts[f.baseIdx + 3] = toWorld(f.mcpX + splay, f.mcpY - f.len, 0);
    } else if (f.ext >= 0.32) {
      const tipX = pinchIndex && f.baseIdx === 5 ? -0.03 : f.mcpX + splay * 0.25;
      const tipY = pinchIndex && f.baseIdx === 5 ? -0.168 : f.mcpY - f.len * 0.4;
      pts[f.baseIdx + 1] = toWorld(f.mcpX, f.mcpY - f.len * 0.4, -0.018);
      pts[f.baseIdx + 2] = toWorld((f.mcpX + tipX) * 0.5, f.mcpY - f.len * 0.48, -0.04);
      pts[f.baseIdx + 3] = toWorld(tipX, tipY, -0.04);
    } else {
      pts[f.baseIdx + 1] = toWorld(f.mcpX, f.mcpY - f.len * 0.25, -0.018);
      pts[f.baseIdx + 2] = toWorld(f.mcpX, f.mcpY + f.len * 0.05, -0.03);
      pts[f.baseIdx + 3] = toWorld(f.mcpX, f.mcpY + f.len * 0.2, -0.02);
    }
  }

  return pts;
}

/**
 * Translates a 21-point hand so landmark `anchorIdx` lands directly at `target`.
 */
function alignHandLandmarkTo(hand: Landmark3D[], anchorIdx: number, target: Landmark3D): Landmark3D[] {
  const src = hand[anchorIdx];
  const dx = target.x - src.x;
  const dy = target.y - src.y;
  const dz = target.z - src.z;
  return hand.map((p) => ({
    x: Math.max(0.05, Math.min(0.95, p.x + dx)),
    y: Math.max(0.05, Math.min(0.95, p.y + dy)),
    z: p.z + dz,
  }));
}

/**
 * Generates authentic Indian Sign Language (ISL) simulated 21-point hand poses (1 or 2 hands)
 * for all 26 letters A–Z and 6 basic words.
 * Used for ISL Demo Mode, ISL Guide Target Ghosts, and deterministic unit tests.
 */
export function generateSimulatedIslHandPose(label: string, frameIndex = 0): Landmark3D[][] {
  const phase = (frameIndex % 30) / 30;
  const tau = phase * Math.PI * 2;

  const openCurl = { thumb: 0.95, index: 1, middle: 1, ring: 1, pinky: 1 };
  const fistCurl = { thumb: 0.15, index: 0.08, middle: 0.08, ring: 0.08, pinky: 0.08 };
  const pointCurl = { thumb: 0.15, index: 1, middle: 0.08, ring: 0.08, pinky: 0.08 };

  // Helper for ISL vowels (A, E, I, O, U): dominant pointing index touches supporting open hand's fingertip
  const makeVowelPose = (supportTipIdx: number): Landmark3D[][] => {
    const support = buildIslHand({
      originX: 0.62,
      originY: 0.72,
      curl: openCurl,
      spread: 0.044,
      mirrorX: true,
    });
    const rawPointer = buildIslHand({
      originX: 0.36,
      originY: 0.68,
      curl: pointCurl,
      orient: 'side',
      tiltRad: -0.15,
    });
    const pointer = alignHandLandmarkTo(rawPointer, 8, {
      x: support[supportTipIdx].x - 0.008,
      y: support[supportTipIdx].y,
      z: support[supportTipIdx].z - 0.01,
    });
    return [pointer, support];
  };

  switch (label) {
    // --- Authentic ISL Vowels (dominant index -> supporting fingertip) ---
    case 'A':
      return makeVowelPose(4);
    case 'E':
      return makeVowelPose(8);
    case 'I':
      return makeVowelPose(12);
    case 'O':
      return makeVowelPose(16);
    case 'U':
      return makeVowelPose(20);

    // --- Single-hand ISL C ---
    case 'C':
      return [
        buildIslHand({
          originX: 0.5,
          originY: 0.68,
          curl: { thumb: 0.65, index: 0.45, middle: 0.45, ring: 0.45, pinky: 0.45 },
        }),
      ];

    // --- Two-hand ISL B (twin thumb-index rings touching side-by-side) ---
    case 'B': {
      const ringCurl = { thumb: 0.45, index: 0.42, middle: 0.12, ring: 0.12, pinky: 0.12 };
      const left = buildIslHand({
        originX: 0.43,
        originY: 0.68,
        curl: ringCurl,
        pinchIndex: true,
        mirrorX: true,
      });
      const rawRight = buildIslHand({
        originX: 0.57,
        originY: 0.68,
        curl: ringCurl,
        pinchIndex: true,
      });
      const right = alignHandLandmarkTo(rawRight, 8, {
        x: left[8].x + 0.016,
        y: left[8].y,
        z: left[8].z,
      });
      return [left, right];
    }

    // --- Two-hand ISL D (dominant thumb+index loop against upright supporting index) ---
    case 'D': {
      const support = buildIslHand({ originX: 0.58, originY: 0.7, curl: pointCurl, mirrorX: true });
      const dom = buildIslHand({
        originX: 0.43,
        originY: 0.68,
        curl: { thumb: 0.72, index: 0.46, middle: 0.1, ring: 0.1, pinky: 0.1 },
      });
      return [dom, support];
    }

    // --- Two-hand ISL F (index + middle crossing over supporting index + middle) ---
    case 'F': {
      const twoUp = { thumb: 0.15, index: 1, middle: 1, ring: 0.08, pinky: 0.08 };
      const support = buildIslHand({ originX: 0.57, originY: 0.7, curl: twoUp, orient: 'side', mirrorX: true });
      const dom = buildIslHand({ originX: 0.44, originY: 0.68, curl: twoUp, spread: 0.02 });
      return [dom, support];
    }

    // --- Two-hand ISL G (two closed fists stacked vertically) ---
    case 'G': {
      const top = buildIslHand({ originX: 0.5, originY: 0.54, curl: fistCurl });
      const bottom = buildIslHand({ originX: 0.5, originY: 0.76, curl: fistCurl, mirrorX: true });
      return [top, bottom];
    }

    // --- Two-hand ISL H (open dominant palm sweeping across open supporting palm) ---
    case 'H': {
      const sweep = Math.sin(tau) * 0.05;
      const dom = buildIslHand({ originX: 0.45 + sweep, originY: 0.62, curl: openCurl, orient: 'side' });
      const support = buildIslHand({ originX: 0.56, originY: 0.72, curl: openCurl, mirrorX: true });
      return [dom, support];
    }

    // --- Two-hand dynamic ISL J (dominant index traces down supporting palm to thumb) ---
    case 'J': {
      const support = buildIslHand({ originX: 0.6, originY: 0.72, curl: openCurl, mirrorX: true });
      const targetX = support[12].x + (support[4].x - support[12].x) * phase;
      const targetY = support[12].y + (support[0].y - support[12].y) * phase;
      const rawDom = buildIslHand({ originX: 0.38, originY: 0.66, curl: pointCurl, orient: 'side' });
      const dom = alignHandLandmarkTo(rawDom, 8, { x: targetX, y: targetY, z: -0.01 });
      return [dom, support];
    }

    // --- Two-hand ISL K (dominant hooked index touches upright supporting index) ---
    case 'K': {
      const support = buildIslHand({ originX: 0.58, originY: 0.7, curl: pointCurl, mirrorX: true });
      const dom = buildIslHand({
        originX: 0.43,
        originY: 0.66,
        curl: { thumb: 0.15, index: 0.48, middle: 0.08, ring: 0.08, pinky: 0.08 },
      });
      return [dom, support];
    }

    // --- Two-hand ISL L (dominant index finger resting upright/diagonal on supporting open palm) ---
    case 'L': {
      const support = buildIslHand({ originX: 0.58, originY: 0.72, curl: openCurl, mirrorX: true });
      const rawDom = buildIslHand({ originX: 0.42, originY: 0.68, curl: pointCurl });
      const dom = alignHandLandmarkTo(rawDom, 8, { x: support[9].x - 0.01, y: support[9].y, z: -0.01 });
      return [dom, support];
    }

    // --- Two-hand ISL M (three fingers — index, middle, ring — resting on open supporting palm) ---
    case 'M': {
      const threeCurl = { thumb: 0.15, index: 1, middle: 1, ring: 1, pinky: 0.08 };
      const support = buildIslHand({ originX: 0.58, originY: 0.72, curl: openCurl, mirrorX: true });
      const dom = buildIslHand({ originX: 0.44, originY: 0.66, curl: threeCurl, spread: 0.025 });
      return [dom, support];
    }

    // --- Two-hand ISL N (two fingers — index, middle — resting on open supporting palm) ---
    case 'N': {
      const twoCurl = { thumb: 0.15, index: 1, middle: 1, ring: 0.08, pinky: 0.08 };
      const support = buildIslHand({ originX: 0.58, originY: 0.72, curl: openCurl, mirrorX: true });
      const dom = buildIslHand({ originX: 0.44, originY: 0.66, curl: twoCurl, spread: 0.022 });
      return [dom, support];
    }

    // --- Two-hand ISL P (dominant thumb+index ring touching upright supporting index tip) ---
    case 'P': {
      const support = buildIslHand({ originX: 0.58, originY: 0.72, curl: pointCurl, mirrorX: true });
      const rawDom = buildIslHand({
        originX: 0.42,
        originY: 0.64,
        curl: { thumb: 0.45, index: 0.42, middle: 0.1, ring: 0.1, pinky: 0.1 },
        pinchIndex: true,
      });
      const dom = alignHandLandmarkTo(rawDom, 8, {
        x: support[8].x - 0.015,
        y: support[8].y,
        z: -0.01,
      });
      return [dom, support];
    }

    // --- Two-hand ISL Q (dominant hooked index linked into supporting thumb+index ring) ---
    case 'Q': {
      const support = buildIslHand({
        originX: 0.58,
        originY: 0.7,
        curl: { thumb: 0.45, index: 0.42, middle: 0.1, ring: 0.1, pinky: 0.1 },
        pinchIndex: true,
        mirrorX: true,
      });
      const dom = buildIslHand({
        originX: 0.44,
        originY: 0.68,
        curl: { thumb: 0.15, index: 0.48, middle: 0.08, ring: 0.08, pinky: 0.08 },
      });
      return [dom, support];
    }

    // --- Two-hand ISL R (dominant curved index resting across open supporting palm) ---
    case 'R': {
      const support = buildIslHand({ originX: 0.58, originY: 0.72, curl: openCurl, mirrorX: true });
      const dom = buildIslHand({
        originX: 0.44,
        originY: 0.68,
        curl: { thumb: 0.15, index: 0.48, middle: 0.08, ring: 0.08, pinky: 0.08 },
      });
      return [dom, support];
    }

    // --- Two-hand ISL S (both pinky fingers hooked/linked together) ---
    case 'S': {
      const pinkyHook = { thumb: 0.15, index: 0.08, middle: 0.08, ring: 0.08, pinky: 0.52 };
      const left = buildIslHand({ originX: 0.44, originY: 0.68, curl: pinkyHook });
      const right = buildIslHand({ originX: 0.56, originY: 0.68, curl: pinkyHook, mirrorX: true });
      return [left, right];
    }

    // --- Two-hand ISL T (dominant index touches edge of supporting upright index forming a T) ---
    case 'T': {
      const support = buildIslHand({ originX: 0.58, originY: 0.72, curl: pointCurl, mirrorX: true });
      const rawDom = buildIslHand({ originX: 0.4, originY: 0.62, curl: pointCurl, orient: 'side' });
      const dom = alignHandLandmarkTo(rawDom, 8, {
        x: support[8].x - 0.01,
        y: support[8].y + 0.015,
        z: -0.01,
      });
      return [dom, support];
    }

    // --- Two-hand ISL V (dominant V-spread index+middle resting on supporting palm) ---
    case 'V': {
      const vCurl = { thumb: 0.15, index: 1, middle: 1, ring: 0.08, pinky: 0.08 };
      const support = buildIslHand({ originX: 0.58, originY: 0.72, curl: openCurl, mirrorX: true });
      const dom = buildIslHand({ originX: 0.44, originY: 0.66, curl: vCurl, spread: 0.056 });
      return [dom, support];
    }

    // --- Two-hand ISL W (both hands spread open interlocking upright) ---
    case 'W': {
      const left = buildIslHand({ originX: 0.45, originY: 0.68, curl: openCurl, spread: 0.05 });
      const right = buildIslHand({ originX: 0.55, originY: 0.68, curl: openCurl, spread: 0.05, mirrorX: true });
      return [left, right];
    }

    // --- Two-hand ISL X (both pointing index fingers crossed in an X) ---
    case 'X': {
      const left = buildIslHand({ originX: 0.44, originY: 0.7, curl: pointCurl, tiltRad: 0.36 });
      const rawRight = buildIslHand({
        originX: 0.56,
        originY: 0.7,
        curl: pointCurl,
        mirrorX: true,
        tiltRad: -0.36,
      });
      const right = alignHandLandmarkTo(rawRight, 7, {
        x: left[7].x,
        y: left[7].y,
        z: left[7].z - 0.01,
      });
      return [left, right];
    }

    // --- Two-hand ISL Y (dominant index resting in web between supporting thumb & index) ---
    case 'Y': {
      const support = buildIslHand({ originX: 0.59, originY: 0.72, curl: openCurl, spread: 0.048, mirrorX: true });
      const rawDom = buildIslHand({ originX: 0.4, originY: 0.66, curl: pointCurl, orient: 'side' });
      const webPoint = {
        x: (support[2].x + support[5].x) / 2,
        y: (support[2].y + support[5].y) / 2,
        z: -0.01,
      };
      const dom = alignHandLandmarkTo(rawDom, 8, webPoint);
      return [dom, support];
    }

    // --- Two-hand static ISL Z (dominant flat fingertips angled against open supporting palm) ---
    case 'Z': {
      const support = buildIslHand({ originX: 0.58, originY: 0.72, curl: openCurl, mirrorX: true });
      const dom = buildIslHand({
        originX: 0.43,
        originY: 0.66,
        curl: openCurl,
        spread: 0.022,
        tiltRad: 0.42,
      });
      return [dom, support];
    }

    // --- Authentic ISL Basic Words ---
    case 'Hello': {
      // Namaste: both flat palms brought closely together upright
      const left = buildIslHand({ originX: 0.46, originY: 0.68, curl: openCurl, spread: 0.022 });
      const right = buildIslHand({
        originX: 0.54,
        originY: 0.68,
        curl: openCurl,
        spread: 0.022,
        mirrorX: true,
      });
      return [left, right];
    }

    case 'Please': {
      // Both open palms gently pressed together moving smoothly forward
      const driftY = Math.sin(tau) * 0.03;
      const left = buildIslHand({ originX: 0.46, originY: 0.68 + driftY, curl: openCurl, spread: 0.022 });
      const right = buildIslHand({
        originX: 0.54,
        originY: 0.68 + driftY,
        curl: openCurl,
        spread: 0.022,
        mirrorX: true,
      });
      return [left, right];
    }

    case 'Help': {
      // Thumbs-up fist resting on open supporting palm lifting upward
      const wy = 0.72 - phase * 0.14;
      const fist = buildIslHand({
        originX: 0.48,
        originY: wy,
        curl: { thumb: 0.95, index: 0.08, middle: 0.08, ring: 0.08, pinky: 0.08 },
      });
      const support = buildIslHand({
        originX: 0.55,
        originY: wy + 0.09,
        curl: openCurl,
        orient: 'side',
        spread: 0.024,
      });
      return [fist, support];
    }

    case 'Thank you':
      return [
        buildIslHand({
          originX: 0.5,
          originY: 0.54 + phase * 0.16,
          curl: openCurl,
          spread: 0.026,
        }),
      ];

    case 'Yes':
      return [
        buildIslHand({
          originX: 0.5,
          originY: 0.64 + Math.sin(tau * 1.6) * 0.075,
          curl: fistCurl,
        }),
      ];

    case 'No':
      return [
        buildIslHand({
          originX: 0.5 + Math.sin(tau * 2) * 0.075,
          originY: 0.66,
          curl: pointCurl,
        }),
      ];

    default:
      return [
        buildIslHand({ originX: 0.46, originY: 0.68, curl: openCurl }),
        buildIslHand({ originX: 0.54, originY: 0.68, curl: openCurl, mirrorX: true }),
      ];
  }
}
