import { extractFingerGeometry, distance3D, normalizeHandLandmarks, unflattenNormalizedLandmarks } from './normalization';
import { classifyIslStaticSign, generateSimulatedIslHandPose } from './islClassifier';
import { WindowFrame } from './smoother';
import {
  AcceptSuggestionGesture,
  ASL_DYNAMIC_LETTERS,
  HandednessLabel,
  Landmark3D,
  RecognitionMode,
  RecognitionPrediction,
  SignLanguageCode,
} from './types';

const DYNAMIC_ONLY_SET = new Set<string>(ASL_DYNAMIC_LETTERS);

export interface SignGuideEntry {
  label: string;
  category: 'letter' | 'word';
  isDynamic: boolean;
  cue: string;
}

export const ASL_GUIDE_ENTRIES: SignGuideEntry[] = [
  { label: 'Hello', category: 'word', isDynamic: true, cue: 'Open flat palm near brow/side, wave gently side-to-side' },
  { label: 'Thank you', category: 'word', isDynamic: true, cue: 'Flat open palm moves smoothly forward and slightly down' },
  { label: 'Yes', category: 'word', isDynamic: true, cue: 'Closed fist nodding up and down like a head nod' },
  { label: 'No', category: 'word', isDynamic: true, cue: 'Index & middle fingers tap against thumb repeatedly' },
  { label: 'Please', category: 'word', isDynamic: true, cue: 'Open flat palm rubbing in a gentle circular motion' },
  { label: 'Help', category: 'word', isDynamic: true, cue: 'Two hands: thumbs-up fist resting on open palm, lifting upward' },
  { label: 'A', category: 'letter', isDynamic: false, cue: 'Closed fist with thumb resting straight along the side' },
  { label: 'B', category: 'letter', isDynamic: false, cue: 'Four fingers straight together pointing up, thumb tucked across palm' },
  { label: 'C', category: 'letter', isDynamic: false, cue: 'All fingers and thumb curved into a C crescent shape' },
  { label: 'D', category: 'letter', isDynamic: false, cue: 'Index finger straight up; thumb touches middle/ring/pinky tips' },
  { label: 'E', category: 'letter', isDynamic: false, cue: 'All four fingertips curled tight onto tucked thumb' },
  { label: 'F', category: 'letter', isDynamic: false, cue: 'Thumb and index touch in a circle; middle, ring, pinky raised' },
  { label: 'G', category: 'letter', isDynamic: false, cue: 'Index finger and thumb pointing sideways parallel to each other' },
  { label: 'H', category: 'letter', isDynamic: false, cue: 'Index and middle fingers extended together pointing sideways' },
  { label: 'I', category: 'letter', isDynamic: false, cue: 'Closed fist with pinky finger extended straight upward' },
  { label: 'J', category: 'letter', isDynamic: true, cue: 'Pinky extended tracing a downward J-curve hook' },
  { label: 'K', category: 'letter', isDynamic: false, cue: 'Index and middle raised in V with thumb placed between them' },
  { label: 'L', category: 'letter', isDynamic: false, cue: 'Index finger up and thumb extended out forming an L angle' },
  { label: 'M', category: 'letter', isDynamic: false, cue: 'Fist with thumb tucked beneath index, middle, and ring fingers' },
  { label: 'N', category: 'letter', isDynamic: false, cue: 'Fist with thumb tucked beneath index and middle fingers' },
  { label: 'O', category: 'letter', isDynamic: false, cue: 'All fingertips curved to touch thumb forming an O ring' },
  { label: 'P', category: 'letter', isDynamic: false, cue: 'K handshape angled downward toward floor' },
  { label: 'Q', category: 'letter', isDynamic: false, cue: 'G handshape angled downward (index and thumb pointing down)' },
  { label: 'R', category: 'letter', isDynamic: false, cue: 'Index and middle fingers raised and crossed tightly together' },
  { label: 'S', category: 'letter', isDynamic: false, cue: 'Tight fist with thumb wrapped across the front of curled fingers' },
  { label: 'T', category: 'letter', isDynamic: false, cue: 'Fist with thumb tucked under index finger only' },
  { label: 'U', category: 'letter', isDynamic: false, cue: 'Index and middle fingers straight up pressed closely together' },
  { label: 'V', category: 'letter', isDynamic: false, cue: 'Index and middle fingers straight up spread apart in a V' },
  { label: 'W', category: 'letter', isDynamic: false, cue: 'Index, middle, and ring fingers raised and spread apart' },
  { label: 'X', category: 'letter', isDynamic: false, cue: 'Index finger hooked/bent; other fingers curled into fist' },
  { label: 'Y', category: 'letter', isDynamic: false, cue: 'Thumb and pinky extended wide; middle three fingers curled' },
  { label: 'Z', category: 'letter', isDynamic: true, cue: 'Index finger extended tracing a Z zig-zag in the air' },
];

export interface StaticClassifierOptions {
  recognitionMode?: RecognitionMode;
  frameAspectRatio?: number;
}

/**
 * Classifies Phase 1 static ASL fingerspelling (A-Z) and static word poses
 * from normalized 21-point hand landmarks.
 */
export function classifyStaticSign(
  hands: Landmark3D[][],
  language: SignLanguageCode = 'ASL',
  options?: StaticClassifierOptions,
): RecognitionPrediction | null {
  if (!hands.length || hands[0].length !== 21) return null;

  if (language === 'ISL') {
    return classifyIslStaticSign(hands);
  }

  const allowStaticWords = options?.recognitionMode !== 'letters';
  const frameAspectRatio = options?.frameAspectRatio ?? 1;

  // Two-handed static "Help" pose (fist/thumbs-up near second open palm) — Words mode only
  if (allowStaticWords && hands.length >= 2 && hands[1].length === 21) {
    const g0 = extractFingerGeometry(hands[0], frameAspectRatio);
    const g1 = extractFingerGeometry(hands[1], frameAspectRatio);
    const oneOpen =
      (g0.indexExtended && g0.middleExtended && g0.ringExtended && g0.pinkyExtended) ||
      (g1.indexExtended && g1.middleExtended && g1.ringExtended && g1.pinkyExtended);
    const oneFistThumb =
      (g0.thumbExtended && !g0.indexExtended && !g0.middleExtended) ||
      (g1.thumbExtended && !g1.indexExtended && !g1.middleExtended);
    const wristDist = distance3D(hands[0][0], hands[1][0]);
    if (oneOpen && oneFistThumb && wristDist < 0.42) {
      return {
        label: 'Help',
        confidence: 0.88,
        source: 'builtin-static',
        isWord: true,
        isDynamic: false,
        topCandidates: [{ label: 'Help', confidence: 0.88 }],
      };
    }
  }

  const primary = hands[0];
  const g = extractFingerGeometry(primary, frameAspectRatio);
  const lm = unflattenNormalizedLandmarks(
    normalizeHandLandmarks(primary, frameAspectRatio),
  );

  const candidates: Array<{ label: string; score: number; isWord: boolean }> = [];
  const push = (label: string, score: number, isWord = false) => {
    // J and Z are strictly motion-based dynamic signs handled by the 30-frame sequence pipeline
    if (DYNAMIC_ONLY_SET.has(label)) return;
    if (isWord && !allowStaticWords) return;
    if (score > 0.35) {
      candidates.push({ label, score: Math.min(0.98, Math.max(0, score)), isWord });
    }
  };

  const { ext } = g;
  const openCount =
    (g.indexExtended ? 1 : 0) +
    (g.middleExtended ? 1 : 0) +
    (g.ringExtended ? 1 : 0) +
    (g.pinkyExtended ? 1 : 0);
  const avgCurl = (ext.index + ext.middle + ext.ring + ext.pinky) / 4;

  // --- B: 4 fingers fully straight together pointing up, thumb tucked across palm ---
  if (openCount === 4 && avgCurl >= 0.76 && !g.thumbExtended && g.handOrientation === 'up') {
    const tightness = g.indexToMiddle < 0.48 && g.middleToRing < 0.48 ? 0.91 : 0.84;
    push('B', tightness);
  }

  // --- Open 5 hand (Hello static hold when fingers straight and spread) ---
  if (openCount === 4 && avgCurl >= 0.76 && g.thumbExtended && g.handOrientation === 'up') {
    const spread = (g.indexToMiddle + g.middleToRing + g.ringToPinky) / 3;
    if (spread > 0.42) {
      push('Hello', 0.82, true);
    } else {
      push('B', 0.78);
    }
  }

  // --- W: index, middle, ring up; pinky curled ---
  if (g.indexExtended && g.middleExtended && g.ringExtended && !g.pinkyExtended && !g.thumbExtended) {
    push('W', 0.92);
  }

  // --- F: thumb touches index tip, middle+ring+pinky extended ---
  if (g.middleExtended && g.ringExtended && g.pinkyExtended && !g.indexExtended && g.thumbToIndex < 0.62) {
    push('F', 0.91);
  }

  // --- L: thumb & index extended at right angle, others curled ---
  if (g.thumbExtended && g.indexExtended && !g.middleExtended && !g.ringExtended && !g.pinkyExtended) {
    if (g.handOrientation === 'side') {
      push('G', 0.87);
    } else if (g.handOrientation === 'down') {
      push('Q', 0.86);
    } else if (g.thumbToIndex > 0.85) {
      push('L', 0.93);
    } else {
      push('G', 0.76);
    }
  }

  // --- Y: thumb & pinky extended, middle 3 curled ---
  if (g.thumbExtended && g.pinkyExtended && !g.indexExtended && !g.middleExtended && !g.ringExtended) {
    push('Y', 0.93);
  }

  // --- I: pinky extended only, thumb curled ---
  if (!g.thumbExtended && !g.indexExtended && !g.middleExtended && !g.ringExtended && g.pinkyExtended) {
    push('I', 0.91);
  }

  // --- D: index extended up, thumb touches middle tip ---
  if (g.indexExtended && !g.middleExtended && !g.ringExtended && !g.pinkyExtended && !g.thumbExtended) {
    if (g.handOrientation === 'side') {
      push('G', 0.83);
    } else if (g.handOrientation === 'down') {
      push('Q', 0.82);
    } else if (g.thumbToMiddle < 0.58) {
      push('D', 0.90);
    } else {
      push('D', 0.82);
    }
  }

  // --- X: hooked index finger, all others curled ---
  if (
    ext.index > 0.32 &&
    ext.index < 0.62 &&
    !g.middleExtended &&
    !g.ringExtended &&
    !g.pinkyExtended &&
    !g.thumbExtended &&
    g.thumbToIndex > 0.42
  ) {
    push('X', 0.83);
  }

  // --- V, U, R, K, H, P: index + middle extended, ring + pinky curled ---
  if (g.indexExtended && g.middleExtended && !g.ringExtended && !g.pinkyExtended) {
    if (g.handOrientation === 'side') {
      push('H', 0.88);
    } else if (g.handOrientation === 'down') {
      push('P', 0.86);
    } else {
      const thumbBetween =
        g.thumbExtended &&
        distance3D(lm[4], lm[6]) < 1.15 &&
        distance3D(lm[4], lm[10]) < 1.35;
      if (thumbBetween) {
        push('K', 0.88);
      } else if (g.indexToMiddle > 0.5) {
        push('V', 0.92);
      } else {
        // Distinguish R (crossed) vs U (parallel touching)
        const tipCross = (lm[8].x - lm[12].x) * (lm[5].x - lm[9].x) < 0;
        if (tipCross) {
          push('R', 0.87);
        } else {
          push('U', 0.89);
        }
      }
    }
  }

  // --- O: fingertips curved outward to meet thumb tip in an O ring ---
  if (
    openCount === 0 &&
    (g.thumbToIndex < 0.22 || (avgCurl >= 0.08 && g.thumbToIndex < 0.34)) &&
    g.thumbToMiddle < 0.46
  ) {
    push('O', 0.92);
  }

  // --- C: all four fingers semi-curved into a crescent (no finger fully straight) ---
  if (
    openCount === 0 &&
    ext.index >= 0.2 &&
    ext.middle >= 0.2 &&
    ext.ring >= 0.2 &&
    ext.pinky >= 0.2 &&
    avgCurl >= 0.24 &&
    avgCurl < 0.74 &&
    g.thumbToIndex >= 0.42 &&
    g.thumbToIndex <= 1.28
  ) {
    push('C', 0.89);
  }

  // --- Fist family: A, S, E, M, N, T (no raised hooked index finger) ---
  if (openCount === 0 && ext.index < 0.32 && avgCurl < 0.42 && g.thumbToIndex >= 0.22) {
    const thumbTipX = lm[4].x;
    const indexMcpX = lm[5].x;
    const middleMcpX = lm[9].x;
    const ringMcpX = lm[13].x;
    const thumbHigh = lm[4].y < lm[6].y + 0.12;
    const thumbSideOffset = Math.abs(thumbTipX - indexMcpX);
    const thumbAcrossMiddle = distance3D(lm[4], lm[10]) < 0.55;
    const thumbUnderTips = lm[4].y > lm[8].y - 0.12 && distance3D(lm[4], lm[8]) < 0.52;

    if (g.thumbExtended && thumbHigh && thumbSideOffset > 0.22) {
      push('A', 0.90);
    } else if (thumbAcrossMiddle && !thumbUnderTips && lm[4].y < lm[8].y - 0.14) {
      push('S', 0.86);
    } else if (thumbUnderTips && g.thumbToMiddle < 0.10) {
      push('E', 0.85);
    } else {
      // Distinguish T (between index & middle), N (under middle), M (under ring), S (across front)
      const dIdx = Math.abs(thumbTipX - (indexMcpX + middleMcpX) / 2);
      const dMid = Math.abs(thumbTipX - middleMcpX);
      const dRing = Math.abs(thumbTipX - ringMcpX);
      if (dRing < dIdx && dRing < dMid) {
        push('M', 0.79);
      } else if (dIdx < dMid && dIdx < 0.35) {
        push('T', 0.81);
      } else if (thumbAcrossMiddle && lm[4].z < lm[8].z - 0.04) {
        push('S', 0.84);
      } else if (dMid < 0.28) {
        push('N', 0.80);
      } else {
        push('S', 0.78);
      }
    }
  }

  if (candidates.length === 0) return null;
  candidates.sort((a, b) => b.score - a.score);
  const best = candidates[0];
  return {
    label: best.label,
    confidence: best.score,
    source: 'builtin-static',
    isWord: best.isWord,
    isDynamic: false,
    topCandidates: candidates.slice(0, 3).map((c) => ({ label: c.label, confidence: c.score })),
  };
}

/**
 * Classifies Phase 2 movement-based dynamic signs over a ~30-frame sliding window:
 * - Hello (open palm side-to-side wave)
 * - Thank you (open palm forward/downward arc)
 * - Yes (fist nodding vertically)
 * - No (index+middle tapping thumb)
 * - Please (open palm circular motion)
 * - Help (two-handed upward lift)
 * - J (pinky tracing downward hook)
 * - Z (index tracing horizontal zig-zag)
 */
export interface DynamicWindowOptions {
  /**
   * 'letters' mode (default for ASL): word heuristics MUST emit nothing; only J/Z motion
   * heuristics are checked (and remain behind confirmation tap, never auto-spoken).
   * 'words' mode: enables stricter word heuristics when static classifier is not holding a stable letter.
   */
  recognitionMode?: RecognitionMode;
  /** Suppresses word heuristics while static classifier is holding a stable letter */
  suppressWords?: boolean;
  /** Optional live camera aspect ratio (width / height) for aspect-invariant finger geometry */
  frameAspectRatio?: number;
}

export function classifyDynamicWindow(
  frames: ReadonlyArray<WindowFrame>,
  latestHands: Landmark3D[][],
  language: SignLanguageCode = 'ASL',
  options?: DynamicWindowOptions,
): RecognitionPrediction | null {
  if (frames.length < 18 || latestHands.length === 0 || latestHands[0].length !== 21) {
    return null;
  }

  // Default to 'words' ONLY when explicitly requested (or omitted by legacy unit tests that test dynamic words directly)
  const mode: RecognitionMode = options?.recognitionMode ?? 'words';
  const allowWordHeuristics = mode === 'words' && !options?.suppressWords;

  const recent = frames.slice(-24);
  const g = extractFingerGeometry(latestHands[0], options?.frameAspectRatio ?? 1);

  const xs = recent.map((f) => f.wristPos.x);
  const ys = recent.map((f) => f.wristPos.y);
  const minX = Math.min(...xs);
  const maxX = Math.max(...xs);
  const minY = Math.min(...ys);
  const maxY = Math.max(...ys);
  const rangeX = maxX - minX;
  const rangeY = maxY - minY;
  const dxNet = xs[xs.length - 1] - xs[0];
  const dyNet = ys[ys.length - 1] - ys[0];

  // Count horizontal & vertical direction reversals (oscillation signature)
  let revX = 0;
  let revY = 0;
  let prevDirX = 0;
  let prevDirY = 0;
  for (let i = 2; i < recent.length; i += 2) {
    const vx = xs[i] - xs[i - 2];
    const vy = ys[i] - ys[i - 2];
    if (Math.abs(vx) > 0.008) {
      const d = Math.sign(vx);
      if (prevDirX !== 0 && d !== prevDirX) revX += 1;
      prevDirX = d;
    }
    if (Math.abs(vy) > 0.008) {
      const d = Math.sign(vy);
      if (prevDirY !== 0 && d !== prevDirY) revY += 1;
      prevDirY = d;
    }
  }

  const allFourOpen = g.indexExtended && g.middleExtended && g.ringExtended && g.pinkyExtended;
  const isFist = !g.indexExtended && !g.middleExtended && !g.ringExtended && !g.pinkyExtended;

  if (allowWordHeuristics && recent.length >= 22) {
    // 1. Help (2 hands lifting upward together)
    const twoHandRatio = recent.filter((f) => f.handCount >= 2).length / recent.length;
    if (twoHandRatio > 0.72 && dyNet < -0.085 && rangeY > 0.09) {
      return {
        label: 'Help',
        confidence: 0.91,
        source: 'builtin-dynamic',
        isWord: true,
        isDynamic: true,
      };
    }

    // 2. Hello (ASL open palm waving side to side; ISL uses two-hand static Namaste)
    if (language === 'ASL' && allFourOpen && rangeX > 0.09 && revX >= 1 && rangeX > rangeY * 1.5) {
      return {
        label: 'Hello',
        confidence: 0.92,
        source: 'builtin-dynamic',
        isWord: true,
        isDynamic: true,
      };
    }

    // 3. Please (ASL open palm circular chest motion)
    if (language === 'ASL' && allFourOpen && rangeX > 0.06 && rangeY > 0.06 && revX >= 1 && revY >= 1) {
      const aspect = Math.min(rangeX, rangeY) / Math.max(rangeX, rangeY);
      if (aspect > 0.45) {
        return {
          label: 'Please',
          confidence: 0.89,
          source: 'builtin-dynamic',
          isWord: true,
          isDynamic: true,
        };
      }
    }

    // 4. Thank you (open palm moving smoothly downward/outward over >= 22 frames)
    if (allFourOpen && dyNet > 0.115 && revY === 0 && rangeY > rangeX * 1.35) {
      return {
        label: 'Thank you',
        confidence: 0.90,
        source: 'builtin-dynamic',
        isWord: true,
        isDynamic: true,
      };
    }

    // 5. Yes (closed fist nodding vertically >= 2 reversals)
    if (isFist && rangeY > 0.075 && revY >= 2 && rangeY > rangeX * 1.2) {
      return {
        label: 'Yes',
        confidence: 0.90,
        source: 'builtin-dynamic',
        isWord: true,
        isDynamic: true,
      };
    }

    // 6. No (index+middle pinching toward thumb REPEATEDLY — requires >= 2 pinch oscillations,
    //    never a single monotonic transition between two fingerspelled letters!)
    if (
      language === 'ASL' &&
      !g.ringExtended &&
      !g.pinkyExtended &&
      (g.indexExtended || g.middleExtended || g.thumbToIndex < 0.55)
    ) {
      const pinchDists = recent.map((f) => {
        const tx = f.features[4 * 3];
        const ty = f.features[4 * 3 + 1];
        const ix = f.features[8 * 3];
        const iy = f.features[8 * 3 + 1];
        return Math.hypot(tx - ix, ty - iy);
      });
      const pinchRange = Math.max(...pinchDists) - Math.min(...pinchDists);
      let pinchReversals = 0;
      let prevPinchDir = 0;
      for (let i = 2; i < pinchDists.length; i += 2) {
        const dp = pinchDists[i] - pinchDists[i - 2];
        if (Math.abs(dp) > 0.08) {
          const d = Math.sign(dp);
          if (prevPinchDir !== 0 && d !== prevPinchDir) {
            pinchReversals += 1;
          }
          prevPinchDir = d;
        }
      }
      if (pinchRange > 0.42 && pinchReversals >= 2 && rangeX < 0.075 && rangeY < 0.075) {
        return {
          label: 'No',
          confidence: 0.88,
          source: 'builtin-dynamic',
          isWord: true,
          isDynamic: true,
        };
      }
    }
  }

  // Remaining dynamic rules (1-hand J pinky hook, 1-hand Z zig-zag) are ASL-specific
  if (language !== 'ASL') {
    return null;
  }

  // 7. J (pinky only extended moving downward then hooking sideways)
  if (g.pinkyExtended && !g.indexExtended && !g.middleExtended && !g.ringExtended) {
    if (dyNet > 0.06 && Math.abs(dxNet) > 0.04) {
      return {
        label: 'J',
        confidence: 0.89,
        source: 'builtin-dynamic',
        isWord: false,
        isDynamic: true,
        topCandidates: [
          { label: 'J', confidence: 0.89 },
          { label: 'I', confidence: 0.42 },
        ],
      };
    }
  }

  // 8. Z (index only extended tracing zig-zag with horizontal reversal and vertical span)
  if (g.indexExtended && !g.middleExtended && !g.ringExtended && !g.pinkyExtended) {
    if (rangeX > 0.08 && revX >= 1 && rangeY > 0.05) {
      return {
        label: 'Z',
        confidence: 0.90,
        source: 'builtin-dynamic',
        isWord: false,
        isDynamic: true,
        topCandidates: [
          { label: 'Z', confidence: 0.90 },
          { label: 'D', confidence: 0.38 },
        ],
      };
    }
  }

  return null;
}

/**
 * Detects a deliberate configurable hands-free gesture to accept the top autocomplete suggestion.
 * - 'thumbs-up': thumb clearly extended upward, all 4 fingers curled, thumb tip above index MCP.
 * - 'open-palm': all 5 fingers spread wide upright.
 */
export function detectAcceptSuggestionGesture(
  hands: Landmark3D[][],
  gesture: AcceptSuggestionGesture,
  frameAspectRatio = 1,
): boolean {
  if (gesture === 'off' || hands.length === 0 || hands[0].length !== 21) {
    return false;
  }
  const primary = hands[0];
  const g = extractFingerGeometry(primary, frameAspectRatio);
  const lm = unflattenNormalizedLandmarks(normalizeHandLandmarks(primary, frameAspectRatio));

  if (gesture === 'thumbs-up') {
    const thumbUpward = lm[4].y < lm[2].y - 0.18 && lm[4].y < lm[5].y - 0.12;
    return (
      g.thumbExtended &&
      thumbUpward &&
      !g.indexExtended &&
      !g.middleExtended &&
      !g.ringExtended &&
      !g.pinkyExtended
    );
  }

  if (gesture === 'open-palm') {
    const spread = (g.indexToMiddle + g.middleToRing + g.ringToPinky) / 3;
    return (
      g.thumbExtended &&
      g.indexExtended &&
      g.middleExtended &&
      g.ringExtended &&
      g.pinkyExtended &&
      spread > 0.44
    );
  }

  return false;
}

/**
 * Generates anatomically plausible 21-point hand landmarks (or 2 hands for "Help")
 * for any ASL A-Z letter or basic word, including realistic 30-frame motion for dynamic signs.
 * Used for:
 *  - Visual ASL reference preview
 *  - Deterministic unit testing
 *  - Interactive Demo Simulator when a device has no physical webcam
 */
export interface SimulatedHandOptions {
  hand?: Exclude<HandednessLabel, 'Unknown'>;
  cameraFacing?: 'user' | 'environment';
}

export function generateSimulatedHandPose(
  label: string,
  frameIndex = 0,
  language: SignLanguageCode = 'ASL',
  options?: SimulatedHandOptions,
): Landmark3D[][] {
  const applyHandAndCameraTransform = (hands: Landmark3D[][]): Landmark3D[][] => {
    // Left hand mirrors X around 0.5; back camera ('environment') flips horizontal perspective relative to front selfie view
    const flipLeft = options?.hand === 'Left';
    const flipCamera = options?.cameraFacing === 'environment';
    const shouldMirrorX = flipLeft !== flipCamera;
    if (!shouldMirrorX) return hands;
    return hands.map((h) => h.map((p) => ({ ...p, x: 1 - p.x })));
  };

  if (language === 'ISL') {
    return applyHandAndCameraTransform(generateSimulatedIslHandPose(label, frameIndex));
  }
  const phase = (frameIndex % 30) / 30;
  const tau = phase * Math.PI * 2;

  // Base wrist center in normalized [0..1] viewport space
  let wx = 0.5;
  let wy = 0.68;
  let orientation: 'up' | 'down' | 'side' = 'up';

  // Finger extension targets [thumb, index, middle, ring, pinky] in 0..1
  let curl = { thumb: 0, index: 0, middle: 0, ring: 0, pinky: 0 };
  let spread = 0.032;
  let pinchIndex = false;
  let pinchAll = false;
  let crossed = false;
  let thumbSide = false;
  let thumbUnder: 'none' | 'S' | 'E' | 'T' | 'N' | 'M' = 'none';
  let twoHandsHelp = false;

  switch (label) {
    case 'A':
      curl = { thumb: 0.9, index: 0.08, middle: 0.08, ring: 0.08, pinky: 0.08 };
      thumbSide = true;
      break;
    case 'B':
      curl = { thumb: 0.1, index: 1, middle: 1, ring: 1, pinky: 1 };
      spread = 0.022;
      break;
    case 'C':
      curl = { thumb: 0.65, index: 0.45, middle: 0.45, ring: 0.45, pinky: 0.45 };
      break;
    case 'D':
      curl = { thumb: 0.25, index: 1, middle: 0.2, ring: 0.15, pinky: 0.15 };
      break;
    case 'E':
      curl = { thumb: 0.12, index: 0.24, middle: 0.24, ring: 0.24, pinky: 0.24 };
      thumbUnder = 'E';
      break;
    case 'F':
      curl = { thumb: 0.4, index: 0.3, middle: 1, ring: 1, pinky: 1 };
      pinchIndex = true;
      break;
    case 'G':
      curl = { thumb: 0.85, index: 1, middle: 0.1, ring: 0.1, pinky: 0.1 };
      orientation = 'side';
      break;
    case 'H':
      curl = { thumb: 0.15, index: 1, middle: 1, ring: 0.1, pinky: 0.1 };
      orientation = 'side';
      break;
    case 'I':
      curl = { thumb: 0.12, index: 0.1, middle: 0.1, ring: 0.1, pinky: 1 };
      break;
    case 'J':
      curl = { thumb: 0.12, index: 0.1, middle: 0.1, ring: 0.1, pinky: 1 };
      wy = 0.56 + phase * 0.14;
      wx = 0.52 - Math.pow(phase, 2) * 0.1;
      break;
    case 'K':
      curl = { thumb: 0.82, index: 1, middle: 1, ring: 0.1, pinky: 0.1 };
      spread = 0.048;
      break;
    case 'L':
      curl = { thumb: 1, index: 1, middle: 0.08, ring: 0.08, pinky: 0.08 };
      break;
    case 'M':
      curl = { thumb: 0.1, index: 0.1, middle: 0.1, ring: 0.1, pinky: 0.1 };
      thumbUnder = 'M';
      break;
    case 'N':
      curl = { thumb: 0.1, index: 0.1, middle: 0.1, ring: 0.1, pinky: 0.1 };
      thumbUnder = 'N';
      break;
    case 'O':
      curl = { thumb: 0.4, index: 0.42, middle: 0.42, ring: 0.42, pinky: 0.42 };
      pinchAll = true;
      break;
    case 'P':
      curl = { thumb: 0.7, index: 1, middle: 1, ring: 0.1, pinky: 0.1 };
      orientation = 'down';
      break;
    case 'Q':
      curl = { thumb: 0.85, index: 1, middle: 0.1, ring: 0.1, pinky: 0.1 };
      orientation = 'down';
      break;
    case 'R':
      curl = { thumb: 0.15, index: 1, middle: 1, ring: 0.1, pinky: 0.1 };
      spread = 0.015;
      crossed = true;
      break;
    case 'S':
      curl = { thumb: 0.15, index: 0.08, middle: 0.08, ring: 0.08, pinky: 0.08 };
      thumbUnder = 'S';
      break;
    case 'T':
      curl = { thumb: 0.1, index: 0.1, middle: 0.1, ring: 0.1, pinky: 0.1 };
      thumbUnder = 'T';
      break;
    case 'U':
      curl = { thumb: 0.15, index: 1, middle: 1, ring: 0.1, pinky: 0.1 };
      spread = 0.018;
      break;
    case 'V':
      curl = { thumb: 0.15, index: 1, middle: 1, ring: 0.1, pinky: 0.1 };
      spread = 0.056;
      break;
    case 'W':
      curl = { thumb: 0.15, index: 1, middle: 1, ring: 1, pinky: 0.1 };
      spread = 0.044;
      break;
    case 'X':
      curl = { thumb: 0.12, index: 0.48, middle: 0.1, ring: 0.1, pinky: 0.1 };
      break;
    case 'Y':
      curl = { thumb: 1, index: 0.08, middle: 0.08, ring: 0.08, pinky: 1 };
      break;
    case 'Z': {
      curl = { thumb: 0.15, index: 1, middle: 0.1, ring: 0.1, pinky: 0.1 };
      // True 3-stroke Z: top bar right -> diagonal down-left -> bottom bar right
      if (phase < 0.33) {
        const t = phase / 0.33;
        wx = 0.42 + t * 0.16;
        wy = 0.56;
      } else if (phase < 0.67) {
        const t = (phase - 0.33) / 0.34;
        wx = 0.58 - t * 0.16;
        wy = 0.56 + t * 0.13;
      } else {
        const t = (phase - 0.67) / 0.33;
        wx = 0.42 + t * 0.16;
        wy = 0.69;
      }
      break;
    }
    case 'Hello':
      curl = { thumb: 0.95, index: 1, middle: 1, ring: 1, pinky: 1 };
      spread = 0.044;
      wx = 0.5 + Math.sin(tau * 1.5) * 0.085;
      wy = 0.64;
      break;
    case 'Thank you':
      curl = { thumb: 0.95, index: 1, middle: 1, ring: 1, pinky: 1 };
      spread = 0.028;
      wy = 0.54 + phase * 0.16;
      break;
    case 'Yes':
      curl = { thumb: 0.18, index: 0.08, middle: 0.08, ring: 0.08, pinky: 0.08 };
      thumbUnder = 'S';
      wy = 0.64 + Math.sin(tau * 1.6) * 0.075;
      break;
    case 'No': {
      const openPhase = Math.sin(tau * 2) > 0;
      curl = {
        thumb: openPhase ? 0.85 : 0.32,
        index: openPhase ? 0.95 : 0.42,
        middle: openPhase ? 0.95 : 0.42,
        ring: 0.1,
        pinky: 0.1,
      };
      pinchIndex = !openPhase;
      break;
    }
    case 'Please':
      curl = { thumb: 0.9, index: 1, middle: 1, ring: 1, pinky: 1 };
      spread = 0.026;
      wx = 0.5 + Math.cos(tau) * 0.065;
      wy = 0.64 + Math.sin(tau) * 0.065;
      break;
    case 'Help':
      curl = { thumb: 0.95, index: 0.08, middle: 0.08, ring: 0.08, pinky: 0.08 };
      wy = 0.72 - phase * 0.15;
      twoHandsHelp = true;
      break;
    default:
      curl = { thumb: 0.95, index: 1, middle: 1, ring: 1, pinky: 1 };
  }

  const buildHand = (
    originX: number,
    originY: number,
    handCurl: typeof curl,
    handOrient: 'up' | 'down' | 'side',
    handSpread: number,
  ): Landmark3D[] => {
    const pts: Landmark3D[] = new Array(21);
    const palmLen = 0.14;

    const toWorld = (lx: number, ly: number, lz: number): Landmark3D => {
      let rx = lx;
      let ry = ly;
      if (handOrient === 'side') {
        rx = -ly;
        ry = lx;
      } else if (handOrient === 'down') {
        rx = -lx;
        ry = -ly;
      }
      return { x: originX + rx, y: originY + ry, z: lz };
    };

    // Wrist #0
    pts[0] = toWorld(0, 0, 0);

    // Thumb #1..4
    pts[1] = toWorld(-0.045, -0.03, -0.005);
    pts[2] = toWorld(-0.075, -0.075, -0.01);
    if (thumbSide) {
      pts[3] = toWorld(-0.095, -0.125, -0.01);
      pts[4] = toWorld(-0.098, -0.175, -0.01);
    } else if (thumbUnder === 'S') {
      pts[3] = toWorld(-0.03, -0.11, -0.03);
      pts[4] = toWorld(0.015, -0.125, -0.035);
    } else if (thumbUnder === 'E') {
      pts[3] = toWorld(-0.04, -0.09, -0.02);
      pts[4] = toWorld(-0.01, -0.105, -0.025);
    } else if (thumbUnder === 'T') {
      pts[3] = toWorld(-0.05, -0.10, -0.015);
      pts[4] = toWorld(-0.035, -0.13, -0.018);
    } else if (thumbUnder === 'N') {
      pts[3] = toWorld(-0.03, -0.10, -0.015);
      pts[4] = toWorld(0.0, -0.12, -0.018);
    } else if (thumbUnder === 'M') {
      pts[3] = toWorld(-0.015, -0.10, -0.015);
      pts[4] = toWorld(0.045, -0.12, -0.018);
    } else if (pinchIndex || pinchAll) {
      pts[3] = toWorld(-0.055, -0.125, -0.02);
      pts[4] = toWorld(-0.032, -0.17, -0.025);
    } else if (handCurl.thumb > 0.7) {
      pts[3] = toWorld(-0.115, -0.115, -0.01);
      pts[4] = toWorld(-0.155, -0.155, -0.012);
    } else {
      pts[3] = toWorld(-0.04, -0.095, -0.02);
      pts[4] = toWorld(0.005, -0.11, -0.025);
    }

    const fingerSpecs: Array<{
      baseIdx: number;
      mcpX: number;
      mcpY: number;
      len: number;
      ext: number;
      spreadDir: number;
    }> = [
      { baseIdx: 5, mcpX: -0.052, mcpY: -palmLen * 0.92, len: 0.135, ext: handCurl.index, spreadDir: -1.3 },
      { baseIdx: 9, mcpX: -0.012, mcpY: -palmLen, len: 0.15, ext: handCurl.middle, spreadDir: -0.25 },
      { baseIdx: 13, mcpX: 0.026, mcpY: -palmLen * 0.94, len: 0.14, ext: handCurl.ring, spreadDir: 0.5 },
      { baseIdx: 17, mcpX: 0.062, mcpY: -palmLen * 0.82, len: 0.115, ext: handCurl.pinky, spreadDir: 1.3 },
    ];

    for (const f of fingerSpecs) {
      const mcp = { x: f.mcpX, y: f.mcpY, z: 0 };
      pts[f.baseIdx] = toWorld(mcp.x, mcp.y, mcp.z);

      const splay = f.spreadDir * handSpread * f.ext;
      if (f.ext >= 0.7) {
        const crossShift = crossed && f.baseIdx === 5 ? 0.055 : crossed && f.baseIdx === 9 ? -0.045 : 0;
        pts[f.baseIdx + 1] = toWorld(mcp.x + splay * 0.4 + crossShift * 0.35, mcp.y - f.len * 0.42, 0);
        pts[f.baseIdx + 2] = toWorld(mcp.x + splay * 0.75 + crossShift * 0.75, mcp.y - f.len * 0.72, 0);
        pts[f.baseIdx + 3] = toWorld(mcp.x + splay + crossShift, mcp.y - f.len, 0);
      } else if (f.ext >= 0.32) {
        // Curved C / O / X / F-pinch shape
        const tipTargetX = pinchAll || (pinchIndex && f.baseIdx === 5) ? -0.032 : mcp.x + splay * 0.25;
        const tipTargetY = pinchAll || (pinchIndex && f.baseIdx === 5) ? -0.172 : mcp.y - f.len * 0.40;
        pts[f.baseIdx + 1] = toWorld(mcp.x, mcp.y - f.len * 0.40, -0.02);
        pts[f.baseIdx + 2] = toWorld((mcp.x + tipTargetX) * 0.5, mcp.y - f.len * 0.48, -0.045);
        pts[f.baseIdx + 3] = toWorld(tipTargetX, tipTargetY, -0.045);
      } else {
        // Curled into palm
        pts[f.baseIdx + 1] = toWorld(mcp.x, mcp.y - f.len * 0.25, -0.02);
        pts[f.baseIdx + 2] = toWorld(mcp.x, mcp.y + f.len * 0.05, -0.035);
        pts[f.baseIdx + 3] = toWorld(mcp.x, mcp.y + f.len * 0.22, -0.025);
      }
    }

    return pts;
  };

  const primaryHand = buildHand(wx, wy, curl, orientation, spread);
  if (twoHandsHelp) {
    const supportPalm = buildHand(
      wx + 0.06,
      wy + 0.09,
      { thumb: 0.9, index: 1, middle: 1, ring: 1, pinky: 1 },
      'side',
      0.025,
    );
    return applyHandAndCameraTransform([primaryHand, supportPalm]);
  }
  return applyHandAndCameraTransform([primaryHand]);
}
