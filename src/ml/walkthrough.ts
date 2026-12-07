import {
  distance3D,
  extractFingerGeometry,
  computeHandScale,
} from './normalization';
import { generateSimulatedHandPose } from './aslClassifier';
import {
  ASL_LETTERS,
  BASIC_WORDS,
  Landmark3D,
  SignLanguageCode,
} from './types';
import { isIslWordReviewed } from './islVocabulary';

export type FingerName = 'thumb' | 'index' | 'middle' | 'ring' | 'pinky';
export type FingerPosture = 'extended' | 'curled' | 'curved' | 'any';
export type LandmarkStatus = 'aligned' | 'close' | 'adjust' | 'neutral';
export type PostureFeedbackState = 'none' | 'aligned' | 'close' | 'adjust';

export type MotionCueType =
  | 'none'
  | 'wave-x'
  | 'forward-down'
  | 'nod-y'
  | 'pinch-tap'
  | 'circle'
  | 'lift-up'
  | 'j-hook'
  | 'z-zigzag'
  | 'palms-together';

export interface WalkthroughCheckSpec {
  fingers?: Partial<Record<FingerName, FingerPosture>>;
  pinchPairs?: Array<[number, number]>;
  spreadPair?: { pair: [number, number]; mode: 'together' | 'apart' };
  orientation?: 'up' | 'down' | 'side';
  requireTwoHands?: boolean;
  requireMotion?: boolean;
}

export interface WalkthroughStep {
  id: string;
  title: string;
  instruction: string;
  /** Primary hand (hand 0) MediaPipe landmark indices (0..20) to highlight */
  highlightLandmarks: number[];
  /** Optional secondary hand (hand 1) landmark indices when two hands are involved */
  secondaryLandmarks?: number[];
  /** Specific landmark pairs on hand 0 to draw dashed alignment connectors between (e.g. [4, 8]) */
  connectorPairs?: Array<[number, number]>;
  /** Cross-hand landmark pairs [hand0Idx, hand1Idx] for two-handed ISL contact guidance */
  crossHandPairs?: Array<[number, number]>;
  /** Optional finger bone chains to emphasize brightly */
  focusFingers?: FingerName[];
  /** Directional arrow animation for motion steps */
  motionCue?: MotionCueType;
  /** Real-time anatomical evaluation criteria for this step */
  check: WalkthroughCheckSpec;
}

export interface SignWalkthrough {
  label: string;
  language: SignLanguageCode;
  category: 'word' | 'letter';
  isDynamic: boolean;
  handsRequired: 1 | 2;
  summary: string;
  steps: WalkthroughStep[];
  /** True when the walkthrough was authored from references/heuristics without fluent Deaf signer review. */
  needsSignerReview?: boolean;
  /** Brief explanation of what a fluent signer should verify or correct. */
  signerReviewNote?: string;
}

export interface WalkthroughEvaluation {
  stepIndex: number;
  stepMatched: boolean;
  postureState: PostureFeedbackState;
  progress: number; // 0..1 discrete criteria passed
  closenessScore: number; // 0..1 continuous proximity to target posture
  landmarkStatuses: Record<number, LandmarkStatus>;
  secondaryLandmarkStatuses: Record<number, LandmarkStatus>;
  closeLandmarks: number[];
  coachTip: string;
  handsDetected: number;
  handsRequired: 1 | 2;
}

export interface WristSample {
  x: number;
  y: number;
  t: number;
}

export interface RetryGestureState {
  triggered: boolean;
  progress: number; // 0..1
  reversals: number;
}

export const LANDMARK_SHORT_NAMES: Record<number, string> = {
  0: 'Wrist #0',
  1: 'Thumb CMC #1',
  2: 'Thumb Base #2',
  3: 'Thumb Joint #3',
  4: 'Thumb Tip #4',
  5: 'Index Knuckle #5',
  6: 'Index Joint #6',
  7: 'Index DIP #7',
  8: 'Index Tip #8',
  9: 'Middle Knuckle #9',
  10: 'Middle Joint #10',
  11: 'Middle DIP #11',
  12: 'Middle Tip #12',
  13: 'Ring Knuckle #13',
  14: 'Ring Joint #14',
  15: 'Ring DIP #15',
  16: 'Ring Tip #16',
  17: 'Pinky Knuckle #17',
  18: 'Pinky Joint #18',
  19: 'Pinky DIP #19',
  20: 'Pinky Tip #20',
};

export const FINGER_LANDMARKS: Record<FingerName, number[]> = {
  thumb: [1, 2, 3, 4],
  index: [5, 6, 7, 8],
  middle: [9, 10, 11, 12],
  ring: [13, 14, 15, 16],
  pinky: [17, 18, 19, 20],
};

export const FINGER_TIP_INDEX: Record<FingerName, number> = {
  thumb: 4,
  index: 8,
  middle: 12,
  ring: 16,
  pinky: 20,
};

function makeAslStaticSteps(
  label: string,
  steps: Array<Omit<WalkthroughStep, 'id'>>,
): WalkthroughStep[] {
  return steps.map((s, idx) => ({ ...s, id: `${label.toLowerCase()}-step-${idx + 1}` }));
}

const ASL_WALKTHROUGH_MAP: Record<string, Omit<SignWalkthrough, 'language'>> = {
  Hello: {
    label: 'Hello',
    category: 'word',
    isDynamic: true,
    handsRequired: 1,
    summary: 'Open flat palm raised beside your face, waving gently side to side.',
    steps: makeAslStaticSteps('Hello', [
      {
        title: 'Open all five fingers flat',
        instruction: 'Extend thumb (#4), index (#8), middle (#12), ring (#16), and pinky (#20) upright.',
        highlightLandmarks: [4, 8, 12, 16, 20],
        focusFingers: ['thumb', 'index', 'middle', 'ring', 'pinky'],
        check: {
          fingers: { thumb: 'extended', index: 'extended', middle: 'extended', ring: 'extended', pinky: 'extended' },
          orientation: 'up',
        },
      },
      {
        title: 'Wave palm side to side',
        instruction: 'Keep your wrist (#0) relaxed and sweep your open hand smoothly left and right.',
        highlightLandmarks: [0, 8, 12, 16, 20],
        focusFingers: ['index', 'middle', 'ring', 'pinky'],
        motionCue: 'wave-x',
        check: {
          fingers: { index: 'extended', middle: 'extended', ring: 'extended', pinky: 'extended' },
          requireMotion: true,
        },
      },
    ]),
  },
  'Thank you': {
    label: 'Thank you',
    category: 'word',
    isDynamic: true,
    handsRequired: 1,
    summary: 'Flat open hand starting near chin, moving smoothly forward and downward.',
    steps: makeAslStaticSteps('Thank you', [
      {
        title: 'Hold fingers straight and together',
        instruction: 'Keep index (#8), middle (#12), ring (#16), and pinky (#20) straight and close together.',
        highlightLandmarks: [8, 12, 16, 20],
        connectorPairs: [[8, 12], [12, 16]],
        focusFingers: ['index', 'middle', 'ring', 'pinky'],
        check: {
          fingers: { index: 'extended', middle: 'extended', ring: 'extended', pinky: 'extended' },
        },
      },
      {
        title: 'Move palm smoothly forward & down',
        instruction: 'Glide your wrist (#0) and open fingertips outward toward the listener.',
        highlightLandmarks: [0, 8, 12],
        focusFingers: ['index', 'middle'],
        motionCue: 'forward-down',
        check: {
          fingers: { index: 'extended', middle: 'extended', ring: 'extended', pinky: 'extended' },
          requireMotion: true,
        },
      },
    ]),
  },
  Yes: {
    label: 'Yes',
    category: 'word',
    isDynamic: true,
    handsRequired: 1,
    summary: 'Closed S-fist nodding up and down from the wrist like a nodding head.',
    steps: makeAslStaticSteps('Yes', [
      {
        title: 'Form a closed fist',
        instruction: 'Curl index (#8), middle (#12), ring (#16), and pinky (#20) tightly into the palm with thumb (#4) across front.',
        highlightLandmarks: [4, 8, 12, 16, 20],
        focusFingers: ['thumb', 'index', 'middle', 'ring', 'pinky'],
        check: {
          fingers: { index: 'curled', middle: 'curled', ring: 'curled', pinky: 'curled' },
        },
      },
      {
        title: 'Nod fist up and down',
        instruction: 'Pivot smoothly at the wrist (#0) up and down twice.',
        highlightLandmarks: [0, 5, 9, 13],
        motionCue: 'nod-y',
        check: {
          fingers: { index: 'curled', middle: 'curled', ring: 'curled', pinky: 'curled' },
          requireMotion: true,
        },
      },
    ]),
  },
  No: {
    label: 'No',
    category: 'word',
    isDynamic: true,
    handsRequired: 1,
    summary: 'Index and middle fingers tap closed against the thumb tip.',
    steps: makeAslStaticSteps('No', [
      {
        title: 'Curl ring & pinky fingers',
        instruction: 'Tuck ring (#16) and pinky (#20) down while keeping thumb (#4), index (#8), and middle (#12) ready.',
        highlightLandmarks: [4, 8, 12, 16, 20],
        focusFingers: ['ring', 'pinky'],
        check: {
          fingers: { ring: 'curled', pinky: 'curled' },
        },
      },
      {
        title: 'Tap index & middle onto thumb tip',
        instruction: 'Bring index tip (#8) and middle tip (#12) down to pinch against thumb tip (#4) repeatedly.',
        highlightLandmarks: [4, 8, 12],
        connectorPairs: [[4, 8], [4, 12]],
        focusFingers: ['thumb', 'index', 'middle'],
        motionCue: 'pinch-tap',
        check: {
          fingers: { ring: 'curled', pinky: 'curled' },
          requireMotion: true,
        },
      },
    ]),
  },
  Please: {
    label: 'Please',
    category: 'word',
    isDynamic: true,
    handsRequired: 1,
    summary: 'Flat open palm circling smoothly over your chest.',
    steps: makeAslStaticSteps('Please', [
      {
        title: 'Flatten all four fingers',
        instruction: 'Extend index (#8), middle (#12), ring (#16), and pinky (#20) flat with thumb (#4) relaxed.',
        highlightLandmarks: [4, 8, 12, 16, 20],
        focusFingers: ['index', 'middle', 'ring', 'pinky'],
        check: {
          fingers: { index: 'extended', middle: 'extended', ring: 'extended', pinky: 'extended' },
        },
      },
      {
        title: 'Trace a smooth circle',
        instruction: 'Keep your palm flat and guide wrist (#0) and palm center (#9) in a gentle circular motion.',
        highlightLandmarks: [0, 9, 12],
        motionCue: 'circle',
        check: {
          fingers: { index: 'extended', middle: 'extended', ring: 'extended', pinky: 'extended' },
          requireMotion: true,
        },
      },
    ]),
  },
  Help: {
    label: 'Help',
    category: 'word',
    isDynamic: true,
    handsRequired: 2,
    summary: 'Thumbs-up fist resting on your open supporting palm, lifting upward together.',
    steps: makeAslStaticSteps('Help', [
      {
        title: 'Bring both hands into frame',
        instruction: 'Make a thumbs-up fist on your primary hand (#4 up, #8–#20 curled) and hold your second palm open underneath.',
        highlightLandmarks: [4, 8, 12, 16, 20],
        secondaryLandmarks: [0, 8, 12, 16, 20],
        focusFingers: ['thumb'],
        check: {
          requireTwoHands: true,
          fingers: { thumb: 'extended', index: 'curled', middle: 'curled', ring: 'curled', pinky: 'curled' },
        },
      },
      {
        title: 'Lift both hands upward',
        instruction: 'Keep your fist resting on the flat support palm and raise both wrists (#0) smoothly upward.',
        highlightLandmarks: [0, 4],
        secondaryLandmarks: [0, 9],
        motionCue: 'lift-up',
        check: {
          requireTwoHands: true,
          requireMotion: true,
        },
      },
    ]),
  },
  A: {
    label: 'A',
    category: 'letter',
    isDynamic: false,
    handsRequired: 1,
    summary: 'Closed fist with the thumb resting upright along the side of the index finger.',
    steps: makeAslStaticSteps('A', [
      {
        title: 'Curl all four fingers into a fist',
        instruction: 'Fold index (#8), middle (#12), ring (#16), and pinky (#20) down into the palm.',
        highlightLandmarks: [8, 12, 16, 20],
        focusFingers: ['index', 'middle', 'ring', 'pinky'],
        check: {
          fingers: { index: 'curled', middle: 'curled', ring: 'curled', pinky: 'curled' },
        },
      },
      {
        title: 'Rest thumb upright along index side',
        instruction: 'Keep thumb tip (#4) straight beside the index knuckle (#5–#6) rather than tucked in front.',
        highlightLandmarks: [2, 3, 4, 5],
        connectorPairs: [[4, 6]],
        focusFingers: ['thumb'],
        check: {
          fingers: { thumb: 'extended', index: 'curled', middle: 'curled', ring: 'curled', pinky: 'curled' },
        },
      },
    ]),
  },
  B: {
    label: 'B',
    category: 'letter',
    isDynamic: false,
    handsRequired: 1,
    summary: 'Four fingers straight up pressed together with the thumb tucked across the palm.',
    steps: makeAslStaticSteps('B', [
      {
        title: 'Extend four fingers straight up',
        instruction: 'Lift index (#8), middle (#12), ring (#16), and pinky (#20) upright and press them together.',
        highlightLandmarks: [8, 12, 16, 20],
        connectorPairs: [[8, 12], [12, 16], [16, 20]],
        focusFingers: ['index', 'middle', 'ring', 'pinky'],
        check: {
          fingers: { index: 'extended', middle: 'extended', ring: 'extended', pinky: 'extended' },
          spreadPair: { pair: [8, 12], mode: 'together' },
          orientation: 'up',
        },
      },
      {
        title: 'Tuck thumb across your palm',
        instruction: 'Fold thumb tip (#4) inward across the center of the palm (#9).',
        highlightLandmarks: [3, 4, 9],
        connectorPairs: [[4, 9]],
        focusFingers: ['thumb'],
        check: {
          fingers: { thumb: 'curled', index: 'extended', middle: 'extended', ring: 'extended', pinky: 'extended' },
          orientation: 'up',
        },
      },
    ]),
  },
  C: {
    label: 'C',
    category: 'letter',
    isDynamic: false,
    handsRequired: 1,
    summary: 'All four fingers and thumb curved cleanly into a C-shaped crescent.',
    steps: makeAslStaticSteps('C', [
      {
        title: 'Curve fingers halfway forward',
        instruction: 'Arc index (#8), middle (#12), ring (#16), and pinky (#20) together without closing into a fist.',
        highlightLandmarks: [6, 8, 10, 12, 14, 16],
        focusFingers: ['index', 'middle', 'ring', 'pinky'],
        check: {
          fingers: { index: 'curved', middle: 'curved' },
        },
      },
      {
        title: 'Opposing thumb forms open C gap',
        instruction: 'Curve thumb tip (#4) opposite index tip (#8), leaving a clear gap between #4 and #8.',
        highlightLandmarks: [4, 8, 12],
        connectorPairs: [[4, 8]],
        focusFingers: ['thumb', 'index'],
        check: {
          fingers: { index: 'curved', middle: 'curved', ring: 'curved' },
        },
      },
    ]),
  },
  D: {
    label: 'D',
    category: 'letter',
    isDynamic: false,
    handsRequired: 1,
    summary: 'Index finger points straight up while thumb touches curled middle, ring, and pinky tips.',
    steps: makeAslStaticSteps('D', [
      {
        title: 'Point index finger straight up',
        instruction: 'Extend index finger (#5–#8) vertically upward.',
        highlightLandmarks: [5, 6, 7, 8],
        focusFingers: ['index'],
        check: {
          fingers: { index: 'extended' },
          orientation: 'up',
        },
      },
      {
        title: 'Form circle with thumb & middle finger',
        instruction: 'Curl middle (#12), ring (#16), and pinky (#20) so middle tip (#12) meets thumb tip (#4).',
        highlightLandmarks: [4, 12, 16, 20],
        connectorPairs: [[4, 12]],
        focusFingers: ['thumb', 'middle', 'ring', 'pinky'],
        check: {
          fingers: { index: 'extended', middle: 'curled', ring: 'curled', pinky: 'curled' },
        },
      },
    ]),
  },
  E: {
    label: 'E',
    category: 'letter',
    isDynamic: false,
    handsRequired: 1,
    summary: 'All four fingertips tightly curled down to rest on top of the tucked thumb.',
    steps: makeAslStaticSteps('E', [
      {
        title: 'Tuck thumb horizontally across palm',
        instruction: 'Fold thumb tip (#4) snugly beneath the knuckles inside the palm.',
        highlightLandmarks: [2, 3, 4],
        focusFingers: ['thumb'],
        check: {
          fingers: { thumb: 'curled' },
        },
      },
      {
        title: 'Curl all four fingertips onto thumb',
        instruction: 'Bend index (#8), middle (#12), ring (#16), and pinky (#20) down to touch the tucked thumb.',
        highlightLandmarks: [4, 8, 12, 16, 20],
        connectorPairs: [[4, 8], [4, 12]],
        focusFingers: ['index', 'middle', 'ring', 'pinky'],
        check: {
          fingers: { thumb: 'curled', index: 'curled', middle: 'curled', ring: 'curled', pinky: 'curled' },
        },
      },
    ]),
  },
  F: {
    label: 'F',
    category: 'letter',
    isDynamic: false,
    handsRequired: 1,
    summary: 'Thumb and index tips pinch into an OK ring while middle, ring, and pinky stand straight up.',
    steps: makeAslStaticSteps('F', [
      {
        title: 'Pinch thumb & index tips together',
        instruction: 'Touch thumb tip (#4) directly to index tip (#8) to form a clear closed ring.',
        highlightLandmarks: [3, 4, 7, 8],
        connectorPairs: [[4, 8]],
        focusFingers: ['thumb', 'index'],
        check: {
          pinchPairs: [[4, 8]],
        },
      },
      {
        title: 'Raise middle, ring & pinky straight up',
        instruction: 'Extend middle (#12), ring (#16), and pinky (#20) upward and slightly fanned.',
        highlightLandmarks: [12, 16, 20],
        focusFingers: ['middle', 'ring', 'pinky'],
        check: {
          pinchPairs: [[4, 8]],
          fingers: { middle: 'extended', ring: 'extended', pinky: 'extended' },
        },
      },
    ]),
  },
  G: {
    label: 'G',
    category: 'letter',
    isDynamic: false,
    handsRequired: 1,
    summary: 'Index finger and thumb point sideways parallel to each other.',
    steps: makeAslStaticSteps('G', [
      {
        title: 'Extend index & curl remaining three',
        instruction: 'Straighten index (#8) while curling middle (#12), ring (#16), and pinky (#20).',
        highlightLandmarks: [4, 8, 12, 16, 20],
        focusFingers: ['thumb', 'index'],
        check: {
          fingers: { index: 'extended', middle: 'curled', ring: 'curled', pinky: 'curled' },
        },
      },
      {
        title: 'Turn hand sideways',
        instruction: 'Rotate wrist (#0) so index tip (#8) and thumb tip (#4) point horizontally sideways.',
        highlightLandmarks: [0, 4, 8],
        connectorPairs: [[4, 8]],
        focusFingers: ['thumb', 'index'],
        check: {
          fingers: { index: 'extended', middle: 'curled', ring: 'curled', pinky: 'curled' },
          orientation: 'side',
        },
      },
    ]),
  },
  H: {
    label: 'H',
    category: 'letter',
    isDynamic: false,
    handsRequired: 1,
    summary: 'Index and middle fingers extended together pointing sideways.',
    steps: makeAslStaticSteps('H', [
      {
        title: 'Extend index & middle together',
        instruction: 'Straighten index (#8) and middle (#12) side-by-side while curling ring (#16) and pinky (#20).',
        highlightLandmarks: [8, 12, 16, 20],
        connectorPairs: [[8, 12]],
        focusFingers: ['index', 'middle'],
        check: {
          fingers: { index: 'extended', middle: 'extended', ring: 'curled', pinky: 'curled' },
        },
      },
      {
        title: 'Point both fingers sideways',
        instruction: 'Rotate wrist (#0) horizontally so index (#8) and middle (#12) point cleanly to the side.',
        highlightLandmarks: [0, 8, 12],
        focusFingers: ['index', 'middle'],
        check: {
          fingers: { index: 'extended', middle: 'extended', ring: 'curled', pinky: 'curled' },
          orientation: 'side',
        },
      },
    ]),
  },
  I: {
    label: 'I',
    category: 'letter',
    isDynamic: false,
    handsRequired: 1,
    summary: 'Closed fist with only the pinky finger extended straight upward.',
    steps: makeAslStaticSteps('I', [
      {
        title: 'Curl thumb, index, middle & ring',
        instruction: 'Fold index (#8), middle (#12), and ring (#16) into a fist with thumb (#4) across front.',
        highlightLandmarks: [4, 8, 12, 16],
        focusFingers: ['index', 'middle', 'ring'],
        check: {
          fingers: { index: 'curled', middle: 'curled', ring: 'curled' },
        },
      },
      {
        title: 'Raise pinky finger straight up',
        instruction: 'Extend pinky (#17–#20) straight upward as high as comfortable.',
        highlightLandmarks: [17, 18, 19, 20],
        focusFingers: ['pinky'],
        check: {
          fingers: { index: 'curled', middle: 'curled', ring: 'curled', pinky: 'extended' },
        },
      },
    ]),
  },
  J: {
    label: 'J',
    category: 'letter',
    isDynamic: true,
    handsRequired: 1,
    summary: 'Start from letter I (pinky up) and sweep downward into a hooked J curve.',
    steps: makeAslStaticSteps('J', [
      {
        title: 'Start with pinky extended (I pose)',
        instruction: 'Extend pinky (#20) straight up and curl index (#8), middle (#12), and ring (#16).',
        highlightLandmarks: [17, 18, 19, 20],
        focusFingers: ['pinky'],
        check: {
          fingers: { index: 'curled', middle: 'curled', ring: 'curled', pinky: 'extended' },
        },
      },
      {
        title: 'Trace a downward J hook',
        instruction: 'Guide pinky tip (#20) and wrist (#0) downward then curve sideways upward like the letter J.',
        highlightLandmarks: [0, 20],
        focusFingers: ['pinky'],
        motionCue: 'j-hook',
        check: {
          fingers: { index: 'curled', middle: 'curled', ring: 'curled', pinky: 'extended' },
          requireMotion: true,
        },
      },
    ]),
  },
  K: {
    label: 'K',
    category: 'letter',
    isDynamic: false,
    handsRequired: 1,
    summary: 'Index and middle fingers raised in a V with thumb tucked up between them.',
    steps: makeAslStaticSteps('K', [
      {
        title: 'Raise index & middle in a V',
        instruction: 'Extend index (#8) and middle (#12) slightly apart while curling ring (#16) and pinky (#20).',
        highlightLandmarks: [8, 12, 16, 20],
        focusFingers: ['index', 'middle'],
        check: {
          fingers: { index: 'extended', middle: 'extended', ring: 'curled', pinky: 'curled' },
        },
      },
      {
        title: 'Place thumb tip against middle base',
        instruction: 'Rest thumb tip (#4) right between index (#5) and middle (#10) joints.',
        highlightLandmarks: [4, 5, 10],
        connectorPairs: [[4, 10]],
        focusFingers: ['thumb', 'index', 'middle'],
        check: {
          fingers: { thumb: 'extended', index: 'extended', middle: 'extended', ring: 'curled', pinky: 'curled' },
        },
      },
    ]),
  },
  L: {
    label: 'L',
    category: 'letter',
    isDynamic: false,
    handsRequired: 1,
    summary: 'Index finger straight up and thumb extended out sideways at a 90° L angle.',
    steps: makeAslStaticSteps('L', [
      {
        title: 'Extend thumb & index in a 90° L',
        instruction: 'Point index tip (#8) straight up and stretch thumb tip (#4) horizontally outward.',
        highlightLandmarks: [2, 4, 5, 8],
        connectorPairs: [[4, 8]],
        focusFingers: ['thumb', 'index'],
        check: {
          fingers: { thumb: 'extended', index: 'extended' },
          orientation: 'up',
        },
      },
      {
        title: 'Curl middle, ring & pinky tightly',
        instruction: 'Tuck middle (#12), ring (#16), and pinky (#20) down into the palm.',
        highlightLandmarks: [12, 16, 20],
        focusFingers: ['middle', 'ring', 'pinky'],
        check: {
          fingers: { thumb: 'extended', index: 'extended', middle: 'curled', ring: 'curled', pinky: 'curled' },
          orientation: 'up',
        },
      },
    ]),
  },
  M: {
    label: 'M',
    category: 'letter',
    isDynamic: false,
    handsRequired: 1,
    summary: 'Closed fist with the thumb tucked beneath the first three fingers (index, middle, ring).',
    steps: makeAslStaticSteps('M', [
      {
        title: 'Tuck thumb deep under three fingers',
        instruction: 'Slide thumb tip (#4) across palm beneath index (#5), middle (#9), and ring (#13) knuckles.',
        highlightLandmarks: [4, 13, 17],
        connectorPairs: [[4, 13]],
        focusFingers: ['thumb'],
        check: {
          fingers: { thumb: 'curled' },
        },
      },
      {
        title: 'Fold fingers over tucked thumb',
        instruction: 'Curl index (#8), middle (#12), ring (#16), and pinky (#20) down over thumb (#4).',
        highlightLandmarks: [4, 8, 12, 16, 20],
        focusFingers: ['index', 'middle', 'ring'],
        check: {
          fingers: { thumb: 'curled', index: 'curled', middle: 'curled', ring: 'curled', pinky: 'curled' },
        },
      },
    ]),
  },
  N: {
    label: 'N',
    category: 'letter',
    isDynamic: false,
    handsRequired: 1,
    summary: 'Closed fist with thumb tucked between middle and ring fingers.',
    steps: makeAslStaticSteps('N', [
      {
        title: 'Tuck thumb under index & middle',
        instruction: 'Place thumb tip (#4) beneath index (#5) and middle (#9) fingers.',
        highlightLandmarks: [4, 9, 13],
        connectorPairs: [[4, 9]],
        focusFingers: ['thumb'],
        check: {
          fingers: { thumb: 'curled' },
        },
      },
      {
        title: 'Close fist cleanly around thumb',
        instruction: 'Fold index (#8), middle (#12), ring (#16), and pinky (#20) down into the palm.',
        highlightLandmarks: [4, 8, 12, 16, 20],
        focusFingers: ['index', 'middle'],
        check: {
          fingers: { thumb: 'curled', index: 'curled', middle: 'curled', ring: 'curled', pinky: 'curled' },
        },
      },
    ]),
  },
  O: {
    label: 'O',
    category: 'letter',
    isDynamic: false,
    handsRequired: 1,
    summary: 'All fingertips curved forward to touch the thumb tip in a clean O ring.',
    steps: makeAslStaticSteps('O', [
      {
        title: 'Curve all four fingers forward',
        instruction: 'Arc index (#8), middle (#12), ring (#16), and pinky (#20) together into a rounded curve.',
        highlightLandmarks: [6, 8, 10, 12, 14, 16],
        focusFingers: ['index', 'middle', 'ring', 'pinky'],
        check: {
          fingers: { index: 'curved', middle: 'curved' },
        },
      },
      {
        title: 'Touch thumb tip to fingertips',
        instruction: 'Bring thumb tip (#4) to meet index tip (#8) and middle tip (#12) to close the O circle.',
        highlightLandmarks: [4, 8, 12],
        connectorPairs: [[4, 8]],
        focusFingers: ['thumb', 'index'],
        check: {
          pinchPairs: [[4, 8]],
        },
      },
    ]),
  },
  P: {
    label: 'P',
    category: 'letter',
    isDynamic: false,
    handsRequired: 1,
    summary: 'Same finger shape as K (index, middle, thumb between), angled downward.',
    steps: makeAslStaticSteps('P', [
      {
        title: 'Form K handshape',
        instruction: 'Extend index (#8) and middle (#12) with thumb (#4) resting between them; curl #16 and #20.',
        highlightLandmarks: [4, 8, 12, 16, 20],
        focusFingers: ['thumb', 'index', 'middle'],
        check: {
          fingers: { index: 'extended', middle: 'extended', ring: 'curled', pinky: 'curled' },
        },
      },
      {
        title: 'Angle hand downward',
        instruction: 'Tilt wrist (#0) down so index (#8) and middle (#12) point toward the floor.',
        highlightLandmarks: [0, 8, 12],
        focusFingers: ['index', 'middle'],
        check: {
          fingers: { index: 'extended', middle: 'extended', ring: 'curled', pinky: 'curled' },
          orientation: 'down',
        },
      },
    ]),
  },
  Q: {
    label: 'Q',
    category: 'letter',
    isDynamic: false,
    handsRequired: 1,
    summary: 'Index finger and thumb pointing downward toward the floor (downward G).',
    steps: makeAslStaticSteps('Q', [
      {
        title: 'Extend index & thumb, curl others',
        instruction: 'Extend index (#8) and thumb (#4) while curling middle (#12), ring (#16), and pinky (#20).',
        highlightLandmarks: [4, 8, 12, 16, 20],
        focusFingers: ['thumb', 'index'],
        check: {
          fingers: { index: 'extended', middle: 'curled', ring: 'curled', pinky: 'curled' },
        },
      },
      {
        title: 'Point fingertips downward',
        instruction: 'Rotate wrist (#0) so index tip (#8) and thumb tip (#4) point straight down.',
        highlightLandmarks: [0, 4, 8],
        connectorPairs: [[4, 8]],
        focusFingers: ['thumb', 'index'],
        check: {
          fingers: { index: 'extended', middle: 'curled', ring: 'curled', pinky: 'curled' },
          orientation: 'down',
        },
      },
    ]),
  },
  R: {
    label: 'R',
    category: 'letter',
    isDynamic: false,
    handsRequired: 1,
    summary: 'Index and middle fingers raised upward and crossed tightly over each other.',
    steps: makeAslStaticSteps('R', [
      {
        title: 'Raise index & middle fingers',
        instruction: 'Lift index (#8) and middle (#12) upright while curling ring (#16) and pinky (#20).',
        highlightLandmarks: [8, 12, 16, 20],
        focusFingers: ['index', 'middle'],
        check: {
          fingers: { index: 'extended', middle: 'extended', ring: 'curled', pinky: 'curled' },
        },
      },
      {
        title: 'Cross middle finger behind index',
        instruction: 'Tightly cross index tip (#8) and middle tip (#12) together.',
        highlightLandmarks: [7, 8, 11, 12],
        connectorPairs: [[8, 12]],
        focusFingers: ['index', 'middle'],
        check: {
          fingers: { index: 'extended', middle: 'extended', ring: 'curled', pinky: 'curled' },
          spreadPair: { pair: [8, 12], mode: 'together' },
        },
      },
    ]),
  },
  S: {
    label: 'S',
    category: 'letter',
    isDynamic: false,
    handsRequired: 1,
    summary: 'Tight closed fist with the thumb wrapped firmly across the front of the fingers.',
    steps: makeAslStaticSteps('S', [
      {
        title: 'Close all four fingers tightly',
        instruction: 'Curl index (#8), middle (#12), ring (#16), and pinky (#20) snugly into a fist.',
        highlightLandmarks: [8, 12, 16, 20],
        focusFingers: ['index', 'middle', 'ring', 'pinky'],
        check: {
          fingers: { index: 'curled', middle: 'curled', ring: 'curled', pinky: 'curled' },
        },
      },
      {
        title: 'Wrap thumb across front of knuckles',
        instruction: 'Cross thumb tip (#4) horizontally in front of index (#6) and middle (#10) fingers.',
        highlightLandmarks: [3, 4, 6, 10],
        connectorPairs: [[4, 10]],
        focusFingers: ['thumb'],
        check: {
          fingers: { thumb: 'curled', index: 'curled', middle: 'curled', ring: 'curled', pinky: 'curled' },
        },
      },
    ]),
  },
  T: {
    label: 'T',
    category: 'letter',
    isDynamic: false,
    handsRequired: 1,
    summary: 'Closed fist with the thumb tucked under the index finger only.',
    steps: makeAslStaticSteps('T', [
      {
        title: 'Place thumb between index & middle',
        instruction: 'Tuck thumb tip (#4) right beside index base (#5–#6) and middle knuckle (#9).',
        highlightLandmarks: [4, 5, 6, 9],
        connectorPairs: [[4, 6]],
        focusFingers: ['thumb', 'index'],
        check: {
          fingers: { thumb: 'curled' },
        },
      },
      {
        title: 'Fold index & other fingers into fist',
        instruction: 'Curl index (#8), middle (#12), ring (#16), and pinky (#20) down over the tucked thumb.',
        highlightLandmarks: [4, 8, 12, 16, 20],
        focusFingers: ['index', 'middle', 'ring', 'pinky'],
        check: {
          fingers: { thumb: 'curled', index: 'curled', middle: 'curled', ring: 'curled', pinky: 'curled' },
        },
      },
    ]),
  },
  U: {
    label: 'U',
    category: 'letter',
    isDynamic: false,
    handsRequired: 1,
    summary: 'Index and middle fingers straight up pressed closely together (no V gap).',
    steps: makeAslStaticSteps('U', [
      {
        title: 'Extend index & middle straight up',
        instruction: 'Lift index (#8) and middle (#12) straight up while curling ring (#16), pinky (#20), and thumb (#4).',
        highlightLandmarks: [8, 12, 16, 20],
        focusFingers: ['index', 'middle'],
        check: {
          fingers: { index: 'extended', middle: 'extended', ring: 'curled', pinky: 'curled' },
          orientation: 'up',
        },
      },
      {
        title: 'Press index & middle tightly together',
        instruction: 'Close the gap so index tip (#8) and middle tip (#12) touch side-by-side.',
        highlightLandmarks: [7, 8, 11, 12],
        connectorPairs: [[8, 12]],
        focusFingers: ['index', 'middle'],
        check: {
          fingers: { index: 'extended', middle: 'extended', ring: 'curled', pinky: 'curled' },
          spreadPair: { pair: [8, 12], mode: 'together' },
          orientation: 'up',
        },
      },
    ]),
  },
  V: {
    label: 'V',
    category: 'letter',
    isDynamic: false,
    handsRequired: 1,
    summary: 'Index and middle fingers extended upward and spread apart in a clear V shape.',
    steps: makeAslStaticSteps('V', [
      {
        title: 'Curl thumb, ring & pinky',
        instruction: 'Hold ring (#16) and pinky (#20) curled down with thumb (#4) resting over them.',
        highlightLandmarks: [4, 16, 20],
        focusFingers: ['ring', 'pinky'],
        check: {
          fingers: { ring: 'curled', pinky: 'curled' },
        },
      },
      {
        title: 'Spread index & middle into a wide V',
        instruction: 'Lift index (#8) and middle (#12) straight up and spread their tips clearly apart.',
        highlightLandmarks: [5, 8, 9, 12],
        connectorPairs: [[8, 12]],
        focusFingers: ['index', 'middle'],
        check: {
          fingers: { index: 'extended', middle: 'extended', ring: 'curled', pinky: 'curled' },
          spreadPair: { pair: [8, 12], mode: 'apart' },
          orientation: 'up',
        },
      },
    ]),
  },
  W: {
    label: 'W',
    category: 'letter',
    isDynamic: false,
    handsRequired: 1,
    summary: 'Index, middle, and ring fingers raised and fanned apart; thumb holds pinky down.',
    steps: makeAslStaticSteps('W', [
      {
        title: 'Hold pinky down with thumb',
        instruction: 'Curl pinky tip (#20) down and rest thumb tip (#4) over it.',
        highlightLandmarks: [4, 20],
        connectorPairs: [[4, 20]],
        focusFingers: ['thumb', 'pinky'],
        check: {
          fingers: { pinky: 'curled' },
        },
      },
      {
        title: 'Raise & fan index, middle, and ring',
        instruction: 'Extend index (#8), middle (#12), and ring (#16) straight upward with small gaps between them.',
        highlightLandmarks: [8, 12, 16],
        focusFingers: ['index', 'middle', 'ring'],
        check: {
          fingers: { index: 'extended', middle: 'extended', ring: 'extended', pinky: 'curled' },
          orientation: 'up',
        },
      },
    ]),
  },
  X: {
    label: 'X',
    category: 'letter',
    isDynamic: false,
    handsRequired: 1,
    summary: 'Index finger bent into a hook shape while all other fingers stay closed in a fist.',
    steps: makeAslStaticSteps('X', [
      {
        title: 'Curl middle, ring & pinky into fist',
        instruction: 'Keep middle (#12), ring (#16), pinky (#20), and thumb (#4) folded tightly.',
        highlightLandmarks: [4, 12, 16, 20],
        focusFingers: ['middle', 'ring', 'pinky'],
        check: {
          fingers: { middle: 'curled', ring: 'curled', pinky: 'curled' },
        },
      },
      {
        title: 'Hook index finger halfway',
        instruction: 'Bend index finger at joints #6 and #7 so index tip (#8) forms a distinct hook.',
        highlightLandmarks: [5, 6, 7, 8],
        focusFingers: ['index'],
        check: {
          fingers: { index: 'curved', middle: 'curled', ring: 'curled', pinky: 'curled' },
        },
      },
    ]),
  },
  Y: {
    label: 'Y',
    category: 'letter',
    isDynamic: false,
    handsRequired: 1,
    summary: 'Thumb and pinky stretched wide outward while the middle three fingers curl down.',
    steps: makeAslStaticSteps('Y', [
      {
        title: 'Curl index, middle & ring into palm',
        instruction: 'Fold index (#8), middle (#12), and ring (#16) down snugly into the palm.',
        highlightLandmarks: [8, 12, 16],
        focusFingers: ['index', 'middle', 'ring'],
        check: {
          fingers: { index: 'curled', middle: 'curled', ring: 'curled' },
        },
      },
      {
        title: 'Stretch thumb & pinky wide apart',
        instruction: 'Extend thumb tip (#4) and pinky tip (#20) outward in opposite directions.',
        highlightLandmarks: [2, 4, 17, 20],
        connectorPairs: [[4, 20]],
        focusFingers: ['thumb', 'pinky'],
        check: {
          fingers: { thumb: 'extended', index: 'curled', middle: 'curled', ring: 'curled', pinky: 'extended' },
        },
      },
    ]),
  },
  Z: {
    label: 'Z',
    category: 'letter',
    isDynamic: true,
    handsRequired: 1,
    summary: 'Index finger extended tracing a sharp 3-stroke Z zig-zag in the air.',
    steps: makeAslStaticSteps('Z', [
      {
        title: 'Point index finger upright',
        instruction: 'Extend index (#5–#8) straight while curling middle (#12), ring (#16), and pinky (#20).',
        highlightLandmarks: [5, 6, 7, 8],
        focusFingers: ['index'],
        check: {
          fingers: { index: 'extended', middle: 'curled', ring: 'curled', pinky: 'curled' },
        },
      },
      {
        title: 'Trace a Z zig-zag in the air',
        instruction: 'Move index tip (#8) right, then diagonally down-left, then right across the bottom.',
        highlightLandmarks: [0, 8],
        focusFingers: ['index'],
        motionCue: 'z-zigzag',
        check: {
          fingers: { index: 'extended', middle: 'curled', ring: 'curled', pinky: 'curled' },
          requireMotion: true,
        },
      },
    ]),
  },
};

// Draft Indian Sign Language (ISL) walkthrough catalog (all 32 entries start unreviewed until confirmed by a fluent Deaf ISL signer)
const ISL_WALKTHROUGH_MAP: Record<string, Omit<SignWalkthrough, 'language'>> = {
  Hello: {
    label: 'Hello',
    category: 'word',
    isDynamic: false,
    handsRequired: 2,
    summary: 'ISL Namaste greeting: both flat palms brought closely together upright at chest level.',
    steps: makeAslStaticSteps('isl-hello', [
      {
        title: 'Open both hands flat upright',
        instruction: 'Extend all fingers (#8, #12, #16, #20) on both hands facing each other.',
        highlightLandmarks: [4, 8, 12, 16, 20],
        secondaryLandmarks: [4, 8, 12, 16, 20],
        focusFingers: ['index', 'middle', 'ring', 'pinky'],
        motionCue: 'palms-together',
        check: {
          requireTwoHands: true,
          fingers: { index: 'extended', middle: 'extended', ring: 'extended', pinky: 'extended' },
        },
      },
      {
        title: 'Bring both palms close together',
        instruction: 'Align wrists (#0) and fingertips (#8, #12) gently together in Namaste greeting posture.',
        highlightLandmarks: [0, 8, 12],
        secondaryLandmarks: [0, 8, 12],
        crossHandPairs: [[8, 8], [0, 0]],
        motionCue: 'palms-together',
        check: {
          requireTwoHands: true,
          fingers: { index: 'extended', middle: 'extended', ring: 'extended', pinky: 'extended' },
        },
      },
    ]),
  },
  'Thank you': {
    label: 'Thank you',
    category: 'word',
    isDynamic: true,
    handsRequired: 1,
    summary: 'ISL Thank you: flat open hand starts near chin and glides smoothly forward and slightly down.',
    steps: makeAslStaticSteps('isl-thank-you', [
      {
        title: 'Hold fingers straight together near chin',
        instruction: 'Keep index (#8), middle (#12), ring (#16), and pinky (#20) straight and close together.',
        highlightLandmarks: [8, 12, 16, 20],
        connectorPairs: [[8, 12], [12, 16]],
        focusFingers: ['index', 'middle', 'ring', 'pinky'],
        check: {
          fingers: { index: 'extended', middle: 'extended', ring: 'extended', pinky: 'extended' },
        },
      },
      {
        title: 'Glide palm forward & down',
        instruction: 'Move wrist (#0) and flat palm smoothly forward toward the person you are thanking.',
        highlightLandmarks: [0, 8, 12],
        focusFingers: ['index', 'middle'],
        motionCue: 'forward-down',
        check: {
          fingers: { index: 'extended', middle: 'extended', ring: 'extended', pinky: 'extended' },
          requireMotion: true,
        },
      },
    ]),
  },
  Yes: {
    label: 'Yes',
    category: 'word',
    isDynamic: true,
    handsRequired: 1,
    summary: 'ISL Yes: closed fist nodding smoothly up and down from the wrist.',
    steps: makeAslStaticSteps('isl-yes', [
      {
        title: 'Close fingers into a relaxed fist',
        instruction: 'Curl index (#8), middle (#12), ring (#16), and pinky (#20) cleanly into the palm.',
        highlightLandmarks: [4, 8, 12, 16, 20],
        focusFingers: ['index', 'middle', 'ring', 'pinky'],
        check: {
          fingers: { index: 'curled', middle: 'curled', ring: 'curled', pinky: 'curled' },
        },
      },
      {
        title: 'Nod wrist up and down',
        instruction: 'Pivot your wrist (#0) smoothly up and down twice.',
        highlightLandmarks: [0, 5, 9, 13],
        motionCue: 'nod-y',
        check: {
          fingers: { index: 'curled', middle: 'curled', ring: 'curled', pinky: 'curled' },
          requireMotion: true,
        },
      },
    ]),
  },
  No: {
    label: 'No',
    category: 'word',
    isDynamic: true,
    handsRequired: 1,
    summary: 'ISL No: upright index finger wagging briskly side to side in negation.',
    steps: makeAslStaticSteps('isl-no', [
      {
        title: 'Raise index finger upright',
        instruction: 'Extend index (#8) straight up while curling middle (#12), ring (#16), and pinky (#20).',
        highlightLandmarks: [5, 6, 7, 8],
        focusFingers: ['index'],
        check: {
          fingers: { index: 'extended', middle: 'curled', ring: 'curled', pinky: 'curled' },
        },
      },
      {
        title: 'Wag index finger side to side',
        instruction: 'Sweep index tip (#8) and wrist (#0) smoothly left and right.',
        highlightLandmarks: [0, 8],
        focusFingers: ['index'],
        motionCue: 'wave-x',
        check: {
          fingers: { index: 'extended', middle: 'curled', ring: 'curled', pinky: 'curled' },
          requireMotion: true,
        },
      },
    ]),
  },
  Please: {
    label: 'Please',
    category: 'word',
    isDynamic: true,
    handsRequired: 2,
    summary: 'ISL Please: both flat palms pressed together at chest level with a gentle forward nod.',
    steps: makeAslStaticSteps('isl-please', [
      {
        title: 'Bring both flat palms together',
        instruction: 'Open all fingers (#8–#20) on both hands and align palms neatly facing each other.',
        highlightLandmarks: [4, 8, 12, 16, 20],
        secondaryLandmarks: [4, 8, 12, 16, 20],
        crossHandPairs: [[8, 8], [12, 12]],
        motionCue: 'palms-together',
        check: {
          requireTwoHands: true,
          fingers: { index: 'extended', middle: 'extended', ring: 'extended', pinky: 'extended' },
        },
      },
      {
        title: 'Tilt gently forward & back',
        instruction: 'Keep both wrists (#0) together and rock fingertips gently forward in polite request.',
        highlightLandmarks: [0, 8, 12],
        secondaryLandmarks: [0, 8, 12],
        motionCue: 'forward-down',
        check: {
          requireTwoHands: true,
          requireMotion: true,
        },
      },
    ]),
  },
  Help: {
    label: 'Help',
    category: 'word',
    isDynamic: true,
    handsRequired: 2,
    summary: 'ISL Help: dominant thumbs-up fist resting on open supporting palm, lifting upward together.',
    steps: makeAslStaticSteps('isl-help', [
      {
        title: 'Rest thumbs-up fist on supporting palm',
        instruction: 'Form thumbs-up (#4 up, #8–#20 curled) on dominant hand above your flat supporting palm.',
        highlightLandmarks: [4, 8, 12, 16, 20],
        secondaryLandmarks: [0, 8, 12, 16, 20],
        crossHandPairs: [[0, 9]],
        focusFingers: ['thumb'],
        check: {
          requireTwoHands: true,
          fingers: { thumb: 'extended', index: 'curled', middle: 'curled', ring: 'curled', pinky: 'curled' },
        },
      },
      {
        title: 'Lift both hands upward smoothly',
        instruction: 'Raise both wrists (#0) upward together to show offering or requesting help.',
        highlightLandmarks: [0, 4],
        secondaryLandmarks: [0, 9],
        motionCue: 'lift-up',
        check: {
          requireTwoHands: true,
          requireMotion: true,
        },
      },
    ]),
  },
  A: {
    label: 'A',
    category: 'letter',
    isDynamic: false,
    handsRequired: 2,
    summary: 'ISL two-hand A (vowel 1): dominant index tip touches the thumb tip of the open supporting hand.',
    steps: makeAslStaticSteps('isl-a', [
      {
        title: 'Open supporting hand with thumb clear',
        instruction: 'Hold your non-dominant hand open so its thumb tip (#4) is clearly visible in frame.',
        highlightLandmarks: [5, 8],
        secondaryLandmarks: [1, 2, 3, 4],
        focusFingers: ['index'],
        check: {
          requireTwoHands: true,
          fingers: { index: 'extended' },
        },
      },
      {
        title: 'Touch dominant index to supporting thumb',
        instruction: 'Touch dominant index tip (#8) directly onto the supporting hand thumb tip (#4).',
        highlightLandmarks: [5, 6, 7, 8],
        secondaryLandmarks: [4],
        crossHandPairs: [[8, 4]],
        focusFingers: ['index'],
        check: {
          requireTwoHands: true,
          fingers: { index: 'extended', middle: 'curled', ring: 'curled', pinky: 'curled' },
        },
      },
    ]),
  },
  B: {
    label: 'B',
    category: 'letter',
    isDynamic: false,
    handsRequired: 2,
    summary: 'ISL two-hand B: both hands form thumb-index rings and touch side-by-side.',
    steps: makeAslStaticSteps('isl-b', [
      {
        title: 'Form thumb-index rings on both hands',
        instruction: 'Pinch thumb tip (#4) to index tip (#8) on both hands.',
        highlightLandmarks: [4, 8],
        secondaryLandmarks: [4, 8],
        connectorPairs: [[4, 8]],
        focusFingers: ['thumb', 'index'],
        check: {
          requireTwoHands: true,
          pinchPairs: [[4, 8]],
        },
      },
      {
        title: 'Bring both rings together side-by-side',
        instruction: 'Touch the curved index joints (#6–#8) of both hands facing each other cleanly.',
        highlightLandmarks: [4, 6, 8],
        secondaryLandmarks: [4, 6, 8],
        crossHandPairs: [[6, 6], [8, 8]],
        focusFingers: ['thumb', 'index'],
        check: {
          requireTwoHands: true,
          pinchPairs: [[4, 8]],
        },
      },
    ]),
  },
  C: {
    label: 'C',
    category: 'letter',
    isDynamic: false,
    handsRequired: 1,
    summary: 'ISL one-hand C: single hand curved cleanly into a C-shaped crescent (universally 1-handed in ISL).',
    steps: makeAslStaticSteps('isl-c', [
      {
        title: 'Curve four fingers into an arc',
        instruction: 'Curve index (#8), middle (#12), ring (#16), and pinky (#20) halfway without closing into a fist.',
        highlightLandmarks: [6, 8, 10, 12, 14, 16],
        focusFingers: ['index', 'middle', 'ring', 'pinky'],
        check: {
          fingers: { index: 'curved', middle: 'curved' },
        },
      },
      {
        title: 'Curve thumb opposite index to form C',
        instruction: 'Hold thumb tip (#4) opposite index tip (#8) leaving a clean open C gap.',
        highlightLandmarks: [4, 8, 12],
        connectorPairs: [[4, 8]],
        focusFingers: ['thumb', 'index'],
        check: {
          fingers: { index: 'curved', middle: 'curved', ring: 'curved' },
        },
      },
    ]),
  },
  D: {
    label: 'D',
    category: 'letter',
    isDynamic: false,
    handsRequired: 2,
    summary: 'ISL two-hand D: dominant curved index and thumb form a D-loop against the upright supporting index.',
    steps: makeAslStaticSteps('isl-d', [
      {
        title: 'Hold supporting index upright',
        instruction: 'Extend supporting index (#8) straight up as the vertical stem of the letter D.',
        highlightLandmarks: [4, 8],
        secondaryLandmarks: [5, 6, 7, 8],
        focusFingers: ['thumb', 'index'],
        check: {
          requireTwoHands: true,
        },
      },
      {
        title: 'Touch curved dominant thumb & index onto stem',
        instruction: 'Arc dominant index tip (#8) to supporting tip (#8) and dominant thumb (#4) to supporting base (#5).',
        highlightLandmarks: [4, 6, 8],
        secondaryLandmarks: [5, 8],
        crossHandPairs: [[8, 8], [4, 5]],
        focusFingers: ['thumb', 'index'],
        check: {
          requireTwoHands: true,
          fingers: { index: 'curved', middle: 'curled', ring: 'curled', pinky: 'curled' },
        },
      },
    ]),
  },
  E: {
    label: 'E',
    category: 'letter',
    isDynamic: false,
    handsRequired: 2,
    summary: 'ISL two-hand E (vowel 2): dominant index tip touches the supporting hand index tip.',
    steps: makeAslStaticSteps('isl-e', [
      {
        title: 'Extend dominant index & open supporting hand',
        instruction: 'Point dominant index (#8) while holding your supporting hand open.',
        highlightLandmarks: [5, 8],
        secondaryLandmarks: [5, 8],
        focusFingers: ['index'],
        check: {
          requireTwoHands: true,
          fingers: { index: 'extended' },
        },
      },
      {
        title: 'Touch dominant index tip to supporting index tip',
        instruction: 'Tap dominant index tip (#8) cleanly onto the supporting hand index tip (#8).',
        highlightLandmarks: [7, 8],
        secondaryLandmarks: [7, 8],
        crossHandPairs: [[8, 8]],
        focusFingers: ['index'],
        check: {
          requireTwoHands: true,
          fingers: { index: 'extended', middle: 'curled', ring: 'curled', pinky: 'curled' },
        },
      },
    ]),
  },
  F: {
    label: 'F',
    category: 'letter',
    isDynamic: false,
    handsRequired: 2,
    summary: 'ISL two-hand F: dominant index and middle fingers cross over supporting index and middle fingers.',
    steps: makeAslStaticSteps('isl-f', [
      {
        title: 'Extend index & middle on both hands',
        instruction: 'Keep index (#8) and middle (#12) straight on both hands; curl ring (#16) and pinky (#20).',
        highlightLandmarks: [8, 12],
        secondaryLandmarks: [8, 12],
        focusFingers: ['index', 'middle'],
        check: {
          requireTwoHands: true,
          fingers: { index: 'extended', middle: 'extended', ring: 'curled', pinky: 'curled' },
        },
      },
      {
        title: 'Rest dominant pair across supporting pair',
        instruction: 'Place dominant index (#8) and middle (#12) perpendicularly over supporting index (#6–#8) and middle (#10–#12).',
        highlightLandmarks: [7, 8, 11, 12],
        secondaryLandmarks: [6, 8, 10, 12],
        crossHandPairs: [[8, 6], [12, 10]],
        focusFingers: ['index', 'middle'],
        check: {
          requireTwoHands: true,
          fingers: { index: 'extended', middle: 'extended', ring: 'curled', pinky: 'curled' },
        },
      },
    ]),
  },
  G: {
    label: 'G',
    category: 'letter',
    isDynamic: false,
    handsRequired: 2,
    summary: 'ISL two-hand G: two closed fists stacked cleanly one above the other.',
    steps: makeAslStaticSteps('isl-g', [
      {
        title: 'Close both hands into fists',
        instruction: 'Curl index (#8), middle (#12), ring (#16), and pinky (#20) tightly on both hands.',
        highlightLandmarks: [8, 12, 16, 20],
        secondaryLandmarks: [8, 12, 16, 20],
        focusFingers: ['index', 'middle', 'ring', 'pinky'],
        check: {
          requireTwoHands: true,
          fingers: { index: 'curled', middle: 'curled', ring: 'curled', pinky: 'curled' },
        },
      },
      {
        title: 'Stack dominant fist atop supporting fist',
        instruction: 'Rest your dominant fist (#0, #17) squarely above the thumb side (#5) of your supporting fist.',
        highlightLandmarks: [0, 5, 17],
        secondaryLandmarks: [0, 5, 9],
        crossHandPairs: [[17, 5]],
        check: {
          requireTwoHands: true,
          fingers: { index: 'curled', middle: 'curled', ring: 'curled', pinky: 'curled' },
        },
      },
    ]),
  },
  H: {
    label: 'H',
    category: 'letter',
    isDynamic: true,
    handsRequired: 2,
    summary: 'ISL two-hand H: flat dominant palm brushes outward across the open supporting palm.',
    steps: makeAslStaticSteps('isl-h', [
      {
        title: 'Hold both palms flat and open',
        instruction: 'Extend index (#8), middle (#12), ring (#16), and pinky (#20) flat on both hands.',
        highlightLandmarks: [8, 12, 16, 20],
        secondaryLandmarks: [8, 12, 16, 20],
        focusFingers: ['index', 'middle', 'ring', 'pinky'],
        check: {
          requireTwoHands: true,
          fingers: { index: 'extended', middle: 'extended', ring: 'extended', pinky: 'extended' },
        },
      },
      {
        title: 'Brush dominant palm outward across support',
        instruction: 'Glide dominant fingertips (#8, #12) horizontally forward across your open supporting palm (#9).',
        highlightLandmarks: [0, 8, 12],
        secondaryLandmarks: [9, 12],
        crossHandPairs: [[12, 9]],
        motionCue: 'wave-x',
        check: {
          requireTwoHands: true,
          fingers: { index: 'extended', middle: 'extended', ring: 'extended', pinky: 'extended' },
          requireMotion: true,
        },
      },
    ]),
  },
  I: {
    label: 'I',
    category: 'letter',
    isDynamic: false,
    handsRequired: 2,
    summary: 'ISL two-hand I (vowel 3): dominant index tip touches the supporting hand middle fingertip.',
    steps: makeAslStaticSteps('isl-i', [
      {
        title: 'Hold supporting palm open & point index',
        instruction: 'Extend dominant index (#8) while showing your supporting palm open.',
        highlightLandmarks: [5, 8],
        secondaryLandmarks: [9, 12],
        focusFingers: ['index'],
        check: {
          requireTwoHands: true,
          fingers: { index: 'extended' },
        },
      },
      {
        title: 'Tap supporting middle fingertip (#12)',
        instruction: 'Bring dominant index tip (#8) directly onto the supporting hand middle tip (#12).',
        highlightLandmarks: [7, 8],
        secondaryLandmarks: [11, 12],
        crossHandPairs: [[8, 12]],
        focusFingers: ['index'],
        check: {
          requireTwoHands: true,
          fingers: { index: 'extended', middle: 'curled', ring: 'curled', pinky: 'curled' },
        },
      },
    ]),
  },
  J: {
    label: 'J',
    category: 'letter',
    isDynamic: true,
    handsRequired: 2,
    summary: 'ISL two-hand dynamic J: dominant index traces down supporting middle finger onto the palm and thumb.',
    steps: makeAslStaticSteps('isl-j', [
      {
        title: 'Start at supporting middle tip (like ISL I)',
        instruction: 'Point dominant index tip (#8) toward the open supporting hand middle tip (#12).',
        highlightLandmarks: [5, 8],
        secondaryLandmarks: [12, 9, 4],
        crossHandPairs: [[8, 12]],
        focusFingers: ['index'],
        check: {
          requireTwoHands: true,
          fingers: { index: 'extended', middle: 'curled', ring: 'curled', pinky: 'curled' },
        },
      },
      {
        title: 'Trace J-curve down palm to thumb',
        instruction: 'Glide dominant index tip (#8) smoothly down supporting palm (#9) and curve toward thumb (#4).',
        highlightLandmarks: [0, 8],
        secondaryLandmarks: [9, 4],
        crossHandPairs: [[8, 4]],
        motionCue: 'j-hook',
        check: {
          requireTwoHands: true,
          fingers: { index: 'extended' },
          requireMotion: true,
        },
      },
    ]),
  },
  K: {
    label: 'K',
    category: 'letter',
    isDynamic: false,
    handsRequired: 2,
    summary: 'ISL two-hand K: dominant hooked index knuckle rests against the upright supporting index finger.',
    steps: makeAslStaticSteps('isl-k', [
      {
        title: 'Hook dominant index & raise supporting index',
        instruction: 'Bend dominant index at #6–#7 into a hook while holding supporting index (#8) straight up.',
        highlightLandmarks: [5, 6, 7, 8],
        secondaryLandmarks: [5, 6, 7, 8],
        focusFingers: ['index'],
        check: {
          requireTwoHands: true,
          fingers: { index: 'curved', middle: 'curled', ring: 'curled', pinky: 'curled' },
        },
      },
      {
        title: 'Touch hooked joint against supporting index',
        instruction: 'Rest dominant bent index joint (#6–#7) against the side of supporting index (#6) to form K.',
        highlightLandmarks: [6, 7, 8],
        secondaryLandmarks: [6, 7],
        crossHandPairs: [[6, 6]],
        focusFingers: ['index'],
        check: {
          requireTwoHands: true,
          fingers: { index: 'curved', middle: 'curled', ring: 'curled', pinky: 'curled' },
        },
      },
    ]),
  },
  L: {
    label: 'L',
    category: 'letter',
    isDynamic: false,
    handsRequired: 2,
    summary: 'ISL two-hand L: single extended dominant index finger rests squarely across the open supporting palm.',
    steps: makeAslStaticSteps('isl-l', [
      {
        title: 'Extend dominant index & open supporting palm',
        instruction: 'Point dominant index (#8) straight while holding your supporting palm open facing upward.',
        highlightLandmarks: [5, 6, 7, 8],
        secondaryLandmarks: [0, 9, 12],
        focusFingers: ['index'],
        check: {
          requireTwoHands: true,
          fingers: { index: 'extended', middle: 'curled', ring: 'curled', pinky: 'curled' },
        },
      },
      {
        title: 'Place index finger onto supporting palm center',
        instruction: 'Rest dominant index (#6–#8) cleanly onto the center of your supporting palm (#9).',
        highlightLandmarks: [6, 8],
        secondaryLandmarks: [9],
        crossHandPairs: [[8, 9]],
        focusFingers: ['index'],
        check: {
          requireTwoHands: true,
          fingers: { index: 'extended', middle: 'curled', ring: 'curled', pinky: 'curled' },
        },
      },
    ]),
  },
  M: {
    label: 'M',
    category: 'letter',
    isDynamic: false,
    handsRequired: 2,
    summary: 'ISL two-hand M: three extended dominant fingers (index, middle, ring) rest on the open supporting palm.',
    steps: makeAslStaticSteps('isl-m', [
      {
        title: 'Extend index, middle & ring on dominant hand',
        instruction: 'Straighten index (#8), middle (#12), and ring (#16) together; curl pinky (#20) and thumb (#4).',
        highlightLandmarks: [8, 12, 16, 20],
        secondaryLandmarks: [0, 9],
        focusFingers: ['index', 'middle', 'ring'],
        check: {
          requireTwoHands: true,
          fingers: { index: 'extended', middle: 'extended', ring: 'extended', pinky: 'curled' },
        },
      },
      {
        title: 'Place three fingertips onto supporting palm',
        instruction: 'Rest dominant tips (#8, #12, #16) neatly across the open supporting palm (#9).',
        highlightLandmarks: [8, 12, 16],
        secondaryLandmarks: [9, 13],
        crossHandPairs: [[12, 9]],
        focusFingers: ['index', 'middle', 'ring'],
        check: {
          requireTwoHands: true,
          fingers: { index: 'extended', middle: 'extended', ring: 'extended', pinky: 'curled' },
        },
      },
    ]),
  },
  N: {
    label: 'N',
    category: 'letter',
    isDynamic: false,
    handsRequired: 2,
    summary: 'ISL two-hand N: two extended dominant fingers (index, middle) rest on the open supporting palm.',
    steps: makeAslStaticSteps('isl-n', [
      {
        title: 'Extend index & middle on dominant hand',
        instruction: 'Straighten index (#8) and middle (#12) together while curling ring (#16) and pinky (#20).',
        highlightLandmarks: [8, 12, 16, 20],
        secondaryLandmarks: [0, 9],
        focusFingers: ['index', 'middle'],
        check: {
          requireTwoHands: true,
          fingers: { index: 'extended', middle: 'extended', ring: 'curled', pinky: 'curled' },
        },
      },
      {
        title: 'Rest two fingertips onto supporting palm',
        instruction: 'Touch dominant index (#8) and middle (#12) cleanly onto your open supporting palm (#9).',
        highlightLandmarks: [8, 12],
        secondaryLandmarks: [9],
        crossHandPairs: [[8, 9], [12, 9]],
        focusFingers: ['index', 'middle'],
        check: {
          requireTwoHands: true,
          fingers: { index: 'extended', middle: 'extended', ring: 'curled', pinky: 'curled' },
        },
      },
    ]),
  },
  O: {
    label: 'O',
    category: 'letter',
    isDynamic: false,
    handsRequired: 2,
    summary: 'ISL two-hand O (vowel 4): dominant index tip touches the supporting hand ring fingertip.',
    steps: makeAslStaticSteps('isl-o', [
      {
        title: 'Point dominant index toward supporting hand',
        instruction: 'Extend dominant index (#8) and hold supporting palm open facing forward.',
        highlightLandmarks: [5, 8],
        secondaryLandmarks: [13, 16],
        focusFingers: ['index'],
        check: {
          requireTwoHands: true,
          fingers: { index: 'extended' },
        },
      },
      {
        title: 'Touch supporting ring fingertip (#16)',
        instruction: 'Tap dominant index tip (#8) directly onto the supporting hand ring tip (#16).',
        highlightLandmarks: [7, 8],
        secondaryLandmarks: [15, 16],
        crossHandPairs: [[8, 16]],
        focusFingers: ['index'],
        check: {
          requireTwoHands: true,
          fingers: { index: 'extended', middle: 'curled', ring: 'curled', pinky: 'curled' },
        },
      },
    ]),
  },
  P: {
    label: 'P',
    category: 'letter',
    isDynamic: false,
    handsRequired: 2,
    summary: 'ISL two-hand P: dominant thumb-index ring touches the top of the upright supporting index finger.',
    steps: makeAslStaticSteps('isl-p', [
      {
        title: 'Form a small thumb-index ring on dominant hand',
        instruction: 'Pinch dominant thumb tip (#4) to index tip (#8) while holding supporting index (#8) straight up.',
        highlightLandmarks: [4, 8],
        secondaryLandmarks: [5, 8],
        connectorPairs: [[4, 8]],
        focusFingers: ['thumb', 'index'],
        check: {
          requireTwoHands: true,
          pinchPairs: [[4, 8]],
        },
      },
      {
        title: 'Touch ring against supporting index tip',
        instruction: 'Place the dominant ring (#4, #8) cleanly beside the top of supporting index (#8) to form P.',
        highlightLandmarks: [4, 8],
        secondaryLandmarks: [7, 8],
        crossHandPairs: [[8, 8]],
        focusFingers: ['thumb', 'index'],
        check: {
          requireTwoHands: true,
          pinchPairs: [[4, 8]],
        },
      },
    ]),
  },
  Q: {
    label: 'Q',
    category: 'letter',
    isDynamic: false,
    handsRequired: 2,
    summary: 'ISL two-hand Q: dominant hooked index hooks into the thumb-index circle of the supporting hand.',
    steps: makeAslStaticSteps('isl-q', [
      {
        title: 'Form a circle on supporting hand & hook dominant index',
        instruction: 'Make a thumb-index O-ring (#4–#8) on your supporting hand and curve dominant index (#6–#8).',
        highlightLandmarks: [6, 7, 8],
        secondaryLandmarks: [4, 8],
        focusFingers: ['index'],
        check: {
          requireTwoHands: true,
          fingers: { index: 'curved', middle: 'curled', ring: 'curled', pinky: 'curled' },
        },
      },
      {
        title: 'Hook dominant index onto supporting ring',
        instruction: 'Link dominant hooked index tip (#8) onto the supporting thumb-index ring (#4, #8).',
        highlightLandmarks: [7, 8],
        secondaryLandmarks: [4, 8],
        crossHandPairs: [[8, 4]],
        focusFingers: ['index'],
        check: {
          requireTwoHands: true,
          fingers: { index: 'curved', middle: 'curled', ring: 'curled', pinky: 'curled' },
        },
      },
    ]),
  },
  R: {
    label: 'R',
    category: 'letter',
    isDynamic: false,
    handsRequired: 2,
    summary: 'ISL two-hand R: dominant curved/hooked index finger rests across the open supporting palm.',
    steps: makeAslStaticSteps('isl-r', [
      {
        title: 'Curve dominant index into an R hook',
        instruction: 'Bend dominant index (#6–#8) into a clear curve while curling middle (#12), ring (#16), and pinky (#20).',
        highlightLandmarks: [5, 6, 7, 8],
        secondaryLandmarks: [0, 9],
        focusFingers: ['index'],
        check: {
          requireTwoHands: true,
          fingers: { index: 'curved', middle: 'curled', ring: 'curled', pinky: 'curled' },
        },
      },
      {
        title: 'Rest curved index across supporting palm',
        instruction: 'Place dominant curved index (#7–#8) squarely onto the center of your open supporting palm (#9).',
        highlightLandmarks: [7, 8],
        secondaryLandmarks: [9],
        crossHandPairs: [[8, 9]],
        focusFingers: ['index'],
        check: {
          requireTwoHands: true,
          fingers: { index: 'curved', middle: 'curled', ring: 'curled', pinky: 'curled' },
        },
      },
    ]),
  },
  S: {
    label: 'S',
    category: 'letter',
    isDynamic: false,
    handsRequired: 2,
    summary: 'ISL two-hand S: both pinky fingers bend slightly and interlock cleanly together.',
    steps: makeAslStaticSteps('isl-s', [
      {
        title: 'Curl first three fingers & ready both pinkies',
        instruction: 'Fold index (#8), middle (#12), and ring (#16) down while curving pinky (#18–#20) on both hands.',
        highlightLandmarks: [18, 19, 20],
        secondaryLandmarks: [18, 19, 20],
        focusFingers: ['pinky'],
        check: {
          requireTwoHands: true,
          fingers: { index: 'curled', middle: 'curled', ring: 'curled' },
        },
      },
      {
        title: 'Hook both pinky fingers together',
        instruction: 'Interlock dominant pinky tip (#20) with supporting pinky tip (#20) at chest height.',
        highlightLandmarks: [19, 20],
        secondaryLandmarks: [19, 20],
        crossHandPairs: [[20, 20]],
        focusFingers: ['pinky'],
        check: {
          requireTwoHands: true,
          fingers: { index: 'curled', middle: 'curled', ring: 'curled' },
        },
      },
    ]),
  },
  T: {
    label: 'T',
    category: 'letter',
    isDynamic: false,
    handsRequired: 2,
    summary: 'ISL two-hand T: horizontal dominant index touches the top/side of upright supporting index forming a T.',
    steps: makeAslStaticSteps('isl-t', [
      {
        title: 'Point both index fingers cleanly',
        instruction: 'Hold supporting index (#8) straight up and dominant index (#8) horizontal.',
        highlightLandmarks: [5, 8],
        secondaryLandmarks: [5, 8],
        focusFingers: ['index'],
        check: {
          requireTwoHands: true,
          fingers: { index: 'extended', middle: 'curled', ring: 'curled', pinky: 'curled' },
        },
      },
      {
        title: 'Touch dominant index to supporting index forming T',
        instruction: 'Bring dominant index tip (#8) perpendicular to supporting index (#8) to outline a clear T.',
        highlightLandmarks: [7, 8],
        secondaryLandmarks: [7, 8],
        crossHandPairs: [[8, 8]],
        focusFingers: ['index'],
        check: {
          requireTwoHands: true,
          fingers: { index: 'extended', middle: 'curled', ring: 'curled', pinky: 'curled' },
        },
      },
    ]),
  },
  U: {
    label: 'U',
    category: 'letter',
    isDynamic: false,
    handsRequired: 2,
    summary: 'ISL two-hand U (vowel 5): dominant index tip touches the supporting hand pinky fingertip.',
    steps: makeAslStaticSteps('isl-u', [
      {
        title: 'Hold supporting palm open with pinky clear',
        instruction: 'Extend dominant index (#8) while holding your supporting hand open.',
        highlightLandmarks: [5, 8],
        secondaryLandmarks: [17, 20],
        focusFingers: ['index'],
        check: {
          requireTwoHands: true,
          fingers: { index: 'extended' },
        },
      },
      {
        title: 'Touch supporting pinky fingertip (#20)',
        instruction: 'Bring dominant index tip (#8) directly onto the supporting hand pinky tip (#20).',
        highlightLandmarks: [7, 8],
        secondaryLandmarks: [19, 20],
        crossHandPairs: [[8, 20]],
        focusFingers: ['index'],
        check: {
          requireTwoHands: true,
          fingers: { index: 'extended', middle: 'curled', ring: 'curled', pinky: 'curled' },
        },
      },
    ]),
  },
  V: {
    label: 'V',
    category: 'letter',
    isDynamic: false,
    handsRequired: 2,
    summary: 'ISL two-hand V: dominant index and middle spread in a V resting against the open supporting palm.',
    steps: makeAslStaticSteps('isl-v', [
      {
        title: 'Spread dominant index & middle into a V',
        instruction: 'Extend index (#8) and middle (#12) spread wide apart while curling ring (#16) and pinky (#20).',
        highlightLandmarks: [8, 12],
        secondaryLandmarks: [0, 9],
        connectorPairs: [[8, 12]],
        focusFingers: ['index', 'middle'],
        check: {
          requireTwoHands: true,
          fingers: { index: 'extended', middle: 'extended', ring: 'curled', pinky: 'curled' },
          spreadPair: { pair: [8, 12], mode: 'apart' },
        },
      },
      {
        title: 'Place V fingers onto open supporting palm',
        instruction: 'Touch spread dominant tips (#8, #12) onto your open supporting palm (#9).',
        highlightLandmarks: [8, 12],
        secondaryLandmarks: [9],
        crossHandPairs: [[8, 9], [12, 9]],
        focusFingers: ['index', 'middle'],
        check: {
          requireTwoHands: true,
          fingers: { index: 'extended', middle: 'extended', ring: 'curled', pinky: 'curled' },
          spreadPair: { pair: [8, 12], mode: 'apart' },
        },
      },
    ]),
  },
  W: {
    label: 'W',
    category: 'letter',
    isDynamic: false,
    handsRequired: 2,
    summary: 'ISL two-hand W: both open hands spread and interlock fingers upright.',
    steps: makeAslStaticSteps('isl-w', [
      {
        title: 'Open and spread all fingers on both hands',
        instruction: 'Extend index (#8), middle (#12), ring (#16), and pinky (#20) fanned apart on both hands.',
        highlightLandmarks: [8, 12, 16, 20],
        secondaryLandmarks: [8, 12, 16, 20],
        focusFingers: ['index', 'middle', 'ring', 'pinky'],
        check: {
          requireTwoHands: true,
          fingers: { index: 'extended', middle: 'extended', ring: 'extended', pinky: 'extended' },
        },
      },
      {
        title: 'Interlock spread fingers together',
        instruction: 'Bring both spread hands together so fingers weave cleanly across each other.',
        highlightLandmarks: [8, 12, 16],
        secondaryLandmarks: [8, 12, 16],
        crossHandPairs: [[8, 8], [12, 12]],
        focusFingers: ['index', 'middle', 'ring'],
        check: {
          requireTwoHands: true,
          fingers: { index: 'extended', middle: 'extended', ring: 'extended', pinky: 'extended' },
        },
      },
    ]),
  },
  X: {
    label: 'X',
    category: 'letter',
    isDynamic: false,
    handsRequired: 2,
    summary: 'ISL two-hand X: both extended index fingers cross diagonally over each other to form an X.',
    steps: makeAslStaticSteps('isl-x', [
      {
        title: 'Point index finger on both hands',
        instruction: 'Extend index (#8) on both hands while curling middle (#12), ring (#16), and pinky (#20).',
        highlightLandmarks: [5, 6, 7, 8],
        secondaryLandmarks: [5, 6, 7, 8],
        focusFingers: ['index'],
        check: {
          requireTwoHands: true,
          fingers: { index: 'extended', middle: 'curled', ring: 'curled', pinky: 'curled' },
        },
      },
      {
        title: 'Cross both index fingers in an X',
        instruction: 'Overlap dominant index (#6–#7) diagonally across supporting index (#6–#7).',
        highlightLandmarks: [6, 7, 8],
        secondaryLandmarks: [6, 7, 8],
        crossHandPairs: [[7, 7]],
        focusFingers: ['index'],
        check: {
          requireTwoHands: true,
          fingers: { index: 'extended', middle: 'curled', ring: 'curled', pinky: 'curled' },
        },
      },
    ]),
  },
  Y: {
    label: 'Y',
    category: 'letter',
    isDynamic: false,
    handsRequired: 2,
    summary: 'ISL two-hand Y: dominant index finger rests in the web between the supporting thumb and index.',
    steps: makeAslStaticSteps('isl-y', [
      {
        title: 'Open thumb-index gap on supporting hand',
        instruction: 'Hold your supporting hand open with a clear space between thumb (#2–#4) and index (#5–#8).',
        highlightLandmarks: [5, 8],
        secondaryLandmarks: [2, 4, 5],
        focusFingers: ['index'],
        check: {
          requireTwoHands: true,
          fingers: { index: 'extended', middle: 'curled', ring: 'curled', pinky: 'curled' },
        },
      },
      {
        title: 'Rest dominant index into the thumb-index web',
        instruction: 'Place dominant index tip (#8) squarely in the fork between supporting thumb (#2) and index (#5).',
        highlightLandmarks: [7, 8],
        secondaryLandmarks: [2, 5],
        crossHandPairs: [[8, 2], [8, 5]],
        focusFingers: ['index'],
        check: {
          requireTwoHands: true,
          fingers: { index: 'extended', middle: 'curled', ring: 'curled', pinky: 'curled' },
        },
      },
    ]),
  },
  Z: {
    label: 'Z',
    category: 'letter',
    isDynamic: false,
    handsRequired: 2,
    summary: 'ISL two-hand static Z: flat dominant fingertips press diagonally against the open supporting palm.',
    steps: makeAslStaticSteps('isl-z', [
      {
        title: 'Hold both hands flat and straight',
        instruction: 'Extend index (#8), middle (#12), ring (#16), and pinky (#20) tightly together on both hands.',
        highlightLandmarks: [8, 12, 16, 20],
        secondaryLandmarks: [8, 12, 16, 20],
        focusFingers: ['index', 'middle', 'ring', 'pinky'],
        check: {
          requireTwoHands: true,
          fingers: { index: 'extended', middle: 'extended', ring: 'extended', pinky: 'extended' },
        },
      },
      {
        title: 'Angle dominant fingertips onto supporting palm',
        instruction: 'Touch dominant fingertips (#8, #12) diagonally against your open supporting palm (#9) — static in ISL.',
        highlightLandmarks: [8, 12],
        secondaryLandmarks: [9, 12],
        crossHandPairs: [[8, 9], [12, 9]],
        focusFingers: ['index', 'middle'],
        check: {
          requireTwoHands: true,
          fingers: { index: 'extended', middle: 'extended', ring: 'extended', pinky: 'extended' },
        },
      },
    ]),
  },
};

export const ALL_WALKTHROUGH_LABELS: string[] = [...BASIC_WORDS, ...ASL_LETTERS];

/**
 * Explicit review flags for ISL walkthroughs that have NOT yet been verified by a
 * fluent Deaf ISL signer (see ISL_WALKTHROUGH_REVIEW.md for the full review checklist).
 * Every ISL walkthrough starts unreviewed (all 32 entries) until confirmed by a signer.
 */
export const ISL_SIGNER_REVIEW_NOTES: Record<string, string> = {
  Hello:
    'Walkthrough shows two-hand Namaste, whereas the bundled INCLUDE-50 word model uses a raised greeting wave/salute; regional ISL greetings vary across India.',
  'Thank you':
    'Authored without fluent Deaf ISL signer verification; regional ISL variants exist across Delhi/ISLRTC, Chennai (INCLUDE), and Maharashtra.',
  Yes:
    'Currently mirrors the ASL nodding-fist sign rather than a verified ISL sign; needs review and likely replacement by a fluent Deaf ISL signer.',
  No:
    'Authored from a generic wagging-index gesture without fluent Deaf ISL signer verification; regional ISL negation signs and non-manual headshake cues vary.',
  Please:
    'Walkthrough shows two-hand pressed palms, which varies regionally across India; needs review by a fluent Deaf ISL signer.',
  Help:
    'Currently mirrors the ASL thumbs-up-on-palm sign rather than a verified ISL sign; needs review and likely replacement by a fluent Deaf ISL signer.',
  A: 'Authored from written two-hand vowel references without fluent Deaf ISL signer review.',
  B: 'Authored from written two-hand references without fluent Deaf ISL signer review.',
  C: 'Unreviewed draft ISL fingerspelling entry; needs fluent Deaf ISL signer confirmation before being treated as verified.',
  D: 'Authored from written two-hand references without fluent Deaf ISL signer review.',
  E: 'Authored from written two-hand vowel references without fluent Deaf ISL signer review.',
  F: 'Authored from written two-hand references without fluent Deaf ISL signer review.',
  G: 'Authored from written two-hand references without fluent Deaf ISL signer review.',
  H: 'Authored from written references (marked dynamic brush); regional static/dynamic variants need fluent Deaf ISL signer review.',
  I: 'Drafted as two-hand vowel, while the Mendeley ISL dataset (Maharashtra) recorded one-handed regional variants; needs Deaf ISL signer review.',
  J: 'Authored from written two-hand dynamic palm-trace references without fluent Deaf ISL signer review.',
  K: 'Authored from written two-hand references without fluent Deaf ISL signer review.',
  L: 'Drafted as two-hand letter, while the Mendeley ISL dataset (Maharashtra) recorded one-handed regional variants; needs Deaf ISL signer review.',
  M: 'Authored from written two-hand references without fluent Deaf ISL signer review.',
  N: 'Authored from written two-hand references without fluent Deaf ISL signer review.',
  O: 'Drafted as two-hand vowel, while the Mendeley ISL dataset (Maharashtra) recorded one-handed regional variants; needs Deaf ISL signer review.',
  P: 'Authored from written two-hand references without fluent Deaf ISL signer review.',
  Q: 'Authored from written two-hand references without fluent Deaf ISL signer review.',
  R: 'Authored from written two-hand references without fluent Deaf ISL signer review.',
  S: 'Authored from written two-hand references without fluent Deaf ISL signer review.',
  T: 'Authored from written two-hand references without fluent Deaf ISL signer review.',
  U: 'Authored from written two-hand vowel references without fluent Deaf ISL signer review.',
  V: 'Drafted as two-hand letter, while the Mendeley ISL dataset (Maharashtra) recorded one-handed regional variants; needs Deaf ISL signer review.',
  W: 'Authored from written two-hand references without fluent Deaf ISL signer review.',
  X: 'Authored from written two-hand references without fluent Deaf ISL signer review.',
  Y: 'Authored from written two-hand references without fluent Deaf ISL signer review.',
  Z: 'Authored from written two-hand static references without fluent Deaf ISL signer review.',
};

export function getWalkthroughForSign(
  label: string,
  language: SignLanguageCode,
): SignWalkthrough {
  if (language === 'ISL') {
    const islBase = ISL_WALKTHROUGH_MAP[label] ?? ISL_WALKTHROUGH_MAP.Hello;
    const reviewed = isIslWordReviewed(islBase.label);
    const reviewNote = reviewed ? undefined : ISL_SIGNER_REVIEW_NOTES[islBase.label];
    return {
      ...islBase,
      language: 'ISL',
      needsSignerReview: !reviewed,
      signerReviewNote: reviewNote,
    };
  }
  const base = ASL_WALKTHROUGH_MAP[label] ?? ASL_WALKTHROUGH_MAP.Hello;
  return {
    ...base,
    language: 'ASL',
    needsSignerReview: false,
  };
}

export function getAllWalkthroughs(language: SignLanguageCode): SignWalkthrough[] {
  return ALL_WALKTHROUGH_LABELS.map((label) => getWalkthroughForSign(label, language));
}

function checkFingerPosture(
  finger: FingerName,
  expected: FingerPosture,
  g: ReturnType<typeof extractFingerGeometry>,
): boolean {
  if (expected === 'any') return true;
  if (finger === 'thumb') {
    if (expected === 'extended') return g.thumbExtended;
    if (expected === 'curled') return !g.thumbExtended;
    return true;
  }
  const val = g.ext[finger];
  if (expected === 'extended') return val >= 0.65;
  if (expected === 'curled') return val <= 0.45;
  // curved: neither ramrod straight nor buried in palm
  return val > 0.25 && val < 0.86;
}

function fingerCloseness(
  finger: FingerName,
  expected: FingerPosture,
  g: ReturnType<typeof extractFingerGeometry>,
): { ok: boolean; close: boolean; score: number } {
  if (expected === 'any') return { ok: true, close: false, score: 1 };
  if (finger === 'thumb') {
    const ok = expected === 'extended' ? g.thumbExtended : expected === 'curled' ? !g.thumbExtended : true;
    if (ok) return { ok: true, close: false, score: 1 };
    const close = g.thumbToIndex >= 0.45 && g.thumbToIndex <= 0.85;
    return { ok: false, close, score: close ? 0.65 : 0.2 };
  }
  const val = g.ext[finger];
  if (expected === 'extended') {
    if (val >= 0.65) return { ok: true, close: false, score: 1 };
    const close = val >= 0.45;
    return { ok: false, close, score: Math.max(0, Math.min(0.95, val / 0.65)) };
  }
  if (expected === 'curled') {
    if (val <= 0.45) return { ok: true, close: false, score: 1 };
    const close = val <= 0.68;
    const score = Math.max(0, Math.min(0.95, (1 - val) / 0.55));
    return { ok: false, close, score };
  }
  // curved
  if (val > 0.25 && val < 0.86) return { ok: true, close: false, score: 1 };
  const close = (val >= 0.14 && val <= 0.25) || (val >= 0.86 && val <= 0.96);
  return { ok: false, close, score: close ? 0.68 : 0.25 };
}

/**
 * Evaluates the user's live tracked hand landmarks against the active walkthrough step.
 * Returns per-landmark alignment statuses ('aligned' | 'close' | 'adjust' | 'neutral')
 * and overall postureState so the video overlay & haptic controller can distinguish
 * "close but slightly off" postures from completely unaligned hands.
 */
export function evaluateWalkthroughFrame(
  hands: Landmark3D[][],
  walkthrough: SignWalkthrough,
  stepIndex: number,
  motionEnergy = 0,
): WalkthroughEvaluation {
  const safeIndex = Math.max(0, Math.min(stepIndex, walkthrough.steps.length - 1));
  const step = walkthrough.steps[safeIndex];
  const landmarkStatuses: Record<number, LandmarkStatus> = {};
  const secondaryLandmarkStatuses: Record<number, LandmarkStatus> = {};

  for (const idx of step.highlightLandmarks) {
    landmarkStatuses[idx] = 'adjust';
  }
  for (const idx of step.secondaryLandmarks ?? []) {
    secondaryLandmarkStatuses[idx] = 'adjust';
  }

  if (hands.length === 0 || hands[0].length !== 21) {
    return {
      stepIndex: safeIndex,
      stepMatched: false,
      postureState: 'none',
      progress: 0,
      closenessScore: 0,
      landmarkStatuses,
      secondaryLandmarkStatuses,
      closeLandmarks: [],
      coachTip:
        walkthrough.handsRequired === 2
          ? 'Show both hands clearly in frame to start this step.'
          : 'Hold your hand in view of the camera to highlight landmarks.',
      handsDetected: 0,
      handsRequired: walkthrough.handsRequired,
    };
  }

  const primary = hands[0];
  const g = extractFingerGeometry(primary);
  const scale = computeHandScale(primary);
  const check = step.check;

  let checksTotal = 0;
  let checksPassed = 0;
  let scoreSum = 0;
  let hasNearMiss = false;
  const issues: string[] = [];
  const nudgeIssues: string[] = [];

  // 1. Two-hand requirement
  if (check.requireTwoHands) {
    checksTotal += 1;
    if (hands.length >= 2 && hands[1].length === 21) {
      checksPassed += 1;
      scoreSum += 1;
      for (const idx of step.secondaryLandmarks ?? []) {
        secondaryLandmarkStatuses[idx] = 'aligned';
      }
    } else {
      scoreSum += 0.25;
      issues.push('Bring your second hand into frame');
    }
  }

  // 2. Per-finger posture checks (with near-miss 'close' tolerance)
  if (check.fingers) {
    const entries = Object.entries(check.fingers) as Array<[FingerName, FingerPosture]>;
    for (const [finger, expected] of entries) {
      checksTotal += 1;
      const res = fingerCloseness(finger, expected, g);
      scoreSum += res.score;
      const fingerIndices = FINGER_LANDMARKS[finger];
      if (res.ok) {
        checksPassed += 1;
        for (const idx of fingerIndices) {
          if (idx in landmarkStatuses) {
            landmarkStatuses[idx] = 'aligned';
          }
        }
      } else {
        const nextStatus: LandmarkStatus = res.close ? 'close' : 'adjust';
        if (res.close) hasNearMiss = true;
        for (const idx of fingerIndices) {
          if (idx in landmarkStatuses) {
            landmarkStatuses[idx] = nextStatus;
          }
        }
        const verb =
          expected === 'extended'
            ? res.close ? 'Straighten' : 'Extend'
            : expected === 'curled'
              ? res.close ? 'Tuck' : 'Curl'
              : 'Curve';
        const suffix = res.close ? ' a little more' : '';
        const msg = `${verb} ${finger} (${LANDMARK_SHORT_NAMES[FINGER_TIP_INDEX[finger]]})${suffix}`;
        if (res.close) nudgeIssues.push(msg);
        issues.push(msg);
      }
    }
  }

  // 3. Pinch / contact pair checks (normalized by palm scale, accounting for finger pad thickness)
  if (check.pinchPairs) {
    for (const [a, b] of check.pinchPairs) {
      checksTotal += 1;
      const distNorm = distance3D(primary[a], primary[b]) / scale;
      const ok = distNorm <= 0.56;
      const close = !ok && distNorm <= 0.78;
      if (ok) {
        checksPassed += 1;
        scoreSum += 1;
        if (a in landmarkStatuses) landmarkStatuses[a] = 'aligned';
        if (b in landmarkStatuses) landmarkStatuses[b] = 'aligned';
      } else if (close) {
        hasNearMiss = true;
        scoreSum += Math.max(0.58, 1 - (distNorm - 0.56) / 0.38);
        if (a in landmarkStatuses) landmarkStatuses[a] = 'close';
        if (b in landmarkStatuses) landmarkStatuses[b] = 'close';
        const msg = `Almost touching — bring ${LANDMARK_SHORT_NAMES[a]} slightly closer to ${LANDMARK_SHORT_NAMES[b]}`;
        nudgeIssues.push(msg);
        issues.push(msg);
      } else {
        scoreSum += 0.15;
        if (a in landmarkStatuses) landmarkStatuses[a] = 'adjust';
        if (b in landmarkStatuses) landmarkStatuses[b] = 'adjust';
        issues.push(`Touch ${LANDMARK_SHORT_NAMES[a]} to ${LANDMARK_SHORT_NAMES[b]}`);
      }
    }
  }

  // 4. Spread / together pair checks
  if (check.spreadPair) {
    checksTotal += 1;
    const [a, b] = check.spreadPair.pair;
    const distNorm = distance3D(primary[a], primary[b]) / scale;
    const ok = check.spreadPair.mode === 'apart' ? distNorm >= 0.46 : distNorm <= 0.44;
    const close =
      !ok &&
      (check.spreadPair.mode === 'apart' ? distNorm >= 0.32 : distNorm <= 0.62);
    if (ok) {
      checksPassed += 1;
      scoreSum += 1;
      if (a in landmarkStatuses) landmarkStatuses[a] = 'aligned';
      if (b in landmarkStatuses) landmarkStatuses[b] = 'aligned';
    } else if (close) {
      hasNearMiss = true;
      scoreSum += 0.68;
      if (a in landmarkStatuses) landmarkStatuses[a] = 'close';
      if (b in landmarkStatuses) landmarkStatuses[b] = 'close';
      const msg =
        check.spreadPair.mode === 'apart'
          ? `Almost there — spread ${LANDMARK_SHORT_NAMES[a]} & ${LANDMARK_SHORT_NAMES[b]} slightly wider`
          : `Almost there — press ${LANDMARK_SHORT_NAMES[a]} & ${LANDMARK_SHORT_NAMES[b]} slightly closer`;
      nudgeIssues.push(msg);
      issues.push(msg);
    } else {
      scoreSum += 0.2;
      if (a in landmarkStatuses) landmarkStatuses[a] = 'adjust';
      if (b in landmarkStatuses) landmarkStatuses[b] = 'adjust';
      issues.push(
        check.spreadPair.mode === 'apart'
          ? `Spread ${LANDMARK_SHORT_NAMES[a]} & ${LANDMARK_SHORT_NAMES[b]} wider`
          : `Press ${LANDMARK_SHORT_NAMES[a]} & ${LANDMARK_SHORT_NAMES[b]} closer together`,
      );
    }
  }

  // 5. Hand orientation check
  if (check.orientation) {
    checksTotal += 1;
    if (g.handOrientation === check.orientation) {
      checksPassed += 1;
      scoreSum += 1;
      if (0 in landmarkStatuses) landmarkStatuses[0] = 'aligned';
    } else {
      scoreSum += 0.25;
      if (0 in landmarkStatuses) landmarkStatuses[0] = 'adjust';
      const dirWord =
        check.orientation === 'up'
          ? 'upward'
          : check.orientation === 'down'
            ? 'downward'
            : 'sideways';
      issues.push(`Angle hand ${dirWord} from wrist (#0)`);
    }
  }

  // 6. Motion requirement for dynamic steps
  if (check.requireMotion) {
    checksTotal += 1;
    if (motionEnergy >= 0.008) {
      checksPassed += 1;
      scoreSum += 1;
      if (0 in landmarkStatuses) landmarkStatuses[0] = 'aligned';
    } else if (motionEnergy >= 0.003) {
      hasNearMiss = true;
      scoreSum += 0.65;
      if (0 in landmarkStatuses) landmarkStatuses[0] = 'close';
      const msg = 'Almost there — make the motion slightly larger along the arrow';
      nudgeIssues.push(msg);
      issues.push(msg);
    } else {
      scoreSum += 0.15;
      if (0 in landmarkStatuses) landmarkStatuses[0] = 'adjust';
      issues.push('Follow the highlighted motion path arrow');
    }
  }

  const stepMatched = checksTotal > 0 ? checksPassed === checksTotal : true;
  const progress = checksTotal > 0 ? checksPassed / checksTotal : 1;
  const closenessScore = checksTotal > 0 ? Math.min(1, scoreSum / checksTotal) : 1;

  if (stepMatched) {
    for (const idx of step.highlightLandmarks) {
      landmarkStatuses[idx] = 'aligned';
    }
    for (const idx of step.secondaryLandmarks ?? []) {
      secondaryLandmarkStatuses[idx] = 'aligned';
    }
  } else {
    // If overall posture is close (>= 52% proximity or a near-miss), promote remaining
    // non-aligned highlighted joints to 'close' so the visual guide nudges cleanly.
    if (hasNearMiss || closenessScore >= 0.55) {
      for (const idx of step.highlightLandmarks) {
        if (landmarkStatuses[idx] === 'adjust' && hasNearMiss && checksPassed > 0) {
          landmarkStatuses[idx] = 'close';
        }
      }
    }
  }

  const isClosePose = !stepMatched && (hasNearMiss || closenessScore >= 0.55);
  const postureState: PostureFeedbackState = stepMatched
    ? 'aligned'
    : isClosePose
      ? 'close'
      : 'adjust';

  const closeLandmarks = step.highlightLandmarks.filter(
    (idx) => landmarkStatuses[idx] === 'close' || (isClosePose && landmarkStatuses[idx] === 'adjust'),
  );

  const coachTip = stepMatched
    ? 'Step aligned! Hold steady or advance to the next step.'
    : isClosePose
      ? nudgeIssues[0] ?? `Almost there — ${issues[0] ?? step.instruction}`
      : issues[0] ?? step.instruction;

  return {
    stepIndex: safeIndex,
    stepMatched,
    postureState,
    progress,
    closenessScore,
    landmarkStatuses,
    secondaryLandmarkStatuses,
    closeLandmarks,
    coachTip,
    handsDetected: hands.length,
    handsRequired: walkthrough.handsRequired,
  };
}

/**
 * Detects a deliberate hands-free "Retry" gesture during Guide walkthrough:
 * a brisk horizontal wrist shake (>= 3 horizontal reversals within 950ms).
 * Uses stricter speed/reversal gating when practicing "Hello" so normal waving
 * does not accidentally reset the walkthrough.
 */
export function detectWalkthroughRetryGesture(
  samples: WristSample[],
  options: { activeLabel?: string; nowMs?: number } = {},
): RetryGestureState {
  if (samples.length < 6) {
    return { triggered: false, progress: 0, reversals: 0 };
  }

  const nowMs = options.nowMs ?? samples[samples.length - 1].t;
  const windowMs = 950;
  const recent = samples.filter((s) => nowMs - s.t <= windowMs);
  if (recent.length < 6) {
    return { triggered: false, progress: 0, reversals: 0 };
  }

  const xs = recent.map((s) => s.x);
  const ys = recent.map((s) => s.y);
  const rangeX = Math.max(...xs) - Math.min(...xs);
  const rangeY = Math.max(...ys) - Math.min(...ys);

  // Measure horizontal path travel & direction reversals
  let reversals = 0;
  let prevDir = 0;
  let pathX = 0;
  for (let i = 1; i < recent.length; i++) {
    const dx = recent[i].x - recent[i - 1].x;
    pathX += Math.abs(dx);
    if (Math.abs(dx) >= 0.014) {
      const dir = Math.sign(dx);
      if (prevDir !== 0 && dir !== prevDir) {
        reversals += 1;
      }
      prevDir = dir;
    }
  }

  const durationSec = Math.max(0.15, (recent[recent.length - 1].t - recent[0].t) / 1000);
  const speedX = pathX / durationSec;

  const isHello = options.activeLabel === 'Hello';
  const requiredReversals = isHello ? 4 : 3;
  const minSpeed = isHello ? 0.62 : 0.34;
  const minRangeX = 0.095;

  const horizontalDominant = rangeX >= minRangeX && rangeX >= rangeY * 1.25;
  if (!horizontalDominant || speedX < minSpeed * 0.55) {
    return { triggered: false, progress: 0, reversals };
  }

  const progress = Math.min(1, reversals / requiredReversals);
  const triggered = reversals >= requiredReversals && speedX >= minSpeed;
  return { triggered, progress, reversals };
}

/**
 * Generates an aligned target hand ghost pose anchored directly onto the user's live
 * wrist position and palm size so they can match their fingers visually on the video feed.
 */
export function projectTargetGhostOntoUserHand(
  label: string,
  language: SignLanguageCode,
  userHands: Landmark3D[][],
  frameIndex = 0,
): Landmark3D[][] {
  let template = generateSimulatedHandPose(label, frameIndex, language);

  const walkthrough = getWalkthroughForSign(label, language);
  if (walkthrough.handsRequired === 2 && template.length === 1) {
    const support = generateSimulatedHandPose('Hello', 0, 'ASL')[0].map((p) => ({
      x: Math.min(0.95, p.x + 0.14),
      y: Math.min(0.95, p.y + 0.06),
      z: p.z,
    }));
    template = [template[0], support];
  }

  if (userHands.length === 0 || userHands[0].length !== 21) {
    return template;
  }

  const userWrist = userHands[0][0];
  const userScale = computeHandScale(userHands[0]);
  const tplWrist = template[0][0];
  const tplScale = computeHandScale(template[0]);
  const ratio = Math.max(0.5, Math.min(2.2, userScale / tplScale));

  return template.map((hand) =>
    hand.map((p) => ({
      x: userWrist.x + (p.x - tplWrist.x) * ratio,
      y: userWrist.y + (p.y - tplWrist.y) * ratio,
      z: userWrist.z + (p.z - tplWrist.z) * ratio,
    })),
  );
}

/**
 * Synthesizes a realistic "close but slightly off" hand posture for interactive Demo Hand
 * mode so users without a camera can see the coral/orange near-miss guidance and arrows.
 */
export function generateCloseDemoPose(
  label: string,
  language: SignLanguageCode,
  frameIndex = 0,
): Landmark3D[][] {
  const walkthrough = getWalkthroughForSign(label, language);
  const target = projectTargetGhostOntoUserHand(label, language, [], frameIndex);
  const neutralLabel =
    label === 'Hello' || label === 'Thank you' || label === 'Please' ? 'S' : 'Hello';
  const neutral = generateSimulatedHandPose(neutralLabel, 0);
  const check = walkthrough.steps[0]?.check ?? {};

  return target.map((hand, hIdx) => {
    const base = neutral[hIdx] ?? neutral[0];
    // Clone target hand and apply subtle realistic posture drift so joints sit in the "close" zone
    const out = hand.map((tp, i) => {
      if (i === 0) return { ...tp };
      // Subtle blend toward neutral for finger posture checks (keeps handshape clearly recognizable)
      const alpha = check.pinchPairs ? 0.92 : 0.72;
      return {
        x: base[i].x + (tp.x - base[i].x) * alpha,
        y: base[i].y + (tp.y - base[i].y) * alpha,
        z: base[i].z + (tp.z - base[i].z) * alpha,
      };
    });

    // If the step checks a pinch contact pair (e.g., F or O), open a small visible gap (~0.68 palm units)
    if (hIdx === 0 && check.pinchPairs && check.pinchPairs.length > 0) {
      const scale = computeHandScale(out);
      for (const [a, b] of check.pinchPairs) {
        const pa = out[a];
        const pb = out[b];
        let dx = pb.x - pa.x;
        let dy = pb.y - pa.y;
        const curDist = Math.hypot(dx, dy) || 0.001;
        dx /= curDist;
        dy /= curDist;
        const desiredDist = scale * 0.68;
        const delta = Math.max(0, (desiredDist - curDist) * 0.55);
        out[a] = { ...pa, x: pa.x - dx * delta, y: pa.y - dy * delta };
        out[b] = { ...pb, x: pb.x + dx * delta, y: pb.y + dy * delta };
      }
    }

    // If the step checks spreadPair ('apart' vs 'together'), nudge tips just outside target threshold
    if (hIdx === 0 && check.spreadPair) {
      const scale = computeHandScale(out);
      const [a, b] = check.spreadPair.pair;
      const pa = out[a];
      const pb = out[b];
      const dx = pb.x - pa.x;
      const dy = pb.y - pa.y;
      const curDist = Math.hypot(dx, dy) || 0.001;
      const desiredDist =
        check.spreadPair.mode === 'apart' ? scale * 0.38 : scale * 0.54;
      const shift = ((desiredDist - curDist) / curDist) * 0.5;
      out[a] = { ...pa, x: pa.x - dx * shift, y: pa.y - dy * shift };
      out[b] = { ...pb, x: pb.x + dx * shift, y: pb.y + dy * shift };
    }

    return out;
  });
}

/**
 * Generates a brisk horizontal wrist-shake animation sequence for Demo Hand retry testing.
 */
export function generateRetryGesturePose(frameIndex: number): Landmark3D[][] {
  const base = generateSimulatedHandPose('S', 0)[0];
  const shiftX = Math.sin(frameIndex * 0.95) * 0.095;
  return [
    base.map((p) => ({
      x: Math.max(0.08, Math.min(0.92, p.x + shiftX)),
      y: p.y,
      z: p.z,
    })),
  ];
}

export type HapticKind = 'close' | 'aligned' | 'retry';

/**
 * Triggers a gentle, cooldown-throttled haptic vibration when supported by the device.
 * Returns true if the cooldown window elapsed (allowing UI to pulse a visual cue too).
 */
export function triggerGentleHaptic(
  kind: HapticKind,
  lastTriggeredRef: { current: number },
  enabled = true,
  nowMs = Date.now(),
): boolean {
  const cooldownMs = kind === 'close' ? 1800 : kind === 'retry' ? 1200 : 650;
  if (nowMs - lastTriggeredRef.current < cooldownMs) {
    return false;
  }
  lastTriggeredRef.current = nowMs;

  if (!enabled) {
    return false;
  }

  const pattern =
    kind === 'close' ? 28 : kind === 'retry' ? [24, 45, 24] : [14, 30, 14];
  try {
    if (typeof navigator !== 'undefined' && typeof navigator.vibrate === 'function') {
      navigator.vibrate(pattern);
    }
  } catch {
    // Gracefully ignore vibration permission/platform restrictions
  }
  return true;
}

