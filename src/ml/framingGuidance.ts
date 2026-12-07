import { computeHandScale } from './normalization';
import { LANDMARK_COUNT, Landmark3D } from './types';

export type HandFramingState = 'ok' | 'no-hand' | 'too-small' | 'edge-clipped';

export interface HandFramingGuidance {
  state: HandFramingState;
  /** Whether the translucent target framing box should be emphasized */
  showTargetBox: boolean;
  /** Short, actionable guidance copy (null when framing is good) */
  message: string | null;
  /** Optional secondary tip (e.g., front light / distance hint) */
  secondaryTip: string | null;
  /** Measured palm scale in normalized coordinates (0 when no hand) */
  palmScale: number;
  /** Measured bounding box span (max of width, height) in normalized [0..1] space */
  boundingSpan: number;
}

const EDGE_MARGIN = 0.035;
const MIN_PALM_SCALE = 0.075;
const MIN_BOUNDING_SPAN = 0.15;

/**
 * Evaluates hand framing purely from 21 normalized [0..1] landmarks (no video/image access).
 * Produces actionable on-screen guidance when no hand is found, hand is too far/small,
 * or fingertips/wrist are clipped against the frame edge.
 */
export function evaluateHandFraming(params: {
  hands: Landmark3D[][];
  noHandSeconds: number;
  noHandGuidanceDelaySeconds?: number;
}): HandFramingGuidance {
  const { hands, noHandSeconds, noHandGuidanceDelaySeconds = 3 } = params;

  if (!hands.length || hands[0].length !== LANDMARK_COUNT) {
    const delayed = noHandSeconds >= noHandGuidanceDelaySeconds;
    return {
      state: 'no-hand',
      showTargetBox: true,
      message: delayed
        ? 'No hand found — center your hand in the box and add front light'
        : 'Center your hand inside the target box',
      secondaryTip: delayed
        ? 'Hold your whole hand and wrist ~30–60 cm from the camera in even lighting.'
        : null,
      palmScale: 0,
      boundingSpan: 0,
    };
  }

  const primary = hands[0];
  let minX = Infinity;
  let maxX = -Infinity;
  let minY = Infinity;
  let maxY = -Infinity;

  for (const p of primary) {
    if (p.x < minX) minX = p.x;
    if (p.x > maxX) maxX = p.x;
    if (p.y < minY) minY = p.y;
    if (p.y > maxY) maxY = p.y;
  }

  const width = Math.max(0, maxX - minX);
  const height = Math.max(0, maxY - minY);
  const boundingSpan = Math.max(width, height);
  const palmScale = computeHandScale(primary);

  const edgeClipped =
    minX < EDGE_MARGIN ||
    maxX > 1 - EDGE_MARGIN ||
    minY < EDGE_MARGIN ||
    maxY > 1 - EDGE_MARGIN;

  if (edgeClipped) {
    return {
      state: 'edge-clipped',
      showTargetBox: true,
      message: 'Keep your whole hand and wrist inside the box',
      secondaryTip: 'Step slightly back or center your hand.',
      palmScale,
      boundingSpan,
    };
  }

  if (palmScale < MIN_PALM_SCALE || boundingSpan < MIN_BOUNDING_SPAN) {
    return {
      state: 'too-small',
      showTargetBox: true,
      message: 'Move hand closer to camera',
      secondaryTip: 'Fill roughly half the target box for clearer finger tracking.',
      palmScale,
      boundingSpan,
    };
  }

  return {
    state: 'ok',
    showTargetBox: false,
    message: null,
    secondaryTip: null,
    palmScale,
    boundingSpan,
  };
}
