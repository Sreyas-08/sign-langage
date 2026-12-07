import { computeHandScale } from './normalization';
import { Landmark3D } from './types';

export const TEACH_COUNTDOWN_SECONDS = 3;
export const TEACH_BURST_TARGET = 10;

export type TeachQualityIssueCode =
  | 'too-small'
  | 'out-of-frame'
  | 'low-confidence'
  | 'missing-second-hand';

export interface TeachQualityAssessment {
  status: 'none' | 'good' | 'warn';
  issues: TeachQualityIssueCode[];
  message: string;
  handCount: number;
  palmScale: number;
}

export interface TeachQualityOptions {
  requireTwoHands?: boolean;
}

export interface TeachCaptureGateInput {
  label: string;
  cameraState: string;
  handsDetected: number;
  isBusy: boolean;
}

export interface TeachCaptureGateResult {
  allowed: boolean;
  reason: string | null;
}

const EDGE_MARGIN = 0.035;
const MIN_PALM_SCALE = 0.11;
const MIN_HAND_SPAN = 0.17;
const MIN_CONFIDENCE = 0.65;

/**
 * Assesses live hand framing and tracking quality during Teach recording.
 * Warns when the hand is too small, partly out of frame, tracking confidence is low,
 * or only 1 hand is visible while recording a two-hand ISL sign.
 */
export function assessHandCaptureQuality(
  hands: Landmark3D[][],
  confidence: number,
  options?: TeachQualityOptions,
): TeachQualityAssessment {
  const requireTwoHands = Boolean(options?.requireTwoHands);
  const validHands = hands.filter((h) => h.length === 21);
  if (validHands.length === 0) {
    return {
      status: 'none',
      issues: [],
      message: requireTwoHands
        ? 'No hands detected — bring both hands clearly into view for two-hand ISL signs.'
        : 'No hand detected — hold your hand clearly in view to record.',
      handCount: 0,
      palmScale: 0,
    };
  }

  let minX = Infinity;
  let maxX = -Infinity;
  let minY = Infinity;
  let maxY = -Infinity;
  let nearEdge = false;

  for (const hand of validHands) {
    for (const pt of hand) {
      if (pt.x < minX) minX = pt.x;
      if (pt.x > maxX) maxX = pt.x;
      if (pt.y < minY) minY = pt.y;
      if (pt.y > maxY) maxY = pt.y;
      if (
        pt.x < EDGE_MARGIN ||
        pt.x > 1 - EDGE_MARGIN ||
        pt.y < EDGE_MARGIN ||
        pt.y > 1 - EDGE_MARGIN
      ) {
        nearEdge = true;
      }
    }
  }

  const palmScale = Math.min(...validHands.map((h) => computeHandScale(h)));
  const span = Math.max(maxX - minX, maxY - minY);

  const issues: TeachQualityIssueCode[] = [];
  const hints: string[] = [];

  if (requireTwoHands && validHands.length < 2) {
    issues.push('missing-second-hand');
    hints.push('1 of 2 hands detected — bring both hands into frame for two-hand ISL signs');
  }

  if (nearEdge) {
    issues.push('out-of-frame');
    hints.push('Hand is partly near the frame edge — center it inside view');
  }

  if (palmScale < MIN_PALM_SCALE || span < MIN_HAND_SPAN) {
    issues.push('too-small');
    hints.push('Hand looks small — move slightly closer to the camera');
  }

  if (confidence > 0 && confidence < MIN_CONFIDENCE) {
    issues.push('low-confidence');
    hints.push('Low tracking confidence — brighten lighting or hold steady');
  }

  if (issues.length > 0) {
    return {
      status: 'warn',
      issues,
      message: hints.slice(0, 2).join(' · '),
      handCount: validHands.length,
      palmScale,
    };
  }

  return {
    status: 'good',
    issues: [],
    message:
      validHands.length === 2
        ? 'Both hands framed clearly — ready to capture.'
        : 'Hand framed clearly — ready to capture.',
    handCount: validHands.length,
    palmScale,
  };
}

/**
 * Pure capture gating check for Teach mode.
 * Blocks capture with a clear actionable message whenever label is empty,
 * camera/demo feed is inactive, no hand is detected, or a capture is already running.
 */
export function evaluateTeachCaptureGate(
  input: TeachCaptureGateInput,
): TeachCaptureGateResult {
  if (input.isBusy) {
    return {
      allowed: false,
      reason: 'A capture is already in progress. Wait for it to finish or cancel first.',
    };
  }
  if (!input.label.trim()) {
    return {
      allowed: false,
      reason: 'Enter a sign label first (for example: "Coffee" or "Water").',
    };
  }
  const feedReady = input.cameraState === 'active' || input.cameraState === 'simulated';
  if (!feedReady) {
    return {
      allowed: false,
      reason: 'Start your camera or Demo Feed before recording hand samples.',
    };
  }
  if (input.handsDetected <= 0) {
    return {
      allowed: false,
      reason: 'No hand detected in frame. Hold your hand clearly in view before capturing.',
    };
  }
  return { allowed: true, reason: null };
}
