import { HAND_CONNECTIONS, Landmark3D } from './types';
import {
  FINGER_LANDMARKS,
  LANDMARK_SHORT_NAMES,
  LandmarkStatus,
  MotionCueType,
  WalkthroughEvaluation,
  WalkthroughStep,
} from './walkthrough';

export interface WalkthroughOverlayOptions {
  width: number;
  height: number;
  userHands: Landmark3D[][];
  ghostHands: Landmark3D[][];
  step: WalkthroughStep;
  evaluation: WalkthroughEvaluation;
  mirror: boolean;
  highContrast: boolean;
  showGhostGuide: boolean;
  showLandmarkLabels: boolean;
  retryProgress?: number;
  timeMs: number;
}

function toPx(
  pt: Landmark3D,
  width: number,
  height: number,
  mirror: boolean,
): { x: number; y: number } {
  return {
    x: mirror ? (1 - pt.x) * width : pt.x * width,
    y: pt.y * height,
  };
}

function drawGhostSkeleton(
  ctx: CanvasRenderingContext2D,
  hands: Landmark3D[][],
  width: number,
  height: number,
  mirror: boolean,
  highContrast: boolean,
  highlightSet: Set<number>,
  secondarySet: Set<number>,
): void {
  if (!hands.length) return;
  ctx.save();
  ctx.lineCap = 'round';
  ctx.lineJoin = 'round';

  hands.forEach((landmarks, handIdx) => {
    if (landmarks.length !== 21) return;
    const activeTargetSet = handIdx === 0 ? highlightSet : secondarySet;
    ctx.setLineDash([7, 6]);
    ctx.lineWidth = handIdx === 0 ? 3 : 2.5;
    ctx.strokeStyle = highContrast
      ? 'rgba(250, 204, 21, 0.55)'
      : handIdx === 0
        ? 'rgba(45, 212, 191, 0.58)'
        : 'rgba(192, 132, 252, 0.50)';

    ctx.beginPath();
    for (const [a, b] of HAND_CONNECTIONS) {
      const pa = toPx(landmarks[a], width, height, mirror);
      const pb = toPx(landmarks[b], width, height, mirror);
      ctx.moveTo(pa.x, pa.y);
      ctx.lineTo(pb.x, pb.y);
    }
    ctx.stroke();
    ctx.setLineDash([]);

    // Target landmark target rings on ghost hand for focus joints
    for (let i = 0; i < landmarks.length; i++) {
      if (!activeTargetSet.has(i) && i !== 0) continue;
      const p = toPx(landmarks[i], width, height, mirror);
      ctx.beginPath();
      ctx.arc(p.x, p.y, activeTargetSet.has(i) ? 6.5 : 3.5, 0, Math.PI * 2);
      ctx.fillStyle = activeTargetSet.has(i)
        ? highContrast
          ? 'rgba(250, 204, 21, 0.25)'
          : handIdx === 0
            ? 'rgba(45, 212, 191, 0.28)'
            : 'rgba(192, 132, 252, 0.28)'
        : 'rgba(194, 208, 224, 0.25)';
      ctx.fill();
      ctx.lineWidth = 1.5;
      ctx.strokeStyle = highContrast
        ? 'rgba(250, 204, 21, 0.75)'
        : handIdx === 0
          ? 'rgba(45, 212, 191, 0.78)'
          : 'rgba(192, 132, 252, 0.75)';
      ctx.stroke();
    }
  });

  ctx.restore();
}

function drawMotionArrow(
  ctx: CanvasRenderingContext2D,
  cue: MotionCueType,
  anchor: { x: number; y: number },
  timeMs: number,
  highContrast: boolean,
): void {
  if (cue === 'none') return;
  const pulse = (Math.sin(timeMs / 260) + 1) * 0.5;
  const color = highContrast ? '#facc15' : '#2DD4BF';

  ctx.save();
  ctx.strokeStyle = color;
  ctx.fillStyle = color;
  ctx.lineWidth = 3;
  ctx.lineCap = 'round';
  ctx.lineJoin = 'round';

  const drawArrowHead = (x: number, y: number, angle: number) => {
    const size = 9;
    ctx.beginPath();
    ctx.moveTo(x, y);
    ctx.lineTo(x - size * Math.cos(angle - 0.5), y - size * Math.sin(angle - 0.5));
    ctx.lineTo(x - size * Math.cos(angle + 0.5), y - size * Math.sin(angle + 0.5));
    ctx.closePath();
    ctx.fill();
  };

  const cx = anchor.x;
  const cy = Math.max(54, anchor.y - 34);

  if (cue === 'wave-x') {
    const span = 46;
    ctx.beginPath();
    ctx.moveTo(cx - span, cy);
    ctx.quadraticCurveTo(cx, cy - 14, cx + span, cy);
    ctx.stroke();
    drawArrowHead(cx + span, cy, 0.2);
    drawArrowHead(cx - span, cy, Math.PI - 0.2);
  } else if (cue === 'nod-y') {
    const span = 34;
    const x = cx + 48;
    ctx.beginPath();
    ctx.moveTo(x, cy - span * 0.5);
    ctx.lineTo(x, cy + span);
    ctx.stroke();
    drawArrowHead(x, cy - span * 0.5, -Math.PI / 2);
    drawArrowHead(x, cy + span, Math.PI / 2);
  } else if (cue === 'forward-down') {
    ctx.beginPath();
    ctx.moveTo(cx - 18, cy - 12);
    ctx.quadraticCurveTo(cx + 12, cy - 6, cx + 36, cy + 28);
    ctx.stroke();
    drawArrowHead(cx + 36, cy + 28, Math.PI * 0.34);
  } else if (cue === 'lift-up') {
    const yStart = cy + 24;
    const yEnd = cy - 30 - pulse * 6;
    ctx.beginPath();
    ctx.moveTo(cx, yStart);
    ctx.lineTo(cx, yEnd);
    ctx.stroke();
    drawArrowHead(cx, yEnd, -Math.PI / 2);
  } else if (cue === 'circle') {
    const r = 24;
    ctx.beginPath();
    ctx.arc(cx, cy + 16, r, -Math.PI * 0.8, Math.PI * 0.9);
    ctx.stroke();
    const endAngle = Math.PI * 0.9;
    drawArrowHead(
      cx + Math.cos(endAngle) * r,
      cy + 16 + Math.sin(endAngle) * r,
      endAngle + Math.PI / 2,
    );
  } else if (cue === 'j-hook') {
    ctx.beginPath();
    ctx.moveTo(cx + 22, cy - 14);
    ctx.lineTo(cx + 22, cy + 24);
    ctx.quadraticCurveTo(cx + 22, cy + 44, cx - 8, cy + 36);
    ctx.stroke();
    drawArrowHead(cx - 8, cy + 36, Math.PI + 0.35);
  } else if (cue === 'z-zigzag') {
    ctx.beginPath();
    ctx.moveTo(cx - 32, cy - 14);
    ctx.lineTo(cx + 28, cy - 14);
    ctx.lineTo(cx - 28, cy + 22);
    ctx.lineTo(cx + 32, cy + 22);
    ctx.stroke();
    drawArrowHead(cx + 32, cy + 22, 0);
  } else if (cue === 'pinch-tap') {
    const gap = 8 + pulse * 10;
    ctx.beginPath();
    ctx.moveTo(cx - gap - 14, cy);
    ctx.lineTo(cx - gap, cy);
    ctx.moveTo(cx + gap + 14, cy);
    ctx.lineTo(cx + gap, cy);
    ctx.stroke();
    drawArrowHead(cx - gap, cy, 0);
    drawArrowHead(cx + gap, cy, Math.PI);
  } else if (cue === 'palms-together') {
    const gap = 12 + (1 - pulse) * 14;
    ctx.beginPath();
    ctx.moveTo(cx - gap - 22, cy + 12);
    ctx.lineTo(cx - gap, cy + 12);
    ctx.moveTo(cx + gap + 22, cy + 12);
    ctx.lineTo(cx + gap, cy + 12);
    ctx.stroke();
    drawArrowHead(cx - gap, cy + 12, 0);
    drawArrowHead(cx + gap, cy + 12, Math.PI);
  }

  ctx.restore();
}

interface LabelBox {
  x: number;
  y: number;
  w: number;
  h: number;
}

function boxesOverlap(a: LabelBox, b: LabelBox, pad = 4): boolean {
  return (
    a.x < b.x + b.w + pad &&
    a.x + a.w + pad > b.x &&
    a.y < b.y + b.h + pad &&
    a.y + a.h + pad > b.y
  );
}

function statusColors(
  status: LandmarkStatus | undefined,
  highContrast: boolean,
): { stroke: string; fill: string; text: string; stem: string; glyph: string } {
  if (status === 'aligned') {
    return {
      stroke: '#10b981',
      fill: 'rgba(16, 185, 129, 0.28)',
      text: '#a7f3d0',
      stem: 'rgba(16, 185, 129, 0.75)',
      glyph: '✓',
    };
  }
  if (status === 'close') {
    return {
      stroke: highContrast ? '#fb7185' : '#f97316',
      fill: 'rgba(249, 115, 22, 0.3)',
      text: '#fed7aa',
      stem: 'rgba(249, 115, 22, 0.85)',
      glyph: '↗',
    };
  }
  return {
    stroke: highContrast ? '#facc15' : '#f59e0b',
    fill: 'rgba(245, 158, 11, 0.28)',
    text: '#fde68a',
    stem: 'rgba(245, 158, 11, 0.75)',
    glyph: '•',
  };
}

function drawCorrectionVector(
  ctx: CanvasRenderingContext2D,
  from: { x: number; y: number },
  to: { x: number; y: number },
  color: string,
  pulse: number,
): void {
  const dx = to.x - from.x;
  const dy = to.y - from.y;
  const dist = Math.hypot(dx, dy);
  if (dist < 10) return;

  const ux = dx / dist;
  const uy = dy / dist;
  const startX = from.x + ux * 10;
  const startY = from.y + uy * 10;
  const endX = to.x - ux * 6;
  const endY = to.y - uy * 6;
  const angle = Math.atan2(dy, dx);

  ctx.save();
  ctx.strokeStyle = color;
  ctx.fillStyle = color;
  ctx.lineWidth = 2.6 + pulse * 0.8;
  ctx.lineCap = 'round';
  ctx.setLineDash([4, 3]);
  ctx.beginPath();
  ctx.moveTo(startX, startY);
  ctx.lineTo(endX, endY);
  ctx.stroke();
  ctx.setLineDash([]);

  const head = 7.5;
  ctx.beginPath();
  ctx.moveTo(endX, endY);
  ctx.lineTo(endX - head * Math.cos(angle - 0.55), endY - head * Math.sin(angle - 0.55));
  ctx.lineTo(endX - head * Math.cos(angle + 0.55), endY - head * Math.sin(angle + 0.55));
  ctx.closePath();
  ctx.fill();
  ctx.restore();
}

function drawLandmarkTag(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  text: string,
  status: LandmarkStatus | undefined,
  highContrast: boolean,
  canvasWidth: number,
  canvasHeight: number,
  palmCenter: { x: number; y: number },
  placedBoxes: LabelBox[],
): void {
  const palette = statusColors(status, highContrast);
  ctx.save();
  ctx.font = '600 11px "Plus Jakarta Sans", system-ui, sans-serif';
  const padX = 7;
  const h = 21;
  const textW = ctx.measureText(text).width;
  const boxW = textW + padX * 2;

  // Offset tag outward from palm center so callouts fan cleanly away from fingers
  const dx = x - palmCenter.x;
  const dy = y - palmCenter.y;
  const len = Math.hypot(dx, dy) || 1;
  const offX = (dx / len) * 34;
  const offY = (dy / len) * 28;

  let bx = x + offX - boxW / 2;
  let by = y + offY - h / 2;
  bx = Math.max(8, Math.min(canvasWidth - boxW - 8, bx));
  by = Math.max(44, Math.min(canvasHeight - h - 84, by));

  // Resolve vertical overlaps against already-placed callout labels
  for (let attempt = 0; attempt < 8; attempt++) {
    const candidate: LabelBox = { x: bx, y: by, w: boxW, h };
    const hit = placedBoxes.find((b) => boxesOverlap(candidate, b, 5));
    if (!hit) break;
    const nudgeDir = by <= hit.y ? -1 : 1;
    by = Math.max(44, Math.min(canvasHeight - h - 84, hit.y + nudgeDir * (h + 6)));
  }

  placedBoxes.push({ x: bx, y: by, w: boxW, h });

  // Subtle leader stem
  ctx.beginPath();
  ctx.moveTo(x, y);
  ctx.lineTo(bx + boxW / 2, by + h / 2);
  ctx.strokeStyle = palette.stem;
  ctx.lineWidth = 1.5;
  ctx.stroke();

  // Crisp high-contrast label plate
  const r = 6;
  ctx.beginPath();
  ctx.roundRect(bx, by, boxW, h, r);
  ctx.fillStyle = 'rgba(11, 31, 58, 0.94)';
  ctx.fill();
  ctx.lineWidth = 1.5;
  ctx.strokeStyle = palette.stroke;
  ctx.stroke();

  ctx.fillStyle = palette.text;
  ctx.textBaseline = 'middle';
  ctx.fillText(text, bx + padX, by + h / 2 + 0.5);
  ctx.restore();
}

/**
 * Renders the live Guide Walkthrough overlay over the user's video feed:
 * - Translucent wrist-anchored target hand guide (optional)
 * - Live user hand skeleton
 * - Specific highlighted finger bones, pinch/spread alignment connectors,
 *   pulsing landmark rings, dual-coded status tags, and dynamic motion arrows.
 */
export function drawWalkthroughOverlay(
  ctx: CanvasRenderingContext2D,
  options: WalkthroughOverlayOptions,
): void {
  const {
    width,
    height,
    userHands,
    ghostHands,
    step,
    evaluation,
    mirror,
    highContrast,
    showGhostGuide,
    showLandmarkLabels,
    timeMs,
  } = options;

  ctx.clearRect(0, 0, width, height);

  const highlightSet = new Set(step.highlightLandmarks);
  const secondarySet = new Set(step.secondaryLandmarks ?? []);
  const focusBoneLandmarks = new Set<number>();
  for (const finger of step.focusFingers ?? []) {
    for (const idx of FINGER_LANDMARKS[finger]) {
      focusBoneLandmarks.add(idx);
    }
  }

  // 1. Draw target ghost guide anchored onto user's hand (or centered when no hand yet)
  if (showGhostGuide && ghostHands.length > 0) {
    drawGhostSkeleton(
      ctx,
      ghostHands,
      width,
      height,
      mirror,
      highContrast,
      highlightSet,
      secondarySet,
    );
  }

  const pulse = (Math.sin(timeMs / 240) + 1) * 0.5;

  // 2. Draw user's live tracked hands with targeted landmark highlighting
  userHands.forEach((landmarks, handIdx) => {
    if (landmarks.length !== 21) return;
    const isPrimary = handIdx === 0;
    const activeSet = isPrimary ? highlightSet : secondarySet;
    const statuses = isPrimary
      ? evaluation.landmarkStatuses
      : evaluation.secondaryLandmarkStatuses;

    const px = (i: number) => toPx(landmarks[i], width, height, mirror);
    const palmCenter = px(9);

    ctx.save();
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';

    // Base dark outline for legibility over bright or dark camera lighting
    ctx.strokeStyle = '#0B1F3A';
    ctx.lineWidth = 5.5;
    ctx.beginPath();
    for (const [a, b] of HAND_CONNECTIONS) {
      const pa = px(a);
      const pb = px(b);
      ctx.moveTo(pa.x, pa.y);
      ctx.lineTo(pb.x, pb.y);
    }
    ctx.stroke();

    // Base neutral skeleton lines
    ctx.strokeStyle = isPrimary ? '#ffffff' : 'rgba(247, 244, 238, 0.78)';
    ctx.lineWidth = 2.4;
    ctx.beginPath();
    for (const [a, b] of HAND_CONNECTIONS) {
      const pa = px(a);
      const pb = px(b);
      ctx.moveTo(pa.x, pa.y);
      ctx.lineTo(pb.x, pb.y);
    }
    ctx.stroke();

    // Emphasized focus finger bones (emerald aligned, coral close-nudge, amber adjust)
    if (isPrimary && focusBoneLandmarks.size > 0) {
      for (const [a, b] of HAND_CONNECTIONS) {
        if (!focusBoneLandmarks.has(a) || !focusBoneLandmarks.has(b)) continue;
        const pa = px(a);
        const pb = px(b);
        const boneStatus: LandmarkStatus =
          evaluation.stepMatched || statuses[b] === 'aligned' || statuses[a] === 'aligned'
            ? 'aligned'
            : statuses[b] === 'close' || statuses[a] === 'close'
              ? 'close'
              : 'adjust';
        const bonePalette = statusColors(boneStatus, highContrast);

        ctx.strokeStyle = bonePalette.stroke;
        ctx.lineWidth = 4.5;
        ctx.beginPath();
        ctx.moveTo(pa.x, pa.y);
        ctx.lineTo(pb.x, pb.y);
        ctx.stroke();
      }
    }

    // Pinch / contact / spread connector lines between landmark pairs
    if (isPrimary && step.connectorPairs) {
      for (const [a, b] of step.connectorPairs) {
        const pa = px(a);
        const pb = px(b);
        const pairStatus: LandmarkStatus =
          statuses[a] === 'aligned' && statuses[b] === 'aligned'
            ? 'aligned'
            : statuses[a] === 'close' || statuses[b] === 'close'
              ? 'close'
              : 'adjust';
        const pairPalette = statusColors(pairStatus, highContrast);
        ctx.save();
        ctx.setLineDash([5, 4]);
        ctx.strokeStyle = pairPalette.stroke;
        ctx.lineWidth = 2.6;
        ctx.beginPath();
        ctx.moveTo(pa.x, pa.y);
        ctx.lineTo(pb.x, pb.y);
        ctx.stroke();
        ctx.restore();
      }
    }

    // Directional pull arrows for "close but slightly off" landmarks pointing toward target ghost joints
    if (
      isPrimary &&
      evaluation.postureState === 'close' &&
      ghostHands[0] &&
      ghostHands[0].length === 21
    ) {
      const nudgeColor = highContrast ? '#fb7185' : '#f97316';
      for (const idx of evaluation.closeLandmarks.slice(0, 4)) {
        const livePt = px(idx);
        const targetPt = toPx(ghostHands[0][idx], width, height, mirror);
        drawCorrectionVector(ctx, livePt, targetPt, nudgeColor, pulse);
      }
    }

    // Draw all 21 joints; highlighted landmarks get pulsing outer rings + dual-coded status badges
    for (let i = 0; i < landmarks.length; i++) {
      const p = px(i);
      const highlighted = activeSet.has(i);
      if (!highlighted) {
        ctx.beginPath();
        ctx.arc(p.x, p.y, 3.2, 0, Math.PI * 2);
        ctx.fillStyle = '#5eead4';
        ctx.fill();
        ctx.lineWidth = 1.5;
        ctx.strokeStyle = '#0B1F3A';
        ctx.stroke();
        continue;
      }

      const jointStatus = statuses[i];
      const palette = statusColors(jointStatus, highContrast);
      const isClose = jointStatus === 'close';

      // Pulsing outer halo (stronger double-ring pulse when landmark is close-but-off)
      ctx.beginPath();
      ctx.arc(p.x, p.y, (isClose ? 13 : 11) + pulse * (isClose ? 6 : 4), 0, Math.PI * 2);
      ctx.fillStyle = palette.fill;
      ctx.fill();
      if (isClose) {
        ctx.lineWidth = 1.6;
        ctx.strokeStyle = palette.stroke;
        ctx.stroke();
      }

      // Core highlighted landmark circle
      ctx.beginPath();
      ctx.arc(p.x, p.y, 7.5, 0, Math.PI * 2);
      ctx.fillStyle = palette.stroke;
      ctx.fill();
      ctx.lineWidth = 2.2;
      ctx.strokeStyle = '#ffffff';
      ctx.stroke();

      // Dual-coded glyph inside joint (✓ aligned, ↗ close nudge, • adjust)
      ctx.fillStyle = '#0B1F3A';
      ctx.font = '700 9px system-ui, sans-serif';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText(palette.glyph, p.x, p.y + 0.5);
      ctx.textAlign = 'start';
    }

    // Draw anatomical callout tags for up to 4 priority highlighted landmarks so view stays clean
    if (showLandmarkLabels) {
      const placedBoxes: LabelBox[] = [];
      const priorityIndices = Array.from(activeSet).slice(0, 4);
      for (const idx of priorityIndices) {
        const p = px(idx);
        const st = statuses[idx];
        const palette = statusColors(st, highContrast);
        const shortName = LANDMARK_SHORT_NAMES[idx] ?? `#${idx}`;
        const labelText = `${palette.glyph} ${shortName}`;
        drawLandmarkTag(
          ctx,
          p.x,
          p.y,
          labelText,
          st,
          highContrast,
          width,
          height,
          palmCenter,
          placedBoxes,
        );
      }
    }

    ctx.restore();
  });

  // 2b. Cross-hand contact alignment connectors for two-handed ISL signs (e.g., dominant #8 -> supporting #4)
  if (step.crossHandPairs && step.crossHandPairs.length > 0) {
    const pairHands = userHands.length >= 2 ? userHands : showGhostGuide && ghostHands.length >= 2 ? ghostHands : null;
    if (pairHands && pairHands[0].length === 21 && pairHands[1].length === 21) {
      const aligned = evaluation.stepMatched && userHands.length >= 2;
      const stroke = aligned
        ? '#4ADE80'
        : highContrast
          ? '#facc15'
          : '#2DD4BF';
      ctx.save();
      ctx.setLineDash([5, 4]);
      ctx.strokeStyle = stroke;
      ctx.lineWidth = 2.6;
      for (const [h0Idx, h1Idx] of step.crossHandPairs) {
        const p0 = toPx(pairHands[0][h0Idx], width, height, mirror);
        const p1 = toPx(pairHands[1][h1Idx], width, height, mirror);
        ctx.beginPath();
        ctx.moveTo(p0.x, p0.y);
        ctx.lineTo(p1.x, p1.y);
        ctx.stroke();
      }
      ctx.restore();
    }
  }

  // 3. Pulsing coral border halo when hand pose is close-but-incorrect (visual companion to gentle haptic)
  if (evaluation.postureState === 'close') {
    ctx.save();
    ctx.strokeStyle = highContrast
      ? `rgba(251, 113, 133, ${0.42 + pulse * 0.35})`
      : `rgba(249, 115, 22, ${0.38 + pulse * 0.32})`;
    ctx.lineWidth = 6;
    ctx.strokeRect(3, 3, width - 6, height - 6);
    ctx.restore();
  }

  // 4. Draw directional motion arrow for dynamic signs (anchored to primary hand or ghost)
  if (step.motionCue && step.motionCue !== 'none') {
    const refHand = userHands[0] ?? ghostHands[0];
    if (refHand && refHand.length === 21) {
      const tipIdx = step.highlightLandmarks[step.highlightLandmarks.length - 1] ?? 9;
      const anchor = toPx(refHand[tipIdx], width, height, mirror);
      drawMotionArrow(ctx, step.motionCue, anchor, timeMs, highContrast);
    }
  }
}
