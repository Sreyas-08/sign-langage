import {
  FEATURE_SET_GEOM_V1,
  FeatureSetVersion,
  HAND_GEOM_DIM,
  LANDMARK_COUNT,
  Landmark3D,
  SIGNED_LATERAL_GEOM_INDICES,
  SINGLE_HAND_DIM,
  TWO_HAND_DIM,
  TWO_HAND_ENGINEERED_DIM,
  TWO_HAND_GEOM_DIM,
} from './types';

export function distance3D(a: Landmark3D, b: Landmark3D): number {
  const dx = a.x - b.x;
  const dy = a.y - b.y;
  const dz = a.z - b.z;
  return Math.sqrt(dx * dx + dy * dy + dz * dz);
}

export function distance2D(a: Landmark3D, b: Landmark3D): number {
  const dx = a.x - b.x;
  const dy = a.y - b.y;
  return Math.sqrt(dx * dx + dy * dy);
}

/**
 * Computes a robust scale factor for a 21-point hand skeleton.
 * Uses the palm length (wrist #0 to middle MCP #9) blended with max wrist distance
 * so normalization remains stable across hand sizes, camera distance, and pitch angles.
 */
export function computeHandScale(landmarks: Landmark3D[]): number {
  if (landmarks.length < LANDMARK_COUNT) {
    return 1;
  }
  const wrist = landmarks[0];
  const middleMcp = landmarks[9];
  const palmLen = distance3D(wrist, middleMcp);

  let maxDist = 0;
  for (let i = 1; i < LANDMARK_COUNT; i++) {
    const d = distance3D(wrist, landmarks[i]);
    if (d > maxDist) maxDist = d;
  }

  // Primary scale is palm size; fall back to maxDist if palm is foreshortened
  const scale = palmLen > 1e-4 ? palmLen : maxDist;
  return scale > 1e-6 ? scale : 1;
}

/**
 * Converts MediaPipe normalized landmarks (where x and z are normalized by frame width,
 * and y is normalized by frame height) into isotropic square-frame units before
 * wrist-centering and palm-scaling.
 *
 * When frameAspectRatio === 1 (square training datasets like Massey 400x400 and Dan Rasband 200x200),
 * landmarks are returned unchanged. On non-square cameras (e.g., 9:16 portrait phones where
 * frameAspectRatio = 0.5625, or 16:9 webcams where frameAspectRatio = 1.778), scaling y by
 * (1 / frameAspectRatio) = (height / width) eliminates non-square stretch/squash.
 */
export function correctLandmarksForAspectRatio(
  landmarks: Landmark3D[],
  frameAspectRatio = 1,
): Landmark3D[] {
  if (
    !Number.isFinite(frameAspectRatio) ||
    frameAspectRatio <= 0 ||
    Math.abs(frameAspectRatio - 1) < 1e-4
  ) {
    return landmarks;
  }
  const yScale = 1 / frameAspectRatio;
  return landmarks.map((lm) => ({
    ...lm,
    y: lm.y * yScale,
  }));
}

/**
 * Converts live MediaPipe landmarks into the exact coordinate aspect ratio seen during model
 * training (Option B, without retraining):
 *   1. Convert live frame coordinates into isotropic 1:1 coordinates via (1 / liveFrameAspectRatio).
 *   2. Re-express those isotropic coordinates in a frame of `targetTrainingAspectRatio` (e.g., 16/9
 *      for INCLUDE-50 isl-dynamic-v1) by scaling y by `targetTrainingAspectRatio`.
 *
 * When `targetTrainingAspectRatio === 1`, this reduces exactly to `correctLandmarksForAspectRatio`.
 * When `liveFrameAspectRatio === targetTrainingAspectRatio`, y is unchanged (exact identity).
 */
export function adaptLandmarksToTargetAspectRatio(
  landmarks: Landmark3D[],
  liveFrameAspectRatio = 1,
  targetTrainingAspectRatio = 1,
): Landmark3D[] {
  const isotropic = correctLandmarksForAspectRatio(landmarks, liveFrameAspectRatio);
  if (
    !Number.isFinite(targetTrainingAspectRatio) ||
    targetTrainingAspectRatio <= 0 ||
    Math.abs(targetTrainingAspectRatio - 1) < 1e-4
  ) {
    return isotropic;
  }
  return isotropic.map((lm) => ({
    ...lm,
    y: lm.y * targetTrainingAspectRatio,
  }));
}

/**
 * Normalizes 21 hand landmarks:
 * 1. Converts live non-square coordinates to isotropic 1:1 and optionally re-expresses them into
 *    a model's single known `targetTrainingAspectRatio` (defaults to 1 = isotropic square).
 * 2. Translates origin to the wrist (landmark 0 -> [0, 0, 0]).
 * 3. Scales coordinates by hand size (wrist-to-middle-MCP distance).
 * Returns a flat 63-number feature vector [x0, y0, z0, ..., x20, y20, z20].
 */
export function normalizeHandLandmarks(
  landmarks: Landmark3D[],
  frameAspectRatio = 1,
  targetTrainingAspectRatio = 1,
): number[] {
  if (landmarks.length !== LANDMARK_COUNT) {
    return new Array<number>(SINGLE_HAND_DIM).fill(0);
  }

  const adapted = adaptLandmarksToTargetAspectRatio(
    landmarks,
    frameAspectRatio,
    targetTrainingAspectRatio,
  );
  const wrist = adapted[0];
  const scale = computeHandScale(adapted);
  const out = new Array<number>(SINGLE_HAND_DIM);

  for (let i = 0; i < LANDMARK_COUNT; i++) {
    const lm = adapted[i];
    out[i * 3] = (lm.x - wrist.x) / scale;
    out[i * 3 + 1] = (lm.y - wrist.y) / scale;
    out[i * 3 + 2] = (lm.z - wrist.z) / scale;
  }

  return out;
}

/**
 * Packs up to 2 hands into a fixed 126-element feature vector.
 * - Hand 0 occupies indices [0..62]
 * - Hand 1 occupies indices [63..125] (zero-padded if only 1 hand detected)
 * Sorting hands by horizontal wrist position (when 2 hands exist) ensures
 * consistent slot ordering for two-handed signs (e.g., Help or ISL alphabet).
 */
export function normalizeTwoHandFrame(
  hands: Landmark3D[][],
  frameAspectRatio = 1,
  targetTrainingAspectRatio = 1,
): number[] {
  const out = new Array<number>(TWO_HAND_DIM).fill(0);
  if (!hands.length) {
    return out;
  }

  const ordered =
    hands.length >= 2
      ? [...hands].slice(0, 2).sort((a, b) => (a[0]?.x ?? 0) - (b[0]?.x ?? 0))
      : [hands[0]];

  const first = normalizeHandLandmarks(ordered[0], frameAspectRatio, targetTrainingAspectRatio);
  for (let i = 0; i < SINGLE_HAND_DIM; i++) {
    out[i] = first[i];
  }

  if (ordered.length > 1) {
    const second = normalizeHandLandmarks(ordered[1], frameAspectRatio, targetTrainingAspectRatio);
    for (let i = 0; i < SINGLE_HAND_DIM; i++) {
      out[SINGLE_HAND_DIM + i] = second[i];
    }
  }

  return out;
}

function isHandBlockActive(vec: ReadonlyArray<number>, offset: number): boolean {
  for (let i = 0; i < SINGLE_HAND_DIM; i++) {
    if (Math.abs(vec[offset + i] ?? 0) > 1e-6) {
      return true;
    }
  }
  return false;
}

function mirrorSingleHandBlockInto(
  src: ReadonlyArray<number>,
  srcOffset: number,
  dst: number[],
  dstOffset: number,
): void {
  for (let i = 0; i < LANDMARK_COUNT; i++) {
    const sIdx = srcOffset + i * 3;
    const dIdx = dstOffset + i * 3;
    if (i === 0) {
      // Wrist stays centered at [0, 0, 0]
      dst[dIdx] = 0;
      dst[dIdx + 1] = 0;
      dst[dIdx + 2] = 0;
    } else {
      dst[dIdx] = -(src[sIdx] ?? 0);
      dst[dIdx + 1] = src[sIdx + 1] ?? 0;
      dst[dIdx + 2] = src[sIdx + 2] ?? 0;
    }
  }
}

export interface MirrorAugmentationOptions {
  language?: import('./types').SignLanguageCode;
  label?: string;
  /**
   * For ISL two-hand signs, horizontal mirroring is disabled by default unless
   * the specific sign label is explicitly allowlisted after review.
   */
  allowIslMirrorLabels?: ReadonlySet<string>;
}

/**
 * Horizontally mirrors a 126-feature two-hand normalized landmark vector:
 * - Negates all x coordinates (x -> -x) while keeping y, z, and wrist origin intact.
 * - When BOTH hand slots [0..62] and [63..125] are populated, SWAPS slot 0 and slot 1
 *   so left-to-right wrist slot ordering matches normalizeTwoHandFrame on a mirrored frame.
 * - When only 1 hand is populated in slot 0, mirrors x in slot 0 and keeps slot 1 zero-padded.
 * - For ISL, mirroring is skipped unless the label is explicitly allowlisted.
 */
export function mirrorTwoHandFeatureVector(
  vec: ReadonlyArray<number>,
  options?: MirrorAugmentationOptions,
): number[] {
  if (vec.length !== TWO_HAND_DIM) {
    throw new Error(`Expected ${TWO_HAND_DIM}-element feature vector, got ${vec.length}`);
  }

  if (options?.language === 'ISL') {
    const allowed = options.allowIslMirrorLabels;
    const label = options.label ?? '';
    if (!allowed || !allowed.has(label)) {
      return Array.from(vec);
    }
  }

  const out = new Array<number>(TWO_HAND_DIM).fill(0);
  const hand0Active = isHandBlockActive(vec, 0);
  const hand1Active = isHandBlockActive(vec, SINGLE_HAND_DIM);

  if (hand0Active && hand1Active) {
    // Two-hand frame: swap hand slots AND mirror x coordinates
    mirrorSingleHandBlockInto(vec, SINGLE_HAND_DIM, out, 0);
    mirrorSingleHandBlockInto(vec, 0, out, SINGLE_HAND_DIM);
  } else if (hand0Active) {
    // Single-hand frame: mirror x in slot 0, preserve zero-padding in slot 1
    mirrorSingleHandBlockInto(vec, 0, out, 0);
  } else if (hand1Active) {
    // Degenerate slot-1-only vector: normalize back into slot 0 mirrored
    mirrorSingleHandBlockInto(vec, SINGLE_HAND_DIM, out, 0);
  }

  return out;
}

function dot3(a: Landmark3D, b: Landmark3D): number {
  return a.x * b.x + a.y * b.y + a.z * b.z;
}

function sub3(a: Landmark3D, b: Landmark3D): Landmark3D {
  return { x: a.x - b.x, y: a.y - b.y, z: a.z - b.z };
}

function norm3(v: Landmark3D): number {
  return Math.sqrt(v.x * v.x + v.y * v.y + v.z * v.z);
}

function jointAngleNorm(a: Landmark3D, b: Landmark3D, c: Landmark3D): number {
  const v1 = sub3(a, b);
  const v2 = sub3(c, b);
  const n1 = norm3(v1);
  const n2 = norm3(v2);
  if (n1 < 1e-6 || n2 < 1e-6) return 0;
  const cosV = Math.max(-1, Math.min(1, dot3(v1, v2) / (n1 * n2)));
  return Math.acos(cosV) / Math.PI;
}

/**
 * Computes 19 deterministic hand-geometry features (geom-v1) for one hand block
 * in the wrist-centered, palm-scaled frame. Must match python_pipeline/pipeline_utils.py
 * within 1e-5. Missing hand slots return 19 zeros (handPresence = 0).
 */
export function extractSingleHandGeometry(vec: ReadonlyArray<number>, offset: number): number[] {
  if (!isHandBlockActive(vec, offset)) {
    return new Array<number>(HAND_GEOM_DIM).fill(0);
  }

  const lm: Landmark3D[] = new Array<Landmark3D>(LANDMARK_COUNT);
  for (let i = 0; i < LANDMARK_COUNT; i++) {
    lm[i] = {
      x: vec[offset + i * 3] ?? 0,
      y: vec[offset + i * 3 + 1] ?? 0,
      z: vec[offset + i * 3 + 2] ?? 0,
    };
  }

  const palmVec = sub3(lm[9], lm[0]);
  let palmSize = norm3(palmVec);
  let u: Landmark3D;
  if (palmSize < 1e-6) {
    palmSize = 1;
    u = { x: 0, y: -1, z: 0 };
  } else {
    u = { x: palmVec.x / palmSize, y: palmVec.y / palmSize, z: palmVec.z / palmSize };
  }

  const uXy = Math.hypot(u.x, u.y);
  const lImg: Landmark3D =
    uXy > 1e-6 ? { x: -u.y / uXy, y: u.x / uXy, z: 0 } : { x: 1, y: 0, z: 0 };

  const rawK = sub3(lm[5], lm[17]);
  const kDotU = dot3(rawK, u);
  const projK: Landmark3D = {
    x: rawK.x - kDotU * u.x,
    y: rawK.y - kDotU * u.y,
    z: rawK.z - kDotU * u.z,
  };
  const kNorm = norm3(projK);
  const kAxis: Landmark3D =
    kNorm > 1e-6
      ? { x: projK.x / kNorm, y: projK.y / kNorm, z: projK.z / kNorm }
      : { x: 0, y: 0, z: 0 };

  // R vs U features
  const tipDiff = sub3(lm[8], lm[12]);
  const pipDiff = sub3(lm[6], lm[10]);
  const tipLatRaw = dot3(tipDiff, lImg);
  const pipLatRaw = dot3(pipDiff, lImg);
  const indexMiddleTipLateral = tipLatRaw / palmSize;
  const indexMiddlePipLateral = pipLatRaw / palmSize;
  const indexMiddleTipDist = distance3D(lm[8], lm[12]) / palmSize;
  const indexMiddleCrossingOrder =
    Math.abs(pipLatRaw) < 1e-6 ? 0 : ((pipLatRaw > 0 ? 1 : -1) * tipLatRaw) / palmSize;
  const indexMiddleKnuckleOrder = dot3(tipDiff, kAxis) / palmSize;

  // C vs O features
  const thumbIndexDist = distance3D(lm[4], lm[8]);
  const thumbMiddleDist = distance3D(lm[4], lm[12]);
  const thumbIndexTipDist = thumbIndexDist / palmSize;
  const thumbMiddleTipDist = thumbMiddleDist / palmSize;
  const cOApertureRatio = (0.5 * (thumbIndexDist + thumbMiddleDist)) / palmSize;

  // E vs M features
  const mcpCenter: Landmark3D = {
    x: (lm[5].x + lm[9].x + lm[13].x) / 3,
    y: (lm[5].y + lm[9].y + lm[13].y) / 3,
    z: (lm[5].z + lm[9].z + lm[13].z) / 3,
  };
  const tipsImr: Landmark3D = {
    x: (lm[8].x + lm[12].x + lm[16].x) / 3,
    y: (lm[8].y + lm[12].y + lm[16].y) / 3,
    z: (lm[8].z + lm[12].z + lm[16].z) / 3,
  };
  const thumbRelMcp = sub3(lm[4], mcpCenter);
  const thumbRelTips = sub3(lm[4], tipsImr);

  const thumbBaseLateral = dot3(thumbRelMcp, lImg) / palmSize;
  const thumbBaseKnuckleOrder = dot3(thumbRelMcp, kAxis) / palmSize;
  const thumbBaseAxial = dot3(thumbRelMcp, u) / palmSize;
  const thumbVsTipsAxial = dot3(thumbRelTips, u) / palmSize;
  const thumbVsTipsDepthZ = thumbRelTips.z / palmSize;

  const curlThumb = jointAngleNorm(lm[1], lm[2], lm[4]);
  const curlIndex = 0.5 * (jointAngleNorm(lm[5], lm[6], lm[7]) + jointAngleNorm(lm[6], lm[7], lm[8]));
  const curlMiddle =
    0.5 * (jointAngleNorm(lm[9], lm[10], lm[11]) + jointAngleNorm(lm[10], lm[11], lm[12]));
  const curlRing =
    0.5 * (jointAngleNorm(lm[13], lm[14], lm[15]) + jointAngleNorm(lm[14], lm[15], lm[16]));
  const curlPinky =
    0.5 * (jointAngleNorm(lm[17], lm[18], lm[19]) + jointAngleNorm(lm[18], lm[19], lm[20]));

  return [
    1,
    indexMiddleTipLateral,
    indexMiddlePipLateral,
    indexMiddleTipDist,
    indexMiddleCrossingOrder,
    indexMiddleKnuckleOrder,
    thumbIndexTipDist,
    thumbMiddleTipDist,
    cOApertureRatio,
    thumbBaseLateral,
    thumbBaseKnuckleOrder,
    thumbBaseAxial,
    thumbVsTipsAxial,
    thumbVsTipsDepthZ,
    curlThumb,
    curlIndex,
    curlMiddle,
    curlRing,
    curlPinky,
  ];
}

/** Extracts the 38-element geom-v1 engineered feature vector (19 per hand slot). */
export function extractEngineeredHandFeatures(vec126: ReadonlyArray<number>): number[] {
  if (vec126.length !== TWO_HAND_DIM) {
    throw new Error(`Expected ${TWO_HAND_DIM}-element feature vector, got ${vec126.length}`);
  }
  return [
    ...extractSingleHandGeometry(vec126, 0),
    ...extractSingleHandGeometry(vec126, SINGLE_HAND_DIM),
  ];
}

/** Returns the 164-element geom-v1 vector: 126 normalized landmarks + 38 geometry features. */
export function appendEngineeredHandFeatures(vec126: ReadonlyArray<number>): number[] {
  if (vec126.length !== TWO_HAND_DIM) {
    throw new Error(`Expected ${TWO_HAND_DIM}-element feature vector, got ${vec126.length}`);
  }
  return [...vec126, ...extractEngineeredHandFeatures(vec126)];
}

function mirrorGeomBlock(block: ReadonlyArray<number>): number[] {
  const out = Array.from(block);
  for (const idx of SIGNED_LATERAL_GEOM_INDICES) {
    if (out[idx] !== 0) {
      out[idx] = -out[idx];
    }
  }
  return out;
}

/**
 * Horizontally mirrors a 164-feature geom-v1 vector consistently:
 * - Mirrors the 126-dim landmark block (negating x and swapping hand slots if 2 hands active).
 * - Swaps the two 19-dim geometry blocks if 2 hands active and flips signed lateral feature signs.
 */
export function mirrorEngineeredFeatureVector(
  vec164: ReadonlyArray<number>,
  options?: MirrorAugmentationOptions,
): number[] {
  if (vec164.length !== TWO_HAND_ENGINEERED_DIM) {
    throw new Error(
      `Expected ${TWO_HAND_ENGINEERED_DIM}-element feature vector, got ${vec164.length}`,
    );
  }

  if (options?.language === 'ISL') {
    const allowed = options.allowIslMirrorLabels;
    const label = options.label ?? '';
    if (!allowed || !allowed.has(label)) {
      return Array.from(vec164);
    }
  }

  const lmPart = vec164.slice(0, TWO_HAND_DIM);
  const geom0 = vec164.slice(TWO_HAND_DIM, TWO_HAND_DIM + HAND_GEOM_DIM);
  const geom1 = vec164.slice(TWO_HAND_DIM + HAND_GEOM_DIM, TWO_HAND_ENGINEERED_DIM);

  const mirroredLm = mirrorTwoHandFeatureVector(lmPart, options);
  const hand0Active = isHandBlockActive(lmPart, 0);
  const hand1Active = isHandBlockActive(lmPart, SINGLE_HAND_DIM);

  let mirroredGeom: number[];
  if (hand0Active && hand1Active) {
    mirroredGeom = [...mirrorGeomBlock(geom1), ...mirrorGeomBlock(geom0)];
  } else if (hand0Active) {
    mirroredGeom = [...mirrorGeomBlock(geom0), ...new Array<number>(HAND_GEOM_DIM).fill(0)];
  } else if (hand1Active) {
    mirroredGeom = [...mirrorGeomBlock(geom1), ...new Array<number>(HAND_GEOM_DIM).fill(0)];
  } else {
    mirroredGeom = new Array<number>(TWO_HAND_GEOM_DIM).fill(0);
  }

  return [...mirroredLm, ...mirroredGeom];
}

/**
 * Adapts a base 126-dim normalized landmark vector to the feature set expected by a loaded model
 * (`landmarks-v1` -> 126 dims, `geom-v1` -> 164 dims) so older user-trained 126-dim models
 * and newer 164-dim bundled models coexist seamlessly.
 */
export function buildModelInputFeatures(
  vec126: ReadonlyArray<number>,
  featureSetVersion?: FeatureSetVersion,
  expectedInputDim?: number,
): number[] {
  if (
    featureSetVersion === FEATURE_SET_GEOM_V1 ||
    expectedInputDim === TWO_HAND_ENGINEERED_DIM
  ) {
    return appendEngineeredHandFeatures(vec126);
  }
  return Array.from(vec126);
}

/**
 * Converts a normalized 63-element vector back to 21 Landmark3D objects.
 */
export function unflattenNormalizedLandmarks(vec: number[]): Landmark3D[] {
  const pts: Landmark3D[] = [];
  for (let i = 0; i < LANDMARK_COUNT; i++) {
    pts.push({
      x: vec[i * 3] ?? 0,
      y: vec[i * 3 + 1] ?? 0,
      z: vec[i * 3 + 2] ?? 0,
    });
  }
  return pts;
}

export interface FingerGeometry {
  /** Extension ratio per finger: > 1.25 extended, < 0.95 curled */
  thumbExtended: boolean;
  indexExtended: boolean;
  middleExtended: boolean;
  ringExtended: boolean;
  pinkyExtended: boolean;
  /** Continuous extension scores (0 curled .. 1 straight) */
  ext: {
    thumb: number;
    index: number;
    middle: number;
    ring: number;
    pinky: number;
  };
  /** Normalized distances between key tips (divided by palm scale) */
  thumbToIndex: number;
  thumbToMiddle: number;
  thumbToRing: number;
  thumbToPinky: number;
  indexToMiddle: number;
  middleToRing: number;
  ringToPinky: number;
  /** Index finger pointing direction vector (unit 2D) */
  indexDir: { x: number; y: number };
  /** Hand orientation: 'up' | 'down' | 'side' */
  handOrientation: 'up' | 'down' | 'side';
  /** Palm center in normalized coordinates */
  palmCenter: Landmark3D;
}

function clamp01(v: number): number {
  return Math.max(0, Math.min(1, v));
}

function angleAtJoint(a: Landmark3D, b: Landmark3D, c: Landmark3D): number {
  const v1x = a.x - b.x;
  const v1y = a.y - b.y;
  const v1z = a.z - b.z;
  const v2x = c.x - b.x;
  const v2y = c.y - b.y;
  const v2z = c.z - b.z;
  const n1 = Math.sqrt(v1x * v1x + v1y * v1y + v1z * v1z);
  const n2 = Math.sqrt(v2x * v2x + v2y * v2y + v2z * v2z);
  if (n1 < 1e-6 || n2 < 1e-6) return 0;
  const dot = (v1x * v2x + v1y * v2y + v1z * v2z) / (n1 * n2);
  return Math.acos(Math.max(-1, Math.min(1, dot))); // radians, pi = straight
}

/**
 * Extracts rotation- and scale-tolerant geometric finger features from 21 landmarks.
 */
export function extractFingerGeometry(
  rawLandmarks: Landmark3D[],
  frameAspectRatio = 1,
): FingerGeometry {
  const normVec = normalizeHandLandmarks(rawLandmarks, frameAspectRatio);
  const lm = unflattenNormalizedLandmarks(normVec);

  const wrist = lm[0];
  const palmCenter: Landmark3D = {
    x: (lm[0].x + lm[5].x + lm[9].x + lm[13].x + lm[17].x) / 5,
    y: (lm[0].y + lm[5].y + lm[9].y + lm[13].y + lm[17].y) / 5,
    z: (lm[0].z + lm[5].z + lm[9].z + lm[13].z + lm[17].z) / 5,
  };

  // Finger extension score combines joint straightness (PIP angle) + tip-to-wrist vs pip-to-wrist ratio
  const fingerScore = (mcp: number, pip: number, tip: number): number => {
    const pipAngle = angleAtJoint(lm[mcp], lm[pip], lm[tip]) / Math.PI; // 1.0 = straight, 0.3 = curled
    const tipDist = distance3D(lm[tip], wrist);
    const pipDist = Math.max(0.1, distance3D(lm[pip], wrist));
    const ratio = clamp01((tipDist / pipDist - 0.85) / 0.5);
    const angleTerm = clamp01((pipAngle - 0.45) / 0.45);
    return clamp01(0.55 * angleTerm + 0.45 * ratio);
  };

  // Thumb extension checks tip distance from index MCP (#5) and pinky MCP (#17)
  const thumbToPinkyMcp = distance3D(lm[4], lm[17]);
  const thumbIpToPinkyMcp = distance3D(lm[3], lm[17]);
  const thumbAngle = angleAtJoint(lm[1], lm[2], lm[4]) / Math.PI;
  const thumbScore = clamp01(
    0.5 * clamp01((thumbToPinkyMcp - 0.85) / 0.75) +
      0.3 * clamp01((thumbToPinkyMcp - thumbIpToPinkyMcp + 0.15) / 0.4) +
      0.2 * clamp01((thumbAngle - 0.55) / 0.35),
  );

  const ext = {
    thumb: thumbScore,
    index: fingerScore(5, 6, 8),
    middle: fingerScore(9, 10, 12),
    ring: fingerScore(13, 14, 16),
    pinky: fingerScore(17, 18, 20),
  };

  const idxDx = lm[8].x - lm[5].x;
  const idxDy = lm[8].y - lm[5].y;
  const idxLen = Math.hypot(idxDx, idxDy) || 1;
  const indexDir = { x: idxDx / idxLen, y: idxDy / idxLen };

  // Hand orientation via wrist -> middle MCP vector
  const palmDx = lm[9].x - lm[0].x;
  const palmDy = lm[9].y - lm[0].y;
  let handOrientation: 'up' | 'down' | 'side' = 'up';
  if (Math.abs(palmDx) > Math.abs(palmDy) * 1.15) {
    handOrientation = 'side';
  } else if (palmDy > 0.2) {
    handOrientation = 'down';
  } else {
    handOrientation = 'up';
  }

  const thumbGated =
    lm[4].visibility !== undefined && lm[4].visibility < 0;

  return {
    thumbExtended: thumbGated ? false : ext.thumb >= 0.55,
    indexExtended: ext.index >= 0.58,
    middleExtended: ext.middle >= 0.58,
    ringExtended: ext.ring >= 0.58,
    pinkyExtended: ext.pinky >= 0.58,
    ext: {
      ...ext,
      thumb: thumbGated ? 0 : ext.thumb,
    },
    thumbToIndex: distance3D(lm[4], lm[8]),
    thumbToMiddle: distance3D(lm[4], lm[12]),
    thumbToRing: distance3D(lm[4], lm[16]),
    thumbToPinky: distance3D(lm[4], lm[20]),
    indexToMiddle: distance3D(lm[8], lm[12]),
    middleToRing: distance3D(lm[12], lm[16]),
    ringToPinky: distance3D(lm[16], lm[20]),
    indexDir,
    handOrientation,
    palmCenter,
  };
}

export const THUMB_LANDMARK_INDICES = [1, 2, 3, 4] as const;
const VELOCITY_KEYPOINTS = [0, 4, 8, 12, 16, 20] as const;

/**
 * Light exponential moving average (EMA) filter applied ONLY to thumb landmarks (1-4).
 * Leaves wrist (0) and fingers (5-20) untouched so non-thumb responsiveness is unaffected.
 */
export class ThumbLandmarkSmoother {
  private prevThumbByHand: Array<Landmark3D[] | null> = [];
  private alpha: number;

  constructor(alpha = 0.6) {
    this.alpha = Math.min(1, Math.max(0.05, alpha));
  }

  setAlpha(alpha: number): void {
    this.alpha = Math.min(1, Math.max(0.05, alpha));
  }

  reset(): void {
    this.prevThumbByHand = [];
  }

  smoothHands(hands: Landmark3D[][], enabled = true): Landmark3D[][] {
    if (!hands.length) {
      this.reset();
      return [];
    }
    if (!enabled) {
      this.prevThumbByHand = hands.map((h) =>
        h.length === LANDMARK_COUNT ? THUMB_LANDMARK_INDICES.map((i) => ({ ...h[i] })) : null,
      );
      return hands.map((h) => h.map((p) => ({ ...p })));
    }

    const a = this.alpha;
    const out: Landmark3D[][] = [];
    const nextPrev: Array<Landmark3D[] | null> = [];

    for (let hi = 0; hi < hands.length; hi++) {
      const hand = hands[hi];
      if (hand.length !== LANDMARK_COUNT) {
        out.push(hand.map((p) => ({ ...p })));
        nextPrev.push(null);
        continue;
      }
      const prev = this.prevThumbByHand[hi] ?? null;
      const cloned = hand.map((p) => ({ ...p }));
      const nextThumb: Landmark3D[] = [];

      for (let ti = 0; ti < THUMB_LANDMARK_INDICES.length; ti++) {
        const idx = THUMB_LANDMARK_INDICES[ti];
        const curr = hand[idx];
        const p = prev?.[ti];
        const smoothed: Landmark3D = p
          ? {
              ...curr,
              x: a * curr.x + (1 - a) * p.x,
              y: a * curr.y + (1 - a) * p.y,
              z: a * curr.z + (1 - a) * p.z,
            }
          : { ...curr };
        cloned[idx] = smoothed;
        nextThumb.push(smoothed);
      }

      out.push(cloned);
      nextPrev.push(nextThumb);
    }

    this.prevThumbByHand = nextPrev;
    return out;
  }
}

export interface LowVisibilityThumbGateResult {
  landmarks: Landmark3D[];
  gated: boolean;
  reason: 'none' | 'low-visibility' | 'off-frame';
  thumbTipVisibility: number | null;
}

/**
 * Optional low-visibility thumb gating (off by default because MediaPipe HandLandmarker
 * does not populate per-landmark visibility on standard hand models).
 * When enabled and thumb tip (#4) or IP (#3) has visibility < threshold OR is off-frame,
 * treats the thumb as unknown (neutral compact anchor beside index base) instead of extended.
 */
export function applyLowVisibilityThumbGating(
  landmarks: Landmark3D[],
  threshold = 0.5,
  enabled = true,
): LowVisibilityThumbGateResult {
  if (landmarks.length !== LANDMARK_COUNT) {
    return { landmarks, gated: false, reason: 'none', thumbTipVisibility: null };
  }

  const tip = landmarks[4];
  const ip = landmarks[3];
  const tipVis = typeof tip.visibility === 'number' ? tip.visibility : null;
  const ipVis = typeof ip.visibility === 'number' ? ip.visibility : null;

  if (!enabled) {
    return { landmarks, gated: false, reason: 'none', thumbTipVisibility: tipVis };
  }

  const offFrame = tip.x < 0 || tip.x > 1 || tip.y < 0 || tip.y > 1;
  const lowVis =
    (tipVis !== null && tipVis < threshold) ||
    (ipVis !== null && ipVis < threshold);

  if (!offFrame && !lowVis) {
    return { landmarks, gated: false, reason: 'none', thumbTipVisibility: tipVis };
  }

  // Anchor thumb tip neutrally near MCP/index base (between lm[2] and lm[5]) rather than extended outward
  const cloned = landmarks.map((p) => ({ ...p }));
  const mcp = landmarks[2];
  const idxMcp = landmarks[5];
  cloned[3] = {
    ...ip,
    x: 0.65 * mcp.x + 0.35 * idxMcp.x,
    y: 0.65 * mcp.y + 0.35 * idxMcp.y,
    z: 0.65 * mcp.z + 0.35 * idxMcp.z,
  };
  cloned[4] = {
    ...tip,
    x: 0.4 * mcp.x + 0.6 * idxMcp.x,
    y: 0.4 * mcp.y + 0.6 * idxMcp.y,
    z: 0.4 * mcp.z + 0.6 * idxMcp.z,
    // Sentinel negative visibility marks thumb as gated/unknown for rule-based geometry
    visibility: -1,
  };

  return {
    landmarks: cloned,
    gated: true,
    reason: offFrame ? 'off-frame' : 'low-visibility',
    thumbTipVisibility: tipVis,
  };
}

/**
 * Computes hand velocity in palm-widths per second across wrist + 5 fingertips.
 * Scale-invariant and aspect-ratio-corrected so thresholds work identically across
 * phones, webcams, distances, and frame rates (15/30/60 FPS).
 */
export function computeHandVelocity(
  prevHands: Landmark3D[][],
  currHands: Landmark3D[][],
  dtMs: number,
  frameAspectRatio = 1,
): number {
  if (!prevHands.length || !currHands.length || dtMs <= 0) {
    return 0;
  }
  const prev = prevHands[0];
  const curr = currHands[0];
  if (prev.length !== LANDMARK_COUNT || curr.length !== LANDMARK_COUNT) {
    return 0;
  }

  const pIso = correctLandmarksForAspectRatio(prev, frameAspectRatio);
  const cIso = correctLandmarksForAspectRatio(curr, frameAspectRatio);
  const palmScale = Math.max(0.02, computeHandScale(cIso));
  const dtSec = Math.max(0.005, dtMs / 1000);

  let sumDist = 0;
  for (const idx of VELOCITY_KEYPOINTS) {
    sumDist += distance2D(pIso[idx], cIso[idx]);
  }
  const meanNormalizedDisp = sumDist / VELOCITY_KEYPOINTS.length / palmScale;
  return meanNormalizedDisp / dtSec;
}

/**
 * Jitter-resistant hand velocity tracker for live camera pipelines.
 * Applies a lightweight EMA low-pass filter (default alpha = 0.45) to the 6 velocity
 * keypoints ONLY for speed estimation (never modifies classifier landmarks).
 * Dampens high-frequency 1-3px MediaPipe sensor noise by ~2.5-3x while preserving
 * real letter-to-letter hand transitions (~3-4+ palm-widths/sec).
 */
export class SmoothedHandVelocityTracker {
  private alpha: number;
  private smoothedKeypoints: Landmark3D[] | null = null;

  constructor(alpha = 0.45) {
    this.alpha = Math.max(0.15, Math.min(1, alpha));
  }

  reset(): void {
    this.smoothedKeypoints = null;
  }

  update(hands: Landmark3D[][], dtMs: number, frameAspectRatio = 1): number {
    if (!hands.length || hands[0].length !== LANDMARK_COUNT) {
      this.smoothedKeypoints = null;
      return 0;
    }

    const iso = correctLandmarksForAspectRatio(hands[0], frameAspectRatio);
    const currKeypoints = VELOCITY_KEYPOINTS.map((idx) => ({ ...iso[idx] }));

    if (!this.smoothedKeypoints || dtMs <= 0) {
      this.smoothedKeypoints = currKeypoints;
      return 0;
    }

    const palmScale = Math.max(0.02, computeHandScale(iso));
    const dtSec = Math.max(0.005, dtMs / 1000);
    const a = this.alpha;

    let sumDist = 0;
    const nextSmoothed: Landmark3D[] = [];
    for (let i = 0; i < currKeypoints.length; i++) {
      const prev = this.smoothedKeypoints[i];
      const curr = currKeypoints[i];
      const filt: Landmark3D = {
        x: a * curr.x + (1 - a) * prev.x,
        y: a * curr.y + (1 - a) * prev.y,
        z: a * curr.z + (1 - a) * prev.z,
      };
      sumDist += distance2D(prev, filt);
      nextSmoothed.push(filt);
    }

    this.smoothedKeypoints = nextSmoothed;
    const meanNormalizedDisp = sumDist / VELOCITY_KEYPOINTS.length / palmScale;
    return meanNormalizedDisp / dtSec;
  }
}

/**
 * Computes the screen-pixel alignment offset between an object-cover <video> element
 * and an object-cover <canvas> element for a normalized landmark point (x, y).
 * When canvasW/canvasH matches videoW/videoH, dx = 0 and dy = 0 at every container aspect ratio.
 */
export function computeCoverOverlayAlignmentError(params: {
  videoWidth: number;
  videoHeight: number;
  canvasWidth: number;
  canvasHeight: number;
  containerWidth: number;
  containerHeight: number;
  point: { x: number; y: number };
}): { dx: number; dy: number; distPx: number } {
  const { videoWidth, videoHeight, canvasWidth, canvasHeight, containerWidth, containerHeight, point } = params;
  const vScale = Math.max(containerWidth / videoWidth, containerHeight / videoHeight);
  const vDrawW = videoWidth * vScale;
  const vDrawH = videoHeight * vScale;
  const vx = (containerWidth - vDrawW) / 2 + point.x * vDrawW;
  const vy = (containerHeight - vDrawH) / 2 + point.y * vDrawH;

  const cScale = Math.max(containerWidth / canvasWidth, containerHeight / canvasHeight);
  const cDrawW = canvasWidth * cScale;
  const cDrawH = canvasHeight * cScale;
  const cx = (containerWidth - cDrawW) / 2 + point.x * cDrawW;
  const cy = (containerHeight - cDrawH) / 2 + point.y * cDrawH;

  const dx = cx - vx;
  const dy = cy - vy;
  return { dx, dy, distPx: Math.hypot(dx, dy) };
}
