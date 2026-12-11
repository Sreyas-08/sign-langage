import { FilesetResolver, HandLandmarker } from '@mediapipe/tasks-vision';
import { HAND_CONNECTIONS, HandednessLabel, Landmark3D, TrackedHand } from './types';

// Self-hosted MediaPipe assets in public/mediapipe/ (precached by Service Worker for 100% offline launch)
export const SELF_HOSTED_WASM_ROOT = '/mediapipe';
export const SELF_HOSTED_MODEL_URL = '/mediapipe/hand_landmarker.task';

export type TrackerStatus = 'idle' | 'loading' | 'ready' | 'error';

/**
 * Guarantees strictly increasing, finite millisecond timestamps for MediaPipe VIDEO mode
 * even across camera restarts, front/back switches, or background tab resumes.
 */
export function computeNextMonotonicTimestamp(
  rawTimestampMs: number,
  lastTimestampMs: number,
): number {
  const safeRaw = Number.isFinite(rawTimestampMs) && rawTimestampMs >= 0 ? rawTimestampMs : 0;
  const rounded = Math.round(safeRaw);
  if (lastTimestampMs < 0) {
    return rounded;
  }
  return rounded > lastTimestampMs ? rounded : lastTimestampMs + 1;
}

/**
 * Browser-only MediaPipe HandLandmarker wrapper running via self-hosted WebAssembly/WebGL.
 * Detects up to 2 hands and extracts 21 3D landmarks per hand per video frame.
 */
export class BrowserHandTracker {
  private landmarker: HandLandmarker | null = null;
  private initPromise: Promise<void> | null = null;
  private status: TrackerStatus = 'idle';
  private errorMessage: string | null = null;
  private lastVideoTime = -1;
  private lastTimestampMs = -1;

  /**
   * Call whenever the underlying MediaStream changes (camera restart, front/back switch,
   * or resume from background). Resets `lastVideoTime` so the new stream's first frame
   * is never skipped while preserving monotonically increasing `lastTimestampMs` for MediaPipe.
   */
  resetTiming(): void {
    this.lastVideoTime = -1;
  }

  getStatus(): TrackerStatus {
    return this.status;
  }

  getError(): string | null {
    return this.errorMessage;
  }

  async initialize(): Promise<void> {
    if (this.landmarker && this.status === 'ready') return;
    if (this.initPromise) return this.initPromise;

    this.status = 'loading';
    this.errorMessage = null;

    this.initPromise = (async () => {
      try {
        const vision = await FilesetResolver.forVisionTasks(SELF_HOSTED_WASM_ROOT);

        try {
          // Prefer GPU delegate for 20+ FPS on mid-range mobile devices
          this.landmarker = await HandLandmarker.createFromOptions(vision, {
            baseOptions: {
              modelAssetPath: SELF_HOSTED_MODEL_URL,
              delegate: 'GPU',
            },
            runningMode: 'VIDEO',
            numHands: 2,
            minHandDetectionConfidence: 0.55,
            minHandPresenceConfidence: 0.55,
            minTrackingConfidence: 0.5,
          });
        } catch {
          // Automatic fallback to CPU WASM delegate if WebGL delegate is unavailable
          this.landmarker = await HandLandmarker.createFromOptions(vision, {
            baseOptions: {
              modelAssetPath: SELF_HOSTED_MODEL_URL,
              delegate: 'CPU',
            },
            runningMode: 'VIDEO',
            numHands: 2,
            minHandDetectionConfidence: 0.55,
            minHandPresenceConfidence: 0.55,
            minTrackingConfidence: 0.5,
          });
        }

        this.status = 'ready';
      } catch (err) {
        this.status = 'error';
        this.errorMessage =
          err instanceof Error
            ? err.message
            : 'Unable to load local MediaPipe hand tracking model.';
        this.initPromise = null;
        throw err;
      }
    })();

    return this.initPromise;
  }

  detectFrame(video: HTMLVideoElement, timestampMs: number): TrackedHand[] {
    if (!this.landmarker || this.status !== 'ready') return [];
    if (video.readyState < 2 || video.videoWidth === 0 || video.videoHeight === 0) {
      return [];
    }

    if (video.currentTime === this.lastVideoTime) {
      return [];
    }
    this.lastVideoTime = video.currentTime;

    const monotonicTs = computeNextMonotonicTimestamp(timestampMs, this.lastTimestampMs);
    this.lastTimestampMs = monotonicTs;

    const result = this.landmarker.detectForVideo(video, monotonicTs);
    if (!result.landmarks || result.landmarks.length === 0) {
      return [];
    }

    return result.landmarks.map((lmList, idx) => {
      const cat = result.handedness?.[idx]?.[0];
      const rawName = cat?.categoryName ?? 'Unknown';
      const handedness: HandednessLabel =
        rawName === 'Left' || rawName === 'Right' ? rawName : 'Unknown';
      return {
        landmarks: lmList.map((p) => {
          const withVis = p as { x: number; y: number; z: number; visibility?: number; presence?: number };
          return {
            x: p.x,
            y: p.y,
            z: p.z,
            ...(typeof withVis.visibility === 'number' ? { visibility: withVis.visibility } : {}),
            ...(typeof withVis.presence === 'number' ? { presence: withVis.presence } : {}),
          };
        }),
        worldLandmarks: result.worldLandmarks?.[idx]?.map((p) => ({ x: p.x, y: p.y, z: p.z })),
        handedness,
        score: cat?.score ?? 0.9,
      };
    });
  }

  dispose(): void {
    this.landmarker?.close();
    this.landmarker = null;
    this.initPromise = null;
    this.lastVideoTime = -1;
    this.lastTimestampMs = -1;
    this.status = 'idle';
  }
}

export interface ThumbDebugOverlayOptions {
  enabled: boolean;
  rawHands?: Landmark3D[][];
  smoothedHands?: Landmark3D[][];
}

/**
 * Draws 21-point hand skeletons onto an overlay canvas.
 * High-contrast styling differentiates primary hand vs second hand cleanly.
 * When thumbDebug.enabled is true (off by default), highlights thumb landmarks 1-4
 * in distinct colors comparing raw (magenta dashed) vs smoothed (amber solid).
 */
export function drawHandSkeletonOverlay(
  ctx: CanvasRenderingContext2D,
  width: number,
  height: number,
  hands: Landmark3D[][],
  mirror: boolean,
  highContrast: boolean,
  thumbDebug?: ThumbDebugOverlayOptions,
): void {
  ctx.clearRect(0, 0, width, height);
  if (!hands.length) return;

  const palettes = highContrast
    ? [
        { line: '#facc15', outline: '#000000', joint: '#000000', tip: '#facc15', ring: '#ffffff' },
        { line: '#5eead4', outline: '#000000', joint: '#000000', tip: '#5eead4', ring: '#ffffff' },
      ]
    : [
        { line: '#ffffff', outline: '#0B1F3A', joint: '#5eead4', tip: '#5eead4', ring: '#0B1F3A' },
        { line: '#f7f4ee', outline: '#0B1F3A', joint: '#fbbf24', tip: '#fbbf24', ring: '#0B1F3A' },
      ];

  const px = (x: number) => (mirror ? (1 - x) * width : x * width);
  const py = (y: number) => y * height;

  hands.forEach((landmarks, handIdx) => {
    if (landmarks.length !== 21) return;
    const palette = palettes[handIdx % palettes.length];

    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';

    ctx.strokeStyle = palette.outline;
    ctx.lineWidth = highContrast ? 7 : 5.5;
    ctx.beginPath();
    for (const [a, b] of HAND_CONNECTIONS) {
      ctx.moveTo(px(landmarks[a].x), py(landmarks[a].y));
      ctx.lineTo(px(landmarks[b].x), py(landmarks[b].y));
    }
    ctx.stroke();

    ctx.strokeStyle = palette.line;
    ctx.lineWidth = 3;
    ctx.beginPath();
    for (const [a, b] of HAND_CONNECTIONS) {
      ctx.moveTo(px(landmarks[a].x), py(landmarks[a].y));
      ctx.lineTo(px(landmarks[b].x), py(landmarks[b].y));
    }
    ctx.stroke();

    const tips = new Set([4, 8, 12, 16, 20]);
    for (let i = 0; i < landmarks.length; i++) {
      const x = px(landmarks[i].x);
      const y = py(landmarks[i].y);
      const r = i === 0 ? 6 : tips.has(i) ? 5.5 : 4.5;

      ctx.beginPath();
      ctx.arc(x, y, r, 0, Math.PI * 2);
      ctx.fillStyle = tips.has(i) ? palette.tip : palette.joint;
      ctx.fill();
      ctx.lineWidth = 1.75;
      ctx.strokeStyle = palette.ring;
      ctx.stroke();
    }
  });

  // Off-by-default Thumb Debug Overlay: raw (magenta dashed) vs smoothed (amber solid) for landmarks 1-4
  if (thumbDebug?.enabled) {
    const thumbChain = [0, 1, 2, 3, 4];
    const rawList = thumbDebug.rawHands ?? hands;
    const smoothList = thumbDebug.smoothedHands ?? hands;

    rawList.forEach((rawLm, hi) => {
      if (rawLm.length !== 21) return;
      ctx.save();
      ctx.strokeStyle = '#f43f5e';
      ctx.lineWidth = 2.5;
      ctx.setLineDash([5, 4]);
      ctx.beginPath();
      for (let i = 0; i < thumbChain.length - 1; i++) {
        const a = rawLm[thumbChain[i]];
        const b = rawLm[thumbChain[i + 1]];
        ctx.moveTo(px(a.x), py(a.y));
        ctx.lineTo(px(b.x), py(b.y));
      }
      ctx.stroke();
      ctx.setLineDash([]);
      for (const idx of [1, 2, 3, 4]) {
        const pt = rawLm[idx];
        ctx.beginPath();
        ctx.arc(px(pt.x), py(pt.y), 7, 0, Math.PI * 2);
        ctx.strokeStyle = '#f43f5e';
        ctx.lineWidth = 2;
        ctx.stroke();
      }

      const smoothLm = smoothList[hi];
      if (smoothLm && smoothLm.length === 21) {
        ctx.strokeStyle = '#f59e0b';
        ctx.lineWidth = 3.5;
        ctx.beginPath();
        for (let i = 0; i < thumbChain.length - 1; i++) {
          const a = smoothLm[thumbChain[i]];
          const b = smoothLm[thumbChain[i + 1]];
          ctx.moveTo(px(a.x), py(a.y));
          ctx.lineTo(px(b.x), py(b.y));
        }
        ctx.stroke();
        ctx.font = 'bold 11px monospace';
        for (const idx of [1, 2, 3, 4]) {
          const pt = smoothLm[idx];
          const x = px(pt.x);
          const y = py(pt.y);
          ctx.beginPath();
          ctx.arc(x, y, 5, 0, Math.PI * 2);
          ctx.fillStyle = '#f59e0b';
          ctx.fill();
          ctx.lineWidth = 1.5;
          ctx.strokeStyle = '#0B1F3A';
          ctx.stroke();
          ctx.fillStyle = '#ffffff';
          ctx.fillText(`T${idx}`, x + 8, y - 4);
        }
      }
      ctx.restore();
    });
  }
}
