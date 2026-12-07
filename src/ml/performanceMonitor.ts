import { PerformanceMode } from './types';

export interface PerformanceMonitorConfig {
  /** FPS below which the device is considered struggling (default 15) */
  lowFpsThreshold: number;
  /** How long FPS must stay below threshold before stepping down (default 3000ms) */
  sustainMs: number;
  /** Minimum warmup duration before evaluating FPS drops (default 2000ms) */
  warmupMs: number;
}

export interface PerformanceAction {
  mode: PerformanceMode;
  frameStride: number;
  targetResolution: { width: number; height: number };
  changed: boolean;
  reason: string | null;
}

/**
 * Pure adaptive performance monitor:
 * Tracks rolling FPS over a 1-second window. If FPS stays below `lowFpsThreshold`
 * continuously for `sustainMs`, automatically steps down:
 *   1. 'full' -> 'frame-skip' (runs ML inference on every 2nd frame)
 *   2. 'frame-skip' -> 'low-res-and-skip' (also lowers camera resolution to 320x240)
 */
export class AdaptivePerformanceMonitor {
  private readonly config: PerformanceMonitorConfig;
  private mode: PerformanceMode = 'full';
  private frameTimestamps: number[] = [];
  private startedAt: number | null = null;
  private lowFpsSince: number | null = null;
  private frameCounter = 0;
  private lastReason: string | null = null;

  constructor(config?: Partial<PerformanceMonitorConfig>) {
    this.config = {
      lowFpsThreshold: config?.lowFpsThreshold ?? 15,
      sustainMs: config?.sustainMs ?? 3000,
      warmupMs: config?.warmupMs ?? 2000,
    };
  }

  getMode(): PerformanceMode {
    return this.mode;
  }

  getFrameStride(): number {
    return this.mode === 'full' ? 1 : 2;
  }

  getTargetResolution(): { width: number; height: number } {
    return this.mode === 'low-res-and-skip'
      ? { width: 320, height: 240 }
      : { width: 640, height: 480 };
  }

  getReason(): string | null {
    return this.lastReason;
  }

  /**
   * Returns true if ML inference should run on this frame according to current stride.
   */
  shouldRunInference(): boolean {
    const stride = this.getFrameStride();
    this.frameCounter += 1;
    return this.frameCounter % stride === 0;
  }

  reset(): void {
    this.mode = 'full';
    this.frameTimestamps = [];
    this.startedAt = null;
    this.lowFpsSince = null;
    this.frameCounter = 0;
    this.lastReason = null;
  }

  /**
   * Records a frame timestamp (in ms) and returns current FPS + any performance tier change.
   */
  recordFrame(nowMs: number): { fps: number; action: PerformanceAction } {
    if (this.startedAt === null) {
      this.startedAt = nowMs;
    }

    this.frameTimestamps.push(nowMs);
    while (this.frameTimestamps.length > 0 && nowMs - this.frameTimestamps[0] > 1000) {
      this.frameTimestamps.shift();
    }

    const elapsedSinceStart = nowMs - this.startedAt;
    const windowSpanMs =
      this.frameTimestamps.length > 1
        ? Math.max(250, nowMs - this.frameTimestamps[0])
        : 1000;
    const fps =
      this.frameTimestamps.length > 1
        ? ((this.frameTimestamps.length - 1) * 1000) / windowSpanMs
        : this.frameTimestamps.length;

    let changed = false;

    if (elapsedSinceStart >= this.config.warmupMs) {
      if (fps < this.config.lowFpsThreshold) {
        if (this.lowFpsSince === null) {
          this.lowFpsSince = nowMs;
        } else if (nowMs - this.lowFpsSince >= this.config.sustainMs) {
          if (this.mode === 'full') {
            this.mode = 'frame-skip';
            this.lastReason = `FPS stayed below ${this.config.lowFpsThreshold} (${fps.toFixed(1)} fps). Switched to every-2nd-frame inference.`;
            this.lowFpsSince = nowMs; // Reset timer before escalating further
            changed = true;
          } else if (this.mode === 'frame-skip') {
            this.mode = 'low-res-and-skip';
            this.lastReason = `FPS remained below ${this.config.lowFpsThreshold} (${fps.toFixed(1)} fps). Reduced camera to 320×240 + every-2nd-frame inference.`;
            this.lowFpsSince = null;
            changed = true;
          }
        }
      } else {
        this.lowFpsSince = null;
      }
    }

    return {
      fps,
      action: {
        mode: this.mode,
        frameStride: this.getFrameStride(),
        targetResolution: this.getTargetResolution(),
        changed,
        reason: this.lastReason,
      },
    };
  }
}
