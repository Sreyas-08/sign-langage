export type CameraState = 'consent' | 'starting' | 'active' | 'paused' | 'simulated' | 'error';

export type CameraErrorCode =
  | 'permission-denied'
  | 'not-found'
  | 'in-use'
  | 'camera-lost'
  | 'insecure-context'
  | 'unknown';

export interface CameraErrorInfo {
  code: CameraErrorCode;
  title: string;
  message: string;
  actionHint: string;
}

export interface CameraTrackLike {
  kind?: string;
  readyState: 'live' | 'ended';
  muted?: boolean;
  stop: () => void;
  applyConstraints?: (constraints: MediaTrackConstraints) => Promise<void>;
  addEventListener?: (type: string, listener: () => void) => void;
  removeEventListener?: (type: string, listener: () => void) => void;
}

export interface CameraStreamLike {
  getTracks: () => CameraTrackLike[];
  getVideoTracks: () => CameraTrackLike[];
}

export interface CameraLifecycleSnapshot {
  cameraState: CameraState;
  facingMode: 'user' | 'environment';
  errorInfo: CameraErrorInfo | null;
  mediaStream: CameraStreamLike | null;
  hasLiveStream: boolean;
  isDetectionPaused: boolean;
  hasMultipleCameras: boolean;
  streamSessionId: number;
}

export interface CameraLifecycleDeps {
  getUserMedia?: (constraints: MediaStreamConstraints) => Promise<CameraStreamLike>;
  enumerateDevices?: () => Promise<Array<{ kind: string }>>;
  attachAndPlay?: (stream: CameraStreamLike) => Promise<void>;
  detachVideo?: () => void;
  isSecureContext?: () => boolean;
  setTimer?: (fn: () => void, ms: number) => ReturnType<typeof setTimeout>;
  clearTimer?: (id: ReturnType<typeof setTimeout>) => void;
  backgroundReleaseDelayMs?: number;
  muteGraceDelayMs?: number;
}

export const DEFAULT_BACKGROUND_RELEASE_DELAY_MS = 30_000;
export const DEFAULT_MUTE_GRACE_DELAY_MS = 2_500;

export function createCameraLostError(): CameraErrorInfo {
  return {
    code: 'camera-lost',
    title: 'Camera disconnected',
    message: 'Your camera was unplugged, revoked, or taken by another app.',
    actionHint: 'Reconnect or free your camera and tap Retry, or use Interactive Demo mode.',
  };
}

export function mapCameraError(
  err: unknown,
  options?: { isSecureContext?: boolean },
): CameraErrorInfo {
  const name = err instanceof Error ? err.name : '';

  const insecure =
    options?.isSecureContext === false ||
    (options?.isSecureContext === undefined &&
      typeof window !== 'undefined' &&
      !window.isSecureContext &&
      window.location.hostname !== 'localhost' &&
      window.location.hostname !== '127.0.0.1');

  if (insecure) {
    return {
      code: 'insecure-context',
      title: 'HTTPS required for camera access',
      message: 'Browsers only allow webcam access over a secure HTTPS connection (or localhost).',
      actionHint:
        'Open SignSpeak over HTTPS, or use Interactive Demo mode to explore sign recognition.',
    };
  }

  if (name === 'NotAllowedError' || name === 'PermissionDeniedError' || name === 'SecurityError') {
    return {
      code: 'permission-denied',
      title: 'Camera permission was denied',
      message: 'SignSpeak needs camera access to track your hand signs locally on your device.',
      actionHint:
        'Tap the camera icon in your browser address bar, allow camera access, then press Retry.',
    };
  }

  if (name === 'NotFoundError' || name === 'DevicesNotFoundError') {
    return {
      code: 'not-found',
      title: 'No camera found on this device',
      message: 'We could not detect a connected webcam or phone camera.',
      actionHint: 'Connect a camera and tap Retry, or try Interactive Demo mode below.',
    };
  }

  if (name === 'NotReadableError' || name === 'TrackStartError') {
    return {
      code: 'in-use',
      title: 'Camera is currently in use',
      message: 'Another app, video call, or browser tab is currently holding your camera.',
      actionHint: 'Close other apps using the camera and tap Retry.',
    };
  }

  if (name === 'AbortError') {
    return {
      code: 'unknown',
      title: 'Camera startup was interrupted',
      message: 'The camera request was interrupted before video playback started.',
      actionHint: 'Tap Retry to start your camera again, or try Interactive Demo mode.',
    };
  }

  return {
    code: 'unknown',
    title: 'Unable to start camera',
    message:
      err instanceof Error && err.message
        ? err.message
        : 'An unexpected camera error occurred.',
    actionHint: 'Check your device camera settings and tap Retry, or try Interactive Demo mode.',
  };
}

export function buildPrimaryCameraConstraints(
  requestedFacing: 'user' | 'environment',
): MediaStreamConstraints {
  return {
    video: {
      facingMode: { ideal: requestedFacing },
      width: { ideal: 640 },
      height: { ideal: 480 },
      frameRate: { ideal: 30 },
    },
    audio: false,
  };
}

export function buildOverconstrainedFallbackConstraints(
  requestedFacing: 'user' | 'environment',
): MediaStreamConstraints {
  return {
    video: {
      facingMode: { ideal: requestedFacing },
    },
    audio: false,
  };
}

function stopStreamTracks(stream: CameraStreamLike | null): void {
  if (!stream) return;
  try {
    for (const track of stream.getTracks()) {
      try {
        track.stop();
      } catch {
        // Ignore individual track stop failures
      }
    }
  } catch {
    // Ignore getTracks failure on partially torn-down streams
  }
}

function streamHasLiveVideoTrack(stream: CameraStreamLike | null): boolean {
  if (!stream) return false;
  try {
    const tracks = stream.getVideoTracks();
    return tracks.length > 0 && tracks.some((t) => t.readyState === 'live');
  } catch {
    return false;
  }
}

/**
 * Pure, testable camera lifecycle state machine that guarantees:
 * - No leaked streams when Stop, unmount, camera switch, or tab/language change happens during getUserMedia
 * - Clean stop + Retry UI when a camera track ends or stays muted
 * - Immediate detection pause + configurable background stream release on page hide
 * - Play AbortError never misreported as "camera in use"
 * - Camera On indicator strictly reflects live stream state
 */
export class CameraLifecycleController {
  private readonly deps: CameraLifecycleDeps;
  private readonly listeners = new Set<(snap: CameraLifecycleSnapshot) => void>();
  private readonly backgroundReleaseDelayMs: number;
  private readonly muteGraceDelayMs: number;

  private requestToken = 0;
  private disposed = false;
  private isPageHidden = false;
  private isTrackMuted = false;

  private stream: CameraStreamLike | null = null;
  private trackCleanups: Array<() => void> = [];
  private backgroundTimer: ReturnType<typeof setTimeout> | null = null;
  private muteTimer: ReturnType<typeof setTimeout> | null = null;

  private state: CameraLifecycleSnapshot = {
    cameraState: 'consent',
    facingMode: 'user',
    errorInfo: null,
    mediaStream: null,
    hasLiveStream: false,
    isDetectionPaused: false,
    hasMultipleCameras: false,
    streamSessionId: 0,
  };

  constructor(deps: CameraLifecycleDeps = {}) {
    this.deps = deps;
    this.backgroundReleaseDelayMs =
      deps.backgroundReleaseDelayMs ?? DEFAULT_BACKGROUND_RELEASE_DELAY_MS;
    this.muteGraceDelayMs = deps.muteGraceDelayMs ?? DEFAULT_MUTE_GRACE_DELAY_MS;
  }

  getSnapshot(): CameraLifecycleSnapshot {
    return this.state;
  }

  subscribe(listener: (snap: CameraLifecycleSnapshot) => void): () => void {
    this.listeners.add(listener);
    return () => {
      this.listeners.delete(listener);
    };
  }

  private emit(next: Partial<CameraLifecycleSnapshot>): void {
    if (this.disposed) return;
    const mergedStream = next.mediaStream !== undefined ? next.mediaStream : this.state.mediaStream;
    const nextCameraState = next.cameraState ?? this.state.cameraState;
    const hasLiveStream =
      nextCameraState === 'active' && streamHasLiveVideoTrack(mergedStream);
    this.state = {
      ...this.state,
      ...next,
      mediaStream: mergedStream,
      hasLiveStream,
      isDetectionPaused: this.isPageHidden || this.isTrackMuted || nextCameraState !== 'active',
    };
    for (const listener of this.listeners) {
      listener(this.state);
    }
  }

  private clearBackgroundTimer(): void {
    if (this.backgroundTimer !== null) {
      const clear = this.deps.clearTimer ?? clearTimeout;
      clear(this.backgroundTimer);
      this.backgroundTimer = null;
    }
  }

  private clearMuteTimer(): void {
    if (this.muteTimer !== null) {
      const clear = this.deps.clearTimer ?? clearTimeout;
      clear(this.muteTimer);
      this.muteTimer = null;
    }
  }

  private detachTrackListeners(): void {
    for (const cleanup of this.trackCleanups) {
      try {
        cleanup();
      } catch {
        // Ignore cleanup failure
      }
    }
    this.trackCleanups = [];
  }

  private stopCurrentStream(): void {
    this.clearBackgroundTimer();
    this.clearMuteTimer();
    this.isTrackMuted = false;
    this.detachTrackListeners();
    if (this.stream) {
      stopStreamTracks(this.stream);
      this.stream = null;
    }
    try {
      this.deps.detachVideo?.();
    } catch {
      // Ignore video detach error
    }
  }

  private attachTrackListeners(stream: CameraStreamLike, token: number): void {
    this.detachTrackListeners();
    const videoTracks = stream.getVideoTracks();
    for (const track of videoTracks) {
      const handleEnded = () => {
        if (this.disposed || this.requestToken !== token || this.stream !== stream) return;
        this.requestToken += 1;
        this.stopCurrentStream();
        this.emit({
          cameraState: 'error',
          mediaStream: null,
          errorInfo: createCameraLostError(),
        });
      };

      const handleMute = () => {
        if (this.disposed || this.requestToken !== token || this.stream !== stream) return;
        if (track.readyState === 'ended') {
          handleEnded();
          return;
        }
        this.isTrackMuted = true;
        this.emit({});
        this.clearMuteTimer();
        const schedule = this.deps.setTimer ?? setTimeout;
        this.muteTimer = schedule(() => {
          this.muteTimer = null;
          if (this.disposed || this.requestToken !== token || this.stream !== stream) return;
          if (!this.isTrackMuted && track.readyState === 'live') return;
          this.requestToken += 1;
          this.stopCurrentStream();
          this.emit({
            cameraState: 'error',
            mediaStream: null,
            errorInfo: createCameraLostError(),
          });
        }, this.muteGraceDelayMs);
      };

      const handleUnmute = () => {
        if (this.disposed || this.requestToken !== token || this.stream !== stream) return;
        this.isTrackMuted = false;
        this.clearMuteTimer();
        this.emit({});
      };

      track.addEventListener?.('ended', handleEnded);
      track.addEventListener?.('mute', handleMute);
      track.addEventListener?.('unmute', handleUnmute);
      this.trackCleanups.push(() => {
        track.removeEventListener?.('ended', handleEnded);
        track.removeEventListener?.('mute', handleMute);
        track.removeEventListener?.('unmute', handleUnmute);
      });
    }
  }

  private async refreshDeviceCount(): Promise<void> {
    if (!this.deps.enumerateDevices || this.disposed) return;
    try {
      const devices = await this.deps.enumerateDevices();
      if (this.disposed) return;
      const cams = devices.filter((d) => d.kind === 'videoinput');
      this.emit({ hasMultipleCameras: cams.length > 1 });
    } catch {
      // Ignore device enumeration errors
    }
  }

  async startCamera(requestedFacing: 'user' | 'environment' = this.state.facingMode): Promise<void> {
    if (this.disposed) return;
    const token = ++this.requestToken;
    this.stopCurrentStream();
    this.emit({
      facingMode: requestedFacing,
      errorInfo: null,
      mediaStream: null,
      cameraState: 'starting',
    });

    if (!this.deps.getUserMedia) {
      this.emit({
        errorInfo: mapCameraError(new DOMException('Camera API unavailable', 'NotFoundError'), {
          isSecureContext: this.deps.isSecureContext?.(),
        }),
        cameraState: 'error',
      });
      return;
    }

    let acquiredStream: CameraStreamLike | null = null;
    try {
      try {
        acquiredStream = await this.deps.getUserMedia(
          buildPrimaryCameraConstraints(requestedFacing),
        );
      } catch (firstErr) {
        if (firstErr instanceof Error && firstErr.name === 'OverconstrainedError') {
          if (this.disposed || this.requestToken !== token) return;
          acquiredStream = await this.deps.getUserMedia(
            buildOverconstrainedFallbackConstraints(requestedFacing),
          );
        } else {
          throw firstErr;
        }
      }

      // Guard against Stop, unmount, language/tab switch, or newer start while getUserMedia was pending
      if (this.disposed || this.requestToken !== token) {
        stopStreamTracks(acquiredStream);
        return;
      }

      // Guard against page being hidden while getUserMedia was pending
      if (this.isPageHidden) {
        stopStreamTracks(acquiredStream);
        this.emit({
          cameraState: 'paused',
          mediaStream: null,
          errorInfo: null,
        });
        return;
      }

      this.stream = acquiredStream;
      this.attachTrackListeners(acquiredStream, token);

      if (this.deps.attachAndPlay) {
        try {
          await this.deps.attachAndPlay(acquiredStream);
        } catch (playErr) {
          // If request was superseded while play() was pending, stop quietly
          if (this.disposed || this.requestToken !== token) {
            stopStreamTracks(acquiredStream);
            if (this.stream === acquiredStream) {
              this.stream = null;
            }
            return;
          }
          // AbortError on play() usually means a stream replacement or transient browser autoplay interruption:
          // never surface it as "Camera is currently in use".
          if (playErr instanceof Error && playErr.name === 'AbortError') {
            if (!streamHasLiveVideoTrack(acquiredStream)) {
              this.stopCurrentStream();
              this.emit({
                cameraState: 'error',
                mediaStream: null,
                errorInfo: mapCameraError(playErr, {
                  isSecureContext: this.deps.isSecureContext?.(),
                }),
              });
              return;
            }
            // Stream tracks are live; continue to active state rather than falsely claiming camera-in-use
          } else {
            throw playErr;
          }
        }
      }

      // Final token check after play() awaited
      if (this.disposed || this.requestToken !== token) {
        stopStreamTracks(acquiredStream);
        if (this.stream === acquiredStream) {
          this.stream = null;
        }
        return;
      }

      if (!streamHasLiveVideoTrack(acquiredStream)) {
        this.stopCurrentStream();
        this.emit({
          cameraState: 'error',
          mediaStream: null,
          errorInfo: createCameraLostError(),
        });
        return;
      }

      this.emit({
        cameraState: 'active',
        facingMode: requestedFacing,
        mediaStream: acquiredStream,
        errorInfo: null,
        streamSessionId: this.state.streamSessionId + 1,
      });
      void this.refreshDeviceCount();
    } catch (err) {
      if (acquiredStream && (this.disposed || this.requestToken !== token)) {
        stopStreamTracks(acquiredStream);
        return;
      }
      if (this.disposed || this.requestToken !== token) {
        return;
      }
      this.stopCurrentStream();
      this.emit({
        mediaStream: null,
        errorInfo: mapCameraError(err, { isSecureContext: this.deps.isSecureContext?.() }),
        cameraState: 'error',
      });
    }
  }

  stopCamera(): void {
    this.requestToken += 1;
    this.stopCurrentStream();
    this.emit({
      mediaStream: null,
      errorInfo: null,
      cameraState: 'consent',
    });
  }

  /**
   * Cancels an in-flight getUserMedia request without disturbing an already-active camera
   * (used when switching tabs or language while camera startup is still pending).
   */
  cancelPendingStart(): void {
    if (this.state.cameraState !== 'starting') return;
    this.requestToken += 1;
    this.stopCurrentStream();
    this.emit({
      mediaStream: null,
      errorInfo: null,
      cameraState: 'consent',
    });
  }

  switchCamera(): void {
    const next: 'user' | 'environment' =
      this.state.facingMode === 'user' ? 'environment' : 'user';
    if (this.state.cameraState === 'active' || this.state.cameraState === 'starting') {
      void this.startCamera(next);
    } else {
      this.emit({ facingMode: next });
    }
  }

  startSimulatedMode(): void {
    this.requestToken += 1;
    this.stopCurrentStream();
    this.emit({
      mediaStream: null,
      errorInfo: null,
      cameraState: 'simulated',
      streamSessionId: this.state.streamSessionId + 1,
    });
  }

  handleVisibilityChange(hidden: boolean): void {
    if (this.disposed) return;
    this.isPageHidden = hidden;

    if (hidden) {
      // Cancel pending startup immediately so camera never activates in background
      if (this.state.cameraState === 'starting') {
        this.requestToken += 1;
        this.stopCurrentStream();
        this.emit({
          cameraState: 'paused',
          mediaStream: null,
          errorInfo: null,
        });
        return;
      }

      if (this.state.cameraState === 'active') {
        // Pause detection immediately
        this.emit({});
        this.clearBackgroundTimer();
        const activeToken = this.requestToken;
        const schedule = this.deps.setTimer ?? setTimeout;
        this.backgroundTimer = schedule(() => {
          this.backgroundTimer = null;
          if (this.disposed || !this.isPageHidden || this.requestToken !== activeToken) return;
          this.requestToken += 1;
          this.stopCurrentStream();
          this.emit({
            cameraState: 'paused',
            mediaStream: null,
            errorInfo: null,
          });
        }, this.backgroundReleaseDelayMs);
      }
      return;
    }

    // Tab/app became visible again
    this.clearBackgroundTimer();
    if (this.state.cameraState === 'active') {
      if (!streamHasLiveVideoTrack(this.stream)) {
        this.requestToken += 1;
        this.stopCurrentStream();
        this.emit({
          cameraState: 'paused',
          mediaStream: null,
          errorInfo: null,
        });
      } else {
        // Resume live detection cleanly on the still-live stream
        this.emit({
          streamSessionId: this.state.streamSessionId + 1,
        });
      }
    } else {
      // Keep 'paused' so UI displays "Camera paused, tap to resume"
      this.emit({});
    }
  }

  async setResolution(width: number, height: number): Promise<boolean> {
    if (!this.stream) return false;
    const videoTrack = this.stream.getVideoTracks()[0];
    if (!videoTrack || typeof videoTrack.applyConstraints !== 'function') return false;
    try {
      await videoTrack.applyConstraints({
        width: { ideal: width },
        height: { ideal: height },
      });
      return true;
    } catch {
      return false;
    }
  }

  dispose(): void {
    this.disposed = true;
    this.requestToken += 1;
    this.stopCurrentStream();
    this.listeners.clear();
  }
}
