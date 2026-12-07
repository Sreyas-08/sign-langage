import { useCallback, useEffect, useRef, useState } from 'react';

export type CameraState = 'consent' | 'starting' | 'active' | 'simulated' | 'error';

export type CameraErrorCode =
  | 'permission-denied'
  | 'not-found'
  | 'in-use'
  | 'insecure-context'
  | 'unknown';

export interface CameraErrorInfo {
  code: CameraErrorCode;
  title: string;
  message: string;
  actionHint: string;
}

export function mapCameraError(err: unknown): CameraErrorInfo {
  const name = err instanceof Error ? err.name : '';

  if (
    typeof window !== 'undefined' &&
    !window.isSecureContext &&
    window.location.hostname !== 'localhost' &&
    window.location.hostname !== '127.0.0.1'
  ) {
    return {
      code: 'insecure-context',
      title: 'HTTPS required for camera access',
      message: 'Browsers only allow webcam access over a secure HTTPS connection (or localhost).',
      actionHint: 'Open SignSpeak over HTTPS, or use Interactive Demo mode to explore sign recognition.',
    };
  }

  if (name === 'NotAllowedError' || name === 'PermissionDeniedError' || name === 'SecurityError') {
    return {
      code: 'permission-denied',
      title: 'Camera permission was denied',
      message: 'SignSpeak needs camera access to track your hand signs locally on your device.',
      actionHint: 'Tap the camera icon in your browser address bar, allow camera access, then press Retry.',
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

  if (name === 'NotReadableError' || name === 'TrackStartError' || name === 'AbortError') {
    return {
      code: 'in-use',
      title: 'Camera is currently in use',
      message: 'Another app, video call, or browser tab is currently holding your camera.',
      actionHint: 'Close other apps using the camera and tap Retry.',
    };
  }

  return {
    code: 'unknown',
    title: 'Unable to start camera',
    message: err instanceof Error && err.message ? err.message : 'An unexpected camera error occurred.',
    actionHint: 'Check your device camera settings and tap Retry, or try Interactive Demo mode.',
  };
}

export function useSignCamera() {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const streamRef = useRef<MediaStream | null>(null);

  const [cameraState, setCameraState] = useState<CameraState>('consent');
  const [facingMode, setFacingMode] = useState<'user' | 'environment'>('user');
  const [errorInfo, setErrorInfo] = useState<CameraErrorInfo | null>(null);
  const [hasMultipleCameras, setHasMultipleCameras] = useState<boolean>(false);
  const [mediaStream, setMediaStream] = useState<MediaStream | null>(null);

  const stopTracks = useCallback(() => {
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((track) => track.stop());
      streamRef.current = null;
    }
    setMediaStream(null);
    if (videoRef.current) {
      videoRef.current.srcObject = null;
    }
  }, []);

  const refreshDeviceCount = useCallback(async () => {
    try {
      if (!navigator.mediaDevices?.enumerateDevices) return;
      const devices = await navigator.mediaDevices.enumerateDevices();
      const cams = devices.filter((d) => d.kind === 'videoinput');
      setHasMultipleCameras(cams.length > 1);
    } catch {
      // Ignore device enumeration errors
    }
  }, []);

  const startCamera = useCallback(
    async (requestedFacing: 'user' | 'environment' = facingMode) => {
      stopTracks();
      setErrorInfo(null);
      setCameraState('starting');

      if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        setErrorInfo(mapCameraError(new DOMException('Camera API unavailable', 'NotFoundError')));
        setCameraState('error');
        return;
      }

      try {
        let stream: MediaStream;
        try {
          stream = await navigator.mediaDevices.getUserMedia({
            video: {
              facingMode: { ideal: requestedFacing },
              width: { ideal: 640 },
              height: { ideal: 480 },
              frameRate: { ideal: 30, min: 20 },
            },
            audio: false,
          });
        } catch (firstErr) {
          // Relax constraints if OverconstrainedError occurs on some mobile/desktop webcams
          if (firstErr instanceof Error && firstErr.name === 'OverconstrainedError') {
            stream = await navigator.mediaDevices.getUserMedia({ video: true, audio: false });
          } else {
            throw firstErr;
          }
        }

        streamRef.current = stream;
        setMediaStream(stream);
        setFacingMode(requestedFacing);

        if (videoRef.current) {
          videoRef.current.srcObject = stream;
          await videoRef.current.play();
        }

        setCameraState('active');
        void refreshDeviceCount();
      } catch (err) {
        stopTracks();
        setErrorInfo(mapCameraError(err));
        setCameraState('error');
      }
    },
    [facingMode, refreshDeviceCount, stopTracks],
  );

  const stopCamera = useCallback(() => {
    stopTracks();
    setErrorInfo(null);
    setCameraState('consent');
  }, [stopTracks]);

  const switchCamera = useCallback(() => {
    const next = facingMode === 'user' ? 'environment' : 'user';
    setFacingMode(next);
    if (cameraState === 'active') {
      void startCamera(next);
    }
  }, [cameraState, facingMode, startCamera]);

  const startSimulatedMode = useCallback(() => {
    stopTracks();
    setErrorInfo(null);
    setCameraState('simulated');
  }, [stopTracks]);

  const setResolution = useCallback(async (width: number, height: number): Promise<boolean> => {
    const stream = streamRef.current;
    if (!stream) return false;
    const videoTrack = stream.getVideoTracks()[0];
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
  }, []);

  useEffect(() => {
    return () => {
      stopTracks();
    };
  }, [stopTracks]);

  return {
    videoRef,
    mediaStream,
    cameraState,
    facingMode,
    errorInfo,
    hasMultipleCameras,
    startCamera,
    stopCamera,
    switchCamera,
    startSimulatedMode,
    setResolution,
  };
}
